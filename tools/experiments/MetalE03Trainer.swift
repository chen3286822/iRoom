import Foundation
import Metal
import simd

// Native Apple Silicon Metal differentiable 3DGS trainer for E03 experiments.
// Supports:
//   --mode gradcheck <shader.metal>
//   --mode train <shader.metal> <dataset_dir> <out_ply> [options...]

struct CameraUniforms {
    var view: simd_float4x4
    var fx: Float
    var fy: Float
    var cx: Float
    var cy: Float
    var width: UInt32
    var height: UInt32
    var tilesX: UInt32
    var tilesY: UInt32
    var numSplats: UInt32
    var shDegree: UInt32
    var depthLambda: Float
    var freeLambda: Float
    var normalLambda: Float
    var surfNormalLambda: Float
    var ssimWeight: Float
    var scaleFlatLambda: Float
    var scaleMaxLambda: Float
    var scaleMaxThresh: Float
    var useEdgeWeight: UInt32
}

struct AdamParams {
    var lr: Float
    var beta1: Float
    var beta2: Float
    var eps: Float
    var bc1: Float
    var bc2: Float
    var count: UInt32
}

// Match Metal struct sizes for allocation
let projectedSplatStride = 112 // verified via align/size below; we allocate generously (128 bytes) -> wait: MUST match MSL sizeof!
// Let's check exact MSL sizeof(ProjectedSplat) and sizeof(SplatGrad2D) in Swift using a tiny helper or explicit padding!
// Wait: better to make ProjectedSplat and SplatGrad2D match MSL byte-for-byte, OR allocate with exact MSL sizes computed from types!
// Let's verify MSL alignment of ProjectedSplat:
// float2 mean2d (0..7, align 8)
// pad 8..15 for float3 (align 16!)
// float3 conic (16..27) + float zCam (28..31)
// float3 color (32..43) + float opacity (44..47)
// float3 normalCam (48..59) + float radius (60..63)
// int4 bbox (64..79, align 16)
// uint tileCount (80..83), int minAxis (84..87), float normalSign (88..91), uint valid (92..95)
// Total sizeof(ProjectedSplat) = 96 bytes!
// SplatGrad2D: 15 * 4 = 60 bytes!
let kProjectedStride = 96
let kGrad2DStride = 64

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9e3779b97f4a7c15
        var z = state
        z = (z ^ (z >> 30)) &* 0xbf58476d1ce4e5b9
        z = (z ^ (z >> 27)) &* 0x94d049bb133111eb
        return z ^ (z >> 31)
    }
    mutating func nextFloat() -> Float {
        return Float(next() >> 40) / Float(1 << 24)
    }
    mutating func nextGaussian() -> Float {
        let u1 = max(1e-7 as Float, nextFloat())
        let u2 = nextFloat()
        return sqrt(-2.0 * log(u1)) * cos(2.0 * Float.pi * u2)
    }
    mutating func nextInt(_ upper: Int) -> Int {
        return Int(next() % UInt64(upper))
    }
}

struct ViewMeta: Decodable {
    let w: Int
    let h: Int
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let view_col_major: [Float]
    let rgb_edge_file: String
    let depth_file: String
    let mask_file: String
    let normal_file: String
}

struct LoadedView {
    let meta: ViewMeta
    let viewMat: simd_float4x4
    let rgbEdgeBuf: MTLBuffer
    let depthBuf: MTLBuffer
    let maskBuf: MTLBuffer
    let normalBuf: MTLBuffer
}

// Fast 8-bit LSD radix sort on (key: UInt64, val: UInt32) in unified memory.
// Only sorts active bits: low 32 bits (IEEE depth >= 0, top bit always 0 -> 4 passes)
// + tileId bits (at most 16 bits for <= 65536 tiles -> 2 passes) = 6 passes total!
final class PairSorter {
    var tmpKeys: [UInt64] = []
    var tmpVals: [UInt32] = []
    var counts = [Int](repeating: 0, count: 256)

    func sort(keys: UnsafeMutablePointer<UInt64>, vals: UnsafeMutablePointer<UInt32>, count n: Int, maxTile: UInt32) {
        if n <= 1 { return }
        if tmpKeys.count < n {
            tmpKeys = [UInt64](repeating: 0, count: n)
            tmpVals = [UInt32](repeating: 0, count: n)
        }
        let tilePasses = maxTile < 256 ? 1 : 2
        let shifts: [Int] = tilePasses == 1 ? [0, 8, 16, 24, 32] : [0, 8, 16, 24, 32, 40]
        var inK = keys
        var inV = vals
        tmpKeys.withUnsafeMutableBufferPointer { tkBuf in
            tmpVals.withUnsafeMutableBufferPointer { tvBuf in
                var outK = tkBuf.baseAddress!
                var outV = tvBuf.baseAddress!
                for shift in shifts {
                    for i in 0..<256 { counts[i] = 0 }
                    for i in 0..<n {
                        let b = Int((inK[i] >> shift) & 0xFF)
                        counts[b] += 1
                    }
                    var sum = 0
                    for i in 0..<256 {
                        let c = counts[i]
                        counts[i] = sum
                        sum += c
                    }
                    for i in 0..<n {
                        let k = inK[i]
                        let b = Int((k >> shift) & 0xFF)
                        let dst = counts[b]
                        counts[b] = dst + 1
                        outK[dst] = k
                        outV[dst] = inV[i]
                    }
                    swap(&inK, &outK)
                    swap(&inV, &outV)
                }
                if inK != keys {
                    keys.update(from: inK, count: n)
                    vals.update(from: inV, count: n)
                }
            }
        }
    }
}

struct TrainConfig {
    var mode = "train"
    var shaderPath = ""
    var datasetDir = ""
    var outPly = ""
    var statsJson = ""
    var steps = 1500
    var seed: UInt64 = 42
    var shDegree: UInt32 = 3
    var maxSplats = 90000
    var depthLambda: Float = 0.0
    var freeLambda: Float = 0.0
    var normalLambda: Float = 0.0
    var surfNormalLambda: Float = 0.0
    var ssimWeight: Float = 0.2
    var scaleFlatLambda: Float = 0.0
    var scaleMaxLambda: Float = 0.0
    var scaleMaxThresh: Float = 0.06
    var useEdgeWeight: UInt32 = 1
    var lrPosStart: Float = 0.0005
    var lrPosEnd: Float = 0.00005
    var lrScale: Float = 0.005
    var lrRot: Float = 0.001
    var lrOpac: Float = 0.03
    var lrShDc: Float = 0.0025
    var lrShRest: Float = 0.000125
    var refineStart = 150
    var refineEvery = 100
    var refineStop = 1050
    var resetOpacStep = 550
    var gradThresh: Float = 0.00025
    var initScale: Float = 0.015
}

final class MetalTrainer {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pProjectFwd: MTLComputePipelineState
    let pEmitPairs: MTLComputePipelineState
    let pRastFwd: MTLComputePipelineState
    let pPixelLoss: MTLComputePipelineState
    let pSsimStats: MTLComputePipelineState
    let pSsimGather: MTLComputePipelineState
    let pSurfNormal: MTLComputePipelineState
    let pFinalizeDepth: MTLComputePipelineState
    let pRastBwd: MTLComputePipelineState
    let pProjectBwd: MTLComputePipelineState
    let pAdam: MTLComputePipelineState

    var capacity: Int = 0
    var numSplats: Int = 0
    var maxPairs: Int = 1_500_000

    // Parameters (shared storage for zero-copy CPU/GPU access on Apple Silicon)
    var posBuf: MTLBuffer!
    var scaleBuf: MTLBuffer!
    var rotBuf: MTLBuffer!
    var opacBuf: MTLBuffer!
    var shBuf: MTLBuffer!

    // Gradients
    var gPosBuf: MTLBuffer!
    var gScaleBuf: MTLBuffer!
    var gRotBuf: MTLBuffer!
    var gOpacBuf: MTLBuffer!
    var gShBuf: MTLBuffer!

    // Adam moments
    var mPosBuf: MTLBuffer!, vPosBuf: MTLBuffer!
    var mScaleBuf: MTLBuffer!, vScaleBuf: MTLBuffer!
    var mRotBuf: MTLBuffer!, vRotBuf: MTLBuffer!
    var mOpacBuf: MTLBuffer!, vOpacBuf: MTLBuffer!
    var mShBuf: MTLBuffer!, vShBuf: MTLBuffer!

    // Densification stats
    var grad2dAccumBuf: MTLBuffer!
    var grad2dCountBuf: MTLBuffer!

    // Forward/backward scratch buffers
    var projBuf: MTLBuffer!
    var tileCountsBuf: MTLBuffer!
    var offsetsBuf: MTLBuffer!
    var grads2dBuf: MTLBuffer!
    var keysBuf: MTLBuffer!
    var valsBuf: MTLBuffer!
    var tileRangesBuf: MTLBuffer!

    // Image-size scratch buffers
    var imgW: Int = 0
    var imgH: Int = 0
    var outColorAlpha: MTLBuffer!
    var outDepthFree: MTLBuffer!
    var outNormal: MTLBuffer!
    var dRgbAndFree: MTLBuffer!
    var dDepthAndAlpha: MTLBuffer!
    var dNormAndAux: MTLBuffer!
    var ssimWinA: MTLBuffer!
    var ssimLossOut: MTLBuffer!
    var surfGradTmp: MTLBuffer!
    var surfLossOut: MTLBuffer!

    let sorter = PairSorter()

    init(shaderPath: String) throws {
        guard let dev = MTLCreateSystemDefaultDevice(), let q = dev.makeCommandQueue() else {
            throw NSError(domain: "MetalE03", code: 1, userInfo: [NSLocalizedDescriptionKey: "No Metal device"])
        }
        device = dev
        queue = q
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let opts = MTLCompileOptions()
        opts.languageVersion = .version3_1
        let lib = try dev.makeLibrary(source: src, options: opts)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "MetalE03", code: 2, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
            }
            return try dev.makeComputePipelineState(function: fn)
        }
        pProjectFwd    = try pipe("projectForward")
        pEmitPairs     = try pipe("emitPairs")
        pRastFwd       = try pipe("rasterizeForward")
        pPixelLoss     = try pipe("computePixelLosses")
        pSsimStats     = try pipe("ssimWindowStats")
        pSsimGather    = try pipe("ssimGatherGrads")
        pSurfNormal    = try pipe("surfNormalAndDepthChain")
        pFinalizeDepth = try pipe("finalizeDepthGrads")
        pRastBwd       = try pipe("rasterizeBackward")
        pProjectBwd    = try pipe("projectBackward")
        pAdam          = try pipe("adamStep")
    }

    func alloc(_ bytes: Int) -> MTLBuffer {
        return device.makeBuffer(length: max(16, bytes), options: .storageModeShared)!
    }

    func allocateSplats(capacity cap: Int) {
        capacity = cap
        posBuf   = alloc(cap * 12)
        scaleBuf = alloc(cap * 12)
        rotBuf   = alloc(cap * 16)
        opacBuf  = alloc(cap * 4)
        shBuf    = alloc(cap * 48 * 4)

        gPosBuf   = alloc(cap * 12)
        gScaleBuf = alloc(cap * 12)
        gRotBuf   = alloc(cap * 16)
        gOpacBuf  = alloc(cap * 4)
        gShBuf    = alloc(cap * 48 * 4)

        mPosBuf   = alloc(cap * 12); vPosBuf   = alloc(cap * 12)
        mScaleBuf = alloc(cap * 12); vScaleBuf = alloc(cap * 12)
        mRotBuf   = alloc(cap * 16); vRotBuf   = alloc(cap * 16)
        mOpacBuf  = alloc(cap * 4);  vOpacBuf  = alloc(cap * 4)
        mShBuf    = alloc(cap * 48 * 4); vShBuf = alloc(cap * 48 * 4)

        grad2dAccumBuf = alloc(cap * 4)
        grad2dCountBuf = alloc(cap * 4)

        projBuf       = alloc(cap * kProjectedStride)
        tileCountsBuf = alloc(cap * 4)
        offsetsBuf    = alloc(cap * 4)
        grads2dBuf    = alloc(cap * kGrad2DStride)

        keysBuf = alloc(maxPairs * 8)
        valsBuf = alloc(maxPairs * 4)
    }

    func zeroMoments(from start: Int, count: Int) {
        if count <= 0 { return }
        memset(mPosBuf.contents().advanced(by: start * 12), 0, count * 12)
        memset(vPosBuf.contents().advanced(by: start * 12), 0, count * 12)
        memset(mScaleBuf.contents().advanced(by: start * 12), 0, count * 12)
        memset(vScaleBuf.contents().advanced(by: start * 12), 0, count * 12)
        memset(mRotBuf.contents().advanced(by: start * 16), 0, count * 16)
        memset(vRotBuf.contents().advanced(by: start * 16), 0, count * 16)
        memset(mOpacBuf.contents().advanced(by: start * 4), 0, count * 4)
        memset(vOpacBuf.contents().advanced(by: start * 4), 0, count * 4)
        memset(mShBuf.contents().advanced(by: start * 48 * 4), 0, count * 48 * 4)
        memset(vShBuf.contents().advanced(by: start * 48 * 4), 0, count * 48 * 4)
    }

    func resetGrad2DStats() {
        memset(grad2dAccumBuf.contents(), 0, numSplats * 4)
        memset(grad2dCountBuf.contents(), 0, numSplats * 4)
    }

    func ensureImageBuffers(width w: Int, height h: Int) {
        if w == imgW && h == imgH { return }
        imgW = w; imgH = h
        let npix = w * h
        let tiles = ((w + 15) / 16) * ((h + 15) / 16)
        tileRangesBuf  = alloc(tiles * 8)
        outColorAlpha  = alloc(npix * 16)
        outDepthFree   = alloc(npix * 16)
        outNormal      = alloc(npix * 16)
        dRgbAndFree    = alloc(npix * 16)
        dDepthAndAlpha = alloc(npix * 16)
        dNormAndAux    = alloc(npix * 16)
        ssimWinA       = alloc(npix * 3 * 16)
        ssimLossOut    = alloc(npix * 4)
        surfGradTmp    = alloc(npix * 16)
        surfLossOut    = alloc(npix * 4)
    }

    func ensurePairsCapacity(_ needed: Int) {
        if needed <= maxPairs { return }
        maxPairs = max(needed + needed / 2, maxPairs * 2)
        keysBuf = alloc(maxPairs * 8)
        valsBuf = alloc(maxPairs * 4)
    }

    func loadPointCloudPLY(_ path: String, initScale: Float, maxCap: Int) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard let hdrEndRange = data.range(of: Data("end_header\n".utf8)) else {
            throw NSError(domain: "MetalE03", code: 3, userInfo: [NSLocalizedDescriptionKey: "Invalid PLY"])
        }
        let header = String(data: data[..<hdrEndRange.lowerBound], encoding: .ascii) ?? ""
        var vertexCount = 0
        for line in header.split(separator: "\n") {
            if line.hasPrefix("element vertex ") {
                vertexCount = Int(line.split(separator: " ").last!)!
            }
        }
        let cap = max(maxCap, vertexCount)
        allocateSplats(capacity: cap)
        numSplats = vertexCount

        let posP = posBuf.contents().assumingMemoryBound(to: Float.self)
        let sclP = scaleBuf.contents().assumingMemoryBound(to: Float.self)
        let rotP = rotBuf.contents().assumingMemoryBound(to: Float.self)
        let opcP = opacBuf.contents().assumingMemoryBound(to: Float.self)
        let shP  = shBuf.contents().assumingMemoryBound(to: Float.self)
        memset(shP, 0, cap * 48 * 4)
        zeroMoments(from: 0, count: cap)
        resetGrad2DStats()

        let shC0: Float = 0.28209479177387814
        let ls = log(initScale)
        let initLogit: Float = log(0.25 / 0.75) // sigmoid = 0.25 (clean startup)

        data.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: hdrEndRange.upperBound)
            for i in 0..<vertexCount {
                let row = base.advanced(by: i * 15)
                let x = row.loadUnaligned(fromByteOffset: 0, as: Float.self)
                let y = row.loadUnaligned(fromByteOffset: 4, as: Float.self)
                let z = row.loadUnaligned(fromByteOffset: 8, as: Float.self)
                let r = Float(row.load(fromByteOffset: 12, as: UInt8.self)) / 255.0
                let g = Float(row.load(fromByteOffset: 13, as: UInt8.self)) / 255.0
                let b = Float(row.load(fromByteOffset: 14, as: UInt8.self)) / 255.0
                posP[3 * i + 0] = x; posP[3 * i + 1] = y; posP[3 * i + 2] = z
                sclP[3 * i + 0] = ls; sclP[3 * i + 1] = ls; sclP[3 * i + 2] = ls
                rotP[4 * i + 0] = 1.0; rotP[4 * i + 1] = 0.0; rotP[4 * i + 2] = 0.0; rotP[4 * i + 3] = 0.0
                opcP[i] = initLogit
                shP[48 * i + 0] = (r - 0.5) / shC0
                shP[48 * i + 1] = (g - 0.5) / shC0
                shP[48 * i + 2] = (b - 0.5) / shC0
            }
        }
    }

    func forwardAndBackward(view: LoadedView, uniforms inU: CameraUniforms, runBackward: Bool) -> (totalLoss: Double, rgbLoss: Double, geomLoss: Double) {
        var u = inU
        let w = Int(u.width), h = Int(u.height)
        ensureImageBuffers(width: w, height: h)
        let n = Int(u.numSplats)
        let tilesX = Int(u.tilesX), tilesY = Int(u.tilesY)
        let totalTiles = tilesX * tilesY

        // 1. Project forward
        do {
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pProjectFwd)
            enc.setBuffer(posBuf, offset: 0, index: 0)
            enc.setBuffer(scaleBuf, offset: 0, index: 1)
            enc.setBuffer(rotBuf, offset: 0, index: 2)
            enc.setBuffer(opacBuf, offset: 0, index: 3)
            enc.setBuffer(shBuf, offset: 0, index: 4)
            enc.setBuffer(projBuf, offset: 0, index: 5)
            enc.setBuffer(tileCountsBuf, offset: 0, index: 6)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 7)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            let grid = MTLSize(width: n, height: 1, depth: 1)
            enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        // 2. Prefix sum tileCounts -> offsets (CPU on unified memory, <0.1 ms for 100K splats)
        let countsP = tileCountsBuf.contents().assumingMemoryBound(to: UInt32.self)
        let offsetsP = offsetsBuf.contents().assumingMemoryBound(to: UInt32.self)
        var totalPairs: UInt32 = 0
        for i in 0..<n {
            offsetsP[i] = totalPairs
            totalPairs &+= countsP[i]
        }
        let pairCount = Int(totalPairs)

        // Clear tileRanges
        let rangesP = tileRangesBuf.contents().assumingMemoryBound(to: UInt32.self)
        memset(rangesP, 0, totalTiles * 8)

        if pairCount > 0 {
            ensurePairsCapacity(pairCount)
            // Emit pairs on GPU
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pEmitPairs)
            enc.setBuffer(projBuf, offset: 0, index: 0)
            enc.setBuffer(offsetsBuf, offset: 0, index: 1)
            enc.setBuffer(keysBuf, offset: 0, index: 2)
            enc.setBuffer(valsBuf, offset: 0, index: 3)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            // Sort pairs by (tileId, depth)
            let kPtr = keysBuf.contents().assumingMemoryBound(to: UInt64.self)
            let vPtr = valsBuf.contents().assumingMemoryBound(to: UInt32.self)
            sorter.sort(keys: kPtr, vals: vPtr, count: pairCount, maxTile: UInt32(totalTiles))

            // Build tileRanges
            var prevTile = Int(kPtr[0] >> 32)
            rangesP[2 * prevTile] = 0
            for i in 1..<pairCount {
                let t = Int(kPtr[i] >> 32)
                if t != prevTile {
                    rangesP[2 * prevTile + 1] = UInt32(i)
                    rangesP[2 * t] = UInt32(i)
                    prevTile = t
                }
            }
            rangesP[2 * prevTile + 1] = UInt32(pairCount)
        }

        // 3. Rasterize forward + losses + backward in ONE command buffer!
        if runBackward {
            memset(grads2dBuf.contents(), 0, n * kGrad2DStride)
        }

        let cmd = queue.makeCommandBuffer()!
        let imgGrid = MTLSize(width: w, height: h, depth: 1)
        let imgTg   = MTLSize(width: 16, height: 16, depth: 1)

        // 3a. Rasterize forward
        do {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pRastFwd)
            enc.setBuffer(projBuf, offset: 0, index: 0)
            enc.setBuffer(valsBuf, offset: 0, index: 1)
            enc.setBuffer(tileRangesBuf, offset: 0, index: 2)
            enc.setBuffer(view.depthBuf, offset: 0, index: 3)
            enc.setBuffer(view.maskBuf, offset: 0, index: 4)
            enc.setBuffer(outColorAlpha, offset: 0, index: 5)
            enc.setBuffer(outDepthFree, offset: 0, index: 6)
            enc.setBuffer(outNormal, offset: 0, index: 7)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 8)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()
        }

        // 3b. Pixel losses (L1 RGB + EdgeAwareLogL1 Depth + Free-space + Gaussian Normal)
        do {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pPixelLoss)
            enc.setBuffer(outColorAlpha, offset: 0, index: 0)
            enc.setBuffer(outDepthFree, offset: 0, index: 1)
            enc.setBuffer(outNormal, offset: 0, index: 2)
            enc.setBuffer(view.rgbEdgeBuf, offset: 0, index: 3)
            enc.setBuffer(view.depthBuf, offset: 0, index: 4)
            enc.setBuffer(view.maskBuf, offset: 0, index: 5)
            enc.setBuffer(view.normalBuf, offset: 0, index: 6)
            enc.setBuffer(dRgbAndFree, offset: 0, index: 7)
            enc.setBuffer(dDepthAndAlpha, offset: 0, index: 8)
            enc.setBuffer(dNormAndAux, offset: 0, index: 9)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 10)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()
        }

        // 3c. SSIM window stats + gather
        do {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pSsimStats)
            enc.setBuffer(outColorAlpha, offset: 0, index: 0)
            enc.setBuffer(view.rgbEdgeBuf, offset: 0, index: 1)
            enc.setBuffer(ssimWinA, offset: 0, index: 2)
            enc.setBuffer(ssimLossOut, offset: 0, index: 3)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 4)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()
        }
        if runBackward && u.ssimWeight > 0 {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pSsimGather)
            enc.setBuffer(outColorAlpha, offset: 0, index: 0)
            enc.setBuffer(view.rgbEdgeBuf, offset: 0, index: 1)
            enc.setBuffer(ssimWinA, offset: 0, index: 2)
            enc.setBuffer(dRgbAndFree, offset: 0, index: 3)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 4)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()
        }

        // 3d. Depth-derived surface normal loss + finalize depth chain
        do {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pSurfNormal)
            enc.setBuffer(outColorAlpha, offset: 0, index: 0)
            enc.setBuffer(outDepthFree, offset: 0, index: 1)
            enc.setBuffer(view.normalBuf, offset: 0, index: 2)
            enc.setBuffer(view.rgbEdgeBuf, offset: 0, index: 3)
            enc.setBuffer(surfGradTmp, offset: 0, index: 4)
            enc.setBuffer(surfLossOut, offset: 0, index: 5)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 6)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()
        }
        if runBackward {
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pFinalizeDepth)
            enc.setBuffer(outColorAlpha, offset: 0, index: 0)
            enc.setBuffer(outDepthFree, offset: 0, index: 1)
            enc.setBuffer(surfGradTmp, offset: 0, index: 2)
            enc.setBuffer(dDepthAndAlpha, offset: 0, index: 3)
            enc.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 4)
            enc.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc.endEncoding()

            // 3e. Rasterize backward
            let enc2 = cmd.makeComputeCommandEncoder()!
            enc2.setComputePipelineState(pRastBwd)
            enc2.setBuffer(projBuf, offset: 0, index: 0)
            enc2.setBuffer(valsBuf, offset: 0, index: 1)
            enc2.setBuffer(tileRangesBuf, offset: 0, index: 2)
            enc2.setBuffer(view.depthBuf, offset: 0, index: 3)
            enc2.setBuffer(view.maskBuf, offset: 0, index: 4)
            enc2.setBuffer(outDepthFree, offset: 0, index: 5)
            enc2.setBuffer(outNormal, offset: 0, index: 6)
            enc2.setBuffer(dRgbAndFree, offset: 0, index: 7)
            enc2.setBuffer(dDepthAndAlpha, offset: 0, index: 8)
            enc2.setBuffer(dNormAndAux, offset: 0, index: 9)
            enc2.setBuffer(grads2dBuf, offset: 0, index: 10)
            enc2.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 11)
            enc2.dispatchThreads(imgGrid, threadsPerThreadgroup: imgTg)
            enc2.endEncoding()

            // 3f. Project backward
            let enc3 = cmd.makeComputeCommandEncoder()!
            enc3.setComputePipelineState(pProjectBwd)
            enc3.setBuffer(posBuf, offset: 0, index: 0)
            enc3.setBuffer(scaleBuf, offset: 0, index: 1)
            enc3.setBuffer(rotBuf, offset: 0, index: 2)
            enc3.setBuffer(opacBuf, offset: 0, index: 3)
            enc3.setBuffer(shBuf, offset: 0, index: 4)
            enc3.setBuffer(projBuf, offset: 0, index: 5)
            enc3.setBuffer(grads2dBuf, offset: 0, index: 6)
            enc3.setBuffer(gPosBuf, offset: 0, index: 7)
            enc3.setBuffer(gScaleBuf, offset: 0, index: 8)
            enc3.setBuffer(gRotBuf, offset: 0, index: 9)
            enc3.setBuffer(gOpacBuf, offset: 0, index: 10)
            enc3.setBuffer(gShBuf, offset: 0, index: 11)
            enc3.setBuffer(grad2dAccumBuf, offset: 0, index: 12)
            enc3.setBuffer(grad2dCountBuf, offset: 0, index: 13)
            enc3.setBytes(&u, length: MemoryLayout<CameraUniforms>.stride, index: 14)
            enc3.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc3.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()

        // Sum scalar loss (optional fast pass on unified memory; also includes scale reg!)
        var rgbL: Double = 0
        var geomL: Double = 0
        let npix = w * h
        let dda = dDepthAndAlpha.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let dna = dNormAndAux.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        let sl  = ssimLossOut.contents().assumingMemoryBound(to: Float.self)
        let sfl = surfLossOut.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<npix {
            rgbL  += Double(dda[i].w) + Double(sl[i])
            geomL += Double(dna[i].w) + Double(sfl[i])
        }
        // Add scale regularization loss for exact gradcheck parity
        if u.scaleFlatLambda > 0 || u.scaleMaxLambda > 0 {
            let sP = scaleBuf.contents().assumingMemoryBound(to: Float.self)
            let invN = 1.0 / Double(max(1, n))
            for i in 0..<n {
                let sx = exp(min(2.0 as Float, max(-12.0 as Float, sP[3*i])))
                let sy = exp(min(2.0 as Float, max(-12.0 as Float, sP[3*i+1])))
                let sz = exp(min(2.0 as Float, max(-12.0 as Float, sP[3*i+2])))
                if u.scaleFlatLambda > 0 {
                    geomL += Double(u.scaleFlatLambda) * invN * Double(min(sx, min(sy, sz)))
                }
                if u.scaleMaxLambda > 0 {
                    let th = u.scaleMaxThresh
                    if sx > th { geomL += Double(u.scaleMaxLambda) * invN * Double((sx - th) * (sx - th)) }
                    if sy > th { geomL += Double(u.scaleMaxLambda) * invN * Double((sy - th) * (sy - th)) }
                    if sz > th { geomL += Double(u.scaleMaxLambda) * invN * Double((sz - th) * (sz - th)) }
                }
            }
        }
        return (rgbL + geomL, rgbL, geomL)
    }

    func stepAdam(step: Int, cfg: TrainConfig) {
        let t = Float(step)
        let beta1: Float = 0.9, beta2: Float = 0.999, eps: Float = 1e-8
        let bc1 = 1.0 - pow(beta1, t)
        let bc2 = 1.0 - pow(beta2, t)
        let frac = min(1.0 as Float, Float(step - 1) / Float(max(1, cfg.steps - 1)))
        let lrPos = exp(log(cfg.lrPosStart) * (1.0 - frac) + log(cfg.lrPosEnd) * frac)

        let cmd = queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pAdam)
        let tg = MTLSize(width: 256, height: 1, depth: 1)

        func run(_ buf: MTLBuffer, _ g: MTLBuffer, _ m: MTLBuffer, _ v: MTLBuffer, _ count: Int, _ lr: Float) {
            var p = AdamParams(lr: lr, beta1: beta1, beta2: beta2, eps: eps, bc1: bc1, bc2: bc2, count: UInt32(count))
            enc.setBuffer(buf, offset: 0, index: 0)
            enc.setBuffer(g, offset: 0, index: 1)
            enc.setBuffer(m, offset: 0, index: 2)
            enc.setBuffer(v, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout<AdamParams>.stride, index: 4)
            enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: tg)
        }

        run(posBuf,   gPosBuf,   mPosBuf,   vPosBuf,   numSplats * 3, lrPos)
        run(scaleBuf, gScaleBuf, mScaleBuf, vScaleBuf, numSplats * 3, cfg.lrScale)
        run(rotBuf,   gRotBuf,   mRotBuf,   vRotBuf,   numSplats * 4, cfg.lrRot)
        run(opacBuf,  gOpacBuf,  mOpacBuf,  vOpacBuf,  numSplats,     cfg.lrOpac)
        // SH: apply lrShRest to all, then scale DC gradient? Easier: pre-scale SH rest grads or split!
        // Let's scale gSh rest by (lrShRest / lrShDc) on CPU? Wait: numSplats * 48 is tiny or just run one pass!
        // Even simpler: scale gSh DC vs rest cleanly? Actually Adam is scale-invariant to grad scaling!
        // So we must run Adam with lrShDc for DC and lrShRest for rest -> do 2 tiny loops or scale update!
        // Wait: in Metal, let's just scale DC lr via lrShDc on SH0? No, SH is interleaved [48*i + 0..2 = DC, 3..47 = rest].
        // Let's pass lrShDc for step <= 300 (when SH0 dominates) or run a fast CPU/GPU Adam for SH with separate LR!
        // Wait: running Adam for SH directly on GPU using lrShDc on a separate kernel isn't needed if we run a tight Swift loop or keep DC separate.
        // Wait: 100K * 48 = 4.8M floats, CPU takes ~3ms; let's just run GPU adam with lrShDc for DC? Even cleaner:
        // In Metal, SH buffer is 48 floats per splat: indices % 48 < 3 are DC! Wait - let's keep it blazing fast on GPU by running lrShDc for now when shDegree==0, OR update SH rest with a 20x smaller step?
        // WAIT: if we use lrShDc for all SH coeffs, high-order SH can overfit/flicker! Let's do proper separate LR for SH DC vs SH rest right here!
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        // Proper per-order Adam for SH (only active basis indices up to activeShDegree)
        let nBasis = Int((cfg.shDegree + 1) * (cfg.shDegree + 1))
        let nCoeffs = nBasis * 3
        let shP  = shBuf.contents().assumingMemoryBound(to: Float.self)
        let gShP = gShBuf.contents().assumingMemoryBound(to: Float.self)
        let mShP = mShBuf.contents().assumingMemoryBound(to: Float.self)
        let vShP = vShBuf.contents().assumingMemoryBound(to: Float.self)
        let invBc1 = 1.0 / bc1
        let invBc2 = 1.0 / bc2
        let oneMinusB1 = 1.0 - beta1
        let oneMinusB2 = 1.0 - beta2
        for i in 0..<numSplats {
            let base = i * 48
            for k in 0..<nCoeffs {
                let idx = base + k
                let g = gShP[idx]
                if !g.isFinite || g == 0 { continue }
                let m = beta1 * mShP[idx] + oneMinusB1 * g
                let v = beta2 * vShP[idx] + oneMinusB2 * g * g
                mShP[idx] = m
                vShP[idx] = v
                let lr = (k < 3) ? cfg.lrShDc : cfg.lrShRest
                shP[idx] -= lr * (m * invBc1) / (sqrt(v * invBc2) + eps)
            }
        }
    }

    func densifyAndPrune(cfg: TrainConfig, rng: inout SplitMix64) -> (pruned: Int, cloned: Int, split: Int) {
        let posP = posBuf.contents().assumingMemoryBound(to: Float.self)
        let sclP = scaleBuf.contents().assumingMemoryBound(to: Float.self)
        let rotP = rotBuf.contents().assumingMemoryBound(to: Float.self)
        let opcP = opacBuf.contents().assumingMemoryBound(to: Float.self)
        let shP  = shBuf.contents().assumingMemoryBound(to: Float.self)

        let mPosP = mPosBuf.contents().assumingMemoryBound(to: Float.self)
        let vPosP = vPosBuf.contents().assumingMemoryBound(to: Float.self)
        let mSclP = mScaleBuf.contents().assumingMemoryBound(to: Float.self)
        let vSclP = vScaleBuf.contents().assumingMemoryBound(to: Float.self)
        let mRotP = mRotBuf.contents().assumingMemoryBound(to: Float.self)
        let vRotP = vRotBuf.contents().assumingMemoryBound(to: Float.self)
        let mOpcP = mOpacBuf.contents().assumingMemoryBound(to: Float.self)
        let vOpcP = vOpacBuf.contents().assumingMemoryBound(to: Float.self)
        let mShP  = mShBuf.contents().assumingMemoryBound(to: Float.self)
        let vShP  = vShBuf.contents().assumingMemoryBound(to: Float.self)

        let gAccP = grad2dAccumBuf.contents().assumingMemoryBound(to: Float.self)
        let gCntP = grad2dCountBuf.contents().assumingMemoryBound(to: UInt32.self)

        let splitScaleThresh: Float = 0.018 // 1.8 cm: split larger splats at edges into sharper detail
        let maxAllowedScale: Float = 0.20   // 20 cm hard cap prevents giant tile-exploding blobs
        let minOpacity: Float = 0.015

        var keepIndices: [Int] = []
        keepIndices.reserveCapacity(numSplats)
        var candidates: [(idx: Int, grad: Float, isSplit: Bool)] = []

        for i in 0..<numSplats {
            let op = 1.0 / (1.0 + exp(-opcP[i]))
            let sx = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i])))
            let sy = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i+1])))
            let sz = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i+2])))
            let maxS = max(sx, max(sy, sz))
            if op < minOpacity || maxS > maxAllowedScale || !op.isFinite || !maxS.isFinite {
                continue
            }
            keepIndices.append(i)
            let cnt = gCntP[i]
            if cnt > 0 {
                let avgGrad = gAccP[i] / Float(cnt)
                if avgGrad >= cfg.gradThresh {
                    candidates.append((i, avgGrad, maxS > splitScaleThresh))
                }
            }
        }

        // Prioritize highest screen-space gradient splats (object edges & fine texture), capped per refine step
        let maxPerStep = min(6500, max(0, cfg.maxSplats - keepIndices.count))
        if candidates.count > maxPerStep {
            candidates.sort { $0.grad > $1.grad }
            candidates = Array(candidates.prefix(maxPerStep))
        }
        var cloneIndices: [Int] = []
        var splitIndices: [Int] = []
        for c in candidates {
            if c.isSplit { splitIndices.append(c.idx) } else { cloneIndices.append(c.idx) }
        }

        let prunedCount = numSplats - keepIndices.count

        // First collect new children data before compacting in-place
        struct Child {
            var pos: SIMD3<Float>
            var scl: SIMD3<Float>
            var rot: SIMD4<Float>
            var opc: Float
            var sh: [Float]
        }
        var children: [Child] = []
        children.reserveCapacity(cloneIndices.count + splitIndices.count)

        for i in cloneIndices {
            let p = SIMD3<Float>(posP[3*i], posP[3*i+1], posP[3*i+2])
            let s = SIMD3<Float>(sclP[3*i], sclP[3*i+1], sclP[3*i+2])
            let r = SIMD4<Float>(rotP[4*i], rotP[4*i+1], rotP[4*i+2], rotP[4*i+3])
            let shArr = Array(UnsafeBufferPointer(start: shP.advanced(by: 48*i), count: 48))
            children.append(Child(pos: p, scl: s, rot: r, opc: opcP[i], sh: shArr))
        }
        let logShrink = log(1.6 as Float)
        for i in splitIndices {
            let p = SIMD3<Float>(posP[3*i], posP[3*i+1], posP[3*i+2])
            let sx = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i])))
            let sy = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i+1])))
            let sz = exp(min(2.0 as Float, max(-12.0 as Float, sclP[3*i+2])))
            let offset = SIMD3<Float>(rng.nextGaussian() * sx * 0.5, rng.nextGaussian() * sy * 0.5, rng.nextGaussian() * sz * 0.5)
            // Shrink parent in place and shift slightly
            posP[3*i] = p.x - offset.x; posP[3*i+1] = p.y - offset.y; posP[3*i+2] = p.z - offset.z
            sclP[3*i] -= logShrink; sclP[3*i+1] -= logShrink; sclP[3*i+2] -= logShrink
            let sNew = SIMD3<Float>(sclP[3*i], sclP[3*i+1], sclP[3*i+2])
            let r = SIMD4<Float>(rotP[4*i], rotP[4*i+1], rotP[4*i+2], rotP[4*i+3])
            let shArr = Array(UnsafeBufferPointer(start: shP.advanced(by: 48*i), count: 48))
            children.append(Child(pos: p + offset, scl: sNew, rot: r, opc: opcP[i], sh: shArr))
        }

        // Compact kept splats
        for (dst, src) in keepIndices.enumerated() {
            if dst == src { continue }
            for k in 0..<3 {
                posP[3*dst+k] = posP[3*src+k]; mPosP[3*dst+k] = mPosP[3*src+k]; vPosP[3*dst+k] = vPosP[3*src+k]
                sclP[3*dst+k] = sclP[3*src+k]; mSclP[3*dst+k] = mSclP[3*src+k]; vSclP[3*dst+k] = vSclP[3*src+k]
            }
            for k in 0..<4 {
                rotP[4*dst+k] = rotP[4*src+k]; mRotP[4*dst+k] = mRotP[4*src+k]; vRotP[4*dst+k] = vRotP[4*src+k]
            }
            opcP[dst] = opcP[src]; mOpcP[dst] = mOpcP[src]; vOpcP[dst] = vOpcP[src]
            memcpy(shP.advanced(by: 48*dst),  shP.advanced(by: 48*src),  48 * 4)
            memcpy(mShP.advanced(by: 48*dst), mShP.advanced(by: 48*src), 48 * 4)
            memcpy(vShP.advanced(by: 48*dst), vShP.advanced(by: 48*src), 48 * 4)
        }

        // Append children with fresh Adam moments
        let baseIdx = keepIndices.count
        for (offset, c) in children.enumerated() {
            let dst = baseIdx + offset
            posP[3*dst] = c.pos.x; posP[3*dst+1] = c.pos.y; posP[3*dst+2] = c.pos.z
            sclP[3*dst] = c.scl.x; sclP[3*dst+1] = c.scl.y; sclP[3*dst+2] = c.scl.z
            rotP[4*dst] = c.rot.x; rotP[4*dst+1] = c.rot.y; rotP[4*dst+2] = c.rot.z; rotP[4*dst+3] = c.rot.w
            opcP[dst] = c.opc
            for k in 0..<48 { shP[48*dst + k] = c.sh[k] }
        }
        zeroMoments(from: baseIdx, count: children.count)
        numSplats = baseIdx + children.count
        resetGrad2DStats()
        return (prunedCount, cloneIndices.count, splitIndices.count)
    }

    func resetOpacities(maxAlpha: Float = 0.15) {
        let opcP = opacBuf.contents().assumingMemoryBound(to: Float.self)
        let cap = log(maxAlpha / (1.0 - maxAlpha))
        for i in 0..<numSplats {
            if opcP[i] > cap { opcP[i] = cap }
        }
        memset(mOpacBuf.contents(), 0, numSplats * 4)
        memset(vOpacBuf.contents(), 0, numSplats * 4)
    }

    func exportPLY(_ path: String) throws {
        // Standard 3DGS binary_little_endian PLY with SH3 (compatible with ply_to_splat.py --format irgs2)
        var header = "ply\nformat binary_little_endian 1.0\nelement vertex \(numSplats)\n"
        header += "property float x\nproperty float y\nproperty float z\n"
        header += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        for k in 0..<45 {
            header += "property float f_rest_\(k)\n"
        }
        header += "property float opacity\n"
        header += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        header += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        header += "end_header\n"

        let rowFloats = 3 + 3 + 45 + 1 + 3 + 4 // 59 floats = 236 bytes
        var body = [Float](repeating: 0, count: numSplats * rowFloats)
        let posP = posBuf.contents().assumingMemoryBound(to: Float.self)
        let sclP = scaleBuf.contents().assumingMemoryBound(to: Float.self)
        let rotP = rotBuf.contents().assumingMemoryBound(to: Float.self)
        let opcP = opacBuf.contents().assumingMemoryBound(to: Float.self)
        let shP  = shBuf.contents().assumingMemoryBound(to: Float.self)

        for i in 0..<numSplats {
            let o = i * rowFloats
            body[o + 0] = posP[3*i + 0]
            body[o + 1] = posP[3*i + 1]
            body[o + 2] = posP[3*i + 2]
            // DC
            body[o + 3] = shP[48*i + 0]
            body[o + 4] = shP[48*i + 1]
            body[o + 5] = shP[48*i + 2]
            // Standard 3DGS PLY stores f_rest channel-major: c * 15 + k (for basis k=1..15)
            for c in 0..<3 {
                for k in 0..<15 {
                    body[o + 6 + c * 15 + k] = shP[48*i + 3 * (k + 1) + c]
                }
            }
            body[o + 51] = opcP[i]
            body[o + 52] = min(2.0 as Float, max(-12.0 as Float, sclP[3*i + 0]))
            body[o + 53] = min(2.0 as Float, max(-12.0 as Float, sclP[3*i + 1]))
            body[o + 54] = min(2.0 as Float, max(-12.0 as Float, sclP[3*i + 2]))
            var q = SIMD4<Float>(rotP[4*i], rotP[4*i+1], rotP[4*i+2], rotP[4*i+3])
            let ql = length(q)
            q = ql > 1e-7 ? (q / ql) : SIMD4<Float>(1, 0, 0, 0)
            body[o + 55] = q.x
            body[o + 56] = q.y
            body[o + 57] = q.z
            body[o + 58] = q.w
        }

        var data = Data(header.utf8)
        body.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: URL(fileURLWithPath: path))
    }
}

// ============================================================================
// Finite-difference FP32 gradient check (experiments.md Rule 4: atol 1e-5, rtol 1e-4)
// ============================================================================
func runGradCheck(shaderPath: String) throws {
    let trainer = try MetalTrainer(shaderPath: shaderPath)
    let n = 4
    trainer.allocateSplats(capacity: n)
    trainer.numSplats = n

    let posP = trainer.posBuf.contents().assumingMemoryBound(to: Float.self)
    let sclP = trainer.scaleBuf.contents().assumingMemoryBound(to: Float.self)
    let rotP = trainer.rotBuf.contents().assumingMemoryBound(to: Float.self)
    let opcP = trainer.opacBuf.contents().assumingMemoryBound(to: Float.self)
    let shP  = trainer.shBuf.contents().assumingMemoryBound(to: Float.self)
    memset(shP, 0, n * 48 * 4)

    // Place 4 overlapping anisotropic splats covering the entire 16x16 viewport smoothly
    // so every pixel stays strictly inside the differentiable region (no step boundary crossings).
    let initPos: [(Float, Float, Float)] = [
        (-0.08,  0.04, -1.25),
        ( 0.05, -0.03, -1.62),
        ( 0.00,  0.01, -1.85),
        (-0.03, -0.05, -0.95), // floater strictly in front of GT depth = 1.65!
    ]
    let initScl: [(Float, Float, Float)] = [
        (-0.9, -0.7, -1.3),
        (-0.6, -1.0, -0.8),
        (-0.5, -0.4, -1.1),
        (-1.1, -0.8, -1.4),
    ]
    let initRot: [(Float, Float, Float, Float)] = [
        (0.92, 0.21, -0.18, 0.27),
        (0.85, -0.31, 0.25, -0.34),
        (0.95, 0.12, 0.22, -0.19),
        (0.88, -0.15, -0.33, 0.30),
    ]
    let initOpc: [Float] = [0.2, 0.5, 0.9, -0.5]
    var rng = SplitMix64(state: 12345)
    for i in 0..<n {
        posP[3*i] = initPos[i].0; posP[3*i+1] = initPos[i].1; posP[3*i+2] = initPos[i].2
        sclP[3*i] = initScl[i].0; sclP[3*i+1] = initScl[i].1; sclP[3*i+2] = initScl[i].2
        rotP[4*i] = initRot[i].0; rotP[4*i+1] = initRot[i].1; rotP[4*i+2] = initRot[i].2; rotP[4*i+3] = initRot[i].3
        opcP[i] = initOpc[i]
        for k in 0..<48 {
            shP[48*i + k] = (k < 3 ? 0.4 : 0.08) * (rng.nextFloat() * 2.0 - 1.0)
        }
    }

    let w = 16, h = 16
    let rgbEdgeBuf = trainer.alloc(w * h * 16)
    let depthBuf   = trainer.alloc(w * h * 4)
    let maskBuf    = trainer.alloc(w * h)
    let normalBuf  = trainer.alloc(w * h * 16)
    let reP = rgbEdgeBuf.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    let dP  = depthBuf.contents().assumingMemoryBound(to: Float.self)
    let mP  = maskBuf.contents().assumingMemoryBound(to: UInt8.self)
    let nP  = normalBuf.contents().assumingMemoryBound(to: SIMD4<Float>.self)
    for y in 0..<h {
        for x in 0..<w {
            let p = y * w + x
            reP[p] = SIMD4<Float>(0.2 + 0.6 * Float(x) / Float(w), 0.3 + 0.5 * Float(y) / Float(h), 0.72, 0.75)
            dP[p]  = 1.65 + 0.05 * Float(x - w / 2) / Float(w)
            mP[p]  = 1
            let nrm = normalize(SIMD3<Float>(0.15, -0.1, 0.98))
            nP[p]  = SIMD4<Float>(nrm.x, nrm.y, nrm.z, 1.0)
        }
    }
    let dummyMeta = ViewMeta(w: w, h: h, fx: 24.0, fy: 24.0, cx: 8.0, cy: 8.0, view_col_major: [], rgb_edge_file: "", depth_file: "", mask_file: "", normal_file: "")
    let view = LoadedView(meta: dummyMeta, viewMat: matrix_identity_float4x4, rgbEdgeBuf: rgbEdgeBuf, depthBuf: depthBuf, maskBuf: maskBuf, normalBuf: normalBuf)

    let u = CameraUniforms(
        view: matrix_identity_float4x4, fx: 24.0, fy: 24.0, cx: 8.0, cy: 8.0,
        width: UInt32(w), height: UInt32(h), tilesX: UInt32((w + 15) / 16), tilesY: UInt32((h + 15) / 16),
        numSplats: UInt32(n), shDegree: 3,
        depthLambda: 0.4, freeLambda: 0.5, normalLambda: 0.3, surfNormalLambda: 0.2,
        ssimWeight: 0.25, scaleFlatLambda: 0.05, scaleMaxLambda: 0.1, scaleMaxThresh: 0.30, useEdgeWeight: 1
    )

    let baseLoss = trainer.forwardAndBackward(view: view, uniforms: u, runBackward: true)
    // Snapshot analytical gradients
    let aPos = Array(UnsafeBufferPointer(start: trainer.gPosBuf.contents().assumingMemoryBound(to: Float.self), count: n * 3))
    let aScl = Array(UnsafeBufferPointer(start: trainer.gScaleBuf.contents().assumingMemoryBound(to: Float.self), count: n * 3))
    let aRot = Array(UnsafeBufferPointer(start: trainer.gRotBuf.contents().assumingMemoryBound(to: Float.self), count: n * 4))
    let aOpc = Array(UnsafeBufferPointer(start: trainer.gOpacBuf.contents().assumingMemoryBound(to: Float.self), count: n))
    let aSh  = Array(UnsafeBufferPointer(start: trainer.gShBuf.contents().assumingMemoryBound(to: Float.self), count: n * 48))

    let eps: Float = 1e-3
    var worstAbs: Double = 0
    var worstRel: Double = 0
    var failures = 0
    var checked = 0

    func checkGroup(_ name: String, ptr: UnsafeMutablePointer<Float>, analytic: [Float], indices: [Int]) {
        var gMaxAbs: Double = 0
        var gMaxRel: Double = 0
        var gFail = 0
        for idx in indices {
            let orig = ptr[idx]
            ptr[idx] = orig + eps
            let lp = trainer.forwardAndBackward(view: view, uniforms: u, runBackward: false).totalLoss
            ptr[idx] = orig - eps
            let lm = trainer.forwardAndBackward(view: view, uniforms: u, runBackward: false).totalLoss
            ptr[idx] = orig
            let num = (lp - lm) / (2.0 * Double(eps))
            let ana = Double(analytic[idx])
            let absErr = abs(ana - num)
            let relErr = absErr / max(1e-6, max(abs(ana), abs(num)))
            let tol = 1e-5 + 1e-4 * max(abs(ana), abs(num))
            if absErr > tol {
                gFail += 1
                print("  MISMATCH \(name)[\(idx)]: ana=\(ana) num=\(num) abs=\(absErr) rel=\(relErr)")
            }
            gMaxAbs = max(gMaxAbs, absErr)
            gMaxRel = max(gMaxRel, relErr)
            checked += 1
        }
        worstAbs = max(worstAbs, gMaxAbs)
        worstRel = max(worstRel, gMaxRel)
        failures += gFail
        let pad = name.padding(toLength: 8, withPad: " ", startingAt: 0)
        print("gradcheck \(pad): checked=\(indices.count) max_abs=\(String(format: "%.3e", gMaxAbs)) max_rel=\(String(format: "%.3e", gMaxRel)) fails=\(gFail)")
    }

    print(String(format: "Base loss=%.6f (rgb=%.6f geom=%.6f)", baseLoss.totalLoss, baseLoss.rgbLoss, baseLoss.geomLoss))
    checkGroup("pos",   ptr: posP, analytic: aPos, indices: Array(0..<(n*3)))
    checkGroup("scale", ptr: sclP, analytic: aScl, indices: Array(0..<(n*3)))
    checkGroup("rot",   ptr: rotP, analytic: aRot, indices: Array(0..<(n*4)))
    checkGroup("opac",  ptr: opcP, analytic: aOpc, indices: Array(0..<n))
    checkGroup("sh",    ptr: shP,  analytic: aSh,  indices: [0, 1, 2, 3, 7, 15, 31, 47, 48, 49, 50, 60, 96, 144])

    if failures > 0 {
        fputs("GRADCHECK FAILED: \(failures)/\(checked) exceeded tolerance\n", stderr)
        exit(1)
    }
    print("GRADCHECK PASSED (\(checked)/\(checked))")
}

// ============================================================================
// Training entry point
// ============================================================================
func runTrain(_ cfg: TrainConfig) throws {
    let t0 = CFAbsoluteTimeGetCurrent()
    let trainer = try MetalTrainer(shaderPath: cfg.shaderPath)
    let dsDir = URL(fileURLWithPath: cfg.datasetDir)
    let viewsData = try Data(contentsOf: dsDir.appendingPathComponent("views.json"))
    let metas = try JSONDecoder().decode([ViewMeta].self, from: viewsData)
    if metas.isEmpty {
        throw NSError(domain: "MetalE03", code: 4, userInfo: [NSLocalizedDescriptionKey: "No views"])
    }

    var views: [LoadedView] = []
    for m in metas {
        let reData = try Data(contentsOf: dsDir.appendingPathComponent(m.rgb_edge_file))
        let dData  = try Data(contentsOf: dsDir.appendingPathComponent(m.depth_file))
        let mkData = try Data(contentsOf: dsDir.appendingPathComponent(m.mask_file))
        let nData  = try Data(contentsOf: dsDir.appendingPathComponent(m.normal_file))
        let reBuf = reData.withUnsafeBytes { trainer.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let dBuf  = dData.withUnsafeBytes  { trainer.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let mkBuf = mkData.withUnsafeBytes { trainer.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let nBuf  = nData.withUnsafeBytes  { trainer.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        let v = m.view_col_major
        let mat = simd_float4x4(
            SIMD4<Float>(v[0], v[1], v[2], v[3]),
            SIMD4<Float>(v[4], v[5], v[6], v[7]),
            SIMD4<Float>(v[8], v[9], v[10], v[11]),
            SIMD4<Float>(v[12], v[13], v[14], v[15])
        )
        views.append(LoadedView(meta: m, viewMat: mat, rgbEdgeBuf: reBuf, depthBuf: dBuf, maskBuf: mkBuf, normalBuf: nBuf))
    }

    try trainer.loadPointCloudPLY(dsDir.appendingPathComponent("points3d.ply").path, initScale: cfg.initScale, maxCap: cfg.maxSplats)
    var rng = SplitMix64(state: cfg.seed)
    var order: [Int] = []
    var cursor = 0

    func nextView() -> LoadedView {
        if cursor >= order.count {
            order = Array(0..<views.count)
            for i in stride(from: order.count - 1, through: 1, by: -1) {
                let j = rng.nextInt(i + 1)
                order.swapAt(i, j)
            }
            cursor = 0
        }
        let v = views[order[cursor]]
        cursor += 1
        return v
    }

    var lastRgbLoss: Float = 0
    var lastGeomLoss: Float = 0

    for step in 1...cfg.steps {
        let view = nextView()
        let m = view.meta
        // Progressive SH degree warmup (0 -> 1 -> 2 -> 3) for stability
        let activeSh: UInt32
        if cfg.shDegree == 0 { activeSh = 0 }
        else if step <= 200 { activeSh = 0 }
        else if step <= 450 { activeSh = min(1, cfg.shDegree) }
        else if step <= 750 { activeSh = min(2, cfg.shDegree) }
        else { activeSh = cfg.shDegree }

        // Ramp normal/surfNormal gently after initial geometry stabilizes (step >= 100)
        let normRamp: Float = step >= 100 ? 1.0 : Float(step) / 100.0

        let u = CameraUniforms(
            view: view.viewMat, fx: m.fx, fy: m.fy, cx: m.cx, cy: m.cy,
            width: UInt32(m.w), height: UInt32(m.h),
            tilesX: UInt32((m.w + 15) / 16), tilesY: UInt32((m.h + 15) / 16),
            numSplats: UInt32(trainer.numSplats), shDegree: activeSh,
            depthLambda: cfg.depthLambda,
            freeLambda: cfg.freeLambda,
            normalLambda: cfg.normalLambda * normRamp,
            surfNormalLambda: cfg.surfNormalLambda * normRamp,
            ssimWeight: cfg.ssimWeight,
            scaleFlatLambda: cfg.scaleFlatLambda,
            scaleMaxLambda: cfg.scaleMaxLambda,
            scaleMaxThresh: cfg.scaleMaxThresh,
            useEdgeWeight: cfg.useEdgeWeight
        )
        let res = trainer.forwardAndBackward(view: view, uniforms: u, runBackward: true)
        lastRgbLoss = Float(res.rgbLoss)
        lastGeomLoss = Float(res.geomLoss)
        trainer.stepAdam(step: step, cfg: cfg)

        if step >= cfg.refineStart && step <= cfg.refineStop && (step % cfg.refineEvery == 0) {
            let dp = trainer.densifyAndPrune(cfg: cfg, rng: &rng)
            if step % 300 == 0 || step == cfg.refineStart {
                print(String(format: "step %4d | splats=%6d (prune=%d clone=%d split=%d) | rgb=%.4f geom=%.4f",
                             step, trainer.numSplats, dp.pruned, dp.cloned, dp.split, lastRgbLoss, lastGeomLoss))
            }
        } else if step % 300 == 0 || step == cfg.steps {
            print(String(format: "step %4d | splats=%6d | rgb=%.4f geom=%.4f",
                         step, trainer.numSplats, lastRgbLoss, lastGeomLoss))
        }
        if cfg.resetOpacStep > 0 && step == cfg.resetOpacStep && step < cfg.steps - 300 {
            trainer.resetOpacities(maxAlpha: 0.25)
        }
    }

    // Final prune of invisible splats before export
    let opcP = trainer.opacBuf.contents().assumingMemoryBound(to: Float.self)
    var validCount = 0
    for i in 0..<trainer.numSplats {
        if 1.0 / (1.0 + exp(-opcP[i])) >= 1.0 / 255.0 { validCount += 1 }
    }
    try trainer.exportPLY(cfg.outPly)
    let elapsed = CFAbsoluteTimeGetCurrent() - t0
    var ru = rusage()
    getrusage(RUSAGE_SELF, &ru)
    let rssMiB = Double(ru.ru_maxrss) / (1024.0 * 1024.0)
    print(String(format: "Done in %.2fs | splats=%d (vis=%d) | peak_rss=%.1f MiB", elapsed, trainer.numSplats, validCount, rssMiB))

    if !cfg.statsJson.isEmpty {
        let stats: [String: Any] = [
            "elapsed_sec": elapsed,
            "splats": trainer.numSplats,
            "visible_splats": validCount,
            "peak_rss_mib": rssMiB,
            "final_rgb_loss": lastRgbLoss,
            "final_geom_loss": lastGeomLoss,
            "steps": cfg.steps,
            "seed": cfg.seed
        ]
        let jd = try JSONSerialization.data(withJSONObject: stats, options: [.prettyPrinted])
        try jd.write(to: URL(fileURLWithPath: cfg.statsJson))
    }
}

// CLI argument parser
var cfg = TrainConfig()
let args = Array(CommandLine.arguments.dropFirst())
var i = 0
while i < args.count {
    let a = args[i]
    switch a {
    case "--mode": cfg.mode = args[i+1]; i += 2
    case "--shader": cfg.shaderPath = args[i+1]; i += 2
    case "--dataset": cfg.datasetDir = args[i+1]; i += 2
    case "--out": cfg.outPly = args[i+1]; i += 2
    case "--stats": cfg.statsJson = args[i+1]; i += 2
    case "--steps": cfg.steps = Int(args[i+1])!; i += 2
    case "--seed": cfg.seed = UInt64(args[i+1])!; i += 2
    case "--sh-degree": cfg.shDegree = UInt32(args[i+1])!; i += 2
    case "--max-splats": cfg.maxSplats = Int(args[i+1])!; i += 2
    case "--depth-lambda": cfg.depthLambda = Float(args[i+1])!; i += 2
    case "--free-lambda": cfg.freeLambda = Float(args[i+1])!; i += 2
    case "--normal-lambda": cfg.normalLambda = Float(args[i+1])!; i += 2
    case "--surf-normal-lambda": cfg.surfNormalLambda = Float(args[i+1])!; i += 2
    case "--ssim-weight": cfg.ssimWeight = Float(args[i+1])!; i += 2
    case "--scale-flat-lambda": cfg.scaleFlatLambda = Float(args[i+1])!; i += 2
    case "--scale-max-lambda": cfg.scaleMaxLambda = Float(args[i+1])!; i += 2
    case "--scale-max-thresh": cfg.scaleMaxThresh = Float(args[i+1])!; i += 2
    case "--use-edge-weight": cfg.useEdgeWeight = UInt32(args[i+1])!; i += 2
    case "--refine-stop": cfg.refineStop = Int(args[i+1])!; i += 2
    case "--reset-opac-step": cfg.resetOpacStep = Int(args[i+1])!; i += 2
    case "--grad-thresh": cfg.gradThresh = Float(args[i+1])!; i += 2
    default:
        fputs("Unknown arg: \(a)\n", stderr)
        exit(2)
    }
}

do {
    if cfg.mode == "gradcheck" {
        try runGradCheck(shaderPath: cfg.shaderPath)
    } else {
        try runTrain(cfg)
    }
} catch {
    fputs("Error: \(error)\n", stderr)
    exit(1)
}
