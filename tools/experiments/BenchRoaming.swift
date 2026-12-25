import Foundation
import Metal
import simd

// Standalone E07 Metal Roaming FPS, Memory & Continuous-Path Flicker Benchmark.
// Supports IRGS v1 (32B), IRGS v2 (128B SH3), and single-file IRGS v3 (SH0/SH3 + optional int8 T*T texture).
// Uses the exact same 16384-bucket CPU depth sorter and Metal splat shader as iOS/iRoom/SplatView.swift.
//
// Usage:
//   bench_roaming <model.splat|.irgs3> <poses.json> <width> <height> <out_dir> [save_frames=0|1]

struct PoseItem: Decodable {
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let view_col_major: [Float]
}

struct SplatUniforms {
    var view: simd_float4x4
    var projection: simd_float4x4
    var viewport: SIMD2<Float>
    var focalX: Float
    var focalY: Float
    var cx: Float
    var cy: Float
    var formatVersion: Int32
    var texRes: UInt32
    var hasSh3: UInt32
    var pad: UInt32
}

let shaderSrc = """
#include <metal_stdlib>
using namespace metal;

struct IRGSSplat {
    packed_float3 pos;
    half sx, sy, sz, sa;
    half rw, rx, ry, rz;
    uchar4 color;
};
static_assert(sizeof(IRGSSplat) == 32, "IRGSSplat must be 32 bytes");

struct SplatUniforms {
    float4x4 view;
    float4x4 projection;
    float2 viewport;
    float focalX;
    float focalY;
    float cx;
    float cy;
    int formatVersion;
    uint texRes;
    uint hasSh3;
    uint pad;
};

struct TexOut {
    float4 position [[position]];
    float4 color;
    float2 local;
    float3 camPos [[flat]];
    float3 uCam [[flat]];
    float3 vCam [[flat]];
    float3 nCam [[flat]];
    float dPlane [[flat]];
    uint splatIdx [[flat]];
};

float3 evaluateSH(const device half* sh, float3 dir) {
    float x = dir.x, y = dir.y, z = dir.z;
    float xx = x*x, yy = y*y, zz = z*z;
    float b[16];
    b[0] = 0.2820947918;
    b[1] = -0.4886025119*y;
    b[2] = 0.4886025119*z;
    b[3] = -0.4886025119*x;
    b[4] = 1.0925484306*x*y;
    b[5] = -1.0925484306*y*z;
    b[6] = 0.3153915653*(2.0*zz-xx-yy);
    b[7] = -1.0925484306*x*z;
    b[8] = 0.5462742153*(xx-yy);
    b[9] = -0.5900435899*y*(3.0*xx-yy);
    b[10] = 2.8906114426*x*y*z;
    b[11] = -0.4570457995*y*(4.0*zz-xx-yy);
    b[12] = 0.3731763326*z*(2.0*zz-3.0*xx-3.0*yy);
    b[13] = -0.4570457995*x*(4.0*zz-xx-yy);
    b[14] = 1.4453057213*z*(xx-yy);
    b[15] = -0.5900435899*x*(xx-3.0*yy);
    float3 rgb = float3(0.5);
    for (int i = 0; i < 16; ++i) {
        rgb += b[i] * float3(sh[3*i], sh[3*i+1], sh[3*i+2]);
    }
    return max(rgb, float3(0.0));
}

constant float2 kQuad[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
};

vertex TexOut roamVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    const device uchar* rawBuf [[buffer(0)]],
    const device uint* order [[buffer(1)]],
    constant SplatUniforms& u [[buffer(2)]]
) {
    TexOut out;
    out.position = float4(2.0, 2.0, 2.0, 1.0);
    out.color = float4(0.0);
    out.local = float2(0.0);
    out.camPos = float3(0.0);
    out.uCam = float3(0.0);
    out.vCam = float3(0.0);
    out.nCam = float3(0.0, 0.0, 1.0);
    out.dPlane = 0.0;
    out.splatIdx = 0;

    uint idx = order[instanceID];
    if (idx == 0xFFFFFFFFu) return out;
    uint64_t stride = (u.hasSh3 != 0) ? 128ull : 32ull;
    const device uchar* record = rawBuf + uint64_t(idx) * stride;
    const device IRGSSplat* s = (const device IRGSSplat*)record;
    float3 pos = float3(s->pos);
    float3 sc = float3(float(s->sx), float(s->sy), float(s->sz));
    float4 q = float4(float(s->rw), float(s->rx), float(s->ry), float(s->rz));
    float4 col = float4(float3(s->color.rgb) / 255.0, float(s->sa));
    if (col.a < 1.0 / 255.0) return out;

    float4 camPos4 = u.view * float4(pos, 1.0);
    float3 camPos = camPos4.xyz;
    if (camPos.z >= -0.15) return out;

    float4 clip = u.projection * camPos4;
    if (clip.w <= 0.0) return out;
    float lim = 1.25 * clip.w;
    if (fabs(clip.x) > lim || fabs(clip.y) > lim) return out;

    q /= max(1e-6, length(q));
    float w = q.x, x = q.y, y = q.z, z = q.w;
    float3x3 R = float3x3(
        float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z),       2.0 * (x * z - w * y)),
        float3(2.0 * (x * y - w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
        float3(2.0 * (x * z + w * y),       2.0 * (y * z - w * x),       1.0 - 2.0 * (x * x + y * y))
    );
    float3x3 M = float3x3(R[0] * sc.x, R[1] * sc.y, R[2] * sc.z);
    float3x3 cov3D = M * transpose(M);

    float tz = camPos.z;
    float limX = 1.3 * (u.viewport.x * 0.5 / max(1.0, u.focalX));
    float limY = 1.3 * (u.viewport.y * 0.5 / max(1.0, u.focalY));
    float tx = clamp(camPos.x / tz, -limX, limX) * tz;
    float ty = clamp(camPos.y / tz, -limY, limY) * tz;
    float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    if (u.hasSh3 != 0) {
        const device half* sh = (const device half*)(record + 32ull);
        col.rgb = evaluateSH(sh, normalize(transpose(W) * camPos));
    }
    float3 j0 = float3(u.focalX / tz, 0.0, -u.focalX * tx / (tz * tz));
    float3 j1 = float3(0.0, u.focalY / tz, -u.focalY * ty / (tz * tz));
    float3 t0 = transpose(W) * j0;
    float3 t1 = transpose(W) * j1;

    float a = dot(t0, cov3D * t0) + 0.3;
    float b = dot(t0, cov3D * t1);
    float d = dot(t1, cov3D * t1) + 0.3;
    float mid = 0.5 * (a + d);
    float disc = sqrt(max(0.0, mid * mid - (a * d - b * b)));
    float lam1 = mid + disc;
    float lam2 = max(0.05, mid - disc);
    float2 evRaw = float2(b, lam1 - a);
    float evLen = length(evRaw);
    float2 v1 = (evLen > 1e-6) ? (evRaw / evLen) : float2(1.0, 0.0);
    float2 v2 = float2(-v1.y, v1.x);

    float r1 = min(220.0, sqrt(lam1) * 2.6);
    float r2 = min(220.0, sqrt(lam2) * 2.6);
    if (r1 < 0.35 && r2 < 0.35) return out;
    float2 qCorner = kQuad[vertexID];
    float2 offsetPx = qCorner.x * v1 * r1 + qCorner.y * v2 * r2;
    float2 ndc = clip.xy / clip.w + offsetPx * float2(2.0 / u.viewport.x, 2.0 / u.viewport.y);

    out.position = float4(ndc, clip.z / clip.w, 1.0);
    out.color = col;
    out.local = qCorner * 2.6;
    out.splatIdx = idx;
    out.camPos = camPos;

    if (u.texRes > 0) {
        int minAxis = 0;
        if (sc.y < sc.x && sc.y <= sc.z) minAxis = 1;
        else if (sc.z < sc.x && sc.z < sc.y) minAxis = 2;
        float3 nCam = W * R[minAxis];
        if (dot(nCam, -camPos) < 0.0) nCam = -nCam;
        int axU = (minAxis + 1) % 3;
        int axV = (minAxis + 2) % 3;
        float su = max(1e-4f, 1.8f * ((axU == 0) ? sc.x : ((axU == 1) ? sc.y : sc.z)));
        float sv = max(1e-4f, 1.8f * ((axV == 0) ? sc.x : ((axV == 1) ? sc.y : sc.z)));
        out.uCam = (W * R[axU]) / su;
        out.vCam = (W * R[axV]) / sv;
        out.nCam = nCam;
        out.dPlane = dot(camPos, nCam);
    }
    return out;
}

fragment float4 roamFragment(
    TexOut in [[stage_in]],
    const device char* texBuf [[buffer(0)]],
    constant SplatUniforms& u [[buffer(1)]]
) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    float alpha = min(0.99, in.color.a * exp(-0.5 * r2));
    if (alpha < (1.0 / 255.0)) discard_fragment();

    float3 rgb = in.color.rgb;
    if (u.texRes > 0) {
        float3 ray = float3((in.position.x - u.cx) / u.focalX, (u.cy - in.position.y) / u.focalY, -1.0f);
        float3 rayU = normalize(ray);
        float cosInc = fabs(dot(rayU, in.nCam));
        float wTex = smoothstep(0.12f, 0.30f, cosInc);
        float denom = dot(ray, in.nCam);
        if (wTex > 0.0f && fabs(denom) >= 1e-4f) {
            float tHit = in.dPlane / denom;
            if (tHit > 0.0f) {
                float3 delta = tHit * ray - in.camPos;
                float gx = clamp(dot(delta, in.uCam) * 0.5f + 0.5f, 0.0f, 1.0f) * float(u.texRes - 1);
                float gy = clamp(dot(delta, in.vCam) * 0.5f + 0.5f, 0.0f, 1.0f) * float(u.texRes - 1);
                uint x0 = uint(floor(gx)), y0 = uint(floor(gy));
                uint x1 = min(x0 + 1, u.texRes - 1), y1 = min(y0 + 1, u.texRes - 1);
                float fx = gx - float(x0), fy = gy - float(y0);
                uint64_t base = uint64_t(in.splatIdx) * uint64_t(u.texRes * u.texRes * 3);
                uint i00 = (y0 * u.texRes + x0) * 3;
                uint i10 = (y0 * u.texRes + x1) * 3;
                uint i01 = (y1 * u.texRes + x0) * 3;
                uint i11 = (y1 * u.texRes + x1) * 3;
                float qScale = 0.75f / 127.0f;
                float3 c00 = float3(texBuf[base+i00], texBuf[base+i00+1], texBuf[base+i00+2]) * qScale;
                float3 c10 = float3(texBuf[base+i10], texBuf[base+i10+1], texBuf[base+i10+2]) * qScale;
                float3 c01 = float3(texBuf[base+i01], texBuf[base+i01+1], texBuf[base+i01+2]) * qScale;
                float3 c11 = float3(texBuf[base+i11], texBuf[base+i11+1], texBuf[base+i11+2]) * qScale;
                float3 dTex = (1.0f - fx) * (1.0f - fy) * c00 + fx * (1.0f - fy) * c10
                            + (1.0f - fx) * fy * c01 + fx * fy * c11;
                rgb = clamp(rgb + wTex * dTex, float3(0.0f), float3(1.0f));
            }
        }
    }
    return float4(rgb * alpha, alpha);
}

fragment float4 roamDepthFragment(TexOut in [[stage_in]]) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    float alpha = min(0.99, in.color.a * exp(-0.5 * r2));
    if (alpha < (1.0 / 255.0)) discard_fragment();
    float z = -in.camPos.z;
    return float4(z * alpha, alpha, 0.0, alpha);
}
"""

guard CommandLine.arguments.count >= 6 else {
    fputs("Usage: bench_roaming <model> <poses.json> <width> <height> <out_dir> [save_frames]\n", stderr)
    exit(2)
}

let modelPath = CommandLine.arguments[1]
let posesPath = CommandLine.arguments[2]
let width = Int(CommandLine.arguments[3])!
let height = Int(CommandLine.arguments[4])!
let outDir = URL(fileURLWithPath: CommandLine.arguments[5])
let saveFrames = CommandLine.arguments.count >= 7 && CommandLine.arguments[6] == "1"
try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let lib = try device.makeLibrary(source: shaderSrc, options: nil)

let rDesc = MTLRenderPipelineDescriptor()
rDesc.vertexFunction = lib.makeFunction(name: "roamVertex")
rDesc.fragmentFunction = lib.makeFunction(name: "roamFragment")
let ca = rDesc.colorAttachments[0]!
ca.pixelFormat = .bgra8Unorm
ca.isBlendingEnabled = true
ca.rgbBlendOperation = .add
ca.alphaBlendOperation = .add
ca.sourceRGBBlendFactor = .one
ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
ca.sourceAlphaBlendFactor = .one
ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
let rgbPipe = try device.makeRenderPipelineState(descriptor: rDesc)

let dDesc = MTLRenderPipelineDescriptor()
dDesc.vertexFunction = lib.makeFunction(name: "roamVertex")
dDesc.fragmentFunction = lib.makeFunction(name: "roamDepthFragment")
let dca = dDesc.colorAttachments[0]!
dca.pixelFormat = .rgba32Float
dca.isBlendingEnabled = true
dca.rgbBlendOperation = .add
dca.alphaBlendOperation = .add
dca.sourceRGBBlendFactor = .one
dca.destinationRGBBlendFactor = .oneMinusSourceAlpha
dca.sourceAlphaBlendFactor = .one
dca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
let depthPipe = try device.makeRenderPipelineState(descriptor: dDesc)

// Load IRGS v1 / v2 / v3
let raw = try Data(contentsOf: URL(fileURLWithPath: modelPath))
let magic = String(decoding: raw.prefix(4), as: UTF8.self)
guard magic == "IRGS", raw.count >= 64 else {
    fputs("Expected IRGS v1/v2/v3 file\n", stderr)
    exit(1)
}
let version = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
let count = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })
var texRes: UInt32 = 0
var hasSh3: UInt32 = (version == 2) ? 1 : 0
if version == 3 {
    texRes = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) }
    let flags = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self) }
    hasSh3 = (flags & 1)
}
let stride = (hasSh3 != 0) ? 128 : 32
let geomLen = count * stride
let texLen = count * Int(texRes * texRes * 3)

let splatBuf = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32), length: geomLen, options: .storageModeShared)! }
let texBuf: MTLBuffer = texLen > 0
    ? raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32 + geomLen), length: texLen, options: .storageModeShared)! }
    : device.makeBuffer(length: 16, options: .storageModeShared)!

var positions = [SIMD3<Float>](repeating: .zero, count: count)
raw.withUnsafeBytes { ptr in
    for i in 0..<count {
        let o = 32 + i * stride
        positions[i] = SIMD3(
            ptr.loadUnaligned(fromByteOffset: o, as: Float.self),
            ptr.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
            ptr.loadUnaligned(fromByteOffset: o + 8, as: Float.self)
        )
    }
}

let orderBuf = device.makeBuffer(length: count * 4, options: .storageModeShared)!
let cDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
cDesc.usage = .renderTarget
cDesc.storageMode = .shared
let colorTex = device.makeTexture(descriptor: cDesc)!

let fDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: width, height: height, mipmapped: false)
fDesc.usage = .renderTarget
fDesc.storageMode = .shared
let depthTex = device.makeTexture(descriptor: fDesc)!

let poses = try JSONDecoder().decode([PoseItem].self, from: Data(contentsOf: URL(fileURLWithPath: posesPath)))

// Exact SplatView.swift 16384-bucket back-to-front depth sorter
let buckets = 16384
var sortDepths = [Float](repeating: 0, count: count)
var sortCounts = [Int](repeating: 0, count: buckets)
var sortOffsets = [Int](repeating: 0, count: buckets)

func bucketSort(camPos: SIMD3<Float>, camFwd: SIMD3<Float>) -> Int {
    for b in 0..<buckets { sortCounts[b] = 0 }
    let minD: Float = 0.12, maxD: Float = 10.0
    let invSpan = Float(buckets - 1) / (maxD - minD)
    var visible = 0
    for i in 0..<count {
        let p = positions[i]
        let d = (p.x - camPos.x) * camFwd.x + (p.y - camPos.y) * camFwd.y + (p.z - camPos.z) * camFwd.z
        if !d.isFinite || d < minD || d > maxD {
            sortDepths[i] = -1
            continue
        }
        sortDepths[i] = d
        let b = buckets - 1 - Int((d - minD) * invSpan)
        sortCounts[b] &+= 1
        visible &+= 1
    }
    var sum = 0
    for b in 0..<buckets { sortOffsets[b] = sum; sum &+= sortCounts[b] }
    let outPtr = orderBuf.contents().bindMemory(to: UInt32.self, capacity: count)
    for i in 0..<count {
        let d = sortDepths[i]
        if d < 0 { continue }
        let b = buckets - 1 - Int((d - minD) * invSpan)
        outPtr[sortOffsets[b]] = UInt32(i)
        sortOffsets[b] &+= 1
    }
    return visible
}

let rgbPass = MTLRenderPassDescriptor()
rgbPass.colorAttachments[0].texture = colorTex
rgbPass.colorAttachments[0].loadAction = .clear
rgbPass.colorAttachments[0].storeAction = .store
rgbPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

let depthPass = MTLRenderPassDescriptor()
depthPass.colorAttachments[0].texture = depthTex
depthPass.colorAttachments[0].loadAction = .clear
depthPass.colorAttachments[0].storeAction = .store
depthPass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

var sortMs: [Double] = []
var gpuMs: [Double] = []
var totalMs: [Double] = []
var frameBuf = [UInt8](repeating: 0, count: width * height * 4)
var depthOutBuf = [Float](repeating: 0, count: width * height * 4)

for (fi, item) in poses.enumerated() {
    let v = item.view_col_major
    let view = simd_float4x4(
        SIMD4(v[0], v[1], v[2], v[3]),
        SIMD4(v[4], v[5], v[6], v[7]),
        SIMD4(v[8], v[9], v[10], v[11]),
        SIMD4(v[12], v[13], v[14], v[15])
    )
    let c2w = view.inverse
    let camPos = SIMD3<Float>(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z)
    let camFwd = simd_normalize(SIMD3<Float>(-c2w.columns.2.x, -c2w.columns.2.y, -c2w.columns.2.z))

    let W = Float(width), H = Float(height)
    let proj = simd_float4x4(columns: (
        SIMD4(2 * item.fx / W, 0, 0, 0),
        SIMD4(0, 2 * item.fy / H, 0, 0),
        SIMD4(1 - 2 * item.cx / W, 2 * item.cy / H - 1, -1.001, -1),
        SIMD4(0, 0, -0.02, 0)
    ))

    let t0 = CFAbsoluteTimeGetCurrent()
    let vis = bucketSort(camPos: camPos, camFwd: camFwd)
    let t1 = CFAbsoluteTimeGetCurrent()

    var u = SplatUniforms(
        view: view, projection: proj, viewport: SIMD2(W, H),
        focalX: item.fx, focalY: item.fy, cx: item.cx, cy: item.cy,
        formatVersion: Int32(version), texRes: texRes, hasSh3: hasSh3, pad: 0
    )

    let cmd = queue.makeCommandBuffer()!
    let enc = cmd.makeRenderCommandEncoder(descriptor: rgbPass)!
    enc.setRenderPipelineState(rgbPipe)
    enc.setVertexBuffer(splatBuf, offset: 0, index: 0)
    enc.setVertexBuffer(orderBuf, offset: 0, index: 1)
    enc.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    enc.setFragmentBuffer(texBuf, offset: 0, index: 0)
    enc.setFragmentBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 1)
    if vis > 0 {
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: vis)
    }
    enc.endEncoding()
    cmd.commit()
    cmd.waitUntilCompleted()
    let t2 = CFAbsoluteTimeGetCurrent()

    // Skip frame 0 warmup from steady-state FPS timings
    if fi > 0 {
        sortMs.append((t1 - t0) * 1000.0)
        let g = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : (t2 - t1) * 1000.0
        gpuMs.append(g)
        totalMs.append((t2 - t0) * 1000.0)
    }

    if saveFrames {
        colorTex.getBytes(&frameBuf, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        try Data(frameBuf).write(to: outDir.appendingPathComponent(String(format: "f_%03d.bgra", fi)))

        // Also render expected depth (not included in FPS timing above!) for static-region reprojection flicker check
        let dCmd = queue.makeCommandBuffer()!
        let dEnc = dCmd.makeRenderCommandEncoder(descriptor: depthPass)!
        dEnc.setRenderPipelineState(depthPipe)
        dEnc.setVertexBuffer(splatBuf, offset: 0, index: 0)
        dEnc.setVertexBuffer(orderBuf, offset: 0, index: 1)
        dEnc.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
        if vis > 0 {
            dEnc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: vis)
        }
        dEnc.endEncoding()
        dCmd.commit()
        dCmd.waitUntilCompleted()
        depthTex.getBytes(&depthOutBuf, bytesPerRow: width * 16, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        try depthOutBuf.withUnsafeBytes { try Data($0).write(to: outDir.appendingPathComponent(String(format: "f_%03d.depth", fi))) }
    }
}

func pct(_ xs: [Double], _ p: Double) -> Double {
    let s = xs.sorted()
    guard !s.isEmpty else { return 0 }
    let idx = min(s.count - 1, max(0, Int(Double(s.count - 1) * p)))
    return s[idx]
}

let metalMemMiB = Double(splatBuf.length + texBuf.length + orderBuf.length) / (1024.0 * 1024.0)
let summary: [String: Any] = [
    "device": device.name,
    "width": width, "height": height,
    "version": Int(version), "count": count, "tex_res": Int(texRes), "has_sh3": hasSh3 != 0,
    "frames_timed": gpuMs.count,
    "gpu_p50_ms": pct(gpuMs, 0.50),
    "gpu_p95_ms": pct(gpuMs, 0.95),
    "sort_p50_ms": pct(sortMs, 0.50),
    "sort_p95_ms": pct(sortMs, 0.95),
    "total_p50_ms": pct(totalMs, 0.50),
    "total_p95_ms": pct(totalMs, 0.95),
    "gpu_p95_fps": 1000.0 / max(0.01, pct(gpuMs, 0.95)),
    "total_p95_fps": 1000.0 / max(0.01, pct(totalMs, 0.95)),
    "metal_buffers_mib": metalMemMiB,
]
let jd = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted])
try jd.write(to: outDir.appendingPathComponent("bench.json"))
print(String(decoding: jd, as: UTF8.self))
