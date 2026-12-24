import Foundation
import MetalKit
import simd
import SwiftUI

private struct SplatUniforms {
    var view: simd_float4x4
    var projection: simd_float4x4
    var viewport: SIMD2<Float>
    var focalX: Float
    var focalY: Float
    var formatVersion: Int32
}

#if os(macOS)
typealias SplatHostView = MacWalkView
#else
typealias SplatHostView = UIView
/// 零依赖原生 Metal 3D Gaussian Splatting 渲染视图。
/// 同时支持：
/// - 高精度 `IRGS` v1（32B 头 + 32B/splat：`float32 pos + half3 scale + half alpha + half4 rot + uchar4 rgb`）
/// - IRGS v2（128B/splat，附加 16 组半精度 RGB 球谐系数）
/// - 兼容旧版 antimatter15 `.splat`（32B/splat）
struct SplatViewport: UIViewRepresentable {
    let rooms: [Room]
    let splatURL: URL
    @ObservedObject var state: WalkCameraState

    func makeUIView(context: Context) -> SplatMTKContainer {
        SplatMTKContainer(rooms: rooms, splatURL: splatURL, state: state)
    }

    func updateUIView(_ uiView: SplatMTKContainer, context: Context) {
        uiView.update(rooms: rooms, splatURL: splatURL, state: state)
    }
}

#endif

final class SplatMTKContainer: SplatHostView, MTKViewDelegate {
    private let mtkView = MTKView()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private var pipeline: MTLRenderPipelineState?
    private var splatBuffer: MTLBuffer?
    private var orderBuffers: [MTLBuffer] = []
    private var visibleCounts: [Int] = [0, 0]
    private var activeOrderIdx = 0
    private var splatCount = 0
    private var formatVersion: Int32 = 0
    private var positions: [SIMD3<Float>] = []
    // 下面三个临时数组只由串行 sortQueue 读写，主线程换房时不重置。
    private var sortDepths: [Float] = []
    private var sortCounts: [Int] = []
    private var sortOffsets: [Int] = []
    private let sortBuckets = 16384
    private var loadedURL: URL?

    #if !os(macOS)
    private var rooms: [Room]
    private var walls: [WalkGeometry.WallSegment] = []
    private var state: WalkCameraState
    private var lastLookStart: (yaw: Float, pitch: Float) = (0, 0)
    #endif
    private var lastSortPos: SIMD3<Float> = SIMD3(999, 999, 999)
    private var lastSortFwd: SIMD3<Float> = SIMD3(0, 0, 1)
    private var sorting = false
    private let sortQueue = DispatchQueue(label: "iroom.splat.sort", qos: .userInteractive)
    private var lastTimestamp: CFTimeInterval = CACurrentMediaTime()

    #if os(macOS)
    init(splatURL: URL) {
        device = MTLCreateSystemDefaultDevice()
        queue = device?.makeCommandQueue()
        super.init(frame: .zero)
        setup(splatURL)
    }

    override func layout() {
        super.layout()
        mtkView.frame = bounds
    }
    #else
    init(rooms: [Room], splatURL: URL, state: WalkCameraState) {
        self.rooms = rooms
        self.state = state
        self.device = MTLCreateSystemDefaultDevice()
        self.queue = device?.makeCommandQueue()
        super.init(frame: .zero)

        setup(splatURL)
        walls = WalkGeometry.solidWalls(for: rooms)
        if let first = rooms.first, state.currentRoomID == nil {
            let spawn = WalkGeometry.spawnPoint(in: first)
            state.position = [spawn.pos.x, first.floorHeight + state.eyeHeight, spawn.pos.z]
            state.yaw = spawn.yaw
            state.pitch = -0.10
            state.currentRoomID = first.id
        }

        let pan = UIPanGestureRecognizer(target: self, action: #selector(handleLook))
        pan.maximumNumberOfTouches = 1
        mtkView.addGestureRecognizer(pan)
    }

    override func layoutSubviews() {
        super.layoutSubviews()
        mtkView.frame = bounds
    }

    #endif

    required init?(coder: NSCoder) { nil }

    private func setup(_ splatURL: URL) {
        mtkView.device = device
        // 采用屏幕原生倍率，便于对照同一机位的高清细节。
        #if os(macOS)
        if checkDraw { mtkView.framebufferOnly = false }
        #else
        mtkView.contentScaleFactor = UIScreen.main.scale
        #endif
        // 与 Brush / 3DGS 训练一致：在 sRGB 空间直接预乘混合，避免 pow(2.2) 导致的色彩和透明度偏移。
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.10, alpha: 1.0)
        mtkView.preferredFramesPerSecond = 60
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false
        mtkView.delegate = self
        addSubview(mtkView)

        buildPipeline()
        loadSplat(from: splatURL)
    }

    private func buildPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;

        // 严格 32 字节紧密对齐（与 Brush -> IRGS / legacy .splat 逐字节一致）
        // 注意：half4 在 MSL 中按 8 字节对齐会导致结构体膨胀到 40B，这里使用标量 half 确保 2 字节对齐。
        struct IRGSSplat {
            packed_float3 pos;   // 12B (0..11)
            half sx, sy, sz, sa; // 8B  (12..19): scale xyz + alpha
            half rw, rx, ry, rz; // 8B  (20..27): quaternion wxyz
            uchar4 color;        // 4B  (28..31): r, g, b, a_u8
        };
        static_assert(sizeof(IRGSSplat) == 32, "IRGSSplat must be 32 bytes");

        struct LegacySplat {
            packed_float3 pos;   // 12B
            packed_float3 scale; // 12B
            uchar4 color;        // 4B
            uchar4 rot;          // 4B
        };
        static_assert(sizeof(LegacySplat) == 32, "LegacySplat must be 32 bytes");

        struct SplatUniforms {
            float4x4 view;
            float4x4 projection;
            float2 viewport;
            float focalX;
            float focalY;
            int formatVersion;
        };

        struct SplatOut {
            float4 position [[position]];
            float4 color;
            float2 local;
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

        vertex SplatOut splatVertex(
            uint vertexID [[vertex_id]],
            uint instanceID [[instance_id]],
            const device uchar* rawBuf [[buffer(0)]],
            const device uint* order [[buffer(1)]],
            constant SplatUniforms& u [[buffer(2)]]
        ) {
            SplatOut out;
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.color = float4(0.0);
            out.local = float2(0.0);

            uint idx = order[instanceID];
            if (idx == 0xFFFFFFFFu) return out;

            float3 pos;
            float3 sc;
            float4 q;
            float4 col;
            if (u.formatVersion != 0) {
                const device uchar* record = rawBuf + uint64_t(idx) * (u.formatVersion == 2 ? 128ull : 32ull);
                const device IRGSSplat* s = (const device IRGSSplat*)record;
                pos = float3(s->pos);
                sc = float3(float(s->sx), float(s->sy), float(s->sz));
                q = float4(float(s->rw), float(s->rx), float(s->ry), float(s->rz));
                col = float4(float3(s->color.rgb) / 255.0, float(s->sa));
            } else {
                const device LegacySplat* s = (const device LegacySplat*)(rawBuf + uint64_t(idx) * 32ull);
                pos = float3(s->pos);
                sc = float3(s->scale);
                q = (float4(s->rot) - 128.0) / 128.0;
                col = float4(s->color) / 255.0;
            }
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
            if (u.formatVersion == 2) {
                const device half* sh = (const device half*)(rawBuf + uint64_t(idx) * 128ull + 32ull);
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
            return out;
        }

        fragment float4 splatFragment(SplatOut in [[stage_in]]) {
            float r2 = dot(in.local, in.local);
            if (r2 > 6.76) discard_fragment();
            float alpha = min(0.99, in.color.a * exp(-0.5 * r2));
            if (alpha < (1.0 / 255.0)) discard_fragment();
            return float4(in.color.rgb * alpha, alpha);
        }
        """
        guard let device,
              let library = try? device.makeLibrary(source: src, options: nil),
              let vs = library.makeFunction(name: "splatVertex"),
              let fs = library.makeFunction(name: "splatFragment") else {
            #if DEBUG
            assertionFailure("Splat Metal shader compilation failed")
            #endif
            return
        }
        let desc = MTLRenderPipelineDescriptor()
        desc.vertexFunction = vs
        desc.fragmentFunction = fs
        let ca = desc.colorAttachments[0]!
        ca.pixelFormat = mtkView.colorPixelFormat
        ca.isBlendingEnabled = true
        ca.rgbBlendOperation = .add
        ca.alphaBlendOperation = .add
        ca.sourceRGBBlendFactor = .one
        ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
        ca.sourceAlphaBlendFactor = .one
        ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        pipeline = try? device.makeRenderPipelineState(descriptor: desc)
    }

    #if !os(macOS)
    func update(rooms: [Room], splatURL: URL, state: WalkCameraState) {
        self.rooms = rooms
        self.state = state
        self.walls = WalkGeometry.solidWalls(for: rooms)
        if splatURL != loadedURL {
            loadSplat(from: splatURL)
        }
    }

    #endif

    private func loadSplat(from url: URL) {
        loadedURL = url
        guard let device else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
                  data.count >= 32, data.count % 32 == 0 else { return }
            let irgsMagic = Data("IRGS".utf8)
            let isHeaderIRGS = data.prefix(4) == irgsMagic && data.count >= 64
            let headerSize = isHeaderIRGS ? 32 : 0
            let payloadLen = data.count - headerSize
            let version = isHeaderIRGS ? Int32(data[4]) : 0
            let stride = version == 2 ? 128 : 32
            let count = payloadLen / stride
            if isHeaderIRGS {
                let header = data.withUnsafeBytes { raw in
                    (raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self),
                     raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self))
                }
                guard [1, 2].contains(version), header.0 == UInt32(version),
                      header.1 == UInt32(count), count > 0, payloadLen % stride == 0 else { return }
            }
            var pts: [SIMD3<Float>] = []
            pts.reserveCapacity(count)
            data.withUnsafeBytes { raw in
                for i in 0..<count {
                    let off = headerSize + i * stride
                    let x = raw.loadUnaligned(fromByteOffset: off, as: Float.self)
                    let y = raw.loadUnaligned(fromByteOffset: off + 4, as: Float.self)
                    let z = raw.loadUnaligned(fromByteOffset: off + 8, as: Float.self)
                    pts.append(SIMD3(x, y, z))
                }
            }
            guard let sBuf = data.withUnsafeBytes({ raw in
                device.makeBuffer(bytes: raw.baseAddress!.advanced(by: headerSize), length: payloadLen, options: .storageModeShared)
            }),
            let oBuf0 = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared),
            let oBuf1 = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
                return
            }
            let p0 = oBuf0.contents().bindMemory(to: UInt32.self, capacity: count)
            let p1 = oBuf1.contents().bindMemory(to: UInt32.self, capacity: count)
            for i in 0..<count {
                p0[i] = UInt32(i)
                p1[i] = UInt32(i)
            }
            DispatchQueue.main.async {
                guard let self, self.loadedURL == url else { return }
                self.formatVersion = version
                self.positions = pts
                self.splatBuffer = sBuf
                self.orderBuffers = [oBuf0, oBuf1]
                self.visibleCounts = [count, count]
                self.activeOrderIdx = 0
                self.splatCount = count
                self.lastSortPos = SIMD3(999, 999, 999)
            }
        }
    }

    private func triggerSortIfNeeded(camPos: SIMD3<Float>, camFwd: SIMD3<Float>) {
        guard !sorting, splatCount > 0, orderBuffers.count == 2 else { return }
        let moved = simd_distance(camPos, lastSortPos)
        let turned = 1.0 - simd_dot(camFwd, lastSortFwd)
        if moved < 0.06 && turned < 0.006 { return }
        sorting = true
        lastSortPos = camPos
        lastSortFwd = camFwd
        let targetIdx = 1 - activeOrderIdx
        let dstBuf = orderBuffers[targetIdx]
        let points = positions
        let count = points.count
        let buckets = self.sortBuckets
        sortQueue.async { [weak self] in
            guard let self else { return }
            if self.sortDepths.count != count {
                self.sortDepths = [Float](repeating: 0, count: count)
            }
            if self.sortCounts.isEmpty {
                self.sortCounts = [Int](repeating: 0, count: buckets)
                self.sortOffsets = [Int](repeating: 0, count: buckets)
            }
            points.withUnsafeBufferPointer { pts in
                self.sortDepths.withUnsafeMutableBufferPointer { depths in
                    self.sortCounts.withUnsafeMutableBufferPointer { counts in
                        self.sortOffsets.withUnsafeMutableBufferPointer { offsets in
                            counts.update(repeating: 0)
                            let minD: Float = 0.12
                            let maxD: Float = 10.0
                            let invSpan = Float(buckets - 1) / (maxD - minD)
                            let cx = camPos.x, cy = camPos.y, cz = camPos.z
                            let fx = camFwd.x, fy = camFwd.y, fz = camFwd.z
                            var visible = 0
                            for i in 0..<count {
                                let p = pts[i]
                                let d = (p.x - cx) * fx + (p.y - cy) * fy + (p.z - cz) * fz
                                if !d.isFinite || d < minD || d > maxD {
                                    depths[i] = -1
                                    continue
                                }
                                depths[i] = d
                                let b = buckets - 1 - Int((d - minD) * invSpan)
                                counts[b] &+= 1
                                visible &+= 1
                            }
                            var sum = 0
                            for b in 0..<buckets {
                                offsets[b] = sum
                                sum &+= counts[b]
                            }
                            let outPtr = dstBuf.contents().bindMemory(to: UInt32.self, capacity: count)
                            for i in 0..<count {
                                let d = depths[i]
                                if d < 0 { continue }
                                let b = buckets - 1 - Int((d - minD) * invSpan)
                                outPtr[offsets[b]] = UInt32(i)
                                offsets[b] &+= 1
                            }
                            let vis = visible
                            DispatchQueue.main.async { [weak self] in
                                guard let self else { return }
                                self.sorting = false
                                // 加载新模型后，旧任务的可见点数和排序索引都已失效。
                                guard self.orderBuffers[targetIdx] === dstBuf else { return }
                                self.visibleCounts[targetIdx] = vis
                                self.activeOrderIdx = targetIdx
                            }
                        }
                    }
                }
            }
        }
    }

    private func stepMovement() {
        let now = CACurrentMediaTime()
        let dt = Float(min(0.08, max(0.0, now - lastTimestamp)))
        lastTimestamp = now

        #if os(macOS)
        state.move(dt)
        #else
        if let req = state.teleportRequest {
            state.teleportRequest = nil
            if let pt = req.point {
                state.position = [Float(pt.x), req.room.floorHeight + state.eyeHeight, Float(pt.z)]
            } else {
                let spawn = WalkGeometry.spawnPoint(in: req.room)
                state.position = [spawn.pos.x, req.room.floorHeight + state.eyeHeight, spawn.pos.z]
                state.yaw = spawn.yaw
                state.pitch = -0.10
            }
            state.currentRoomID = req.room.id
            return
        }

        var pos = state.position
        if let r = rooms.first(where: { WalkGeometry.containsPoint($0, x: Double(pos.x), z: Double(pos.z)) }) {
            let targetY = r.floorHeight + state.eyeHeight
            pos.y += (targetY - pos.y) * min(1, dt * 8)
            if state.currentRoomID != r.id { state.currentRoomID = r.id }
        }
        let input = state.moveInput
        if hypot(input.dx, input.dy) > 0.04 {
            let speed: Float = 2.0
            let fwd = Float(-input.dy)
            let right = Float(input.dx)
            let fx = -sin(state.yaw), fz = -cos(state.yaw)
            let rx = cos(state.yaw), rz = -sin(state.yaw)
            let dx = (fx * fwd + rx * right) * speed * dt
            let dz = (fz * fwd + rz * right) * speed * dt
            if !state.collide || !WalkGeometry.isBlocked(x: Double(pos.x + dx), z: Double(pos.z), walls: walls, rooms: rooms) {
                pos.x += dx
            }
            if !state.collide || !WalkGeometry.isBlocked(x: Double(pos.x), z: Double(pos.z + dz), walls: walls, rooms: rooms) {
                pos.z += dz
            }
            state.position = pos
        } else if abs(pos.y - state.position.y) > 0.001 {
            state.position = pos
        }
    #endif
    }

    #if !os(macOS)
    @objc private func handleLook(_ gesture: UIPanGestureRecognizer) {
        if gesture.state == .began {
            lastLookStart = (state.yaw, state.pitch)
        }
        let delta = gesture.translation(in: mtkView)
        state.yaw = lastLookStart.yaw - Float(delta.x) * 0.0055
        state.pitch = max(-1.15, min(1.15, lastLookStart.pitch - Float(delta.y) * 0.0045))
    }

    #endif

    func mtkView(_ view: MTKView, drawableSizeWillChange size: CGSize) {}

    func draw(in view: MTKView) {
        stepMovement()
        guard let drawable = view.currentDrawable,
              let rpd = view.currentRenderPassDescriptor,
              let queue, let pipeline,
              let splatBuffer, orderBuffers.count == 2, splatCount > 0,
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else { return }

        let vw = Float(max(1, view.drawableSize.width))
        let vh = Float(max(1, view.drawableSize.height))
        let aspect = vw / vh
        let fovY: Float = (aspect < 1.0 ? 80.0 : 62.0) * .pi / 180.0
        let f = 1.0 / tan(fovY * 0.5)
        let near: Float = 0.08, far: Float = 60.0
        let proj = simd_float4x4(columns: (
            SIMD4(f / aspect, 0, 0, 0),
            SIMD4(0, f, 0, 0),
            SIMD4(0, 0, (far + near) / (near - far), -1),
            SIMD4(0, 0, (2 * far * near) / (near - far), 0)
        ))

        let qYaw = simd_quatf(angle: state.yaw, axis: [0, 1, 0])
        let qPitch = simd_quatf(angle: state.pitch, axis: [1, 0, 0])
        let camRot = simd_float4x4(qYaw * qPitch)
        let camTrans = simd_float4x4(columns: (
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(state.position.x, state.position.y, state.position.z, 1)
        ))
        let camToWorld = camTrans * camRot
        let viewMat = camToWorld.inverse
        let camFwd = simd_normalize(SIMD3(-camRot.columns.2.x, -camRot.columns.2.y, -camRot.columns.2.z))

        triggerSortIfNeeded(camPos: state.position, camFwd: camFwd)

        var uniforms = SplatUniforms(
            view: viewMat,
            projection: proj,
            viewport: SIMD2(vw, vh),
            focalX: proj.columns.0.x * vw * 0.5,
            focalY: proj.columns.1.y * vh * 0.5,
            formatVersion: formatVersion
        )
        let drawCount = min(splatCount, visibleCounts[activeOrderIdx])
        if drawCount > 0 {
            enc.setRenderPipelineState(pipeline)
            enc.setVertexBuffer(splatBuffer, offset: 0, index: 0)
            enc.setVertexBuffer(orderBuffers[activeOrderIdx], offset: 0, index: 1)
            enc.setVertexBytes(&uniforms, length: MemoryLayout<SplatUniforms>.stride, index: 2)
            enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: drawCount)
        }
        enc.endEncoding()
        #if os(macOS)
        if checkDraw, drawCount > 0 {
            checkDraw = false
            checkFrame(drawable.texture, command: cmd)
        }
        #endif
        cmd.present(drawable)
        cmd.commit()
    }
}
