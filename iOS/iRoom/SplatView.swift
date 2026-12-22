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
}

/// 零依赖原生 Metal 3D Gaussian Splatting 渲染视图（直接读取 32B/splat 标准 `.splat` 文件）。
/// 与 `WalkthroughView` 共用同一份 `WalkCameraState`、摇杆、防穿墙碰撞和 RoomPlan 坐标系。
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

final class SplatMTKContainer: UIView, MTKViewDelegate {
    private let mtkView = MTKView()
    private let device: MTLDevice?
    private let queue: MTLCommandQueue?
    private var pipeline: MTLRenderPipelineState?
    private var splatBuffer: MTLBuffer?
    private var orderBuffers: [MTLBuffer] = []
    private var activeOrderIdx = 0
    private var splatCount = 0
    private var positions: [SIMD3<Float>] = []
    private var loadedURL: URL?

    private var rooms: [Room]
    private var walls: [WalkGeometry.WallSegment] = []
    private var state: WalkCameraState
    private var lastLookStart: (yaw: Float, pitch: Float) = (0, 0)
    private var lastSortPos: SIMD3<Float> = SIMD3(999, 999, 999)
    private var lastSortFwd: SIMD3<Float> = SIMD3(0, 0, 1)
    private var sorting = false
    private let sortQueue = DispatchQueue(label: "iroom.splat.sort", qos: .userInteractive)
    private var lastTimestamp: CFTimeInterval = CACurrentMediaTime()

    init(rooms: [Room], splatURL: URL, state: WalkCameraState) {
        self.rooms = rooms
        self.state = state
        self.device = MTLCreateSystemDefaultDevice()
        self.queue = device?.makeCommandQueue()
        super.init(frame: .zero)

        mtkView.device = device
        mtkView.colorPixelFormat = .bgra8Unorm
        mtkView.clearColor = MTLClearColor(red: 0.08, green: 0.09, blue: 0.10, alpha: 1.0)
        mtkView.preferredFramesPerSecond = 60
        mtkView.isPaused = false
        mtkView.enableSetNeedsDisplay = false
        mtkView.delegate = self
        addSubview(mtkView)

        buildPipeline()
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

        loadSplat(from: splatURL)
    }

    required init?(coder: NSCoder) { nil }

    override func layoutSubviews() {
        super.layoutSubviews()
        mtkView.frame = bounds
    }

    private func buildPipeline() {
        let src = """
        #include <metal_stdlib>
        using namespace metal;

        struct PackedSplat {
            packed_float3 position;
            packed_float3 scale;
            uchar4 color;
            uchar4 rotation;
        };

        struct SplatUniforms {
            float4x4 view;
            float4x4 projection;
            float2 viewport;
            float focalX;
            float focalY;
        };

        struct SplatOut {
            float4 position [[position]];
            float4 color;
            float2 local;
        };

        constant float2 kQuad[4] = {
            float2(-1.0, -1.0),
            float2( 1.0, -1.0),
            float2(-1.0,  1.0),
            float2( 1.0,  1.0),
        };

        vertex SplatOut splatVertex(
            uint vertexID [[vertex_id]],
            uint instanceID [[instance_id]],
            const device PackedSplat* splats [[buffer(0)]],
            const device uint* order [[buffer(1)]],
            constant SplatUniforms& u [[buffer(2)]]
        ) {
            SplatOut out;
            out.position = float4(2.0, 2.0, 2.0, 1.0);
            out.color = float4(0.0);
            out.local = float2(0.0);

            uint idx = order[instanceID];
            PackedSplat s = splats[idx];
            float3 pos = float3(s.position);
            float4 camPos4 = u.view * float4(pos, 1.0);
            float3 camPos = camPos4.xyz;
            if (camPos.z >= -0.15) return out;

            float4 clip = u.projection * camPos4;
            if (clip.w <= 0.0) return out;
            float lim = 1.35 * clip.w;
            if (fabs(clip.x) > lim || fabs(clip.y) > lim) return out;

            float4 q = (float4(s.rotation) - 128.0) / 128.0;
            q /= max(1e-6, length(q));
            float w = q.x, x = q.y, y = q.z, z = q.w;
            float3x3 R = float3x3(
                float3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z),       2.0 * (x * z - w * y)),
                float3(2.0 * (x * y - w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
                float3(2.0 * (x * z + w * y),       2.0 * (y * z - w * x),       1.0 - 2.0 * (x * x + y * y))
            );
            float3 sc = float3(s.scale);
            float3x3 M = float3x3(R[0] * sc.x, R[1] * sc.y, R[2] * sc.z);
            float3x3 cov3D = M * transpose(M);

            float tz = camPos.z;
            float limX = 1.3 * (u.viewport.x * 0.5 / max(1.0, u.focalX));
            float limY = 1.3 * (u.viewport.y * 0.5 / max(1.0, u.focalY));
            float tx = clamp(camPos.x / tz, -limX, limX) * tz;
            float ty = clamp(camPos.y / tz, -limY, limY) * tz;
            float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
            float3 j0 = float3(u.focalX / tz, 0.0, -u.focalX * tx / (tz * tz));
            float3 j1 = float3(0.0, u.focalY / tz, -u.focalY * ty / (tz * tz));
            float3 t0 = transpose(W) * j0;
            float3 t1 = transpose(W) * j1;

            float a = dot(t0, cov3D * t0) + 0.3;
            float b = dot(t0, cov3D * t1);
            float d = dot(t1, cov3D * t1) + 0.3;
            float mid = 0.5 * (a + d);
            float disc = sqrt(max(0.1, mid * mid - (a * d - b * b)));
            float lam1 = mid + disc;
            float lam2 = max(0.1, mid - disc);
            float2 v1 = (fabs(b) > 1e-6 || a < d) ? normalize(float2(b, lam1 - a)) : float2(1.0, 0.0);
            float2 v2 = float2(-v1.y, v1.x);

            float r1 = min(512.0, sqrt(lam1) * 2.8);
            float r2 = min(512.0, sqrt(lam2) * 2.8);
            float2 qCorner = kQuad[vertexID];
            float2 offsetPx = qCorner.x * v1 * r1 + qCorner.y * v2 * r2;
            float2 ndc = clip.xy / clip.w + offsetPx * float2(2.0 / u.viewport.x, 2.0 / u.viewport.y);

            out.position = float4(ndc, clip.z / clip.w, 1.0);
            out.color = float4(s.color) / 255.0;
            out.local = qCorner * 2.8;
            return out;
        }

        fragment float4 splatFragment(SplatOut in [[stage_in]]) {
            float r2 = dot(in.local, in.local);
            if (r2 > 7.84) discard_fragment();
            float alpha = min(0.99, in.color.a * exp(-0.5 * r2));
            if (alpha < (1.0 / 255.0)) discard_fragment();
            return float4(in.color.rgb * alpha, alpha);
        }
        """
        guard let device,
              let library = try? device.makeLibrary(source: src, options: nil),
              let vs = library.makeFunction(name: "splatVertex"),
              let fs = library.makeFunction(name: "splatFragment") else { return }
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

    func update(rooms: [Room], splatURL: URL, state: WalkCameraState) {
        self.rooms = rooms
        self.state = state
        self.walls = WalkGeometry.solidWalls(for: rooms)
        if splatURL != loadedURL {
            loadSplat(from: splatURL)
        }
    }

    private func loadSplat(from url: URL) {
        loadedURL = url
        guard let device else { return }
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe),
                  data.count >= 32, data.count % 32 == 0 else { return }
            let count = data.count / 32
            var pts: [SIMD3<Float>] = []
            pts.reserveCapacity(count)
            data.withUnsafeBytes { raw in
                for i in 0..<count {
                    let off = i * 32
                    let x = raw.loadUnaligned(fromByteOffset: off, as: Float.self)
                    let y = raw.loadUnaligned(fromByteOffset: off + 4, as: Float.self)
                    let z = raw.loadUnaligned(fromByteOffset: off + 8, as: Float.self)
                    pts.append(SIMD3(x, y, z))
                }
            }
            guard let sBuf = data.withUnsafeBytes({ raw in
                device.makeBuffer(bytes: raw.baseAddress!, length: data.count, options: .storageModeShared)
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
                self.positions = pts
                self.splatBuffer = sBuf
                self.orderBuffers = [oBuf0, oBuf1]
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
        if moved < 0.04 && turned < 0.003 { return }
        sorting = true
        lastSortPos = camPos
        lastSortFwd = camFwd
        let targetIdx = 1 - activeOrderIdx
        let dstBuf = orderBuffers[targetIdx]
        let pts = self.positions
        let count = self.splatCount
        sortQueue.async { [weak self] in
            let buckets = 65536
            var depths = [Float](repeating: 0, count: count)
            var minD: Float = .greatestFiniteMagnitude
            var maxD: Float = -.greatestFiniteMagnitude
            for i in 0..<count {
                let d = simd_dot(pts[i] - camPos, camFwd)
                depths[i] = d
                if d < minD { minD = d }
                if d > maxD { maxD = d }
            }
            let span = max(1e-4, maxD - minD)
            let invSpan = Float(buckets - 1) / span
            var counts = [Int](repeating: 0, count: buckets)
            for i in 0..<count {
                // 从远到近（back-to-front）：最远放进桶 0
                let b = max(0, min(buckets - 1, buckets - 1 - Int((depths[i] - minD) * invSpan)))
                counts[b] += 1
            }
            var offsets = [Int](repeating: 0, count: buckets)
            var sum = 0
            for b in 0..<buckets {
                offsets[b] = sum
                sum += counts[b]
            }
            let outPtr = dstBuf.contents().bindMemory(to: UInt32.self, capacity: count)
            for i in 0..<count {
                let b = max(0, min(buckets - 1, buckets - 1 - Int((depths[i] - minD) * invSpan)))
                outPtr[offsets[b]] = UInt32(i)
                offsets[b] += 1
            }
            DispatchQueue.main.async {
                guard let self else { return }
                self.activeOrderIdx = targetIdx
                self.sorting = false
            }
        }
    }

    private func stepMovement() {
        let now = CACurrentMediaTime()
        let dt = Float(min(0.08, max(0.0, now - lastTimestamp)))
        lastTimestamp = now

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
    }

    @objc private func handleLook(_ gesture: UIPanGestureRecognizer) {
        if gesture.state == .began {
            lastLookStart = (state.yaw, state.pitch)
        }
        let delta = gesture.translation(in: mtkView)
        state.yaw = lastLookStart.yaw - Float(delta.x) * 0.0055
        state.pitch = max(-1.15, min(1.15, lastLookStart.pitch - Float(delta.y) * 0.0045))
    }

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
        let fovY: Float = 64.0 * .pi / 180.0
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
            focalY: proj.columns.1.y * vh * 0.5
        )
        enc.setRenderPipelineState(pipeline)
        enc.setVertexBuffer(splatBuffer, offset: 0, index: 0)
        enc.setVertexBuffer(orderBuffers[activeOrderIdx], offset: 0, index: 1)
        enc.setVertexBytes(&uniforms, length: MemoryLayout<SplatUniforms>.stride, index: 2)
        enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: splatCount)
        enc.endEncoding()
        cmd.present(drawable)
        cmd.commit()
    }
}
