import Foundation
import MetalKit
import simd
import SwiftUI
#if DEBUG && !os(macOS)
import ImageIO
import UniformTypeIdentifiers
#endif

private struct SplatUniforms {
    var view: simd_float4x4
    var projection: simd_float4x4
    var viewport: SIMD2<Float>
    var focalX: Float
    var focalY: Float
    var formatVersion: Int32
}

private struct SplatTexUniforms {
    var view: simd_float4x4
    var projection: simd_float4x4
    var viewport: SIMD2<Float>
    var focalX: Float
    var focalY: Float
    var cx: Float
    var cy: Float
    var texRes: UInt32
    var hasSh3: UInt32
    var pad0: UInt32
    var pad1: UInt32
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
    private var texPipeline: MTLRenderPipelineState?
    private var splatBuffer: MTLBuffer?
    private var texBuffer: MTLBuffer?
    private var orderBuffers: [MTLBuffer] = []
    private var visibleCounts: [Int] = [0, 0]
    private var activeOrderIdx = 0
    private var splatCount = 0
    private var formatVersion: Int32 = 0
    private var texRes: UInt32 = 0
    private var hasSh3: UInt32 = 0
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
        wantsLayer = true
        setup(splatURL)
    }

    private func syncMetalScale() {
        let scale = window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2.0
        if scale > 0 {
            layer?.contentsScale = scale
            mtkView.layer?.contentsScale = scale
        }
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        syncMetalScale()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        syncMetalScale()
    }

    override func layout() {
        super.layout()
        mtkView.frame = bounds
        syncMetalScale()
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
        mtkView.autoresizingMask = [.width, .height]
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
        #if os(macOS)
        syncMetalScale()
        #endif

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

        // Separate pipeline for single-file IRGS v3 textured surfels (preserves v0/v1/v2 pipeline & test_splat_metal.py)
        if let tLib = try? device.makeLibrary(source: Self.texShaderSource, options: nil),
           let tvs = tLib.makeFunction(name: "splatTexVertex"),
           let tfs = tLib.makeFunction(name: "splatTexFragment") {
            let td = MTLRenderPipelineDescriptor()
            td.vertexFunction = tvs
            td.fragmentFunction = tfs
            let tca = td.colorAttachments[0]!
            tca.pixelFormat = mtkView.colorPixelFormat
            tca.isBlendingEnabled = true
            tca.rgbBlendOperation = .add
            tca.alphaBlendOperation = .add
            tca.sourceRGBBlendFactor = .one
            tca.destinationRGBBlendFactor = .oneMinusSourceAlpha
            tca.sourceAlphaBlendFactor = .one
            tca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            texPipeline = try? device.makeRenderPipelineState(descriptor: td)
        }
    }

    nonisolated static let texShaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        struct IRGSSplat {
            packed_float3 pos;
            half sx, sy, sz, sa;
            half rw, rx, ry, rz;
            uchar4 color;
        };
        static_assert(sizeof(IRGSSplat) == 32, "IRGSSplat must be 32 bytes");

        struct SplatTexUniforms {
            float4x4 view;
            float4x4 projection;
            float2 viewport;
            float focalX;
            float focalY;
            float cx;
            float cy;
            uint texRes;
            uint hasSh3;
            uint pad0;
            uint pad1;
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

        float3 evaluateSH3(const device half* sh, float3 dir) {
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

        constant float2 kTexQuad[4] = {
            float2(-1.0, -1.0),
            float2( 1.0, -1.0),
            float2(-1.0,  1.0),
            float2( 1.0,  1.0),
        };

        vertex TexOut splatTexVertex(
            uint vertexID [[vertex_id]],
            uint instanceID [[instance_id]],
            const device uchar* rawBuf [[buffer(0)]],
            const device uint* order [[buffer(1)]],
            constant SplatTexUniforms& u [[buffer(2)]]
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
                col.rgb = evaluateSH3(sh, normalize(transpose(W) * camPos));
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
            float2 qCorner = kTexQuad[vertexID];
            float2 offsetPx = qCorner.x * v1 * r1 + qCorner.y * v2 * r2;
            float2 ndc = clip.xy / clip.w + offsetPx * float2(2.0 / u.viewport.x, 2.0 / u.viewport.y);

            out.position = float4(ndc, clip.z / clip.w, 1.0);
            out.color = col;
            out.local = qCorner * 2.6;
            out.camPos = camPos;
            out.splatIdx = idx;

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

        fragment float4 splatTexFragment(
            TexOut in [[stage_in]],
            const device char* texBuf [[buffer(0)]],
            constant SplatTexUniforms& u [[buffer(1)]]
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
        """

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
            var count = 0
            var stride = 32
            var parsedTexRes: UInt32 = 0
            var parsedHasSh3: UInt32 = (version == 2) ? 1 : 0
            var geomLen = payloadLen
            var texLen = 0
            if isHeaderIRGS {
                let hdr = data.withUnsafeBytes { raw in
                    (raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self),
                     raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self),
                     raw.loadUnaligned(fromByteOffset: 12, as: UInt32.self),
                     raw.loadUnaligned(fromByteOffset: 16, as: UInt32.self))
                }
                guard [1, 2, 3].contains(version), hdr.0 == UInt32(version), hdr.1 > 0 else { return }
                count = Int(hdr.1)
                if version == 3 {
                    guard (hdr.3 & ~UInt32(1)) == 0 else { return }
                    parsedTexRes = hdr.2
                    parsedHasSh3 = hdr.3 & 1
                    stride = (parsedHasSh3 != 0) ? 128 : 32
                    geomLen = count * stride
                    texLen = count * Int(parsedTexRes * parsedTexRes * 3)
                    let rawTotal = 32 + geomLen + texLen
                    let expected = rawTotal + ((32 - (rawTotal % 32)) % 32)
                    guard data.count == expected else { return }
                } else {
                    stride = (version == 2) ? 128 : 32
                    geomLen = count * stride
                    guard payloadLen == geomLen else { return }
                }
            } else {
                count = payloadLen / 32
                geomLen = payloadLen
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
                device.makeBuffer(bytes: raw.baseAddress!.advanced(by: headerSize), length: geomLen, options: .storageModeShared)
            }),
            let oBuf0 = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared),
            let oBuf1 = device.makeBuffer(length: count * MemoryLayout<UInt32>.stride, options: .storageModeShared) else {
                return
            }
            let tBuf: MTLBuffer? = texLen > 0 ? data.withUnsafeBytes { raw in
                device.makeBuffer(bytes: raw.baseAddress!.advanced(by: headerSize + geomLen), length: texLen, options: .storageModeShared)
            } : nil
            let p0 = oBuf0.contents().bindMemory(to: UInt32.self, capacity: count)
            let p1 = oBuf1.contents().bindMemory(to: UInt32.self, capacity: count)
            for i in 0..<count {
                p0[i] = UInt32(i)
                p1[i] = UInt32(i)
            }
            DispatchQueue.main.async {
                guard let self, self.loadedURL == url else { return }
                self.formatVersion = version
                self.texRes = parsedTexRes
                self.hasSh3 = parsedHasSh3
                self.positions = pts
                self.splatBuffer = sBuf
                self.texBuffer = tBuf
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
              let queue,
              let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeRenderCommandEncoder(descriptor: rpd) else { return }
        guard let pipeline,
              let splatBuffer, orderBuffers.count == 2, splatCount > 0 else {
            enc.endEncoding()
            cmd.present(drawable)
            cmd.commit()
            return
        }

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

        let drawCount = min(splatCount, visibleCounts[activeOrderIdx])
        if drawCount > 0 {
            if formatVersion == 3, let texPipeline, let texBuffer {
                var tu = SplatTexUniforms(
                    view: viewMat, projection: proj, viewport: SIMD2(vw, vh),
                    focalX: proj.columns.0.x * vw * 0.5, focalY: proj.columns.1.y * vh * 0.5,
                    cx: vw * 0.5, cy: vh * 0.5,
                    texRes: texRes, hasSh3: hasSh3, pad0: 0, pad1: 0
                )
                enc.setRenderPipelineState(texPipeline)
                enc.setVertexBuffer(splatBuffer, offset: 0, index: 0)
                enc.setVertexBuffer(orderBuffers[activeOrderIdx], offset: 0, index: 1)
                enc.setVertexBytes(&tu, length: MemoryLayout<SplatTexUniforms>.stride, index: 2)
                enc.setFragmentBuffer(texBuffer, offset: 0, index: 0)
                enc.setFragmentBytes(&tu, length: MemoryLayout<SplatTexUniforms>.stride, index: 1)
                enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: drawCount)
            } else {
                var uniforms = SplatUniforms(
                    view: viewMat,
                    projection: proj,
                    viewport: SIMD2(vw, vh),
                    focalX: proj.columns.0.x * vw * 0.5,
                    focalY: proj.columns.1.y * vh * 0.5,
                    formatVersion: formatVersion == 3 ? (hasSh3 != 0 ? 2 : 1) : formatVersion
                )
                enc.setRenderPipelineState(pipeline)
                enc.setVertexBuffer(splatBuffer, offset: 0, index: 0)
                enc.setVertexBuffer(orderBuffers[activeOrderIdx], offset: 0, index: 1)
                enc.setVertexBytes(&uniforms, length: MemoryLayout<SplatUniforms>.stride, index: 2)
                enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: drawCount)
            }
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

#if DEBUG && !os(macOS)
/// Debug-only automated real-device IRGS v1/v2/v3 GPU benchmark harness (M5 Rule 5).
/// Triggered exclusively via `devicectl` env `IROOM_BENCH_DIR`; never exposed in user UI or Release builds.
struct DeviceIRGSBenchView: View {
    let dirName: String
    @State private var status = "准备中…"
    @State private var logLines: [String] = []

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text("iRoom E07 真机基准 (Debug)").font(.headline)
                Text(status).font(.subheadline).foregroundStyle(.secondary)
                ForEach(logLines, id: \.self) { line in
                    Text(line).font(.system(.caption, design: .monospaced))
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
        }
        .task { await runBench() }
    }

    private struct BenchPose: Decodable {
        let fx: Float
        let fy: Float
        let cx: Float
        let cy: Float
        let view_col_major: [Float]
    }

    private struct BenchItem: Decodable {
        let name: String
        let file: String
        let poses_file: String
        let width: Int
        let height: Int
        let eval_pose: BenchPose?
        let eval_w: Int?
        let eval_h: Int?
    }

    private static func physFootprintMiB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.stride / MemoryLayout<natural_t>.stride)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { iptr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), iptr, &count)
            }
        }
        return kr == KERN_SUCCESS ? Double(info.phys_footprint) / (1024.0 * 1024.0) : -1.0
    }

    private static func thermalName(_ s: ProcessInfo.ThermalState) -> String {
        switch s {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func writeBGRA(_ buf: [UInt8], width: Int, height: Int, to url: URL) throws {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for p in 0..<(width * height) {
            rgba[4*p + 0] = buf[4*p + 2]
            rgba[4*p + 1] = buf[4*p + 1]
            rgba[4*p + 2] = buf[4*p + 0]
            rgba[4*p + 3] = 255
        }
        let cs = CGColorSpaceCreateDeviceRGB()
        let ok = rgba.withUnsafeMutableBytes { raw -> Bool in
            guard let ctx = CGContext(
                data: raw.baseAddress, width: width, height: height,
                bitsPerComponent: 8, bytesPerRow: width * 4, space: cs,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ), let cg = ctx.makeImage(),
               let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)
            else { return false }
            CGImageDestinationAddImage(dest, cg, nil)
            return CGImageDestinationFinalize(dest)
        }
        if !ok { throw NSError(domain: "Bench", code: 2) }
    }

    @MainActor
    private func append(_ s: String) {
        logLines.append(s)
        print("[E07-iOS] \(s)")
    }

    private func runBench() async {
        let dir = dirName
        await Task.detached(priority: .userInitiated) {
            let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            let root = docs.appendingPathComponent(dir)
            let outDir = root.appendingPathComponent("out")
            do {
                try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
                let manifestData = try Data(contentsOf: root.appendingPathComponent("manifest.json"))
                let items = try JSONDecoder().decode([BenchItem].self, from: manifestData)
                guard let device = MTLCreateSystemDefaultDevice(),
                      let queue = device.makeCommandQueue() else {
                    await MainActor.run { status = "Metal 设备不可用" }
                    return
                }

                // Reuse exact production SplatMTKContainer IRGS v3 shader source
                let lib = try await device.makeLibrary(source: SplatMTKContainer.texShaderSource, options: nil)
                let pd = MTLRenderPipelineDescriptor()
                pd.vertexFunction = lib.makeFunction(name: "splatTexVertex")
                pd.fragmentFunction = lib.makeFunction(name: "splatTexFragment")
                let ca = pd.colorAttachments[0]!
                ca.pixelFormat = .bgra8Unorm
                ca.isBlendingEnabled = true
                ca.rgbBlendOperation = .add; ca.alphaBlendOperation = .add
                ca.sourceRGBBlendFactor = .one; ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
                ca.sourceAlphaBlendFactor = .one; ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
                let pipe = try await device.makeRenderPipelineState(descriptor: pd)

                var results: [[String: Any]] = []
                let buckets = 16384
                var sortCounts = [Int](repeating: 0, count: buckets)
                var sortOffsets = [Int](repeating: 0, count: buckets)

                await append("Device: \(device.name) | baseline mem=\(String(format: "%.1f", Self.physFootprintMiB())) MiB")

                for item in items {
                    await MainActor.run { status = "正在测 \(item.name)…" }
                    let entry: [String: Any] = try autoreleasepool {
                        let ver: UInt32
                        let cnt: Int
                        let tRes: UInt32
                        let hasSh3: UInt32
                        let splatBuf: MTLBuffer
                        let texBuf: MTLBuffer
                        var pts: [SIMD3<Float>]
                        do {
                            let raw = try Data(contentsOf: root.appendingPathComponent(item.file), options: .mappedIfSafe)
                            ver = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
                            cnt = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) })
                            tRes = (ver == 3) ? raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) } : 0
                            hasSh3 = (ver == 3) ? (raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self) } & 1) : ((ver == 2) ? 1 : 0)
                            let stride = (hasSh3 != 0) ? 128 : 32
                            let geomLen = cnt * stride
                            let texLen = cnt * Int(tRes * tRes * 3)
                            splatBuf = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32), length: geomLen, options: .storageModeShared)! }
                            texBuf = texLen > 0
                                ? raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32 + geomLen), length: texLen, options: .storageModeShared)! }
                                : device.makeBuffer(length: 16, options: .storageModeShared)!
                            pts = [SIMD3<Float>](repeating: .zero, count: cnt)
                            raw.withUnsafeBytes { p in
                                for i in 0..<cnt {
                                    let o = 32 + i * stride
                                    pts[i] = SIMD3(p.loadUnaligned(fromByteOffset: o, as: Float.self),
                                                   p.loadUnaligned(fromByteOffset: o + 4, as: Float.self),
                                                   p.loadUnaligned(fromByteOffset: o + 8, as: Float.self))
                                }
                            }
                        }
                        let orderBuf = device.makeBuffer(length: cnt * 4, options: .storageModeShared)!
                        var sortDepths = [Float](repeating: 0, count: cnt)

                        func sortFor(camPos: SIMD3<Float>, camFwd: SIMD3<Float>) -> Int {
                            for b in 0..<buckets { sortCounts[b] = 0 }
                            let minD: Float = 0.12, maxD: Float = 10.0
                            let invSpan = Float(buckets - 1) / (maxD - minD)
                            var vis = 0
                            for i in 0..<cnt {
                                let p = pts[i]
                                let d = (p.x - camPos.x)*camFwd.x + (p.y - camPos.y)*camFwd.y + (p.z - camPos.z)*camFwd.z
                                if !d.isFinite || d < minD || d > maxD { sortDepths[i] = -1; continue }
                                sortDepths[i] = d
                                let b = buckets - 1 - Int((d - minD) * invSpan)
                                sortCounts[b] &+= 1; vis &+= 1
                            }
                            var sum = 0
                            for b in 0..<buckets { sortOffsets[b] = sum; sum &+= sortCounts[b] }
                            let outPtr = orderBuf.contents().bindMemory(to: UInt32.self, capacity: cnt)
                            for i in 0..<cnt {
                                let d = sortDepths[i]; if d < 0 { continue }
                                let b = buckets - 1 - Int((d - minD) * invSpan)
                                outPtr[sortOffsets[b]] = UInt32(i); sortOffsets[b] &+= 1
                            }
                            return vis
                        }

                        let td = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: item.width, height: item.height, mipmapped: false)
                        td.usage = .renderTarget; td.storageMode = .private
                        let colorTex = device.makeTexture(descriptor: td)!
                        let rpd = MTLRenderPassDescriptor()
                        rpd.colorAttachments[0].texture = colorTex
                        rpd.colorAttachments[0].loadAction = .clear
                        rpd.colorAttachments[0].storeAction = .store
                        rpd.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)

                        let poses = try JSONDecoder().decode([BenchPose].self, from: Data(contentsOf: root.appendingPathComponent(item.poses_file)))
                        var sortMs: [Double] = [], gpuMs: [Double] = [], totMs: [Double] = []
                        for (fi, po) in poses.enumerated() {
                            let v = po.view_col_major
                            let view = simd_float4x4(SIMD4(v[0],v[1],v[2],v[3]), SIMD4(v[4],v[5],v[6],v[7]),
                                                     SIMD4(v[8],v[9],v[10],v[11]), SIMD4(v[12],v[13],v[14],v[15]))
                            let c2w = view.inverse
                            let camPos = SIMD3<Float>(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z)
                            let camFwd = simd_normalize(SIMD3<Float>(-c2w.columns.2.x, -c2w.columns.2.y, -c2w.columns.2.z))
                            let W = Float(item.width), H = Float(item.height)
                            let proj = simd_float4x4(columns: (
                                SIMD4(2*po.fx/W, 0, 0, 0), SIMD4(0, 2*po.fy/H, 0, 0),
                                SIMD4(1 - 2*po.cx/W, 2*po.cy/H - 1, -1.001, -1), SIMD4(0, 0, -0.02, 0)
                            ))
                            let t0 = CFAbsoluteTimeGetCurrent()
                            let vis = sortFor(camPos: camPos, camFwd: camFwd)
                            let t1 = CFAbsoluteTimeGetCurrent()
                            var u = SplatTexUniforms(view: view, projection: proj, viewport: SIMD2(W, H),
                                                     focalX: po.fx, focalY: po.fy, cx: po.cx, cy: po.cy,
                                                     texRes: tRes, hasSh3: hasSh3, pad0: 0, pad1: 0)
                            let cmd = queue.makeCommandBuffer()!
                            let enc = cmd.makeRenderCommandEncoder(descriptor: rpd)!
                            enc.setRenderPipelineState(pipe)
                            enc.setVertexBuffer(splatBuf, offset: 0, index: 0)
                            enc.setVertexBuffer(orderBuf, offset: 0, index: 1)
                            enc.setVertexBytes(&u, length: MemoryLayout<SplatTexUniforms>.stride, index: 2)
                            enc.setFragmentBuffer(texBuf, offset: 0, index: 0)
                            enc.setFragmentBytes(&u, length: MemoryLayout<SplatTexUniforms>.stride, index: 1)
                            if vis > 0 { enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: vis) }
                            enc.endEncoding()
                            cmd.commit(); cmd.waitUntilCompleted()
                            let t2 = CFAbsoluteTimeGetCurrent()
                            if fi > 0 {
                                sortMs.append((t1 - t0) * 1000.0)
                                let g = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : (t2 - t1) * 1000.0
                                gpuMs.append(g)
                                totMs.append((t2 - t0) * 1000.0)
                            }
                        }

                        // Render exact held-out eval pose at native 1920x1440 for iPhone-vs-Mac parity & OCR check
                        if let ep = item.eval_pose, let ew = item.eval_w, let eh = item.eval_h {
                            let ed = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: ew, height: eh, mipmapped: false)
                            ed.usage = .renderTarget; ed.storageMode = .shared
                            let eTex = device.makeTexture(descriptor: ed)!
                            let erp = MTLRenderPassDescriptor()
                            erp.colorAttachments[0].texture = eTex; erp.colorAttachments[0].loadAction = .clear
                            erp.colorAttachments[0].storeAction = .store
                            erp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
                            let v = ep.view_col_major
                            let view = simd_float4x4(SIMD4(v[0],v[1],v[2],v[3]), SIMD4(v[4],v[5],v[6],v[7]),
                                                     SIMD4(v[8],v[9],v[10],v[11]), SIMD4(v[12],v[13],v[14],v[15]))
                            let c2w = view.inverse
                            let vis = sortFor(camPos: SIMD3(c2w.columns.3.x, c2w.columns.3.y, c2w.columns.3.z),
                                              camFwd: simd_normalize(SIMD3(-c2w.columns.2.x, -c2w.columns.2.y, -c2w.columns.2.z)))
                            let W = Float(ew), H = Float(eh)
                            let proj = simd_float4x4(columns: (
                                SIMD4(2*ep.fx/W, 0, 0, 0), SIMD4(0, 2*ep.fy/H, 0, 0),
                                SIMD4(1 - 2*ep.cx/W, 2*ep.cy/H - 1, -1.001, -1), SIMD4(0, 0, -0.02, 0)
                            ))
                            var u = SplatTexUniforms(view: view, projection: proj, viewport: SIMD2(W, H),
                                                     focalX: ep.fx, focalY: ep.fy, cx: ep.cx, cy: ep.cy,
                                                     texRes: tRes, hasSh3: hasSh3, pad0: 0, pad1: 0)
                            let cmd = queue.makeCommandBuffer()!
                            let enc = cmd.makeRenderCommandEncoder(descriptor: erp)!
                            enc.setRenderPipelineState(pipe)
                            enc.setVertexBuffer(splatBuf, offset: 0, index: 0)
                            enc.setVertexBuffer(orderBuf, offset: 0, index: 1)
                            enc.setVertexBytes(&u, length: MemoryLayout<SplatTexUniforms>.stride, index: 2)
                            enc.setFragmentBuffer(texBuf, offset: 0, index: 0)
                            enc.setFragmentBytes(&u, length: MemoryLayout<SplatTexUniforms>.stride, index: 1)
                            if vis > 0 { enc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: vis) }
                            enc.endEncoding()
                            cmd.commit(); cmd.waitUntilCompleted()
                            var bgra = [UInt8](repeating: 0, count: ew * eh * 4)
                            eTex.getBytes(&bgra, bytesPerRow: ew * 4, from: MTLRegionMake2D(0, 0, ew, eh), mipmapLevel: 0)
                            try Self.writeBGRA(bgra, width: ew, height: eh, to: outDir.appendingPathComponent("eval_\(item.name).png"))
                        }

                        func pct(_ xs: [Double], _ p: Double) -> Double {
                            let s = xs.sorted(); return s.isEmpty ? 0 : s[min(s.count - 1, max(0, Int(Double(s.count - 1) * p)))]
                        }
                        let gp50 = pct(gpuMs, 0.50), gp95 = pct(gpuMs, 0.95)
                        let sp50 = pct(sortMs, 0.50), sp95 = pct(sortMs, 0.95)
                        let tp50 = pct(totMs, 0.50), tp95 = pct(totMs, 0.95)
                        let memMiB = Self.physFootprintMiB()
                        let bufMiB = Double(splatBuf.length + texBuf.length + orderBuf.length) / (1024.0 * 1024.0)
                        let therm = Self.thermalName(ProcessInfo.processInfo.thermalState)
                        return [
                            "name": item.name, "device": device.name,
                            "width": item.width, "height": item.height,
                            "version": Int(ver), "count": cnt, "tex_res": Int(tRes), "has_sh3": hasSh3 != 0,
                            "frames_timed": gpuMs.count,
                            "gpu_p50_ms": gp50, "gpu_p95_ms": gp95, "gpu_p95_fps": 1000.0 / max(0.01, gp95),
                            "sort_p50_ms": sp50, "sort_p95_ms": sp95,
                            "total_p50_ms": tp50, "total_p95_ms": tp95, "total_p95_fps": 1000.0 / max(0.01, tp95),
                            "metal_buffers_mib": bufMiB, "phys_footprint_mib": memMiB, "thermal_state": therm,
                        ]
                    }
                    results.append(entry)
                    let gp95 = entry["gpu_p95_ms"] as? Double ?? 0
                    let tp95 = entry["total_p95_ms"] as? Double ?? 0
                    let memMiB = entry["phys_footprint_mib"] as? Double ?? 0
                    let therm = entry["thermal_state"] as? String ?? ""
                    await append(String(format: "%@ | GPU P95=%.2fms (%.0ffps) Tot P95=%.2fms (%.0ffps) mem=%.0fMiB %@",
                                        item.name, gp95, 1000.0/max(0.01,gp95), tp95, 1000.0/max(0.01,tp95), memMiB, therm))
                }

                let payload: [String: Any] = [
                    "device_gpu": device.name,
                    "os_version": ProcessInfo.processInfo.operatingSystemVersionString,
                    "results": results,
                ]
                let jd = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted])
                try jd.write(to: outDir.appendingPathComponent("ios_bench.json"))
                try "DONE\n".write(to: outDir.appendingPathComponent("DONE"), atomically: true, encoding: .utf8)
                await MainActor.run { status = "基准全部完成 (\(results.count) 组)" }
            } catch {
                await append("ERROR: \(error)")
                await MainActor.run { status = "失败: \(error.localizedDescription)" }
            }
        }.value
    }
}
#endif
