import Foundation
import Metal
import simd

// Evaluate an IRGS2 .splat at 3 fixed 640x480 views using iRoom's exact Metal shader
// plus exact FP32 expected optical-axis depth and free-space floater opacity.
// Args: <splat_shader.metal> <model.splat> <view_count>
// For each view i in 0..<view_count:
//   Input:  <model.splat><i>           (128B view+proj + order uint32[])
//   Input:  <model.splat><i>.gtz       (640*480 float32 GT optical-axis depth, <=0 invalid)
//   Output: <model.splat><i>.bgra      (640*480*4 uint8 RGB+alpha, exact SplatView shader)
//   Output: <model.splat><i>.geom      (640*480*4 float32: expected_depth, depth_std, alpha_f32, front_alpha)

let depthShaderSrc = """
#include <metal_stdlib>
using namespace metal;

struct IRGSSplat {
    packed_float3 pos;
    half sx, sy, sz, sa;
    half rw, rx, ry, rz;
    uchar4 color;
};

struct SplatUniforms {
    float4x4 view;
    float4x4 projection;
    float2 viewport;
    float focalX;
    float focalY;
    int formatVersion;
};

struct DepthOut {
    float4 position [[position]];
    float2 local;
    float alpha;
    float zCam;
};

constant float2 kQuad[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
};

vertex DepthOut depthVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    const device uchar* rawBuf [[buffer(0)]],
    const device uint* order [[buffer(1)]],
    constant SplatUniforms& u [[buffer(2)]]
) {
    DepthOut out;
    out.position = float4(2.0, 2.0, 2.0, 1.0);
    out.local = float2(0.0);
    out.alpha = 0.0;
    out.zCam = 0.0;

    uint idx = order[instanceID];
    if (idx == 0xFFFFFFFFu) return out;
    const device uchar* record = rawBuf + uint64_t(idx) * 128ull;
    const device IRGSSplat* s = (const device IRGSSplat*)record;
    float3 pos = float3(s->pos);
    float3 sc = float3(float(s->sx), float(s->sy), float(s->sz));
    float4 q = float4(float(s->rw), float(s->rx), float(s->ry), float(s->rz));
    float alpha = float(s->sa);
    if (alpha < 1.0 / 255.0) return out;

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
    out.local = qCorner * 2.6;
    out.alpha = alpha;
    out.zCam = -camPos.z; // Optical-axis depth > 0
    return out;
}

fragment float4 depthMomentsFragment(DepthOut in [[stage_in]]) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    float a = min(0.99, in.alpha * exp(-0.5 * r2));
    if (a < (1.0 / 255.0)) discard_fragment();
    float z = in.zCam;
    return float4(z * a, z * z * a, 0.0, a);
}

fragment float4 frontFloaterFragment(
    DepthOut in [[stage_in]],
    texture2d<float, access::read> gtDepthTex [[texture(0)]]
) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    uint2 pix = uint2(in.position.xy);
    float gtz = gtDepthTex.read(pix).x;
    if (gtz <= 0.0) discard_fragment();
    float margin = max(0.08, 0.06 * gtz);
    if (in.zCam >= gtz - margin) discard_fragment();
    float a = min(0.99, in.alpha * exp(-0.5 * r2));
    if (a < (1.0 / 255.0)) discard_fragment();
    return float4(a, 0.0, 0.0, a);
}
"""

let depthLib = try device.makeLibrary(source: depthShaderSrc, options: nil)
func makeFloatPipeline(_ fragName: String) throws -> MTLRenderPipelineState {
    let d = MTLRenderPipelineDescriptor()
    d.vertexFunction = depthLib.makeFunction(name: "depthVertex")
    d.fragmentFunction = depthLib.makeFunction(name: fragName)
    let ca = d.colorAttachments[0]!
    ca.pixelFormat = .rgba32Float
    ca.isBlendingEnabled = true
    ca.rgbBlendOperation = .add
    ca.alphaBlendOperation = .add
    ca.sourceRGBBlendFactor = .one
    ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
    ca.sourceAlphaBlendFactor = .one
    ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
    return try device.makeRenderPipelineState(descriptor: d)
}

let depthPipeline = try makeFloatPipeline("depthMomentsFragment")
let frontPipeline = try makeFloatPipeline("frontFloaterFragment")

let fDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: 640, height: 480, mipmapped: false)
fDesc.usage = .renderTarget
fDesc.storageMode = .shared
let depthTex = device.makeTexture(descriptor: fDesc)!
let frontTex = device.makeTexture(descriptor: fDesc)!

let gtzDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: 640, height: 480, mipmapped: false)
gtzDesc.usage = .shaderRead
gtzDesc.storageMode = .shared
let gtzTex = device.makeTexture(descriptor: gtzDesc)!

let depthPass = MTLRenderPassDescriptor()
depthPass.colorAttachments[0].texture = depthTex
depthPass.colorAttachments[0].loadAction = .clear
depthPass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
depthPass.colorAttachments[0].storeAction = .store

let frontPass = MTLRenderPassDescriptor()
frontPass.colorAttachments[0].texture = frontTex
frontPass.colorAttachments[0].loadAction = .clear
frontPass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
frontPass.colorAttachments[0].storeAction = .store

let splatPath = CommandLine.arguments[2]
let viewCount = CommandLine.arguments.count > 3 ? Int(CommandLine.arguments[3])! : 3
let raw = try Data(contentsOf: URL(fileURLWithPath: splatPath))
let buf = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32), length: $0.count - 32)! }

for i in 0..<viewCount {
    let input = try Data(contentsOf: URL(fileURLWithPath: splatPath + String(i)))
    let order = input.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 128), length: $0.count - 128)! }
    let view = input.withUnsafeBytes { $0.loadUnaligned(as: simd_float4x4.self) }
    let proj = input.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 64, as: simd_float4x4.self) }
    var u = SplatUniforms(view: view, projection: proj, viewport: [640, 480],
                          focalX: proj.columns.0.x * 320, focalY: proj.columns.1.y * 240, formatVersion: 2)

    let gtzData = try Data(contentsOf: URL(fileURLWithPath: splatPath + String(i) + ".gtz"))
    gtzData.withUnsafeBytes { ptr in
        gtzTex.replace(region: MTLRegionMake2D(0, 0, 640, 480), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: 640 * 4)
    }

    let command = queue.makeCommandBuffer()!

    // 1. Exact iRoom RGB+alpha render
    let e1 = command.makeRenderCommandEncoder(descriptor: pass)!
    e1.setRenderPipelineState(pipeline)
    e1.setVertexBuffer(buf, offset: 0, index: 0)
    e1.setVertexBuffer(order, offset: 0, index: 1)
    e1.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    e1.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: order.length / 4)
    e1.endEncoding()

    // 2. Exact FP32 expected depth + depth variance
    let e2 = command.makeRenderCommandEncoder(descriptor: depthPass)!
    e2.setRenderPipelineState(depthPipeline)
    e2.setVertexBuffer(buf, offset: 0, index: 0)
    e2.setVertexBuffer(order, offset: 0, index: 1)
    e2.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    e2.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: order.length / 4)
    e2.endEncoding()

    // 3. Exact FP32 free-space floater opacity strictly in front of GT LiDAR surface
    let e3 = command.makeRenderCommandEncoder(descriptor: frontPass)!
    e3.setRenderPipelineState(frontPipeline)
    e3.setVertexBuffer(buf, offset: 0, index: 0)
    e3.setVertexBuffer(order, offset: 0, index: 1)
    e3.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    e3.setFragmentTexture(gtzTex, index: 0)
    e3.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: order.length / 4)
    e3.endEncoding()

    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { throw error }

    var pixels = [UInt32](repeating: 0, count: 640 * 480)
    texture.getBytes(&pixels, bytesPerRow: 640 * 4, from: MTLRegionMake2D(0, 0, 640, 480), mipmapLevel: 0)
    try pixels.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: splatPath + String(i) + ".bgra")) }

    var dBuf = [SIMD4<Float>](repeating: .zero, count: 640 * 480)
    var fBuf = [SIMD4<Float>](repeating: .zero, count: 640 * 480)
    depthTex.getBytes(&dBuf, bytesPerRow: 640 * 16, from: MTLRegionMake2D(0, 0, 640, 480), mipmapLevel: 0)
    frontTex.getBytes(&fBuf, bytesPerRow: 640 * 16, from: MTLRegionMake2D(0, 0, 640, 480), mipmapLevel: 0)

    var geom = [SIMD4<Float>](repeating: .zero, count: 640 * 480)
    for k in 0..<(640 * 480) {
        let d1 = dBuf[k].x
        let d2 = dBuf[k].y
        let a = dBuf[k].w
        let ez: Float = a > 1e-4 ? (d1 / a) : 0.0
        let stdz: Float = a > 1e-4 ? sqrt(max(0.0, d2 / a - ez * ez)) : 0.0
        geom[k] = SIMD4<Float>(ez, stdz, a, fBuf[k].w)
    }
    try geom.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: splatPath + String(i) + ".geom")) }
}
