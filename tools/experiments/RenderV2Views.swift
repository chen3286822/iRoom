import Foundation
import Metal
import simd

// Evaluate an IRGS2 .splat (plus optional quantized IRGT v1 per-splat texture) at fixed views
// using iRoom's exact Metal shader + exact FP32 expected optical-axis depth & free-space floater opacity.
// Args: <splat_shader.metal> <model.splat> [view_count=3] [width=640] [height=480] [model.itex=""]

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

struct TexExtraUniforms {
    float cx;
    float cy;
    uint texRes;     // uniform IRGT v1 resolution (0 when adaptiveTex == 1)
    uint psfFilter;
    uint adaptiveTex;
    uint pad1;
};

struct TexMeta {
    uint offset;
    uint res;
};

struct DepthOut {
    float4 position [[position]];
    float2 local;
    float alpha;
    float zCam;
};

struct TexSplatOut {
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

float3 evalSH3(const device half* sh, float3 dir) {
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
    const uint64_t recStride = (u.formatVersion == 2) ? 128ull : 32ull;
    const device uchar* record = rawBuf + uint64_t(idx) * recStride;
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
    out.zCam = -camPos.z;
    return out;
}

vertex TexSplatOut texSplatVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    const device uchar* rawBuf [[buffer(0)]],
    const device uint* order [[buffer(1)]],
    constant SplatUniforms& u [[buffer(2)]]
) {
    TexSplatOut out;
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
    const uint64_t recStride = (u.formatVersion == 2) ? 128ull : 32ull;
    const device uchar* record = rawBuf + uint64_t(idx) * recStride;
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
    float3 rgb = (u.formatVersion == 2)
        ? evalSH3((const device half*)(record + 32ull), normalize(transpose(W) * camPos))
        : (float3(s->color.rgb) / 255.0);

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

    int minAxis = 0;
    if (sc.y < sc.x && sc.y <= sc.z) minAxis = 1;
    else if (sc.z < sc.x && sc.z < sc.y) minAxis = 2;
    float3 nCam = W * R[minAxis];
    if (dot(nCam, -camPos) < 0.0) nCam = -nCam;
    int axU = (minAxis + 1) % 3;
    int axV = (minAxis + 2) % 3;
    float su = max(1e-4, 1.8 * ((axU == 0) ? sc.x : ((axU == 1) ? sc.y : sc.z)));
    float sv = max(1e-4, 1.8 * ((axV == 0) ? sc.x : ((axV == 1) ? sc.y : sc.z)));

    out.position = float4(ndc, clip.z / clip.w, 1.0);
    out.color = float4(rgb, alpha);
    out.local = qCorner * 2.6;
    out.camPos = camPos;
    out.uCam = (W * R[axU]) / su;
    out.vCam = (W * R[axV]) / sv;
    out.nCam = nCam;
    out.dPlane = dot(camPos, nCam);
    out.splatIdx = idx;
    return out;
}

fragment float4 texSplatFragment(
    TexSplatOut in [[stage_in]],
    const device char* texBuf [[buffer(0)]],
    constant SplatUniforms& u [[buffer(1)]],
    constant TexExtraUniforms& ex [[buffer(2)]],
    const device TexMeta* texMeta [[buffer(3)]]
) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    float alpha = min(0.99, in.color.a * exp(-0.5 * r2));
    if (alpha < (1.0 / 255.0)) discard_fragment();

    float3 rgb = in.color.rgb;
    uint T = (ex.adaptiveTex != 0) ? texMeta[in.splatIdx].res : ex.texRes;
    if (T > 0) {
        float2 pxf = in.position.xy;
        float3 ray = float3((pxf.x - ex.cx) / u.focalX, (ex.cy - pxf.y) / u.focalY, -1.0);
        float3 rayUnit = normalize(ray);
        float denom = dot(ray, in.nCam);
        float cosInc = fabs(dot(rayUnit, in.nCam));
        float wTex = smoothstep(0.12, 0.30, cosInc);
        if (wTex > 0.0 && fabs(denom) > 1e-4) {
            float tHit = in.dPlane / denom;
            if (tHit > 0.0) {
                float3 delta = tHit * ray - in.camPos;
                float xi = dot(delta, in.uCam);
                float eta = dot(delta, in.vCam);
                float gx = clamp(xi * 0.5 + 0.5, 0.0, 1.0) * float(T - 1);
                float gy = clamp(eta * 0.5 + 0.5, 0.0, 1.0) * float(T - 1);
                uint64_t tOff = (ex.adaptiveTex != 0) ? (uint64_t(texMeta[in.splatIdx].offset) * 3ull) : (uint64_t(in.splatIdx) * uint64_t(T * T * 3));
                const device char* tb = texBuf + tOff;
                const float sc = 0.75 / 127.0;
                bool useEwa = false;
                float cxx = 0.0, cxy = 0.0, cyy = 0.0;
                int x0i = 0, x1i = 0, y0i = 0, y1i = 0;
                if (ex.psfFilter != 0 && T > 1) {
                    float scaleR = 0.5 * float(T - 1);
                    float invDenom = 1.0 / denom;
                    float ru = dot(ray, in.uCam);
                    float rv = dot(ray, in.vCam);
                    float ax = in.nCam.x * invDenom;
                    float ay = in.nCam.y * invDenom;
                    float sx =  scaleR * tHit / max(1.0, u.focalX);
                    float sy = -scaleR * tHit / max(1.0, u.focalY);
                    float2 jx = sx * float2(in.uCam.x - ax * ru, in.vCam.x - ax * rv);
                    float2 jy = sy * float2(in.uCam.y - ay * ru, in.vCam.y - ay * rv);
                    float sp2 = 0.30;
                    float fxx = sp2 * (jx.x * jx.x + jy.x * jy.x);
                    float fxy = sp2 * (jx.x * jx.y + jy.x * jy.y);
                    float fyy = sp2 * (jx.y * jx.y + jy.y * jy.y);
                    float tr = 0.5 * (fxx + fyy);
                    float diff = 0.5 * (fxx - fyy);
                    float lamMax = tr + sqrt(max(0.0, diff * diff + fxy * fxy));
                    if (lamMax > 0.50 * 0.50) {
                        float maxVar = 6.25;
                        if (lamMax > maxVar) {
                            float scv = maxVar / lamMax;
                            fxx *= scv; fxy *= scv; fyy *= scv;
                        }
                        float sxx = fxx + 0.16666667;
                        float syy = fyy + 0.16666667;
                        float sxy = fxy;
                        float det = max(1e-6, sxx * syy - sxy * sxy);
                        float invDet = 1.0 / det;
                        cxx = syy * invDet; cxy = -sxy * invDet; cyy = sxx * invDet;
                        int ix = clamp(int(floor(gx + 0.5)), 0, int(T) - 1);
                        int iy = clamp(int(floor(gy + 0.5)), 0, int(T) - 1);
                        int rx = min(3, max(1, int(ceil(2.0 * sqrt(sxx)))));
                        int ry = min(3, max(1, int(ceil(2.0 * sqrt(syy)))));
                        x0i = max(0, ix - rx); x1i = min(int(T) - 1, ix + rx);
                        y0i = max(0, iy - ry); y1i = min(int(T) - 1, iy + ry);
                        useEwa = true;
                    }
                }
                float3 dTex = float3(0.0);
                if (!useEwa) {
                    uint x0 = uint(floor(gx));
                    uint y0 = uint(floor(gy));
                    uint x1 = min(x0 + 1, T - 1);
                    uint y1 = min(y0 + 1, T - 1);
                    float fx = gx - float(x0);
                    float fy = gy - float(y0);
                    uint i00 = (y0 * T + x0) * 3;
                    uint i10 = (y0 * T + x1) * 3;
                    uint i01 = (y1 * T + x0) * 3;
                    uint i11 = (y1 * T + x1) * 3;
                    float3 c00 = float3(tb[i00], tb[i00+1], tb[i00+2]) * sc;
                    float3 c10 = float3(tb[i10], tb[i10+1], tb[i10+2]) * sc;
                    float3 c01 = float3(tb[i01], tb[i01+1], tb[i01+2]) * sc;
                    float3 c11 = float3(tb[i11], tb[i11+1], tb[i11+2]) * sc;
                    dTex = (1.0 - fx) * (1.0 - fy) * c00 + fx * (1.0 - fy) * c10
                         + (1.0 - fx) * fy * c01 + fx * fy * c11;
                } else {
                    float3 acc = float3(0.0);
                    float wSum = 0.0;
                    for (int qy = y0i; qy <= y1i; ++qy) {
                        float dy = float(qy) - gy;
                        for (int qx = x0i; qx <= x1i; ++qx) {
                            float dx = float(qx) - gx;
                            float e = -0.5 * (cxx * dx * dx + 2.0 * cxy * dx * dy + cyy * dy * dy);
                            if (e < -6.0) continue;
                            float wt = exp(e);
                            uint idx = (uint(qy) * T + uint(qx)) * 3;
                            acc += wt * (float3(tb[idx], tb[idx+1], tb[idx+2]) * sc);
                            wSum += wt;
                        }
                    }
                    dTex = acc / max(1e-8, wSum);
                }
                rgb = clamp(rgb + wTex * dTex, float3(0.0), float3(1.0));
            }
        }
    }
    return float4(rgb * alpha, alpha);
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

struct TexExtraUniforms {
    var cx: Float
    var cy: Float
    var texRes: UInt32
    var psfFilter: UInt32
    var adaptiveTex: UInt32
    var pad1: UInt32
}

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

let texRgbDesc = MTLRenderPipelineDescriptor()
texRgbDesc.vertexFunction = depthLib.makeFunction(name: "texSplatVertex")
texRgbDesc.fragmentFunction = depthLib.makeFunction(name: "texSplatFragment")
let tca = texRgbDesc.colorAttachments[0]!
tca.pixelFormat = color.pixelFormat
tca.isBlendingEnabled = true
tca.rgbBlendOperation = .add
tca.alphaBlendOperation = .add
tca.sourceRGBBlendFactor = .one
tca.destinationRGBBlendFactor = .oneMinusSourceAlpha
tca.sourceAlphaBlendFactor = .one
tca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
let texRgbPipeline = try device.makeRenderPipelineState(descriptor: texRgbDesc)

let splatPath = CommandLine.arguments[2]
let viewCount = CommandLine.arguments.count > 3 ? Int(CommandLine.arguments[3])! : 3
let renderW = CommandLine.arguments.count > 4 ? Int(CommandLine.arguments[4])! : 640
let renderH = CommandLine.arguments.count > 5 ? Int(CommandLine.arguments[5])! : 480
let itexPath = CommandLine.arguments.count > 6 ? CommandLine.arguments[6] : ""
let psfFlag: UInt32 = CommandLine.arguments.count > 7 ? (UInt32(CommandLine.arguments[7]) ?? 0) : 0

var itexBuf: MTLBuffer? = nil
var itexMetaBuf: MTLBuffer = device.makeBuffer(length: 16, options: .storageModeShared)!
var itexRes: UInt32 = 0
var itexAdaptive: UInt32 = 0
if !itexPath.isEmpty {
    let tRaw = try Data(contentsOf: URL(fileURLWithPath: itexPath))
    let ver = tRaw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
    let cnt = tRaw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) }
    let field3 = tRaw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) }
    if ver == 2 {
        itexAdaptive = 1
        itexRes = 0
        let metaBytes = Int(cnt) * 8
        itexMetaBuf = tRaw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 16), length: max(16, metaBytes))! }
        let pixOff = 16 + metaBytes
        itexBuf = tRaw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: pixOff), length: max(16, tRaw.count - pixOff))! }
    } else {
        itexAdaptive = 0
        itexRes = field3
        itexBuf = tRaw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 16), length: max(16, tRaw.count - 16))! }
    }
}

let rgbTargetDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: color.pixelFormat, width: renderW, height: renderH, mipmapped: false)
rgbTargetDesc.usage = .renderTarget
rgbTargetDesc.storageMode = .shared
let rgbTex = device.makeTexture(descriptor: rgbTargetDesc)!
let rgbPass = MTLRenderPassDescriptor()
rgbPass.colorAttachments[0].texture = rgbTex
rgbPass.colorAttachments[0].loadAction = .clear
rgbPass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
rgbPass.colorAttachments[0].storeAction = .store

let fDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: renderW, height: renderH, mipmapped: false)
fDesc.usage = .renderTarget
fDesc.storageMode = .shared
let depthTex = device.makeTexture(descriptor: fDesc)!
let frontTex = device.makeTexture(descriptor: fDesc)!

let gtzDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r32Float, width: renderW, height: renderH, mipmapped: false)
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

let raw = try Data(contentsOf: URL(fileURLWithPath: splatPath))
let irgsVer = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 4, as: UInt32.self) }
let irgsCnt = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self) }
let irgsV3TexRes = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self) }
let irgsV3Flags = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt32.self) }
let fmtVer: Int32 = (irgsVer == 2) ? 2 : (irgsVer == 3 ? ((irgsV3Flags & 1) != 0 ? 2 : 1) : 1)
let geomStride = (fmtVer == 2) ? 128 : 32
let geomBytes = (irgsVer == 3) ? Int(irgsCnt) * geomStride : (raw.count - 32)
let buf = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 32), length: geomBytes)! }
if irgsVer == 3 && irgsV3TexRes > 0 && itexPath.isEmpty {
    let texOff = 32 + geomBytes
    let texLen = Int(irgsCnt) * Int(irgsV3TexRes * irgsV3TexRes) * 3
    if texOff + texLen <= raw.count {
        itexAdaptive = 0
        itexRes = irgsV3TexRes
        itexBuf = raw.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: texOff), length: max(16, texLen))! }
    }
}

for i in 0..<viewCount {
    let input = try Data(contentsOf: URL(fileURLWithPath: splatPath + String(i)))
    let order = input.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!.advanced(by: 128), length: $0.count - 128)! }
    let view = input.withUnsafeBytes { $0.loadUnaligned(as: simd_float4x4.self) }
    let proj = input.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 64, as: simd_float4x4.self) }
    var u = SplatUniforms(view: view, projection: proj, viewport: [Float(renderW), Float(renderH)],
                          focalX: proj.columns.0.x * Float(renderW) * 0.5, focalY: proj.columns.1.y * Float(renderH) * 0.5, formatVersion: fmtVer)
    // Recover principal point (cx, cy) from projection column 2: p[0][2] = 1 - 2*cx/W, p[1][2] = 2*cy/H - 1
    let cx = (1.0 - proj.columns.2.x) * Float(renderW) * 0.5
    let cy = (proj.columns.2.y + 1.0) * Float(renderH) * 0.5
    var ex = TexExtraUniforms(cx: cx, cy: cy, texRes: itexRes, psfFilter: psfFlag, adaptiveTex: itexAdaptive, pad1: 0)

    let gtzData = try Data(contentsOf: URL(fileURLWithPath: splatPath + String(i) + ".gtz"))
    gtzData.withUnsafeBytes { ptr in
        gtzTex.replace(region: MTLRegionMake2D(0, 0, renderW, renderH), mipmapLevel: 0, withBytes: ptr.baseAddress!, bytesPerRow: renderW * 4)
    }

    let command = queue.makeCommandBuffer()!

    // 1. Exact iRoom RGB+alpha render (or quantized IRGT textured surfel render when .itex provided)
    let e1 = command.makeRenderCommandEncoder(descriptor: rgbPass)!
    if let tb = itexBuf, (itexRes > 0 || itexAdaptive != 0) {
        e1.setRenderPipelineState(texRgbPipeline)
        e1.setVertexBuffer(buf, offset: 0, index: 0)
        e1.setVertexBuffer(order, offset: 0, index: 1)
        e1.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
        e1.setFragmentBuffer(tb, offset: 0, index: 0)
        e1.setFragmentBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 1)
        e1.setFragmentBytes(&ex, length: MemoryLayout<TexExtraUniforms>.stride, index: 2)
        e1.setFragmentBuffer(itexMetaBuf, offset: 0, index: 3)
    } else {
        e1.setRenderPipelineState(pipeline)
        e1.setVertexBuffer(buf, offset: 0, index: 0)
        e1.setVertexBuffer(order, offset: 0, index: 1)
        e1.setVertexBytes(&u, length: MemoryLayout<SplatUniforms>.stride, index: 2)
    }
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

    var pixels = [UInt32](repeating: 0, count: renderW * renderH)
    rgbTex.getBytes(&pixels, bytesPerRow: renderW * 4, from: MTLRegionMake2D(0, 0, renderW, renderH), mipmapLevel: 0)
    try pixels.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: splatPath + String(i) + ".bgra")) }

    var dBuf = [SIMD4<Float>](repeating: .zero, count: renderW * renderH)
    var fBuf = [SIMD4<Float>](repeating: .zero, count: renderW * renderH)
    depthTex.getBytes(&dBuf, bytesPerRow: renderW * 16, from: MTLRegionMake2D(0, 0, renderW, renderH), mipmapLevel: 0)
    frontTex.getBytes(&fBuf, bytesPerRow: renderW * 16, from: MTLRegionMake2D(0, 0, renderW, renderH), mipmapLevel: 0)

    var geom = [SIMD4<Float>](repeating: .zero, count: renderW * renderH)
    for k in 0..<(renderW * renderH) {
        let d1 = dBuf[k].x
        let d2 = dBuf[k].y
        let a = dBuf[k].w
        let ez: Float = a > 1e-4 ? (d1 / a) : 0.0
        let stdz: Float = a > 1e-4 ? sqrt(max(0.0, d2 / a - ez * ez)) : 0.0
        geom[k] = SIMD4<Float>(ez, stdz, a, fBuf[k].w)
    }
    try geom.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: splatPath + String(i) + ".geom")) }
}
