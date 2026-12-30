import CoreGraphics
import Foundation
import ImageIO
import Metal
import simd

// End-to-end native Metal GPU hybrid renderer reading strictly from a single `.ihyb` container:
//   - Pass 1: Single-pass MRT `IRGS v3` Gaussian splatting (RGB+alpha + FP32 depth moments)
//   - Pass 2: Ray-plane MultiChart Z-buffer + `jointZ-v2` coherent occlusion + masked trilinear mipmaps
//   - Pass 3: Exact 3x3 morphological opening on raw occlusion mask (matches CPU `jointZ-v2`)
//
// Usage:
//   render_hybrid_metal <scene.ihyb> <poses.json> <out_dir> [--dump-pngs 0|1] [--mipmap 0|1] [--joint-margin 0.020] [--bg-only 0|1] [--warmup 2]
//
// `poses.json` schema:
//   { "views": [ { "w": 960, "h": 720, "fx": ..., "fy": ..., "cx": ..., "cy": ..., "w2c_cv": [[...4x4...]] }, ... ] }

let MAX_CHARTS = 24
let MAX_MIP_LEVELS = 4

struct ChartMetaGPU {
    var origin: SIMD3<Float>
    var uMin: Float
    var normal: SIMD3<Float>
    var vMin: Float
    var uAxis: SIMD3<Float>
    var texelM: Float
    var vAxis: SIMD3<Float>
    var pad0: Float
    var width: UInt32
    var height: UInt32
    var mipLevels: UInt32
    var pad1: UInt32
}

struct SplatUniforms {
    var view: simd_float4x4
    var projection: simd_float4x4
    var viewport: SIMD2<Float>
    var focalX: Float
    var focalY: Float
    var formatVersion: Int32
    var pad0: Int32
    var pad1: Int32
    var pad2: Int32
}

struct CompUniforms {
    var camC: SIMD3<Float>
    var numCharts: UInt32
    var r0: SIMD3<Float>
    var fx: Float
    var r1: SIMD3<Float>
    var fy: Float
    var r2: SIMD3<Float>
    var cx: Float
    var width: UInt32
    var height: UInt32
    var useMipmap: UInt32
    var bgOnly: UInt32
    var jointMargin: Float
    var cy: Float
    var pad0: Float
    var pad1: Float
}

struct PoseItem {
    let w: Int
    let h: Int
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let w2cCV: simd_float4x4  // row-major stored in convenient arrays below
    let rRows: (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>)
    let camC: SIMD3<Float>
    let w2cGLColMajor: simd_float4x4
    let zGLAxis: SIMD3<Float>
}

let metalShaderSrc = """
#include <metal_stdlib>
using namespace metal;

constant uint kMaxCharts = 24;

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
    int pad0, pad1, pad2;
};

struct ChartMetaGPU {
    float3 origin;
    float uMin;
    float3 normal;
    float vMin;
    float3 uAxis;
    float texelM;
    float3 vAxis;
    float pad0;
    uint width;
    uint height;
    uint mipLevels;
    uint pad1;
};

struct CompUniforms {
    float3 camC;
    uint numCharts;
    float3 r0;
    float fx;
    float3 r1;
    float fy;
    float3 r2;
    float cx;
    uint width;
    uint height;
    uint useMipmap;
    uint bgOnly;
    float jointMargin;
    float cy;
    float pad0;
    float pad1;
};

struct SplatOut {
    float4 position [[position]];
    float4 color;
    float2 local;
    float zCam;
};

struct MRTOut {
    float4 rgb [[color(0)]];
    float4 depthMoments [[color(1)]];
};

constant float2 kQuad[4] = {
    float2(-1.0, -1.0),
    float2( 1.0, -1.0),
    float2(-1.0,  1.0),
    float2( 1.0,  1.0),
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

vertex SplatOut bgSplatVertex(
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

    out.position = float4(ndc, clip.z / clip.w, 1.0);
    out.color = float4(rgb, alpha);
    out.local = qCorner * 2.6;
    out.zCam = -camPos.z;
    return out;
}

fragment MRTOut bgSplatMRTFragment(SplatOut in [[stage_in]]) {
    float r2 = dot(in.local, in.local);
    if (r2 > 6.76) discard_fragment();
    float a = min(0.99, in.color.a * exp(-0.5 * r2));
    if (a < (1.0 / 255.0)) discard_fragment();
    float z = in.zCam;
    MRTOut out;
    out.rgb = float4(in.color.rgb * a, a);
    out.depthMoments = float4(z * a, z * z * a, 0.0, a);
    return out;
}

// Compute 3x3 median of valid (>0.05) background expected depths via simple partial sort
inline float median9(thread float vals[9], int count) {
    for (int i = 1; i < count; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    if (count % 2 == 1) return vals[count / 2];
    return 0.5 * (vals[count / 2 - 1] + vals[count / 2]);
}

// Pass 2: Intersect all plane charts, sample masked trilinear mipmaps, and emit candidate RGB + raw occlusion mask.
kernel void hybridCompositePass(
    uint2 gid [[thread_position_in_grid]],
    texture2d<float, access::read> bgRgbTex [[texture(0)]],
    texture2d<float, access::read> bgDepthTex [[texture(1)]],
    texture2d<float, access::write> candRgbTex [[texture(2)]],
    texture2d<uint, access::write> rawOccTex [[texture(3)]],
    array<texture2d<float, access::sample>, kMaxCharts> chartRgb [[texture(4)]],
    array<texture2d<float, access::read>, kMaxCharts> chartMask [[texture(28)]],
    constant CompUniforms& u [[buffer(0)]],
    const device ChartMetaGPU* charts [[buffer(1)]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    float4 bgSample = bgRgbTex.read(gid);
    if (u.bgOnly != 0 || u.numCharts == 0) {
        candRgbTex.write(float4(clamp(bgSample.rgb, 0.0, 1.0), 1.0), gid);
        rawOccTex.write(uint4(0, 0, 0, 0), gid);
        return;
    }

    float dx = (float(gid.x) - u.cx) / u.fx;
    float dy = (float(gid.y) - u.cy) / u.fy;
    // dir_w = [dx, dy, 1.0] @ R (rows of R are u.r0, u.r1, u.r2)
    float3 dirW = dx * u.r0 + dy * u.r1 + u.r2;

    float bestZ = INFINITY;
    int bestIdx = -1;
    float bestUpx = 0.0;
    float bestVpx = 0.0;

    uint nc = min(u.numCharts, kMaxCharts);
    for (uint ci = 0; ci < nc; ++ci) {
        ChartMetaGPU ch = charts[ci];
        float denom = dot(dirW, ch.normal);
        if (fabs(denom) <= 1e-6) continue;
        float num = dot(ch.origin - u.camC, ch.normal);
        float zt = num / denom;
        if (zt <= 0.08 || zt >= bestZ) continue;
        float3 hit = u.camC + zt * dirW;
        float3 rel = hit - ch.origin;
        float upx = (dot(rel, ch.uAxis) - ch.uMin) / ch.texelM - 0.5;
        float vpx = (dot(rel, ch.vAxis) - ch.vMin) / ch.texelM - 0.5;
        int ix = int(rint(upx));
        int iy = int(rint(vpx));
        if (ix < 0 || ix >= int(ch.width) || iy < 0 || iy >= int(ch.height)) continue;
        float mv = chartMask[ci].read(uint2(uint(ix), uint(iy))).r;
        if (mv <= 0.5) continue;
        bestZ = zt;
        bestIdx = int(ci);
        bestUpx = upx;
        bestVpx = vpx;
    }

    if (bestIdx < 0) {
        candRgbTex.write(float4(clamp(bgSample.rgb, 0.0, 1.0), 1.0), gid);
        rawOccTex.write(uint4(0, 0, 0, 0), gid);
        return;
    }

    ChartMetaGPU ch = charts[uint(bestIdx)];
    constexpr sampler triSamp(coord::normalized, address::clamp_to_edge, filter::linear, mip_filter::linear);
    float2 uvNorm = float2((bestUpx + 0.5) / float(ch.width), (bestVpx + 0.5) / float(ch.height));
    float lod = 0.0;
    if (u.useMipmap != 0 && ch.mipLevels > 1) {
        float rayLen = length(dirW);
        float cosRay = fabs(dot(dirW, ch.normal)) / max(rayLen, 1e-6);
        float fEff = max(u.fx, u.fy);
        float scalePx = bestZ / max(fEff * ch.texelM * max(cosRay, 0.25), 1e-6);
        lod = clamp(log2(max(scalePx, 1.0)), 0.0, float(ch.mipLevels - 1));
    }
    float3 cRgb = chartRgb[uint(bestIdx)].sample(triSamp, uvNorm, level(lod)).rgb;
    candRgbTex.write(float4(clamp(cRgb, 0.0, 1.0), 1.0), gid);

    // Evaluate jointZ-v2 raw foreground occlusion bit
    float4 dm = bgDepthTex.read(gid);
    float bgA = dm.w;
    float bgZ = (bgA > 1e-4) ? (dm.x / bgA) : 0.0;
    uint occ = 0;
    if (bgA >= 0.75 && bgZ > 0.05) {
        float vals[9];
        int vc = 0;
        for (int oy = -1; oy <= 1; ++oy) {
            int py = clamp(int(gid.y) + oy, 0, int(u.height) - 1);
            for (int ox = -1; ox <= 1; ++ox) {
                int px = clamp(int(gid.x) + ox, 0, int(u.width) - 1);
                float4 n = bgDepthTex.read(uint2(uint(px), uint(py)));
                if (n.w > 1e-4) {
                    float nz = n.x / n.w;
                    if (nz > 0.05 && isfinite(nz)) {
                        vals[vc++] = nz;
                    }
                }
            }
        }
        if (vc > 0) {
            float medZ = median9(vals, vc);
            if (fabs(bgZ - medZ) <= 0.015) {
                float margin = max(u.jointMargin, 0.025 * bestZ);
                if (bgZ < (bestZ - margin)) {
                    occ = 1;
                }
            }
        }
    }
    rawOccTex.write(uint4(occ, 0, 0, 0), gid);
}

// Pass 3a: 1-px 8-neighbor binary erosion of raw occlusion mask (matches `_erode_1px_2d`)
kernel void occErodePass(
    uint2 gid [[thread_position_in_grid]],
    texture2d<uint, access::read> rawOccTex [[texture(0)]],
    texture2d<uint, access::write> erodedOccTex [[texture(1)]],
    constant CompUniforms& u [[buffer(0)]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    if (gid.x == 0 || gid.y == 0 || gid.x + 1 >= u.width || gid.y + 1 >= u.height) {
        erodedOccTex.write(uint4(0, 0, 0, 0), gid);
        return;
    }
    uint keep = 1;
    for (int oy = -1; oy <= 1 && keep != 0; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
            if (rawOccTex.read(uint2(uint(int(gid.x) + ox), uint(int(gid.y) + oy))).r == 0) {
                keep = 0;
                break;
            }
        }
    }
    erodedOccTex.write(uint4(keep, 0, 0, 0), gid);
}

// Pass 3b: 1-px 8-neighbor binary dilation + final select between candRgb and bgRgb
kernel void occDilateResolvePass(
    uint2 gid [[thread_position_in_grid]],
    texture2d<float, access::read> bgRgbTex [[texture(0)]],
    texture2d<float, access::read> candRgbTex [[texture(1)]],
    texture2d<uint, access::read> erodedOccTex [[texture(2)]],
    texture2d<float, access::write> outRgbTex [[texture(3)]],
    constant CompUniforms& u [[buffer(0)]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint occ = 0;
    if (u.bgOnly == 0 && u.numCharts > 0) {
        for (int oy = -1; oy <= 1 && occ == 0; ++oy) {
            int py = clamp(int(gid.y) + oy, 0, int(u.height) - 1);
            for (int ox = -1; ox <= 1; ++ox) {
                int px = clamp(int(gid.x) + ox, 0, int(u.width) - 1);
                if (erodedOccTex.read(uint2(uint(px), uint(py))).r != 0) {
                    occ = 1;
                    break;
                }
            }
        }
    }
    float4 c = (occ != 0) ? bgRgbTex.read(gid) : candRgbTex.read(gid);
    outRgbTex.write(float4(clamp(c.rgb, 0.0, 1.0), 1.0), gid);
}
"""

func decodeImageRGBA(data: Data) -> (width: Int, height: Int, pixels: [UInt8]) {
    let src = CGImageSourceCreateWithData(data as CFData, nil)!
    let cg = CGImageSourceCreateImageAtIndex(src, 0, nil)!
    let w = cg.width
    let h = cg.height
    var buf = [UInt8](repeating: 0, count: w * h * 4)
    let cs = CGColorSpaceCreateDeviceRGB()
    let ctx = CGContext(
        data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
        space: cs, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, buf)
}

func decodeMaskGray(data: Data) -> (width: Int, height: Int, pixels: [UInt8]) {
    let src = CGImageSourceCreateWithData(data as CFData, nil)!
    let cg = CGImageSourceCreateImageAtIndex(src, 0, nil)!
    let w = cg.width
    let h = cg.height
    var buf = [UInt8](repeating: 0, count: w * h)
    let cs = CGColorSpaceCreateDeviceGray()
    let ctx = CGContext(
        data: &buf, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w,
        space: cs, bitmapInfo: CGImageAlphaInfo.none.rawValue
    )!
    ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
    return (w, h, buf)
}

// Build masked 2x box mipmap pyramid on CPU once during load so empty black texels never bleed into borders.
func buildMaskedMipPyramid(rgb: [UInt8], mask: [UInt8], w0: Int, h0: Int, maxLevels: Int) -> [(w: Int, h: Int, rgba: [UInt8])] {
    var levels: [(w: Int, h: Int, rgbF: [Float], mF: [Float])] = []
    var rF = [Float](repeating: 0, count: w0 * h0 * 3)
    var mF = [Float](repeating: 0, count: w0 * h0)
    for i in 0..<(w0 * h0) {
        rF[i * 3 + 0] = Float(rgb[i * 4 + 0])
        rF[i * 3 + 1] = Float(rgb[i * 4 + 1])
        rF[i * 3 + 2] = Float(rgb[i * 4 + 2])
        mF[i] = mask[i] > 127 ? 1.0 : 0.0
    }
    levels.append((w0, h0, rF, mF))
    for _ in 1..<maxLevels {
        let prev = levels.last!
        if prev.w < 4 || prev.h < 4 { break }
        let nw = prev.w / 2
        let nh = prev.h / 2
        var nc = [Float](repeating: 0, count: nw * nh * 3)
        var nm = [Float](repeating: 0, count: nw * nh)
        for y in 0..<nh {
            for x in 0..<nw {
                let i00 = (2 * y) * prev.w + (2 * x)
                let i10 = i00 + 1
                let i01 = i00 + prev.w
                let i11 = i01 + 1
                let w00 = prev.mF[i00], w10 = prev.mF[i10], w01 = prev.mF[i01], w11 = prev.mF[i11]
                let ws = w00 + w10 + w01 + w11
                let di = y * nw + x
                if ws > 1e-6 {
                    let inv = 1.0 / ws
                    nc[di * 3 + 0] = (prev.rgbF[i00 * 3 + 0] * w00 + prev.rgbF[i10 * 3 + 0] * w10 + prev.rgbF[i01 * 3 + 0] * w01 + prev.rgbF[i11 * 3 + 0] * w11) * inv
                    nc[di * 3 + 1] = (prev.rgbF[i00 * 3 + 1] * w00 + prev.rgbF[i10 * 3 + 1] * w10 + prev.rgbF[i01 * 3 + 1] * w01 + prev.rgbF[i11 * 3 + 1] * w11) * inv
                    nc[di * 3 + 2] = (prev.rgbF[i00 * 3 + 2] * w00 + prev.rgbF[i10 * 3 + 2] * w10 + prev.rgbF[i01 * 3 + 2] * w01 + prev.rgbF[i11 * 3 + 2] * w11) * inv
                    nm[di] = 1.0
                }
            }
        }
        levels.append((nw, nh, nc, nm))
    }
    return levels.enumerated().map { (lv, item) in
        var out = [UInt8](repeating: 255, count: item.w * item.h * 4)
        if lv == 0 {
            out = rgb
            for i in 0..<(item.w * item.h) { out[i * 4 + 3] = 255 }
        } else {
            for i in 0..<(item.w * item.h) {
                out[i * 4 + 0] = UInt8(min(255, max(0, Int(item.rgbF[i * 3 + 0].rounded()))))
                out[i * 4 + 1] = UInt8(min(255, max(0, Int(item.rgbF[i * 3 + 1].rounded()))))
                out[i * 4 + 2] = UInt8(min(255, max(0, Int(item.rgbF[i * 3 + 2].rounded()))))
                out[i * 4 + 3] = 255
            }
        }
        return (item.w, item.h, out)
    }
}

func writePNG(path: URL, width: Int, height: Int, rgba: [UInt8]) throws {
    let cs = CGColorSpaceCreateDeviceRGB()
    let data = Data(rgba)
    let provider = CGDataProvider(data: data as CFData)!
    let cg = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
        space: cs, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent
    )!
    let dest = CGImageDestinationCreateWithURL(path as CFURL, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, cg, nil)
    if !CGImageDestinationFinalize(dest) {
        throw NSError(domain: "RenderHybridMetal", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to write PNG \(path.path)"])
    }
}

func parseArgs() -> (ihybPath: String, posesPath: String, outDir: String, dumpPNGs: Bool, useMipmap: Bool, jointMargin: Float, bgOnly: Bool, warmup: Int) {
    let args = CommandLine.arguments
    guard args.count >= 4 else {
        fputs("Usage: render_hybrid_metal <scene.ihyb> <poses.json> <out_dir> [--dump-pngs 0|1] [--mipmap 0|1] [--joint-margin 0.020] [--bg-only 0|1] [--warmup 2]\n", stderr)
        exit(2)
    }
    var dumpPNGs = false
    var useMipmap = true
    var jointMargin: Float = 0.020
    var bgOnly = false
    var warmup = 2
    var i = 4
    while i < args.count {
        switch args[i] {
        case "--dump-pngs": dumpPNGs = (i + 1 < args.count && args[i + 1] != "0"); i += 2
        case "--mipmap": useMipmap = (i + 1 < args.count && args[i + 1] != "0"); i += 2
        case "--joint-margin": jointMargin = (i + 1 < args.count ? (Float(args[i + 1]) ?? 0.020) : 0.020); i += 2
        case "--bg-only": bgOnly = (i + 1 < args.count && args[i + 1] != "0"); i += 2
        case "--warmup": warmup = (i + 1 < args.count ? (Int(args[i + 1]) ?? 2) : 2); i += 2
        default: i += 1
        }
    }
    return (args[1], args[2], args[3], dumpPNGs, useMipmap, jointMargin, bgOnly, warmup)
}

func main() throws {
    let cfg = parseArgs()
    let tLoad0 = CFAbsoluteTimeGetCurrent()

    let device = MTLCreateSystemDefaultDevice()!
    let queue = device.makeCommandQueue()!

    // 1. Read single `.ihyb` container exclusively (zero external file reads!)
    let raw = try Data(contentsOf: URL(fileURLWithPath: cfg.ihybPath))
    guard raw.count >= 96 else {
        throw NSError(domain: "RenderHybridMetal", code: 1, userInfo: [NSLocalizedDescriptionKey: "IHYB too small"])
    }
    let magic = String(bytes: raw[0..<6], encoding: .ascii) ?? ""
    guard magic == "IHYB01" else {
        throw NSError(domain: "RenderHybridMetal", code: 1, userInfo: [NSLocalizedDescriptionKey: "Bad IHYB magic: \(magic)"])
    }
    let bgOff = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 16, as: UInt64.self) })
    let bgSz = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 24, as: UInt64.self) })
    let metaOff = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 32, as: UInt64.self) })
    let metaSz = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 40, as: UInt64.self) })
    let atlasOff = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: 48, as: UInt64.self) })

    // Embedded IRGS v3 background
    let irgsVer = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: bgOff + 4, as: UInt32.self) }
    let irgsCnt = Int(raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: bgOff + 8, as: UInt32.self) })
    let irgsFlags = raw.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: bgOff + 16, as: UInt32.self) }
    let hasSH3 = (irgsVer == 2) || (irgsVer == 3 && (irgsFlags & 1) != 0)
    let fmtVer: Int32 = hasSH3 ? 2 : 1
    let geomStride = hasSH3 ? 128 : 32
    let geomBytes = irgsCnt * geomStride
    guard bgSz >= 32 + geomBytes else {
        throw NSError(domain: "RenderHybridMetal", code: 1, userInfo: [NSLocalizedDescriptionKey: "Truncated IRGS section"])
    }
    let splatBuf = raw.withUnsafeBytes {
        device.makeBuffer(bytes: $0.baseAddress!.advanced(by: bgOff + 32), length: max(16, geomBytes), options: .storageModeShared)!
    }
    // Extract XYZ positions for fast CPU depth sorting
    var posX = [Float](repeating: 0, count: irgsCnt)
    var posY = [Float](repeating: 0, count: irgsCnt)
    var posZ = [Float](repeating: 0, count: irgsCnt)
    raw.withUnsafeBytes { ptr in
        let base = ptr.baseAddress!.advanced(by: bgOff + 32)
        for i in 0..<irgsCnt {
            let p = base.advanced(by: i * geomStride)
            posX[i] = p.loadUnaligned(fromByteOffset: 0, as: Float.self)
            posY[i] = p.loadUnaligned(fromByteOffset: 4, as: Float.self)
            posZ[i] = p.loadUnaligned(fromByteOffset: 8, as: Float.self)
        }
    }

    // Parse embedded JSON chart metadata & upload masked mipmap textures
    let metaData = raw.subdata(in: metaOff..<(metaOff + metaSz))
    let metaObj = try JSONSerialization.jsonObject(with: metaData) as! [String: Any]
    let chartDicts = (metaObj["charts"] as? [[String: Any]]) ?? []
    let numCharts = min(chartDicts.count, MAX_CHARTS)

    let dummyRgbDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: 1, height: 1, mipmapped: false)
    dummyRgbDesc.usage = .shaderRead
    let dummyRgb = device.makeTexture(descriptor: dummyRgbDesc)!
    let dummyMskDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: 1, height: 1, mipmapped: false)
    dummyMskDesc.usage = .shaderRead
    let dummyMsk = device.makeTexture(descriptor: dummyMskDesc)!

    var chartRgbTexs = [MTLTexture](repeating: dummyRgb, count: MAX_CHARTS)
    var chartMskTexs = [MTLTexture](repeating: dummyMsk, count: MAX_CHARTS)
    var chartMetas = [ChartMetaGPU]()

    for ci in 0..<numCharts {
        let cd = chartDicts[ci]
        let origin = (cd["origin"] as! [Double]).map { Float($0) }
        let normal = (cd["normal"] as! [Double]).map { Float($0) }
        let uAxis = (cd["u_axis"] as! [Double]).map { Float($0) }
        let vAxis = (cd["v_axis"] as! [Double]).map { Float($0) }
        let jpgOff = atlasOff + (cd["jpg_offset"] as! Int)
        let jpgSz = cd["jpg_size"] as! Int
        let mskOff = atlasOff + (cd["mask_offset"] as! Int)
        let mskSz = cd["mask_size"] as! Int
        let decRgb = decodeImageRGBA(data: raw.subdata(in: jpgOff..<(jpgOff + jpgSz)))
        let decMsk = decodeMaskGray(data: raw.subdata(in: mskOff..<(mskOff + mskSz)))
        let cw = decRgb.width
        let ch = decRgb.height

        let pyr = buildMaskedMipPyramid(rgb: decRgb.pixels, mask: decMsk.pixels, w0: cw, h0: ch, maxLevels: cfg.useMipmap ? MAX_MIP_LEVELS : 1)
        let rDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: cw, height: ch, mipmapped: pyr.count > 1)
        rDesc.mipmapLevelCount = pyr.count
        rDesc.usage = .shaderRead
        rDesc.storageMode = .shared
        let rTex = device.makeTexture(descriptor: rDesc)!
        for (lv, lvlData) in pyr.enumerated() {
            lvlData.rgba.withUnsafeBytes { bp in
                rTex.replace(region: MTLRegionMake2D(0, 0, lvlData.w, lvlData.h), mipmapLevel: lv, withBytes: bp.baseAddress!, bytesPerRow: lvlData.w * 4)
            }
        }
        chartRgbTexs[ci] = rTex

        let mDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: decMsk.width, height: decMsk.height, mipmapped: false)
        mDesc.usage = .shaderRead
        mDesc.storageMode = .shared
        let mTex = device.makeTexture(descriptor: mDesc)!
        decMsk.pixels.withUnsafeBytes { bp in
            mTex.replace(region: MTLRegionMake2D(0, 0, decMsk.width, decMsk.height), mipmapLevel: 0, withBytes: bp.baseAddress!, bytesPerRow: decMsk.width)
        }
        chartMskTexs[ci] = mTex

        chartMetas.append(ChartMetaGPU(
            origin: SIMD3(origin[0], origin[1], origin[2]),
            uMin: Float(cd["u_min"] as! Double),
            normal: SIMD3(normal[0], normal[1], normal[2]),
            vMin: Float(cd["v_min"] as! Double),
            uAxis: SIMD3(uAxis[0], uAxis[1], uAxis[2]),
            texelM: Float(cd["texel_m"] as! Double),
            vAxis: SIMD3(vAxis[0], vAxis[1], vAxis[2]),
            pad0: 0,
            width: UInt32(cw),
            height: UInt32(ch),
            mipLevels: UInt32(pyr.count),
            pad1: 0
        ))
    }
    let chartMetaBuf = chartMetas.isEmpty
        ? device.makeBuffer(length: MemoryLayout<ChartMetaGPU>.stride, options: .storageModeShared)!
        : device.makeBuffer(bytes: chartMetas, length: chartMetas.count * MemoryLayout<ChartMetaGPU>.stride, options: .storageModeShared)!

    // Compile Metal library & pipelines
    let lib = try device.makeLibrary(source: metalShaderSrc, options: nil)
    let mrtDesc = MTLRenderPipelineDescriptor()
    mrtDesc.vertexFunction = lib.makeFunction(name: "bgSplatVertex")
    mrtDesc.fragmentFunction = lib.makeFunction(name: "bgSplatMRTFragment")
    for idx in 0..<2 {
        let ca = mrtDesc.colorAttachments[idx]!
        ca.pixelFormat = (idx == 0) ? .bgra8Unorm : .rgba32Float
        ca.isBlendingEnabled = true
        ca.rgbBlendOperation = .add
        ca.alphaBlendOperation = .add
        ca.sourceRGBBlendFactor = .one
        ca.destinationRGBBlendFactor = .oneMinusSourceAlpha
        ca.sourceAlphaBlendFactor = .one
        ca.destinationAlphaBlendFactor = .oneMinusSourceAlpha
    }
    let mrtPipe = try device.makeRenderPipelineState(descriptor: mrtDesc)
    let compPipe = try device.makeComputePipelineState(function: lib.makeFunction(name: "hybridCompositePass")!)
    let erodePipe = try device.makeComputePipelineState(function: lib.makeFunction(name: "occErodePass")!)
    let dilatePipe = try device.makeComputePipelineState(function: lib.makeFunction(name: "occDilateResolvePass")!)

    // Load poses
    let posesData = try Data(contentsOf: URL(fileURLWithPath: cfg.posesPath))
    let posesObj = try JSONSerialization.jsonObject(with: posesData) as! [String: Any]
    let rawViews = posesObj["views"] as! [[String: Any]]
    let poses: [PoseItem] = rawViews.map { vd in
        let w = vd["w"] as! Int
        let h = vd["h"] as! Int
        let fx = Float(vd["fx"] as! Double)
        let fy = Float(vd["fy"] as! Double)
        let cx = Float(vd["cx"] as! Double)
        let cy = Float(vd["cy"] as! Double)
        let m = (vd["w2c_cv"] as! [[Double]])
        let r0 = SIMD3<Float>(Float(m[0][0]), Float(m[0][1]), Float(m[0][2]))
        let r1 = SIMD3<Float>(Float(m[1][0]), Float(m[1][1]), Float(m[1][2]))
        let r2 = SIMD3<Float>(Float(m[2][0]), Float(m[2][1]), Float(m[2][2]))
        let t = SIMD3<Float>(Float(m[0][3]), Float(m[1][3]), Float(m[2][3]))
        // camC = -R^T * t
        let cX = -(r0.x * t.x + r1.x * t.y + r2.x * t.z)
        let cY = -(r0.y * t.x + r1.y * t.y + r2.y * t.z)
        let cZ = -(r0.z * t.x + r1.z * t.y + r2.z * t.z)
        // w2c_gl = diag(1, -1, -1, 1) * w2c_cv (stored column-major for simd_float4x4)
        let col0 = SIMD4<Float>(r0.x, -r1.x, -r2.x, 0)
        let col1 = SIMD4<Float>(r0.y, -r1.y, -r2.y, 0)
        let col2 = SIMD4<Float>(r0.z, -r1.z, -r2.z, 0)
        let col3 = SIMD4<Float>(t.x, -t.y, -t.z, 1)
        let w2cGL = simd_float4x4(columns: (col0, col1, col2, col3))
        let zGLAxis = SIMD3<Float>(-r2.x, -r2.y, -r2.z)
        return PoseItem(
            w: w, h: h, fx: fx, fy: fy, cx: cx, cy: cy,
            w2cCV: simd_float4x4(1),
            rRows: (r0, r1, r2), camC: SIMD3(cX, cY, cZ),
            w2cGLColMajor: w2cGL, zGLAxis: zGLAxis
        )
    }

    let W = poses[0].w
    let H = poses[0].h

    // Allocate reusable render/compute textures (shared/private)
    let bgRgbDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: W, height: H, mipmapped: false)
    bgRgbDesc.usage = [.renderTarget, .shaderRead]
    bgRgbDesc.storageMode = .private
    let bgRgbTex = device.makeTexture(descriptor: bgRgbDesc)!

    let bgDepDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: W, height: H, mipmapped: false)
    bgDepDesc.usage = [.renderTarget, .shaderRead]
    bgDepDesc.storageMode = .private
    let bgDepTex = device.makeTexture(descriptor: bgDepDesc)!

    let candDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: W, height: H, mipmapped: false)
    candDesc.usage = [.shaderWrite, .shaderRead]
    candDesc.storageMode = .private
    let candTex = device.makeTexture(descriptor: candDesc)!

    let occDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Uint, width: W, height: H, mipmapped: false)
    occDesc.usage = [.shaderWrite, .shaderRead]
    occDesc.storageMode = .private
    let rawOccTex = device.makeTexture(descriptor: occDesc)!
    let eroOccTex = device.makeTexture(descriptor: occDesc)!

    let outDesc = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba8Unorm, width: W, height: H, mipmapped: false)
    outDesc.usage = [.shaderWrite]
    outDesc.storageMode = .shared
    let outTex = device.makeTexture(descriptor: outDesc)!

    let passDesc = MTLRenderPassDescriptor()
    passDesc.colorAttachments[0].texture = bgRgbTex
    passDesc.colorAttachments[0].loadAction = .clear
    passDesc.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0)
    passDesc.colorAttachments[0].storeAction = .store
    passDesc.colorAttachments[1].texture = bgDepTex
    passDesc.colorAttachments[1].loadAction = .clear
    passDesc.colorAttachments[1].clearColor = MTLClearColorMake(0, 0, 0, 0)
    passDesc.colorAttachments[1].storeAction = .store

    // Reusable depth-sort buffer (fast radix/bucket sort in O(N) on CPU -> zero alloc!)
    let orderBuf = device.makeBuffer(length: max(16, irgsCnt * 4), options: .storageModeShared)!
    var depths = [Float](repeating: 0, count: irgsCnt)
    var buckets = [Int](repeating: 0, count: 65536)
    var bucketKeys = [UInt16](repeating: 0, count: irgsCnt)

    func sortBackToFront(axis: SIMD3<Float>, dst: UnsafeMutablePointer<UInt32>) {
        if irgsCnt == 0 { return }
        var dMin = Float.greatestFiniteMagnitude
        var dMax = -Float.greatestFiniteMagnitude
        let ax = axis.x, ay = axis.y, az = axis.z
        for i in 0..<irgsCnt {
            let d = posX[i] * ax + posY[i] * ay + posZ[i] * az
            depths[i] = d
            if d < dMin { dMin = d }
            if d > dMax { dMax = d }
        }
        let invSpan: Float = 65535.0 / max(1e-6, dMax - dMin)
        for k in 0..<65536 { buckets[k] = 0 }
        for i in 0..<irgsCnt {
            let bk = Int(min(65535.0, max(0.0, (depths[i] - dMin) * invSpan)))
            bucketKeys[i] = UInt16(bk)
            buckets[bk] &+= 1
        }
        var sum = 0
        for k in 0..<65536 {
            let c = buckets[k]
            buckets[k] = sum
            sum &+= c
        }
        for i in 0..<irgsCnt {
            let bk = Int(bucketKeys[i])
            let pos = buckets[bk]
            dst[pos] = UInt32(i)
            buckets[bk] = pos &+ 1
        }
    }

    func encodeAndRun(pose: PoseItem, orderPtr: UnsafeMutablePointer<UInt32>) -> (sortMs: Double, gpuMs: Double, wallMs: Double) {
        let t0 = CFAbsoluteTimeGetCurrent()
        sortBackToFront(axis: pose.zGLAxis, dst: orderPtr)
        let tSort = CFAbsoluteTimeGetCurrent()

        let proj = simd_float4x4(columns: (
            SIMD4<Float>(2.0 * pose.fx / Float(W), 0, 0, 0),
            SIMD4<Float>(0, 2.0 * pose.fy / Float(H), 0, 0),
            SIMD4<Float>(1.0 - 2.0 * pose.cx / Float(W), 2.0 * pose.cy / Float(H) - 1.0, -1.001, -1.0),
            SIMD4<Float>(0, 0, -0.02, 0)
        ))
        var su = SplatUniforms(
            view: pose.w2cGLColMajor, projection: proj,
            viewport: SIMD2(Float(W), Float(H)), focalX: pose.fx, focalY: pose.fy,
            formatVersion: fmtVer, pad0: 0, pad1: 0, pad2: 0
        )
        var cu = CompUniforms(
            camC: pose.camC, numCharts: UInt32(numCharts),
            r0: pose.rRows.0, fx: pose.fx,
            r1: pose.rRows.1, fy: pose.fy,
            r2: pose.rRows.2, cx: pose.cx,
            width: UInt32(W), height: UInt32(H),
            useMipmap: cfg.useMipmap ? 1 : 0, bgOnly: cfg.bgOnly ? 1 : 0,
            jointMargin: cfg.jointMargin, cy: pose.cy, pad0: 0, pad1: 0
        )

        let cmd = queue.makeCommandBuffer()!

        let rEnc = cmd.makeRenderCommandEncoder(descriptor: passDesc)!
        if irgsCnt > 0 {
            rEnc.setRenderPipelineState(mrtPipe)
            rEnc.setVertexBuffer(splatBuf, offset: 0, index: 0)
            rEnc.setVertexBuffer(orderBuf, offset: 0, index: 1)
            rEnc.setVertexBytes(&su, length: MemoryLayout<SplatUniforms>.stride, index: 2)
            rEnc.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: irgsCnt)
        }
        rEnc.endEncoding()

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: W, height: H, depth: 1)

        let cEnc = cmd.makeComputeCommandEncoder()!
        cEnc.setComputePipelineState(compPipe)
        cEnc.setTexture(bgRgbTex, index: 0)
        cEnc.setTexture(bgDepTex, index: 1)
        cEnc.setTexture(candTex, index: 2)
        cEnc.setTexture(rawOccTex, index: 3)
        cEnc.setTextures(chartRgbTexs, range: 4..<(4 + MAX_CHARTS))
        cEnc.setTextures(chartMskTexs, range: (4 + MAX_CHARTS)..<(4 + 2 * MAX_CHARTS))
        cEnc.setBytes(&cu, length: MemoryLayout<CompUniforms>.stride, index: 0)
        cEnc.setBuffer(chartMetaBuf, offset: 0, index: 1)
        cEnc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        cEnc.setComputePipelineState(erodePipe)
        cEnc.setTexture(rawOccTex, index: 0)
        cEnc.setTexture(eroOccTex, index: 1)
        cEnc.setBytes(&cu, length: MemoryLayout<CompUniforms>.stride, index: 0)
        cEnc.dispatchThreads(grid, threadsPerThreadgroup: tg)

        cEnc.setComputePipelineState(dilatePipe)
        cEnc.setTexture(bgRgbTex, index: 0)
        cEnc.setTexture(candTex, index: 1)
        cEnc.setTexture(eroOccTex, index: 2)
        cEnc.setTexture(outTex, index: 3)
        cEnc.setBytes(&cu, length: MemoryLayout<CompUniforms>.stride, index: 0)
        cEnc.dispatchThreads(grid, threadsPerThreadgroup: tg)
        cEnc.endEncoding()

        cmd.commit()
        cmd.waitUntilCompleted()
        if let err = cmd.error { fatalError("Metal error: \(err)") }
        let tEnd = CFAbsoluteTimeGetCurrent()
        let gpuMs = (cmd.gpuEndTime > cmd.gpuStartTime) ? (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0 : (tEnd - tSort) * 1000.0
        return ((tSort - t0) * 1000.0, gpuMs, (tEnd - t0) * 1000.0)
    }

    let loadMs = (CFAbsoluteTimeGetCurrent() - tLoad0) * 1000.0
    let outDirURL = URL(fileURLWithPath: cfg.outDir)
    try FileManager.default.createDirectory(at: outDirURL, withIntermediateDirectories: true)
    let orderPtr = orderBuf.contents().bindMemory(to: UInt32.self, capacity: max(1, irgsCnt))

    // Warmup
    for wi in 0..<max(0, cfg.warmup) {
        _ = encodeAndRun(pose: poses[wi % poses.count], orderPtr: orderPtr)
    }

    var sortMsArr = [Double]()
    var gpuMsArr = [Double]()
    var wallMsArr = [Double]()
    var readBuf = [UInt8](repeating: 0, count: W * H * 4)

    for (fi, pose) in poses.enumerated() {
        let tm = encodeAndRun(pose: pose, orderPtr: orderPtr)
        sortMsArr.append(tm.sortMs)
        gpuMsArr.append(tm.gpuMs)
        wallMsArr.append(tm.wallMs)
        if cfg.dumpPNGs {
            outTex.getBytes(&readBuf, bytesPerRow: W * 4, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0)
            let pURL = outDirURL.appendingPathComponent(String(format: "frame_%03d.png", fi))
            try writePNG(path: pURL, width: W, height: H, rgba: readBuf)
        }
    }

    let meanSort = sortMsArr.reduce(0, +) / Double(max(1, sortMsArr.count))
    let meanGPU = gpuMsArr.reduce(0, +) / Double(max(1, gpuMsArr.count))
    let meanWall = wallMsArr.reduce(0, +) / Double(max(1, wallMsArr.count))
    let stats: [String: Any] = [
        "ihyb_path": cfg.ihybPath,
        "width": W,
        "height": H,
        "frames": poses.count,
        "num_splats": irgsCnt,
        "num_charts": numCharts,
        "has_sh3": hasSH3,
        "use_mipmap": cfg.useMipmap,
        "bg_only": cfg.bgOnly,
        "load_ihyb_ms": (loadMs * 100).rounded() / 100,
        "mean_sort_ms": (meanSort * 100).rounded() / 100,
        "mean_gpu_ms": (meanGPU * 100).rounded() / 100,
        "mean_wall_ms": (meanWall * 100).rounded() / 100,
        "fps_wall": (1000.0 / max(0.01, meanWall) * 100).rounded() / 100,
        "fps_gpu_only": (1000.0 / max(0.01, meanGPU) * 100).rounded() / 100,
        "device_name": device.name,
    ]
    let jsonData = try JSONSerialization.data(withJSONObject: stats, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: outDirURL.appendingPathComponent("bench_stats.json"))
    print(String(data: jsonData, encoding: .utf8)!)
}

try main()
