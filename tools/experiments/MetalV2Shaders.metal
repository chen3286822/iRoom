#include <metal_stdlib>
using namespace metal;

#define TILE_SIZE 16
#define SH_COEFFS 16

struct CameraUniforms {
    float4x4 view;      // world -> cam (OpenGL: +X right, +Y up, -Z forward)
    float fx;
    float fy;
    float cx;
    float cy;
    uint width;
    uint height;
    uint tilesX;
    uint tilesY;
    uint numSplats;
    uint shDegree;      // 0..3
    float depthLambda;
    float freeLambda;
    float normalLambda;
    float surfNormalLambda;
    float ssimWeight;
    float scaleFlatLambda;
    float scaleMaxLambda;
    float scaleMaxThresh;
    uint useEdgeWeight; // 1 = EdgeAwareLogL1, 0 = plain LogL1
    float normalEdgeMin; // apply normal losses only where edgeW >= normalEdgeMin (0 = everywhere)
    uint texRes;         // 0 = disabled, e.g. 8 = 8x8 per-splat RGB residual texture
    float texWeight;     // ramp 0..1 for texture residual contribution
    float tightLambda;   // per-splat depth concentration loss: sum w_i |z_i - z_gt|
    uint useCharbonnier; // 1 = smooth Charbonnier RGB loss, 0 = exact L1 (decoupled from GN)
    uint psfFilter;      // Pillar 1: 0 = V1 bilinear, 1 = projective EWA PSF filtering
    float psfSigmaPx;    // sensor PSF std in pixels (default sqrt(0.30) ~= 0.54772256)
    float psfRecVar;     // texel reconstruction kernel variance (default 1/6 ~= 0.16666667)
    float psfThresh;     // EWA activation threshold on sqrt(lambda_max(Sigma_foot)) (default 0.22)
    float4 photoGain;    // Pillar 2B: xyz = exp(a_i), w = photoActive (0 or 1)
    float4 photoBias;    // Pillar 2B: xyz = b_i, w = gnTexActive (0 or 1)
    uint poseOptActive;  // Pillar 2A: 1 = accumulate exact dL/d(xi) into ViewGradBuf
    float gnCharbEps;    // Pillar 2C: Charbonnier IRLS epsilon (default 0.03)
    uint adaptiveTex;    // Pillar 3: 0 = uniform texRes, 1 = per-splat TexMeta {offset, res}
    float opacBinLambda; // Stage-1 binary opacity entropy regularizer: (4*lam/N)*sum o*(1-o)
};

struct TexMeta {
    uint offset;         // texel offset in packed buffer (multiply by 3 for RGB)
    uint res;            // per-splat resolution in {0, 4, 8, 16, 32}
};

struct SurfelDiag {
    atomic<float> errEnergy;
    atomic<uint> maxNyquistBits; // IEEE-754 non-negative float bits for lock-free atomic max
    atomic<float> weightSum;
    atomic<uint> hitCount;
};

struct ViewGradBuf {
    atomic<float> dOmegaX;
    atomic<float> dOmegaY;
    atomic<float> dOmegaZ;
    atomic<float> dTransX;
    atomic<float> dTransY;
    atomic<float> dTransZ;
    atomic<float> dPhotoAR;
    atomic<float> dPhotoAG;
    atomic<float> dPhotoAB;
    atomic<float> dPhotoBR;
    atomic<float> dPhotoBG;
    atomic<float> dPhotoBB;
};

struct ProjectedTexFrame {
    float4 camPosAndD;  // xyz = camPos, w = dot(camPos, nCam)
    float4 uCam;        // xyz = (W * R[axU]) / (2.5 * sc[axU]), w = 0
    float4 vCam;        // xyz = (W * R[axV]) / (2.5 * sc[axV]), w = 0
    float4 nCam;        // xyz = unit normal in cam space facing camera, w = 0
};

struct ProjectedSplat {
    float4 mean2dRad;   // xy = mean2d, z = radius, w = zCam (16B: 0..15)
    float4 conicOpac;   // xyz = conic, w = opacity           (16B: 16..31)
    float4 colorSign;   // xyz = color, w = normalSign        (16B: 32..47)
    float4 normalPad;   // xyz = normalCam, w = 0             (16B: 48..63)
    int4 bbox;          // [tx0, ty0, tx1, ty1)               (16B: 64..79)
    uint4 meta;         // x = tileCount, y = minAxis, z = valid, w = 0 (16B: 80..95)
};

struct SplatGrad2D {
    atomic<float> dMeanX;
    atomic<float> dMeanY;
    atomic<float> dConicX;
    atomic<float> dConicY;
    atomic<float> dConicZ;
    atomic<float> dZCam;
    atomic<float> dColorR;
    atomic<float> dColorG;
    atomic<float> dColorB;
    atomic<float> dOpacity;
    atomic<float> dNormalX;
    atomic<float> dNormalY;
    atomic<float> dNormalZ;
    atomic<uint> hitPixels;
    atomic<uint> pad0;
    atomic<uint> pad1;
};

static inline float sigmoidf(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + exp(-x))) : (exp(x) / (1.0f + exp(x)));
}

static inline void shBasis(float3 dir, thread float b[16]) {
    float x = dir.x, y = dir.y, z = dir.z;
    float xx = x * x, yy = y * y, zz = z * z;
    b[0]  =  0.2820947918f;
    b[1]  = -0.4886025119f * y;
    b[2]  =  0.4886025119f * z;
    b[3]  = -0.4886025119f * x;
    b[4]  =  1.0925484306f * x * y;
    b[5]  = -1.0925484306f * y * z;
    b[6]  =  0.3153915653f * (2.0f * zz - xx - yy);
    b[7]  = -1.0925484306f * x * z;
    b[8]  =  0.5462742153f * (xx - yy);
    b[9]  = -0.5900435899f * y * (3.0f * xx - yy);
    b[10] =  2.8906114426f * x * y * z;
    b[11] = -0.4570457995f * y * (4.0f * zz - xx - yy);
    b[12] =  0.3731763326f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
    b[13] = -0.4570457995f * x * (4.0f * zz - xx - yy);
    b[14] =  1.4453057213f * z * (xx - yy);
    b[15] = -0.5900435899f * x * (xx - 3.0f * yy);
}

static inline float3x3 quatToMat(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(
        float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z),       2.0f * (x * z - w * y)),
        float3(2.0f * (x * y - w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x)),
        float3(2.0f * (x * z + w * y),        2.0f * (y * z - w * x),        1.0f - 2.0f * (x * x + y * y))
    );
}

// ============================================================================
// 1. Forward projection per Gaussian
// ============================================================================
kernel void projectForward(
    const device packed_float3* positions [[buffer(0)]],
    const device packed_float3* logScales [[buffer(1)]],
    const device float4* rotations        [[buffer(2)]],
    const device float* opacLogits        [[buffer(3)]],
    const device float* shCoeffs          [[buffer(4)]], // N * 48 (16 * 3)
    device ProjectedSplat* proj           [[buffer(5)]],
    device uint* tileCounts               [[buffer(6)]],
    constant CameraUniforms& u            [[buffer(7)]],
    device ProjectedTexFrame* texFrames   [[buffer(8)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= u.numSplats) return;

    ProjectedSplat out;
    out.mean2dRad = float4(0.0f);
    out.conicOpac = float4(0.0f);
    out.colorSign = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out.normalPad = float4(0.0f, 0.0f, 1.0f, 0.0f);
    out.bbox = int4(0, 0, 0, 0);
    out.meta = uint4(0, 0, 0, 0);

    float3 pos = float3(positions[idx]);
    float4 camPos4 = u.view * float4(pos, 1.0f);
    float3 camPos = camPos4.xyz;
    float z = -camPos.z;
    if (z <= 0.15f) {
        proj[idx] = out;
        tileCounts[idx] = 0;
        return;
    }

    float op = sigmoidf(opacLogits[idx]);
    if (op < 1.0f / 255.0f) {
        proj[idx] = out;
        tileCounts[idx] = 0;
        return;
    }

    float uPx = u.fx * (camPos.x / z) + u.cx;
    float vPx = u.cy - u.fy * (camPos.y / z);

    float3 ls = clamp(float3(logScales[idx]), float3(-12.0f), float3(2.0f));
    float3 sc = exp(ls);
    float4 qRaw = rotations[idx];
    float qLen = max(1e-7f, length(qRaw));
    float4 q = qRaw / qLen;
    float3x3 R = quatToMat(q);
    float3x3 M = float3x3(R[0] * sc.x, R[1] * sc.y, R[2] * sc.z);

    // Exact frustum-aware Jacobian clamp (handles both centered frames and off-center 4K sub-window crops!)
    float xMin = (0.0f - u.cx) / max(1.0f, u.fx);
    float xMax = (float(u.width) - u.cx) / max(1.0f, u.fx);
    float padX = 0.15f * (xMax - xMin);
    float yMin = (u.cy - float(u.height)) / max(1.0f, u.fy);
    float yMax = u.cy / max(1.0f, u.fy);
    float padY = 0.15f * (yMax - yMin);
    float tx = clamp(camPos.x / z, xMin - padX, xMax + padX) * z;
    float ty = clamp(camPos.y / z, yMin - padY, yMax + padY) * z;

    float3 j0 = float3(u.fx / z, 0.0f, u.fx * tx / (z * z));
    float3 j1 = float3(0.0f, -u.fy / z, -u.fy * ty / (z * z));

    float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    float3x3 WT = transpose(W);
    float3 t0 = WT * j0;
    float3 t1 = WT * j1;

    // A = T * M (2x3)
    float3 a0 = float3(dot(t0, M[0]), dot(t0, M[1]), dot(t0, M[2]));
    float3 a1 = float3(dot(t1, M[0]), dot(t1, M[1]), dot(t1, M[2]));

    float cov_a = dot(a0, a0) + 0.3f;
    float cov_b = dot(a0, a1);
    float cov_d = dot(a1, a1) + 0.3f;
    float det = cov_a * cov_d - cov_b * cov_b;
    if (det <= 1e-6f) {
        proj[idx] = out;
        tileCounts[idx] = 0;
        return;
    }

    float invDet = 1.0f / det;
    float3 conic = float3(cov_d * invDet, -cov_b * invDet, cov_a * invDet);

    float mid = 0.5f * (cov_a + cov_d);
    float disc = sqrt(max(0.0f, mid * mid - det));
    float lam1 = mid + disc;
    float rad = min(220.0f, ceil(3.0f * sqrt(max(0.1f, lam1))));

    int tx0 = max(0, int(floor((uPx - rad) / float(TILE_SIZE))));
    int ty0 = max(0, int(floor((vPx - rad) / float(TILE_SIZE))));
    int tx1 = min(int(u.tilesX), int(ceil((uPx + rad) / float(TILE_SIZE))));
    int ty1 = min(int(u.tilesY), int(ceil((vPx + rad) / float(TILE_SIZE))));
    if (tx0 >= tx1 || ty0 >= ty1) {
        proj[idx] = out;
        tileCounts[idx] = 0;
        return;
    }

    // View direction in world space (camera -> splat), exact match to SplatView.swift
    float3 dirW = normalize(WT * camPos);
    float b[16];
    shBasis(dirW, b);
    uint nBasis = (u.shDegree + 1) * (u.shDegree + 1);
    const device float* sh = shCoeffs + idx * (SH_COEFFS * 3);
    float3 rgb = float3(0.5f);
    for (uint k = 0; k < nBasis; ++k) {
        rgb += b[k] * float3(sh[3 * k], sh[3 * k + 1], sh[3 * k + 2]);
    }
    rgb = max(rgb, float3(0.0f));

    // Shortest-axis Gaussian normal in camera space, oriented toward camera (-camPos)
    int minAxis = 0;
    if (sc.y < sc.x && sc.y <= sc.z) minAxis = 1;
    else if (sc.z < sc.x && sc.z < sc.y) minAxis = 2;
    float3 nCam = W * R[minAxis];
    float nSign = (dot(nCam, -camPos) < 0.0f) ? -1.0f : 1.0f;
    nCam *= nSign;

    if (u.texRes > 0 || u.adaptiveTex != 0) {
        int axU = (minAxis + 1) % 3;
        int axV = (minAxis + 2) % 3;
        float su = max(1e-4f, 1.8f * ((axU == 0) ? sc.x : ((axU == 1) ? sc.y : sc.z)));
        float sv = max(1e-4f, 1.8f * ((axV == 0) ? sc.x : ((axV == 1) ? sc.y : sc.z)));
        float3 uCam = (W * R[axU]) / su;
        float3 vCam = (W * R[axV]) / sv;
        ProjectedTexFrame tf;
        tf.camPosAndD = float4(camPos, dot(camPos, nCam));
        tf.uCam = float4(uCam, 0.0f);
        tf.vCam = float4(vCam, 0.0f);
        tf.nCam = float4(nCam, 0.0f);
        texFrames[idx] = tf;
    }

    uint count = uint((tx1 - tx0) * (ty1 - ty0));
    out.mean2dRad = float4(uPx, vPx, rad, z);
    out.conicOpac = float4(conic, op);
    out.colorSign = float4(rgb, nSign);
    out.normalPad = float4(nCam, 0.0f);
    out.bbox = int4(tx0, ty0, tx1, ty1);
    out.meta = uint4(count, uint(minAxis), 1u, 0u);

    proj[idx] = out;
    tileCounts[idx] = count;
}

// ============================================================================
// 2. Emit (tile_key, splat_idx) pairs for sorting
// ============================================================================
kernel void emitPairs(
    const device ProjectedSplat* proj [[buffer(0)]],
    const device uint* offsets        [[buffer(1)]],
    device ulong* keys                [[buffer(2)]],
    device uint* values               [[buffer(3)]],
    constant CameraUniforms& u        [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= u.numSplats) return;
    ProjectedSplat p = proj[idx];
    if (p.meta.z == 0 || p.meta.x == 0) return;

    uint depthBits = as_type<uint>(p.mean2dRad.w);
    // zCam > 0 so IEEE-754 float bits preserve ascending depth order directly.
    uint cursor = offsets[idx];
    for (int ty = p.bbox.y; ty < p.bbox.w; ++ty) {
        for (int tx = p.bbox.x; tx < p.bbox.z; ++tx) {
            uint tileId = uint(ty) * u.tilesX + uint(tx);
            keys[cursor] = (ulong(tileId) << 32) | ulong(depthBits);
            values[cursor] = idx;
            cursor++;
        }
    }
}

// ============================================================================
// 3. Forward tiled rasterization: RGB (+ optional per-splat UV texture) + depth + normal + free-space
// ============================================================================
struct TexFootprint {
    float gx, gy;
    float xi, eta;
    float denom, tHit, cosInc, rawDot;
    float wTex;
    bool useEwa;
    float cxx, cxy, cyy;
    int x0, x1, y0, y1;
};

static inline bool computeTexFootprint(
    float3 ray, float3 rayUnit, ProjectedTexFrame tf, uint T,
    constant CameraUniforms& u,
    thread TexFootprint& fp
) {
    if (T == 0) return false;
    float denom = dot(ray, tf.nCam.xyz);
    float rawDot = dot(rayUnit, tf.nCam.xyz);
    float cosInc = fabs(rawDot);
    fp.wTex = smoothstep(0.12f, 0.30f, cosInc);
    if (fp.wTex <= 0.0f || fabs(denom) < 1e-4f) return false;
    float tHit = tf.camPosAndD.w / denom;
    if (tHit <= 0.0f) return false;
    float3 delta = tHit * ray - tf.camPosAndD.xyz;
    float xi  = dot(delta, tf.uCam.xyz);
    float eta = dot(delta, tf.vCam.xyz);
    float scaleR = 0.5f * float(T - 1);
    fp.xi = xi;
    fp.eta = eta;
    fp.denom = denom;
    fp.tHit = tHit;
    fp.cosInc = cosInc;
    fp.rawDot = rawDot;
    fp.gx = clamp(xi  * 0.5f + 0.5f, 0.0f, 1.0f) * float(T - 1);
    fp.gy = clamp(eta * 0.5f + 0.5f, 0.0f, 1.0f) * float(T - 1);
    fp.useEwa = false;
    fp.cxx = 0.0f; fp.cxy = 0.0f; fp.cyy = 0.0f;
    fp.x0 = 0; fp.x1 = 0; fp.y0 = 0; fp.y1 = 0;

    if (u.psfFilter != 0 && T > 1) {
        // Exact ray-plane projective Jacobian J = [j_x, j_y] mapping pixel -> texel coordinates:
        // d(delta)/dp_x =  (tHit / fx) * (e_x - (n_x / denom) * ray)
        // d(delta)/dp_y = -(tHit / fy) * (e_y - (n_y / denom) * ray)
        float invDenom = 1.0f / denom;
        float ru = dot(ray, tf.uCam.xyz);
        float rv = dot(ray, tf.vCam.xyz);
        float ax = tf.nCam.x * invDenom;
        float ay = tf.nCam.y * invDenom;
        float sx =  scaleR * tHit / max(1.0f, u.fx);
        float sy = -scaleR * tHit / max(1.0f, u.fy);
        float2 jx = sx * float2(tf.uCam.x - ax * ru, tf.vCam.x - ax * rv);
        float2 jy = sy * float2(tf.uCam.y - ay * ru, tf.vCam.y - ay * rv);

        float sp2 = u.psfSigmaPx * u.psfSigmaPx;
        float fxx = sp2 * (jx.x * jx.x + jy.x * jy.x);
        float fxy = sp2 * (jx.x * jx.y + jy.x * jy.y);
        float fyy = sp2 * (jx.y * jx.y + jy.y * jy.y);

        float tr = 0.5f * (fxx + fyy);
        float diff = 0.5f * (fxx - fyy);
        float lamMax = tr + sqrt(max(0.0f, diff * diff + fxy * fxy));
        if (lamMax > u.psfThresh * u.psfThresh) {
            // Orientation-preserving spectral clamp keeps footprint bounded without rotating eigenvectors
            float maxVar = 6.25f;
            if (lamMax > maxVar) {
                float sc = maxVar / lamMax;
                fxx *= sc; fxy *= sc; fyy *= sc;
            }
            float sxx = fxx + u.psfRecVar;
            float syy = fyy + u.psfRecVar;
            float sxy = fxy;
            float det = max(1e-6f, sxx * syy - sxy * sxy);
            float invDet = 1.0f / det;
            fp.cxx =  syy * invDet;
            fp.cxy = -sxy * invDet;
            fp.cyy =  sxx * invDet;

            int ix = clamp(int(floor(fp.gx + 0.5f)), 0, int(T) - 1);
            int iy = clamp(int(floor(fp.gy + 0.5f)), 0, int(T) - 1);
            int rx = min(3, max(1, int(ceil(2.0f * sqrt(sxx)))));
            int ry = min(3, max(1, int(ceil(2.0f * sqrt(syy)))));
            fp.x0 = max(0, ix - rx);
            fp.x1 = min(int(T) - 1, ix + rx);
            fp.y0 = max(0, iy - ry);
            fp.y1 = min(int(T) - 1, iy + ry);
            fp.useEwa = true;
        }
    }
    return true;
}

static inline float3 sampleTexFootprint(
    const device float* tb, uint T, TexFootprint fp, thread float& outWsum
) {
    if (!fp.useEwa) {
        uint x0 = uint(floor(fp.gx));
        uint y0 = uint(floor(fp.gy));
        uint x1 = min(x0 + 1, T - 1);
        uint y1 = min(y0 + 1, T - 1);
        float fx = fp.gx - float(x0);
        float fy = fp.gy - float(y0);
        uint i00 = (y0 * T + x0) * 3;
        uint i10 = (y0 * T + x1) * 3;
        uint i01 = (y1 * T + x0) * 3;
        uint i11 = (y1 * T + x1) * 3;
        float3 c00 = float3(tb[i00], tb[i00+1], tb[i00+2]);
        float3 c10 = float3(tb[i10], tb[i10+1], tb[i10+2]);
        float3 c01 = float3(tb[i01], tb[i01+1], tb[i01+2]);
        float3 c11 = float3(tb[i11], tb[i11+1], tb[i11+2]);
        outWsum = 1.0f;
        return (1.0f - fx) * (1.0f - fy) * c00 + fx * (1.0f - fy) * c10
             + (1.0f - fx) * fy * c01 + fx * fy * c11;
    }
    float3 acc = float3(0.0f);
    float wSum = 0.0f;
    for (int qy = fp.y0; qy <= fp.y1; ++qy) {
        float dy = float(qy) - fp.gy;
        for (int qx = fp.x0; qx <= fp.x1; ++qx) {
            float dx = float(qx) - fp.gx;
            float e = -0.5f * (fp.cxx * dx * dx + 2.0f * fp.cxy * dx * dy + fp.cyy * dy * dy);
            if (e < -6.0f) continue;
            float wt = exp(e);
            uint idx = (uint(qy) * T + uint(qx)) * 3;
            acc += wt * float3(tb[idx], tb[idx+1], tb[idx+2]);
            wSum += wt;
        }
    }
    outWsum = max(1e-8f, wSum);
    return acc / outWsum;
}

static inline void scatterTexFootprint(
    const device float* tb,
    device atomic<float>* gb,
    device atomic<float>* hb,
    uint T, TexFootprint fp, float wSum, float3 dTex, float3 dTexG,
    float hFactor, bool accumHess, bool needSpatialGrad,
    thread float& outDGx, thread float& outDGy
) {
    outDGx = 0.0f;
    outDGy = 0.0f;
    if (!fp.useEwa) {
        uint x0 = uint(floor(fp.gx));
        uint y0 = uint(floor(fp.gy));
        uint x1 = min(x0 + 1, T - 1);
        uint y1 = min(y0 + 1, T - 1);
        float fx = fp.gx - float(x0);
        float fy = fp.gy - float(y0);
        uint t00 = y0 * T + x0;
        uint t10 = y0 * T + x1;
        uint t01 = y1 * T + x0;
        uint t11 = y1 * T + x1;
        uint i00 = t00 * 3;
        uint i10 = t10 * 3;
        uint i01 = t01 * 3;
        uint i11 = t11 * 3;
        float w00 = (1.0f - fx) * (1.0f - fy);
        float w10 = fx * (1.0f - fy);
        float w01 = (1.0f - fx) * fy;
        float w11 = fx * fy;
        atomic_fetch_add_explicit(&gb[i00+0], dTexG.x * w00, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i00+1], dTexG.y * w00, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i00+2], dTexG.z * w00, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i10+0], dTexG.x * w10, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i10+1], dTexG.y * w10, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i10+2], dTexG.z * w10, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i01+0], dTexG.x * w01, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i01+1], dTexG.y * w01, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i01+2], dTexG.z * w01, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i11+0], dTexG.x * w11, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i11+1], dTexG.y * w11, memory_order_relaxed);
        atomic_fetch_add_explicit(&gb[i11+2], dTexG.z * w11, memory_order_relaxed);
        if (accumHess) {
            atomic_fetch_add_explicit(&hb[t00], hFactor * w00 * w00, memory_order_relaxed);
            atomic_fetch_add_explicit(&hb[t10], hFactor * w10 * w10, memory_order_relaxed);
            atomic_fetch_add_explicit(&hb[t01], hFactor * w01 * w01, memory_order_relaxed);
            atomic_fetch_add_explicit(&hb[t11], hFactor * w11 * w11, memory_order_relaxed);
        }
        if (needSpatialGrad) {
            float3 c00 = float3(tb[i00], tb[i00+1], tb[i00+2]);
            float3 c10 = float3(tb[i10], tb[i10+1], tb[i10+2]);
            float3 c01 = float3(tb[i01], tb[i01+1], tb[i01+2]);
            float3 c11 = float3(tb[i11], tb[i11+1], tb[i11+2]);
            float3 dcDx = (1.0f - fy) * (c10 - c00) + fy * (c11 - c01);
            float3 dcDy = (1.0f - fx) * (c01 - c00) + fx * (c11 - c10);
            outDGx = dot(dTexG, dcDx);
            outDGy = dot(dTexG, dcDy);
        }
        return;
    }
    float invW = 1.0f / max(1e-8f, wSum);
    float3 dcDx = float3(0.0f);
    float3 dcDy = float3(0.0f);
    for (int qy = fp.y0; qy <= fp.y1; ++qy) {
        float dy = float(qy) - fp.gy;
        for (int qx = fp.x0; qx <= fp.x1; ++qx) {
            float dx = float(qx) - fp.gx;
            float e = -0.5f * (fp.cxx * dx * dx + 2.0f * fp.cxy * dx * dy + fp.cyy * dy * dy);
            if (e < -6.0f) continue;
            float wn = exp(e) * invW;
            uint tIdx = uint(qy) * T + uint(qx);
            uint idx = tIdx * 3;
            atomic_fetch_add_explicit(&gb[idx+0], dTexG.x * wn, memory_order_relaxed);
            atomic_fetch_add_explicit(&gb[idx+1], dTexG.y * wn, memory_order_relaxed);
            atomic_fetch_add_explicit(&gb[idx+2], dTexG.z * wn, memory_order_relaxed);
            if (accumHess) {
                atomic_fetch_add_explicit(&hb[tIdx], hFactor * wn * wn, memory_order_relaxed);
            }
            if (needSpatialGrad) {
                float3 tCol = float3(tb[idx], tb[idx+1], tb[idx+2]) - dTex;
                float gxCoeff = fp.cxx * dx + fp.cxy * dy;
                float gyCoeff = fp.cxy * dx + fp.cyy * dy;
                dcDx += (wn * gxCoeff) * tCol;
                dcDy += (wn * gyCoeff) * tCol;
            }
        }
    }
    if (needSpatialGrad) {
        outDGx = dot(dTexG, dcDx);
        outDGy = dot(dTexG, dcDy);
    }
}

kernel void rasterizeForward(
    const device ProjectedSplat* proj    [[buffer(0)]],
    const device uint* sortedIds         [[buffer(1)]],
    const device uint2* tileRanges       [[buffer(2)]],
    const device float* gtDepth          [[buffer(3)]], // H*W optical-axis z (<=0 invalid)
    const device uchar* gtDepthMask      [[buffer(4)]], // H*W (1 = safe depth supervision)
    device float4* outColorAlpha         [[buffer(5)]], // rgb, alpha
    device float4* outDepthFree          [[buffer(6)]], // expected_depth, depth_num, free_alpha, final_T
    device float4* outNormal             [[buffer(7)]], // acc_nx, acc_ny, acc_nz, n_contrib
    constant CameraUniforms& u           [[buffer(8)]],
    const device ProjectedTexFrame* tfs  [[buffer(9)]],
    const device float* splatTex         [[buffer(10)]], // packed N*T*T*3 or adaptive totalTexels*3
    const device TexMeta* texMeta        [[buffer(11)]], // Pillar 3 per-splat {offset, res}
    uint2 gid [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;
    uint tileId = tgid.y * u.tilesX + tgid.x;
    uint2 range = tileRanges[tileId];

    float2 pxf = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float3 ray = float3((pxf.x - u.cx) / u.fx, (u.cy - pxf.y) / u.fy, -1.0f);
    float3 rayUnit = normalize(ray);
    float gtz = gtDepth[pix];
    bool checkFree = (gtDepthMask[pix] != 0) && (gtz > 0.0f);
    float zCut = checkFree ? (gtz - max(0.06f, 0.05f * gtz)) : -1.0f;

    float3 rgb = float3(0.0f);
    float depthNum = 0.0f;
    float freeAlpha = 0.0f;
    float tightErr = 0.0f;
    float3 normAcc = float3(0.0f);
    float T = 1.0f;
    uint contrib = 0;
    uint texStride = u.texRes * u.texRes * 3;

    for (uint k = range.x; k < range.y; ++k) {
        uint sid = sortedIds[k];
        ProjectedSplat s = proj[sid];
        float2 d = pxf - s.mean2dRad.xy;
        float3 conic = s.conicOpac.xyz;
        float power = -0.5f * (conic.x * d.x * d.x + 2.0f * conic.y * d.x * d.y + conic.z * d.y * d.y);
        if (power > 0.0f || power < -4.5f) continue;
        float alpha = min(0.99f, s.conicOpac.w * exp(power));
        if (alpha < (1.0f / 255.0f)) continue;

        float nextT = T * (1.0f - alpha);
        if (nextT < 1e-4f) break;

        float3 sCol = s.colorSign.xyz;
        if ((u.texRes > 0 || u.adaptiveTex != 0) && u.texWeight > 0.0f) {
            uint splatT = (u.adaptiveTex != 0) ? texMeta[sid].res : u.texRes;
            if (splatT > 0) {
                TexFootprint fp;
                if (computeTexFootprint(ray, rayUnit, tfs[sid], splatT, u, fp)) {
                    float wSum = 1.0f;
                    uint texOff = (u.adaptiveTex != 0) ? (texMeta[sid].offset * 3u) : (sid * texStride);
                    const device float* tb = splatTex + texOff;
                    float3 dTex = sampleTexFootprint(tb, splatT, fp, wSum);
                    sCol = clamp(sCol + (u.texWeight * fp.wTex) * dTex, float3(0.0f), float3(1.0f));
                }
            }
        }

        float w = T * alpha;
        float zCam = s.mean2dRad.w;
        rgb += w * sCol;
        depthNum += w * zCam;
        normAcc += w * s.normalPad.xyz;
        if (checkFree) {
            if (zCam < zCut) freeAlpha += w;
            tightErr += w * fabs(zCam - gtz);
        }
        T = nextT;
        contrib = (k - range.x) + 1;
    }

    float alphaSum = 1.0f - T;
    float expDepth = (alphaSum > 1e-4f) ? (depthNum / (alphaSum + 1e-6f)) : 0.0f;
    float3 outRgb = (u.photoGain.w > 0.5f) ? (u.photoGain.xyz * rgb + u.photoBias.xyz) : rgb;

    outColorAlpha[pix] = float4(outRgb, alphaSum);
    outDepthFree[pix]  = float4(expDepth, tightErr, freeAlpha, T);
    outNormal[pix]     = float4(normAcc, float(contrib));
}

// ============================================================================
// 4a. Compute per-pixel RGB L1 + 7x7 SSIM, Depth (EdgeAwareLogL1), Free-Space,
//     and Gaussian Normal losses & image-space gradients
// ============================================================================
kernel void computePixelLosses(
    const device float4* outColorAlpha [[buffer(0)]],
    const device float4* outDepthFree  [[buffer(1)]],
    const device float4* outNormal     [[buffer(2)]],
    const device float4* gtRgbEdge     [[buffer(3)]], // r, g, b, edge_weight
    const device float* gtDepth        [[buffer(4)]],
    const device uchar* gtDepthMask    [[buffer(5)]],
    const device float4* gtNormalPlan  [[buffer(6)]], // nx, ny, nz, is_planar (0 or 1)
    device float4* dRgbAndFree         [[buffer(7)]], // dL/dR, dL/dG, dL/dB, dL/dFreeAlpha
    device float4* dDepthAndAlpha      [[buffer(8)]], // dL/dExpDepth, dL/dDepthNum, dL/dAlphaSum, loss_rgb
    device float4* dNormAndAux         [[buffer(9)]], // dL/dNormAcc.xyz, loss_geom
    constant CameraUniforms& u         [[buffer(10)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;
    float invHW = 1.0f / float(u.width * u.height);

    float4 ca = outColorAlpha[pix];
    float4 df = outDepthFree[pix];
    float4 nm = outNormal[pix];
    float4 gtC = gtRgbEdge[pix];

    float3 predRgb = ca.rgb;
    float alphaSum = ca.a;
    float3 gtRgb = gtC.rgb;
    float edgeW = (u.useEdgeWeight != 0) ? gtC.a : 1.0f;

    // 1. RGB loss (V1 exact L1, or Pillar 2 smooth Charbonnier L1 for exact IRLS Gauss-Newton curvature)
    float l1Weight = (1.0f - u.ssimWeight) * invHW / 3.0f;
    float3 diff = predRgb - gtRgb;
    float rgbL1;
    float3 dRgb;
    if (u.useCharbonnier != 0u) {
        float eps = max(1e-4f, u.gnCharbEps);
        float eps2 = eps * eps;
        float sx = sqrt(diff.x * diff.x + eps2);
        float sy = sqrt(diff.y * diff.y + eps2);
        float sz = sqrt(diff.z * diff.z + eps2);
        rgbL1 = ((sx - eps) + (sy - eps) + (sz - eps)) / 3.0f;
        dRgb = l1Weight * float3(diff.x / sx, diff.y / sy, diff.z / sz);
    } else {
        rgbL1 = (fabs(diff.x) + fabs(diff.y) + fabs(diff.z)) / 3.0f;
        dRgb = l1Weight * float3(
            diff.x > 0.0f ? 1.0f : (diff.x < 0.0f ? -1.0f : 0.0f),
            diff.y > 0.0f ? 1.0f : (diff.y < 0.0f ? -1.0f : 0.0f),
            diff.z > 0.0f ? 1.0f : (diff.z < 0.0f ? -1.0f : 0.0f)
        );
    }

    // 2. Depth loss: LogL1(expDepth, gtDepth) * edgeW
    float dExpDepth = 0.0f;
    float dFree = 0.0f;
    float geomLoss = 0.0f;
    float gtz = gtDepth[pix];
    bool hasDepth = (gtDepthMask[pix] != 0) && (gtz > 0.0f);

    if (hasDepth && u.depthLambda > 0.0f && alphaSum > 0.05f) {
        float ez = df.x;
        float dz = ez - gtz;
        float absDz = fabs(dz);
        float w = u.depthLambda * edgeW * invHW;
        geomLoss += w * log(1.0f + absDz);
        float sgn = dz > 0.0f ? 1.0f : (dz < 0.0f ? -1.0f : 0.0f);
        dExpDepth += w * sgn / (1.0f + absDz);
    }

    // 3. Free-space floater suppression + per-splat surface-tightness concentration loss
    if (hasDepth && u.freeLambda > 0.0f) {
        float w = u.freeLambda * invHW;
        geomLoss += w * df.z;
        dFree = w;
    }
    if (hasDepth && u.tightLambda > 0.0f) {
        float w = u.tightLambda * edgeW * invHW;
        geomLoss += w * df.y; // df.y stores sum w_i |z_i - z_gt|
    }

    // 4. Rendered Gaussian normal loss on planar non-edge pixels (edge-aware + interior-gated)
    float3 dNormAcc = float3(0.0f);
    float4 gn = gtNormalPlan[pix];
    if (u.normalLambda > 0.0f && gn.w > 0.5f && alphaSum > 0.25f && edgeW >= u.normalEdgeMin) {
        float3 acc = nm.xyz;
        float len = length(acc);
        if (len > 1e-4f) {
            float3 nHat = acc / len;
            float3 nGt = gn.xyz;
            float cosSim = dot(nHat, nGt);
            float3 ndiff = nHat - nGt;
            float w = u.normalLambda * edgeW * invHW;
            geomLoss += w * ((1.0f - cosSim) + 0.5f * (fabs(ndiff.x) + fabs(ndiff.y) + fabs(ndiff.z)));
            float3 dNHat = w * (-nGt + 0.5f * float3(
                ndiff.x > 0.0f ? 1.0f : (ndiff.x < 0.0f ? -1.0f : 0.0f),
                ndiff.y > 0.0f ? 1.0f : (ndiff.y < 0.0f ? -1.0f : 0.0f),
                ndiff.z > 0.0f ? 1.0f : (ndiff.z < 0.0f ? -1.0f : 0.0f)
            ));
            // d(acc / ||acc||) projection onto tangent plane
            dNormAcc = (dNHat - nHat * dot(dNHat, nHat)) / len;
        }
    }

    dRgbAndFree[pix]    = float4(dRgb, dFree);
    dDepthAndAlpha[pix] = float4(dExpDepth, 0.0f, 0.0f, (1.0f - u.ssimWeight) * rgbL1 * invHW);
    dNormAndAux[pix]    = float4(dNormAcc, geomLoss);
}

// ============================================================================
// 4b. Exact differentiable 5x5 box SSIM gradient pass + surface-depth normal loss
// ============================================================================
// Step 4b-1: compute local 5x5 window moments (mu_x, mu_y, var_x, var_y, cov_xy)
// and per-window derivatives dL/d(mu_x), dL/d(var_x), dL/d(cov_xy)
kernel void ssimWindowStats(
    const device float4* outColorAlpha [[buffer(0)]],
    const device float4* gtRgbEdge     [[buffer(1)]],
    device float4* winA                [[buffer(2)]],
    device float* ssimLossOut          [[buffer(3)]],
    constant CameraUniforms& u         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;
    if (u.ssimWeight <= 0.0f) {
        ssimLossOut[pix] = 0.0f;
        return;
    }

    const int R = 2; // 5x5 window -> 25 pixels
    const float invN = 1.0f / 25.0f;
    const float C1 = 0.01f * 0.01f;
    const float C2 = 0.03f * 0.03f;
    float invHW = 1.0f / float(u.width * u.height);

    float3 sumX = float3(0.0f), sumY = float3(0.0f);
    for (int dy = -R; dy <= R; ++dy) {
        int yy = clamp(int(gid.y) + dy, 0, int(u.height) - 1);
        for (int dx = -R; dx <= R; ++dx) {
            int xx = clamp(int(gid.x) + dx, 0, int(u.width) - 1);
            uint q = uint(yy) * u.width + uint(xx);
            sumX += outColorAlpha[q].rgb;
            sumY += gtRgbEdge[q].rgb;
        }
    }
    float3 muX = sumX * invN;
    float3 muY = sumY * invN;

    float3 varX = float3(0.0f), varY = float3(0.0f), covXY = float3(0.0f);
    for (int dy = -R; dy <= R; ++dy) {
        int yy = clamp(int(gid.y) + dy, 0, int(u.height) - 1);
        for (int dx = -R; dx <= R; ++dx) {
            int xx = clamp(int(gid.x) + dx, 0, int(u.width) - 1);
            uint q = uint(yy) * u.width + uint(xx);
            float3 dxv = outColorAlpha[q].rgb - muX;
            float3 dyv = gtRgbEdge[q].rgb - muY;
            varX  += dxv * dxv;
            varY  += dyv * dyv;
            covXY += dxv * dyv;
        }
    }
    varX  *= invN;
    varY  *= invN;
    covXY *= invN;

    float3 num1 = 2.0f * muX * muY + C1;
    float3 num2 = 2.0f * covXY + C2;
    float3 den1 = muX * muX + muY * muY + C1;
    float3 den2 = varX + varY + C2;

    float3 ssim = (num1 * num2) / (den1 * den2);
    float w = u.ssimWeight * invHW / 3.0f;
    ssimLossOut[pix] = w * ((1.0f - ssim.x) + (1.0f - ssim.y) + (1.0f - ssim.z));

    float3 dSsim_dMuX = ((2.0f * muY * den1 - 2.0f * muX * num1) / (den1 * den1)) * (num2 / den2);
    float3 dSsim_dVarX = -(num1 * num2) / (den1 * den2 * den2);
    float3 dSsim_dCov = (2.0f * num1) / (den1 * den2);

    float3 aMu  = -w * dSsim_dMuX * invN;
    float3 aVar = -w * dSsim_dVarX * (2.0f * invN);
    float3 aCov = -w * dSsim_dCov * invN;

    float3 c0 = aMu - aVar * muX - aCov * muY;
    winA[3 * pix + 0] = float4(c0, 0.0f);
    winA[3 * pix + 1] = float4(aVar, 0.0f);
    winA[3 * pix + 2] = float4(aCov, 0.0f);
}

kernel void ssimGatherGrads(
    const device float4* outColorAlpha [[buffer(0)]],
    const device float4* gtRgbEdge     [[buffer(1)]],
    const device float4* winA          [[buffer(2)]],
    device float4* dRgbAndFree         [[buffer(3)]],
    constant CameraUniforms& u         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    if (u.ssimWeight <= 0.0f) return;
    uint pix = gid.y * u.width + gid.x;
    float3 x = outColorAlpha[pix].rgb;
    float3 y = gtRgbEdge[pix].rgb;

    // Exact transpose of clamp-padded 5x5 window:
    // Pixel (px, py) appears in window (wx, wy) with multiplicity m(wx, wy, px, py).
    // For interior pixels, simply sum over all (wx, wy) in [px-2..px+2] x [py-2..py+2].
    // For boundary pixels, handle exact clamp multiplicity!
    const int R = 2;
    int px = int(gid.x), py = int(gid.y);
    int W = int(u.width), H = int(u.height);
    float3 acc = float3(0.0f);

    int wy0 = max(0, py - R), wy1 = min(H - 1, py + R);
    int wx0 = max(0, px - R), wx1 = min(W - 1, px + R);
    for (int wy = wy0; wy <= wy1; ++wy) {
        int multY = 1;
        if (py == 0) multY = max(0, R - wy) + 1;
        else if (py == H - 1) multY = max(0, wy + R - (H - 1)) + 1;
        for (int wx = wx0; wx <= wx1; ++wx) {
            int multX = 1;
            if (px == 0) multX = max(0, R - wx) + 1;
            else if (px == W - 1) multX = max(0, wx + R - (W - 1)) + 1;
            float mult = float(multX * multY);
            uint q = uint(wy) * u.width + uint(wx);
            float3 c0   = winA[3 * q + 0].xyz;
            float3 aVar = winA[3 * q + 1].xyz;
            float3 aCov = winA[3 * q + 2].xyz;
            acc += mult * (c0 + aVar * x + aCov * y);
        }
    }
    float4 prev = dRgbAndFree[pix];
    dRgbAndFree[pix] = float4(prev.xyz + acc, prev.w);
}

// ============================================================================
// 4c. Depth-derived surface normal loss (AGS-Mesh / 2DGS style) -> adds into dExpDepth
//     and finalizes (dDepthNum, dAlphaSum) from dExpDepth
// ============================================================================
kernel void surfNormalAndDepthChain(
    const device float4* outColorAlpha [[buffer(0)]],
    const device float4* outDepthFree  [[buffer(1)]],
    const device float4* gtNormalPlan  [[buffer(2)]],
    const device float4* gtRgbEdge     [[buffer(3)]],
    device float4* surfGradTmp         [[buffer(4)]], // stores dL_surf/d(zL, zR, zU, zD) per pixel
    device float* surfLossOut          [[buffer(5)]],
    constant CameraUniforms& u         [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;
    surfGradTmp[pix] = float4(0.0f);
    surfLossOut[pix] = 0.0f;

    if (u.surfNormalLambda <= 0.0f) return;
    if (gid.x < 1 || gid.x + 1 >= u.width || gid.y < 1 || gid.y + 1 >= u.height) return;

    float4 gn = gtNormalPlan[pix];
    if (gn.w < 0.5f) return;

    uint pL = pix - 1, pR = pix + 1, pU = pix - u.width, pD = pix + u.width;
    if (outColorAlpha[pL].a < 0.35f || outColorAlpha[pR].a < 0.35f ||
        outColorAlpha[pU].a < 0.35f || outColorAlpha[pD].a < 0.35f) return;

    float zL = outDepthFree[pL].x;
    float zR = outDepthFree[pR].x;
    float zU = outDepthFree[pU].x;
    float zD = outDepthFree[pD].x;
    if (zL <= 0.1f || zR <= 0.1f || zU <= 0.1f || zD <= 0.1f) return;

    float x = float(gid.x) + 0.5f;
    float y = float(gid.y) + 0.5f;
    float3 rL = float3((x - 1.0f - u.cx) / u.fx, (u.cy - y) / u.fy, -1.0f);
    float3 rR = float3((x + 1.0f - u.cx) / u.fx, (u.cy - y) / u.fy, -1.0f);
    float3 rU = float3((x - u.cx) / u.fx, (u.cy - (y - 1.0f)) / u.fy, -1.0f);
    float3 rD = float3((x - u.cx) / u.fx, (u.cy - (y + 1.0f)) / u.fy, -1.0f);

    float3 du = rR * zR - rL * zL;
    float3 dv = rD * zD - rU * zU;
    float3 nRaw = cross(dv, du);
    float nLen = length(nRaw);
    if (nLen < 1e-6f) return;

    float3 nHat = nRaw / nLen;
    float3 nGt = gn.xyz;
    float edgeW = (u.useEdgeWeight != 0) ? gtRgbEdge[pix].a : 1.0f;
    if (edgeW < u.normalEdgeMin) return;
    float w = u.surfNormalLambda * edgeW / float(u.width * u.height);
    surfLossOut[pix] = w * (1.0f - dot(nHat, nGt));

    float3 dNHat = -w * nGt;
    float3 dNRaw = (dNHat - nHat * dot(dNHat, nHat)) / nLen;
    // nRaw = dv x du => d/d(dv) = du x dNRaw, d/d(du) = dNRaw x dv
    float3 dDv = cross(du, dNRaw);
    float3 dDu = cross(dNRaw, dv);

    float dzR =  dot(dDu, rR);
    float dzL = -dot(dDu, rL);
    float dzD =  dot(dDv, rD);
    float dzU = -dot(dDv, rU);
    surfGradTmp[pix] = float4(dzL, dzR, dzU, dzD);
}

kernel void finalizeDepthGrads(
    const device float4* outColorAlpha [[buffer(0)]],
    const device float4* outDepthFree  [[buffer(1)]],
    const device float4* surfGradTmp   [[buffer(2)]],
    device float4* dDepthAndAlpha      [[buffer(3)]],
    constant CameraUniforms& u         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;

    float dExpDepth = dDepthAndAlpha[pix].x;
    if (u.surfNormalLambda > 0.0f) {
        if (gid.x + 1 < u.width)  dExpDepth += surfGradTmp[pix + 1].x;          // we were left neighbor of pix+1
        if (gid.x >= 1)           dExpDepth += surfGradTmp[pix - 1].y;          // we were right neighbor of pix-1
        if (gid.y + 1 < u.height) dExpDepth += surfGradTmp[pix + u.width].z;    // we were up neighbor of pix+W
        if (gid.y >= 1)           dExpDepth += surfGradTmp[pix - u.width].w;    // we were down neighbor of pix-W
    }

    float alphaSum = outColorAlpha[pix].a;
    float ez = outDepthFree[pix].x;
    float dDepthNum = 0.0f;
    float dAlphaSum = 0.0f;
    if (alphaSum > 1e-4f) {
        float denom = alphaSum + 1e-6f;
        dDepthNum = dExpDepth / denom;
        dAlphaSum = -dExpDepth * ez / denom;
    }
    dDepthAndAlpha[pix].x = dExpDepth;
    dDepthAndAlpha[pix].y = dDepthNum;
    dDepthAndAlpha[pix].z = dAlphaSum;
}

// ============================================================================
// 5. Backward tiled rasterization (exact reverse-order alpha compositing)
// ============================================================================
kernel void rasterizeBackward(
    const device ProjectedSplat* proj    [[buffer(0)]],
    const device uint* sortedIds         [[buffer(1)]],
    const device uint2* tileRanges       [[buffer(2)]],
    const device float* gtDepth          [[buffer(3)]],
    const device uchar* gtDepthMask      [[buffer(4)]],
    const device float4* outDepthFree    [[buffer(5)]],
    const device float4* outNormal       [[buffer(6)]],
    const device float4* dRgbAndFree     [[buffer(7)]],
    const device float4* dDepthAndAlpha  [[buffer(8)]],
    const device float4* dNormAndAux     [[buffer(9)]],
    device SplatGrad2D* grads2d          [[buffer(10)]],
    constant CameraUniforms& u           [[buffer(11)]],
    const device ProjectedTexFrame* tfs  [[buffer(12)]],
    const device float* splatTex         [[buffer(13)]],
    device atomic<float>* gSplatTex      [[buffer(14)]],
    const device float4* gtRgbEdge       [[buffer(15)]],
    const device float4* outColorAlpha   [[buffer(16)]],
    device ViewGradBuf* viewGrad         [[buffer(17)]],
    device atomic<float>* hSplatTex      [[buffer(18)]],
    const device TexMeta* texMeta        [[buffer(19)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    bool inBounds = (gid.x < u.width && gid.y < u.height);
    uint pix = inBounds ? (gid.y * u.width + gid.x) : 0u;

    float3 locPhotoA = float3(0.0f);
    float3 locPhotoB = float3(0.0f);
    float3 locOmega  = float3(0.0f);
    float3 locTrans  = float3(0.0f);

    float3 gRgbObs = inBounds ? dRgbAndFree[pix].rgb : float3(0.0f);
    bool photoOn = (u.photoGain.w > 0.5f);
    if (inBounds && photoOn) {
        float3 obsRgb = outColorAlpha[pix].rgb;
        locPhotoA = gRgbObs * (obsRgb - u.photoBias.xyz);
        locPhotoB = gRgbObs;
    }

    uint tileId = tgid.y * u.tilesX + tgid.x;
    uint2 range = inBounds ? tileRanges[tileId] : uint2(0u, 0u);
    uint contrib = inBounds ? uint(outNormal[pix].w) : 0u;

    if (inBounds && contrib > 0 && range.x < range.y) {
    float2 pxf = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float3 ray = float3((pxf.x - u.cx) / u.fx, (u.cy - pxf.y) / u.fy, -1.0f);
    float3 rayUnit = normalize(ray);
    float gtz = gtDepth[pix];
    bool checkFree = (gtDepthMask[pix] != 0) && (gtz > 0.0f);
    float zCut = checkFree ? (gtz - max(0.06f, 0.05f * gtz)) : -1.0f;

    float T_final = outDepthFree[pix].w;
    float T = T_final;

    float3 gRgb  = photoOn ? (gRgbObs * u.photoGain.xyz) : gRgbObs;
    float  gFree = dRgbAndFree[pix].w;
    float  gDNum = dDepthAndAlpha[pix].y;
    float  gASum = dDepthAndAlpha[pix].z;
    float3 gNorm = dNormAndAux[pix].xyz;
    float  edgeW = (u.useEdgeWeight != 0) ? gtRgbEdge[pix].a : 1.0f;
    float  gTight = (checkFree && u.tightLambda > 0.0f) ? (u.tightLambda * edgeW / float(u.width * u.height)) : 0.0f;

    // Pillar 2C: exact pixel-level IRLS Gauss-Newton curvature kappa_p (in same 1/(3*HW) units as gRgb)
    bool gnActive = (u.photoBias.w > 0.5f);
    float kappaPix = 0.0f;
    if (gnActive) {
        float3 diff = outColorAlpha[pix].rgb - gtRgbEdge[pix].rgb;
        float r2Mean = (diff.x * diff.x + diff.y * diff.y + diff.z * diff.z) / 3.0f;
        float eps = max(1e-4f, u.gnCharbEps);
        float invHW3 = 1.0f / (3.0f * float(u.width * u.height));
        float gainMean = photoOn ? ((u.photoGain.x + u.photoGain.y + u.photoGain.z) / 3.0f) : 1.0f;
        kappaPix = invHW3 * gainMean * gainMean * ((1.0f - u.ssimWeight) / sqrt(r2Mean + eps * eps) + 2.0f * u.ssimWeight);
    }
    bool poseOn = (u.poseOptActive != 0);

    float3 accumRgb   = float3(0.0f);
    float  accumDNum  = 0.0f;
    float  accumFree  = 0.0f;
    float  accumTight = 0.0f;
    float3 accumNorm  = float3(0.0f);
    uint texStride = u.texRes * u.texRes * 3;
    uint hessStride = u.texRes * u.texRes;

    uint endK = min(range.y, range.x + contrib);
    for (int k = int(endK) - 1; k >= int(range.x); --k) {
        uint sid = sortedIds[k];
        ProjectedSplat s = proj[sid];
        float2 d = pxf - s.mean2dRad.xy;
        float3 conic = s.conicOpac.xyz;
        float power = -0.5f * (conic.x * d.x * d.x + 2.0f * conic.y * d.x * d.y + conic.z * d.y * d.y);
        if (power > 0.0f || power < -4.5f) continue;
        float G = exp(power);
        float rawAlpha = s.conicOpac.w * G;
        float alpha = min(0.99f, rawAlpha);
        if (alpha < (1.0f / 255.0f)) continue;

        float oneMinusA = max(1e-6f, 1.0f - alpha);
        T = T / oneMinusA; // T_i before this splat
        float w = T * alpha;

        float zCam = s.mean2dRad.w;
        float3 sCol = s.colorSign.xyz;
        float3 dColBase = w * gRgb;

        if ((u.texRes > 0 || u.adaptiveTex != 0) && u.texWeight > 0.0f) {
            uint splatT = (u.adaptiveTex != 0) ? texMeta[sid].res : u.texRes;
            if (splatT > 0) {
                TexFootprint fp;
                ProjectedTexFrame tf = tfs[sid];
                if (computeTexFootprint(ray, rayUnit, tf, splatT, u, fp)) {
                    uint hOff = (u.adaptiveTex != 0) ? texMeta[sid].offset : (sid * hessStride);
                    uint baseOff = hOff * 3u;
                    const device float* tb = splatTex + baseOff;
                    float wSum = 1.0f;
                    float3 dTex = sampleTexFootprint(tb, splatT, fp, wSum);
                    float effW = u.texWeight * fp.wTex;
                    float3 rawC = sCol + effW * dTex;
                    sCol = clamp(rawC, float3(0.0f), float3(1.0f));
                    float3 maskC = float3(
                        (rawC.x > 0.0f && rawC.x < 1.0f) ? 1.0f : 0.0f,
                        (rawC.y > 0.0f && rawC.y < 1.0f) ? 1.0f : 0.0f,
                        (rawC.z > 0.0f && rawC.z < 1.0f) ? 1.0f : 0.0f
                    );
                    dColBase *= maskC;
                    float3 dTexG = dColBase * effW;
                    float maskMean = (maskC.x + maskC.y + maskC.z) / 3.0f;
                    float hFactor = gnActive ? (kappaPix * (w * effW) * (w * effW) * maskMean) : 0.0f;
                    float dGx = 0.0f, dGy = 0.0f;
                    scatterTexFootprint(
                        tb, gSplatTex + baseOff, hSplatTex + hOff,
                        splatT, fp, wSum, dTex, dTexG, hFactor, gnActive, poseOn, dGx, dGy
                    );
                    if (poseOn) {
                        float scaleR = 0.5f * float(splatT - 1);
                        float dXi  = (fp.xi  > -1.0f && fp.xi  < 1.0f) ? (dGx * scaleR) : 0.0f;
                        float dEta = (fp.eta > -1.0f && fp.eta < 1.0f) ? (dGy * scaleR) : 0.0f;
                        if (dXi != 0.0f || dEta != 0.0f) {
                            float invDen = 1.0f / fp.denom;
                            float ru = dot(ray, tf.uCam.xyz) * invDen;
                            float rv = dot(ray, tf.vCam.xyz) * invDen;
                            float3 nCrossR = cross(tf.nCam.xyz, ray);
                            locTrans += dXi  * (ru * tf.nCam.xyz - tf.uCam.xyz)
                                      + dEta * (rv * tf.nCam.xyz - tf.vCam.xyz);
                            locOmega += (dXi  * fp.tHit) * (cross(tf.uCam.xyz, ray) - ru * nCrossR)
                                      + (dEta * fp.tHit) * (cross(tf.vCam.xyz, ray) - rv * nCrossR);
                        }
                        if (fp.cosInc > 0.12f && fp.cosInc < 0.30f) {
                            float st = (fp.cosInc - 0.12f) / 0.18f;
                            float dwDc = (6.0f * st * (1.0f - st)) / 0.18f;
                            float dWTex = dot(dColBase, u.texWeight * dTex);
                            float sgnD = fp.rawDot >= 0.0f ? 1.0f : -1.0f;
                            locOmega += (dWTex * dwDc * sgnD) * cross(tf.nCam.xyz, rayUnit);
                        }
                    }
                }
            }
        }

        float3 sNorm = s.normalPad.xyz;
        float fFree = (checkFree && zCam < zCut) ? 1.0f : 0.0f;
        float eTight = checkFree ? fabs(zCam - gtz) : 0.0f;
        float sTight = (checkFree && zCam > gtz) ? 1.0f : ((checkFree && zCam < gtz) ? -1.0f : 0.0f);

        // Per-splat attribute gradients
        float3 dCol = dColBase;
        float  dZ   = w * (gDNum + gTight * sTight);
        float3 dN   = w * gNorm;

        // dL / d(alpha_i)
        float dAlpha = 0.0f;
        dAlpha += dot(gRgb,  T * (sCol   - accumRgb));
        dAlpha += gDNum *    (T * (zCam   - accumDNum));
        dAlpha += gFree *    (T * (fFree  - accumFree));
        dAlpha += gTight *   (T * (eTight - accumTight));
        dAlpha += dot(gNorm, T * (sNorm  - accumNorm));
        dAlpha += gASum *    (T_final / oneMinusA);

        // Update reverse-order accumulators (weighted sum AFTER splat i, divided by T_{i+1})
        accumRgb   = alpha * sCol   + (1.0f - alpha) * accumRgb;
        accumDNum  = alpha * zCam   + (1.0f - alpha) * accumDNum;
        accumFree  = alpha * fFree  + (1.0f - alpha) * accumFree;
        accumTight = alpha * eTight + (1.0f - alpha) * accumTight;
        accumNorm  = alpha * sNorm  + (1.0f - alpha) * accumNorm;

        // Chain dAlpha through clamp(rawAlpha, 0.99)
        float dRawAlpha = (rawAlpha < 0.99f) ? dAlpha : 0.0f;
        float dOp = dRawAlpha * G;
        float dPower = dRawAlpha * rawAlpha; // since d(o*exp(p))/dp = o*exp(p)

        // power = -0.5 * (cx*dx^2 + 2*cy*dx*dy + cz*dy^2), d = pxf - mean2d
        float dDx = -dPower * (conic.x * d.x + conic.y * d.y);
        float dDy = -dPower * (conic.y * d.x + conic.z * d.y);
        float2 dMean = float2(-dDx, -dDy);
        float3 dConic = float3(-0.5f * dPower * d.x * d.x,
                               -1.0f * dPower * d.x * d.y,
                               -0.5f * dPower * d.y * d.y);

        device SplatGrad2D& g = grads2d[sid];
        atomic_fetch_add_explicit(&g.dMeanX,   dMean.x,  memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dMeanY,   dMean.y,  memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dConicX,  dConic.x, memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dConicY,  dConic.y, memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dConicZ,  dConic.z, memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dZCam,    dZ,       memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dColorR,  dCol.x,   memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dColorG,  dCol.y,   memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dColorB,  dCol.z,   memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dOpacity, dOp,      memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dNormalX, dN.x,     memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dNormalY, dN.y,     memory_order_relaxed);
        atomic_fetch_add_explicit(&g.dNormalZ, dN.z,     memory_order_relaxed);
        atomic_fetch_add_explicit(&g.hitPixels, 1u,      memory_order_relaxed);
    }
    } // end if (inBounds && contrib > 0 && range.x < range.y)

    // SIMD-group reduction for Pillar 2A (pose) and Pillar 2B (affine photometry)
    if (u.poseOptActive != 0) {
        float sOx = simd_sum(locOmega.x);
        float sOy = simd_sum(locOmega.y);
        float sOz = simd_sum(locOmega.z);
        float sTx = simd_sum(locTrans.x);
        float sTy = simd_sum(locTrans.y);
        float sTz = simd_sum(locTrans.z);
        if (simd_is_first()) {
            atomic_fetch_add_explicit(&viewGrad->dOmegaX, sOx, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dOmegaY, sOy, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dOmegaZ, sOz, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransX, sTx, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransY, sTy, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransZ, sTz, memory_order_relaxed);
        }
    }
    if (photoOn) {
        float sAR = simd_sum(locPhotoA.x);
        float sAG = simd_sum(locPhotoA.y);
        float sAB = simd_sum(locPhotoA.z);
        float sBR = simd_sum(locPhotoB.x);
        float sBG = simd_sum(locPhotoB.y);
        float sBB = simd_sum(locPhotoB.z);
        if (simd_is_first()) {
            atomic_fetch_add_explicit(&viewGrad->dPhotoAR, sAR, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dPhotoAG, sAG, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dPhotoAB, sAB, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dPhotoBR, sBR, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dPhotoBG, sBG, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dPhotoBB, sBB, memory_order_relaxed);
        }
    }
}

// ============================================================================
// 6. Backward projection per Gaussian -> exact 3D parameter gradients
//    + scale flatness & anti-bloat regularization
// ============================================================================
kernel void projectBackward(
    const device packed_float3* positions [[buffer(0)]],
    const device packed_float3* logScales [[buffer(1)]],
    const device float4* rotations        [[buffer(2)]],
    const device float* opacLogits        [[buffer(3)]],
    const device float* shCoeffs          [[buffer(4)]],
    const device ProjectedSplat* proj     [[buffer(5)]],
    const device SplatGrad2D* grads2d     [[buffer(6)]],
    device packed_float3* gPositions      [[buffer(7)]],
    device packed_float3* gLogScales      [[buffer(8)]],
    device float4* gRotations             [[buffer(9)]],
    device float* gOpacLogits             [[buffer(10)]],
    device float* gShCoeffs               [[buffer(11)]],
    device float* grad2dAccum             [[buffer(12)]], // densification stat
    device uint* grad2dCount              [[buffer(13)]],
    constant CameraUniforms& u            [[buffer(14)]],
    device ViewGradBuf* viewGrad          [[buffer(15)]],
    uint idx [[thread_position_in_grid]]
) {
    bool validThread = (idx < u.numSplats);
    float3 locPoseOmega = float3(0.0f);
    float3 locPoseTrans = float3(0.0f);
    if (validThread) {

    // Clear outputs
    gPositions[idx] = packed_float3(0.0f);
    gLogScales[idx] = packed_float3(0.0f);
    gRotations[idx] = float4(0.0f);
    gOpacLogits[idx] = 0.0f;
    device float* gSh = gShCoeffs + idx * (SH_COEFFS * 3);
    for (uint k = 0; k < SH_COEFFS * 3; ++k) gSh[k] = 0.0f;

    float3 rawLs = float3(logScales[idx]);
    float3 ls = clamp(rawLs, float3(-12.0f), float3(2.0f));
    float3 sc = exp(ls);
    float invN = 1.0f / float(max(1u, u.numSplats));

    // Scale flatness & anti-bloat regularization (independent of visibility, matching DN-Splatter)
    float3 regLogScaleGrad = float3(0.0f);
    if (u.scaleFlatLambda > 0.0f) {
        int minA = 0;
        if (sc.y < sc.x && sc.y <= sc.z) minA = 1;
        else if (sc.z < sc.x && sc.z < sc.y) minA = 2;
        if (minA == 0 && rawLs.x > -12.0f && rawLs.x < 2.0f) regLogScaleGrad.x += u.scaleFlatLambda * invN * sc.x;
        if (minA == 1 && rawLs.y > -12.0f && rawLs.y < 2.0f) regLogScaleGrad.y += u.scaleFlatLambda * invN * sc.y;
        if (minA == 2 && rawLs.z > -12.0f && rawLs.z < 2.0f) regLogScaleGrad.z += u.scaleFlatLambda * invN * sc.z;
    }
    if (u.scaleMaxLambda > 0.0f) {
        float th = u.scaleMaxThresh;
        if (sc.x > th && rawLs.x > -12.0f && rawLs.x < 2.0f) regLogScaleGrad.x += 2.0f * u.scaleMaxLambda * invN * (sc.x - th) * sc.x;
        if (sc.y > th && rawLs.y > -12.0f && rawLs.y < 2.0f) regLogScaleGrad.y += 2.0f * u.scaleMaxLambda * invN * (sc.y - th) * sc.y;
        if (sc.z > th && rawLs.z > -12.0f && rawLs.z < 2.0f) regLogScaleGrad.z += 2.0f * u.scaleMaxLambda * invN * (sc.z - th) * sc.z;
    }

    // Stage-1 binary opacity entropy regularizer: L_bin = (4 * lam / N) * sum o * (1 - o)
    // Exact derivative w.r.t. logit: dL/d(logit) = (4 * lam / N) * o * (1 - o) * (1 - 2*o)
    float regOpacGrad = 0.0f;
    if (u.opacBinLambda > 0.0f) {
        float o0 = sigmoidf(opacLogits[idx]);
        regOpacGrad = (4.0f * u.opacBinLambda * invN) * o0 * (1.0f - o0) * (1.0f - 2.0f * o0);
    }

    ProjectedSplat p = proj[idx];
    const device SplatGrad2D& g2 = grads2d[idx];
    uint hits = (p.meta.z != 0) ? atomic_load_explicit(&g2.hitPixels, memory_order_relaxed) : 0u;
    if (p.meta.z == 0 || hits == 0) {
        gLogScales[idx] = packed_float3(regLogScaleGrad);
        gOpacLogits[idx] = regOpacGrad;
    } else {

    float2 dMean = float2(
        atomic_load_explicit(&g2.dMeanX, memory_order_relaxed),
        atomic_load_explicit(&g2.dMeanY, memory_order_relaxed)
    );
    float3 dConic = float3(
        atomic_load_explicit(&g2.dConicX, memory_order_relaxed),
        atomic_load_explicit(&g2.dConicY, memory_order_relaxed),
        atomic_load_explicit(&g2.dConicZ, memory_order_relaxed)
    );
    float dZCam = atomic_load_explicit(&g2.dZCam, memory_order_relaxed);
    float3 dCol = float3(
        atomic_load_explicit(&g2.dColorR, memory_order_relaxed),
        atomic_load_explicit(&g2.dColorG, memory_order_relaxed),
        atomic_load_explicit(&g2.dColorB, memory_order_relaxed)
    );
    float dOp = atomic_load_explicit(&g2.dOpacity, memory_order_relaxed);
    float3 dNormCam = float3(
        atomic_load_explicit(&g2.dNormalX, memory_order_relaxed),
        atomic_load_explicit(&g2.dNormalY, memory_order_relaxed),
        atomic_load_explicit(&g2.dNormalZ, memory_order_relaxed)
    );

    // Track exact NDC screen-space gradient magnitude: dL/d(x_ndc) = (W/2) * dL/d(u_px)
    float2 dNdc = float2(dMean.x * (0.5f * float(u.width)), dMean.y * (0.5f * float(u.height)));
    grad2dAccum[idx] += length(dNdc);
    grad2dCount[idx] += 1;

    // 1. Opacity logit gradient (+ binary opacity concentration regularizer)
    float op = p.conicOpac.w;
    gOpacLogits[idx] = dOp * op * (1.0f - op) + regOpacGrad;

    // 2. Recompute geometry
    float3 pos = float3(positions[idx]);
    float4 camPos4 = u.view * float4(pos, 1.0f);
    float3 camPos = camPos4.xyz;
    float z = -camPos.z;
    float3x3 W = float3x3(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    float3x3 WT = transpose(W);

    float4 qRaw = rotations[idx];
    float qLen = max(1e-7f, length(qRaw));
    float4 q = qRaw / qLen;
    float3x3 R = quatToMat(q);
    float3x3 M = float3x3(R[0] * sc.x, R[1] * sc.y, R[2] * sc.z);

    // 3. SH coefficients gradient (clamp rgb >= 0)
    float3 dirW = normalize(WT * camPos);
    float b[16];
    shBasis(dirW, b);
    uint nBasis = (u.shDegree + 1) * (u.shDegree + 1);
    const device float* sh = shCoeffs + idx * (SH_COEFFS * 3);
    float3 rawRgb = float3(0.5f);
    for (uint k = 0; k < nBasis; ++k) {
        rawRgb += b[k] * float3(sh[3 * k], sh[3 * k + 1], sh[3 * k + 2]);
    }
    float3 dRawRgb = float3(
        rawRgb.x > 0.0f ? dCol.x : 0.0f,
        rawRgb.y > 0.0f ? dCol.y : 0.0f,
        rawRgb.z > 0.0f ? dCol.z : 0.0f
    );
    for (uint k = 0; k < nBasis; ++k) {
        gSh[3 * k + 0] = dRawRgb.x * b[k];
        gSh[3 * k + 1] = dRawRgb.y * b[k];
        gSh[3 * k + 2] = dRawRgb.z * b[k];
    }

    // 4. Conic -> Cov2D gradient: G_Sigma = -C * G_C * C
    float cx = p.conicOpac.x, cy = p.conicOpac.y, cz = p.conicOpac.z;
    float gcx = dConic.x, gcy = 0.5f * dConic.y, gcz = dConic.z;
    // tmp = C * G_C
    float t00 = cx * gcx + cy * gcy;
    float t01 = cx * gcy + cy * gcz;
    float t10 = cy * gcx + cz * gcy;
    float t11 = cy * gcy + cz * gcz;
    // G_Sigma = -tmp * C
    float gs00 = -(t00 * cx + t01 * cy);
    float gs01 = -(t00 * cy + t01 * cz);
    float gs11 = -(t10 * cy + t11 * cz);
    float gCovA = gs00;
    float gCovB = 2.0f * gs01;
    float gCovD = gs11;

    // 5. Cov2D = A * A^T + 0.3 I where A = T * M (exact frustum-aware clamp for off-center crops)
    float xMin = (0.0f - u.cx) / max(1.0f, u.fx);
    float xMax = (float(u.width) - u.cx) / max(1.0f, u.fx);
    float padX = 0.15f * (xMax - xMin);
    float yMin = (u.cy - float(u.height)) / max(1.0f, u.fy);
    float yMax = u.cy / max(1.0f, u.fy);
    float padY = 0.15f * (yMax - yMin);
    float rx = camPos.x / z;
    float ry = camPos.y / z;
    bool clampX = (rx < (xMin - padX) || rx > (xMax + padX));
    bool clampY = (ry < (yMin - padY) || ry > (yMax + padY));
    float tx = clamp(rx, xMin - padX, xMax + padX) * z;
    float ty = clamp(ry, yMin - padY, yMax + padY) * z;

    float3 j0 = float3(u.fx / z, 0.0f, u.fx * tx / (z * z));
    float3 j1 = float3(0.0f, -u.fy / z, -u.fy * ty / (z * z));
    float3 t0 = WT * j0;
    float3 t1 = WT * j1;

    float3 a0 = float3(dot(t0, M[0]), dot(t0, M[1]), dot(t0, M[2]));
    float3 a1 = float3(dot(t1, M[0]), dot(t1, M[1]), dot(t1, M[2]));

    float3 dA0 = 2.0f * gCovA * a0 + gCovB * a1;
    float3 dA1 = gCovB * a0 + 2.0f * gCovD * a1;

    // dT = dA * M^T
    float3 dT0 = M[0] * dA0.x + M[1] * dA0.y + M[2] * dA0.z;
    float3 dT1 = M[0] * dA1.x + M[1] * dA1.y + M[2] * dA1.z;
    float3 dJ0 = W * dT0;
    float3 dJ1 = W * dT1;

    // dM = T^T * dA  (column k of dM is t0 * dA0[k] + t1 * dA1[k])
    float3 dM0 = t0 * dA0.x + t1 * dA1.x;
    float3 dM1 = t0 * dA0.y + t1 * dA1.y;
    float3 dM2 = t0 * dA0.z + t1 * dA1.z;

    // 6. Scale gradient
    float3 dLogScale = float3(
        (rawLs.x > -12.0f && rawLs.x < 2.0f) ? sc.x * dot(R[0], dM0) : 0.0f,
        (rawLs.y > -12.0f && rawLs.y < 2.0f) ? sc.y * dot(R[1], dM1) : 0.0f,
        (rawLs.z > -12.0f && rawLs.z < 2.0f) ? sc.z * dot(R[2], dM2) : 0.0f
    ) + regLogScaleGrad;
    gLogScales[idx] = packed_float3(dLogScale);

    // 7. Rotation matrix gradient dR (includes normal supervision gradient on shortest axis!)
    float3 dR0 = sc.x * dM0;
    float3 dR1 = sc.y * dM1;
    float3 dR2 = sc.z * dM2;
    float3 dNormWorld = p.colorSign.w * (WT * dNormCam);
    if (p.meta.y == 0) dR0 += dNormWorld;
    else if (p.meta.y == 1) dR1 += dNormWorld;
    else dR2 += dNormWorld;

    // Chain dR -> dq (unit q) -> dqRaw
    // Recall R[col][row]:
    // R[0] = (1-2(yy+zz), 2(xy+wz),   2(xz-wy))
    // R[1] = (2(xy-wz),   1-2(xx+zz), 2(yz+wx))
    // R[2] = (2(xz+wy),   2(yz-wx),   1-2(xx+yy))
    float qw = q.x, qx = q.y, qy = q.z, qz = q.w;
    float dqw = 2.0f * (
        dR0.y * qz - dR0.z * qy
      - dR1.x * qz + dR1.z * qx
      + dR2.x * qy - dR2.y * qx
    );
    float dqx = 2.0f * (
        dR0.y * qy + dR0.z * qz
      + dR1.x * qy - 2.0f * dR1.y * qx + dR1.z * qw
      + dR2.x * qz - dR2.y * qw - 2.0f * dR2.z * qx
    );
    float dqy = 2.0f * (
       -2.0f * dR0.x * qy + dR0.y * qx - dR0.z * qw
      + dR1.x * qx + dR1.z * qz
      + dR2.x * qw + dR2.y * qz - 2.0f * dR2.z * qy
    );
    float dqz = 2.0f * (
       -2.0f * dR0.x * qz + dR0.y * qw + dR0.z * qx
      - dR1.x * qw - 2.0f * dR1.y * qz + dR1.z * qy
      + dR2.x * qx + dR2.y * qy
    );
    float4 dq = float4(dqw, dqx, dqy, dqz);
    float4 dqRaw = (dq - q * dot(dq, q)) / qLen;
    gRotations[idx] = dqRaw;

    // 8. Position gradient via camPos:
    // mean2d: u = fx * cx_cam / z + cx, v = cy - fy * cy_cam / z, z = -cz_cam
    float invZ = 1.0f / z;
    float invZ2 = invZ * invZ;
    float3 dCamPos = float3(
        dMean.x * (u.fx * invZ),
        dMean.y * (-u.fy * invZ),
        dMean.x * (u.fx * camPos.x * invZ2) + dMean.y * (-u.fy * camPos.y * invZ2) - dZCam
    );

    // Jacobian dependency on camPos:
    // j0 = (fx/z, 0, fx*tx/z^2), j1 = (0, -fy/z, -fy*ty/z^2)
    float dzFromJ = 0.0f;
    dzFromJ += dJ0.x * (-u.fx * invZ2);
    dzFromJ += dJ1.y * ( u.fy * invZ2);
    if (!clampX) {
        // tx = camPos.x => j0.z = fx * camPos.x / z^2
        dCamPos.x += dJ0.z * (u.fx * invZ2);
        dzFromJ   += dJ0.z * (-2.0f * u.fx * tx * invZ2 * invZ);
    } else {
        // tx = +-limX * z => j0.z = fx * (+-limX) / z
        dzFromJ   += dJ0.z * (-u.fx * tx * invZ2 * invZ);
    }
    if (!clampY) {
        // ty = camPos.y => j1.z = -fy * camPos.y / z^2
        dCamPos.y += dJ1.z * (-u.fy * invZ2);
        dzFromJ   += dJ1.z * (2.0f * u.fy * ty * invZ2 * invZ);
    } else {
        dzFromJ   += dJ1.z * (u.fy * ty * invZ2 * invZ);
    }
    dCamPos.z -= dzFromJ; // since z = -camPos.z
    float3 dCamPosNoSh = dCamPos;

    // Note: SH view-dir dependency on pos is small (standard 3DGS also omits or includes; let's include exact!)
    // Actually for strict finite-diff match on SH > 0, include d(dirW)/d(camPos)!
    if (u.shDegree > 0) {
        float3 camDirW = WT * camPos;
        float rLen = length(camDirW);
        if (rLen > 1e-6f) {
            float x = dirW.x, y = dirW.y, zw = dirW.z;
            // d(b_k)/d(dirW) for k=1..15
            float3 db[16];
            db[0]  = float3(0.0f);
            db[1]  = float3(0.0f, -0.4886025119f, 0.0f);
            db[2]  = float3(0.0f, 0.0f,  0.4886025119f);
            db[3]  = float3(-0.4886025119f, 0.0f, 0.0f);
            db[4]  = float3(1.0925484306f * y, 1.0925484306f * x, 0.0f);
            db[5]  = float3(0.0f, -1.0925484306f * zw, -1.0925484306f * y);
            db[6]  = float3(-0.6307831306f * x, -0.6307831306f * y, 1.2615662612f * zw);
            db[7]  = float3(-1.0925484306f * zw, 0.0f, -1.0925484306f * x);
            db[8]  = float3(1.0925484306f * x, -1.0925484306f * y, 0.0f);
            db[9]  = float3(-3.5402615394f * x * y, -0.5900435899f * (3.0f * x * x - 3.0f * y * y), 0.0f);
            db[10] = float3(2.8906114426f * y * zw, 2.8906114426f * x * zw, 2.8906114426f * x * y);
            db[11] = float3(0.9140915990f * x * y, -0.4570457995f * (4.0f * zw * zw - x * x - 3.0f * y * y), -3.6563663960f * y * zw);
            db[12] = float3(-2.2390579956f * x * zw, -2.2390579956f * y * zw, 0.3731763326f * (6.0f * zw * zw - 3.0f * x * x - 3.0f * y * y));
            db[13] = float3(-0.4570457995f * (4.0f * zw * zw - 3.0f * x * x - y * y), 0.9140915990f * x * y, -3.6563663960f * x * zw);
            db[14] = float3(2.8906114426f * x * zw, -2.8906114426f * y * zw, 1.4453057213f * (x * x - y * y));
            db[15] = float3(-0.5900435899f * (3.0f * x * x - 3.0f * y * y), 3.5402615394f * x * y, 0.0f);
            float3 dDirW = float3(0.0f);
            for (uint k = 1; k < nBasis; ++k) {
                float cdot = dot(dRawRgb, float3(sh[3 * k], sh[3 * k + 1], sh[3 * k + 2]));
                dDirW += cdot * db[k];
            }
            float3 dCamDirW = (dDirW - dirW * dot(dDirW, dirW)) / rLen;
            dCamPos += W * dCamDirW;
        }
    }

    gPositions[idx] = packed_float3(WT * dCamPos);

    // Pillar 2A: exact left-multiplicative se(3) pose gradient from 3DGS projection path
    if (u.poseOptActive != 0) {
        locPoseTrans = dCamPos;
        // W^T * camPos is invariant to left camera rotation, so use dCamPosNoSh for camPos x dCamPos
        locPoseOmega = cross(camPos, dCamPosNoSh)
                     + cross(dJ0, j0) + cross(dJ1, j1)
                     + cross(p.normalPad.xyz, dNormCam);
    }
    } // end else (visible & hits > 0)
    } // end if (validThread)

    if (u.poseOptActive != 0) {
        float sOx = simd_sum(locPoseOmega.x);
        float sOy = simd_sum(locPoseOmega.y);
        float sOz = simd_sum(locPoseOmega.z);
        float sTx = simd_sum(locPoseTrans.x);
        float sTy = simd_sum(locPoseTrans.y);
        float sTz = simd_sum(locPoseTrans.z);
        if (simd_is_first()) {
            atomic_fetch_add_explicit(&viewGrad->dOmegaX, sOx, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dOmegaY, sOy, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dOmegaZ, sOz, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransX, sTx, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransY, sTy, memory_order_relaxed);
            atomic_fetch_add_explicit(&viewGrad->dTransZ, sTz, memory_order_relaxed);
        }
    }
}

// ============================================================================
// 7. Fused Adam optimizer kernel
// ============================================================================
struct AdamParams {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float bc1; // 1 - beta1^t
    float bc2; // 1 - beta2^t
    uint count;
};

kernel void adamStep(
    device float* param        [[buffer(0)]],
    const device float* grad   [[buffer(1)]],
    device float* mBuf         [[buffer(2)]],
    device float* vBuf         [[buffer(3)]],
    constant AdamParams& p     [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.count) return;
    float g = grad[idx];
    if (!isfinite(g)) return;
    float m = p.beta1 * mBuf[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * vBuf[idx] + (1.0f - p.beta2) * g * g;
    mBuf[idx] = m;
    vBuf[idx] = v;
    float mHat = m / p.bc1;
    float vHat = v / p.bc2;
    param[idx] -= p.lr * mHat / (sqrt(vHat) + p.eps);
}

// ============================================================================
// 8. Per-splat texture regularization (gentle L2 + 4-neighbor TV) + clamped Adam
// ============================================================================
struct TexAdamParams {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float bc1;
    float bc2;
    float l2Lambda;
    float tvLambda;
    uint texRes;
    uint numSplats;
    uint totalTexels;
    uint adaptiveTex;
};

kernel void texAdamStep(
    device float* tex                [[buffer(0)]],
    const device float* grad         [[buffer(1)]],
    device float* mBuf               [[buffer(2)]],
    device float* vBuf               [[buffer(3)]],
    constant TexAdamParams& p        [[buffer(4)]],
    const device TexMeta* texMeta    [[buffer(5)]],
    const device uint* texelOwner    [[buffer(6)]],
    uint hIdx [[thread_position_in_grid]]
) {
    uint totalTexels = (p.adaptiveTex != 0) ? p.totalTexels : (p.numSplats * p.texRes * p.texRes);
    if (hIdx >= totalTexels) return;

    uint T, texel, base;
    if (p.adaptiveTex != 0) {
        uint packed = texelOwner[hIdx];
        uint sid = packed >> 10;
        texel = packed & 1023u;
        TexMeta tm = texMeta[sid];
        T = tm.res;
        base = tm.offset * 3u;
    } else {
        T = p.texRes;
        uint tc = T * T;
        uint sid = hIdx / tc;
        texel = hIdx - sid * tc;
        base = sid * tc * 3u;
    }
    uint ty = texel / T;
    uint tx = texel - ty * T;
    uint idx0 = base + texel * 3u;

    for (uint ch = 0; ch < 3u; ++ch) {
        uint idx = idx0 + ch;
        float val = tex[idx];
        float g = grad[idx];
        if (!isfinite(g) || g == 0.0f) continue;

        g += p.l2Lambda * val;
        if (p.tvLambda > 0.0f) {
            float lap = 0.0f;
            if (tx > 0)      lap += val - tex[base + (ty * T + (tx - 1)) * 3 + ch];
            if (tx + 1 < T)  lap += val - tex[base + (ty * T + (tx + 1)) * 3 + ch];
            if (ty > 0)      lap += val - tex[base + ((ty - 1) * T + tx) * 3 + ch];
            if (ty + 1 < T)  lap += val - tex[base + ((ty + 1) * T + tx) * 3 + ch];
            g += p.tvLambda * lap;
        }
        float m = p.beta1 * mBuf[idx] + (1.0f - p.beta1) * g;
        float v = p.beta2 * vBuf[idx] + (1.0f - p.beta2) * g * g;
        mBuf[idx] = m;
        vBuf[idx] = v;
        float mHat = m / p.bc1;
        float vHat = v / p.bc2;
        tex[idx] = clamp(val - p.lr * mHat / (sqrt(vHat) + p.eps), -0.75f, 0.75f);
    }
}

// ============================================================================
// 9. Pillar 2C: Precision-Weighted Diagonal Gauss-Newton / Levenberg-Marquardt
//    sparse texel solver (supports both uniform and Pillar 3 adaptive textures)
// ============================================================================
struct TexGnParams {
    float eta;          // damped Gauss-Newton step size (e.g. 0.85 -> 0.35)
    float gamma;        // Hessian EMA forgetting factor (e.g. 0.75)
    float lmLambda;     // Levenberg-Marquardt damping in pixel-curvature units (e.g. 2.0)
    float maxStep;      // per-step trust-region clamp (e.g. 0.18)
    float l2Lambda;     // L2 prior precision (pixel-curvature units, e.g. 0.008)
    float tvLambda;     // 4-neighbor Laplacian prior precision (e.g. 0.012)
    float scaleHW3;     // 3 * width * height of current view (cancels 1/(3*HW) normalization!)
    uint texRes;
    uint numSplats;
    uint totalTexels;
    uint adaptiveTex;
    float beta1;         // optional sparse first-order gradient momentum in [0, 1) (0 = legacy)
    float chromaL2;      // opt-in extra L2 precision on zero-mean chroma (val - luma) (0 = legacy)
    float chromaTv;      // opt-in extra 4-neighbor Laplacian precision on chroma (0 = legacy)
    float pad1;
    float pad2;
};

kernel void texGnStep(
    device float* tex                [[buffer(0)]],
    const device float* grad         [[buffer(1)]],
    const device float* hCur         [[buffer(2)]],
    device float* hEma               [[buffer(3)]],
    constant TexGnParams& p          [[buffer(4)]],
    const device TexMeta* texMeta    [[buffer(5)]],
    const device uint* texelOwner    [[buffer(6)]],
    device float* mBuf               [[buffer(7)]],
    uint hIdx [[thread_position_in_grid]]
) {
    uint totalTexels = (p.adaptiveTex != 0) ? p.totalTexels : (p.numSplats * p.texRes * p.texRes);
    if (hIdx >= totalTexels) return;

    float hRaw = hCur[hIdx];
    if (!isfinite(hRaw) || hRaw <= 0.0f) return;

    uint T, texel, base;
    if (p.adaptiveTex != 0) {
        uint packed = texelOwner[hIdx];
        uint sid = packed >> 10;
        texel = packed & 1023u;
        TexMeta tm = texMeta[sid];
        T = tm.res;
        base = tm.offset * 3u;
    } else {
        T = p.texRes;
        uint tc = T * T;
        uint sid = hIdx / tc;
        texel = hIdx - sid * tc;
        base = sid * tc * 3u;
    }
    uint ty = texel / T;
    uint tx = texel - ty * T;
    uint idx0 = base + texel * 3u;

    float hUnnorm = hRaw * p.scaleHW3;
    float hNew = p.gamma * hEma[hIdx] + hUnnorm;
    hEma[hIdx] = hNew;

    float cVal[3] = { tex[idx0 + 0], tex[idx0 + 1], tex[idx0 + 2] };
    float cMean = (cVal[0] + cVal[1] + cVal[2]) * (1.0f / 3.0f);
    float cRes[3] = { cVal[0] - cMean, cVal[1] - cMean, cVal[2] - cMean };
    float cLap[3] = { 0.0f, 0.0f, 0.0f };
    if (p.chromaTv > 0.0f) {
        if (tx > 0) {
            uint nb = base + (ty * T + (tx - 1)) * 3;
            float n0 = tex[nb], n1 = tex[nb + 1], n2 = tex[nb + 2];
            float nm = (n0 + n1 + n2) * (1.0f / 3.0f);
            cLap[0] += cRes[0] - (n0 - nm); cLap[1] += cRes[1] - (n1 - nm); cLap[2] += cRes[2] - (n2 - nm);
        }
        if (tx + 1 < T) {
            uint nb = base + (ty * T + (tx + 1)) * 3;
            float n0 = tex[nb], n1 = tex[nb + 1], n2 = tex[nb + 2];
            float nm = (n0 + n1 + n2) * (1.0f / 3.0f);
            cLap[0] += cRes[0] - (n0 - nm); cLap[1] += cRes[1] - (n1 - nm); cLap[2] += cRes[2] - (n2 - nm);
        }
        if (ty > 0) {
            uint nb = base + ((ty - 1) * T + tx) * 3;
            float n0 = tex[nb], n1 = tex[nb + 1], n2 = tex[nb + 2];
            float nm = (n0 + n1 + n2) * (1.0f / 3.0f);
            cLap[0] += cRes[0] - (n0 - nm); cLap[1] += cRes[1] - (n1 - nm); cLap[2] += cRes[2] - (n2 - nm);
        }
        if (ty + 1 < T) {
            uint nb = base + ((ty + 1) * T + tx) * 3;
            float n0 = tex[nb], n1 = tex[nb + 1], n2 = tex[nb + 2];
            float nm = (n0 + n1 + n2) * (1.0f / 3.0f);
            cLap[0] += cRes[0] - (n0 - nm); cLap[1] += cRes[1] - (n1 - nm); cLap[2] += cRes[2] - (n2 - nm);
        }
    }

    float chromaDiag = (p.chromaL2 + 4.0f * p.chromaTv) * (2.0f / 3.0f);
    float denom = max(1e-6f, hNew + p.lmLambda + p.l2Lambda + 4.0f * p.tvLambda + chromaDiag);
    for (uint ch = 0; ch < 3u; ++ch) {
        uint idx = idx0 + ch;
        float gRaw = grad[idx];
        if (!isfinite(gRaw)) continue;
        float val = cVal[ch];
        float gUnnorm = gRaw * p.scaleHW3;
        float gUsed = gUnnorm;
        if (p.beta1 > 0.0f) {
            float mNew = p.beta1 * mBuf[idx] + (1.0f - p.beta1) * gUnnorm;
            mBuf[idx] = mNew;
            gUsed = mNew;
        }
        float gTot = gUsed + p.l2Lambda * val + p.chromaL2 * cRes[ch] + p.chromaTv * cLap[ch];
        if (p.tvLambda > 0.0f) {
            float lap = 0.0f;
            if (tx > 0)      lap += val - tex[base + (ty * T + (tx - 1)) * 3 + ch];
            if (tx + 1 < T)  lap += val - tex[base + (ty * T + (tx + 1)) * 3 + ch];
            if (ty > 0)      lap += val - tex[base + ((ty - 1) * T + tx) * 3 + ch];
            if (ty + 1 < T)  lap += val - tex[base + ((ty + 1) * T + tx) * 3 + ch];
            gTot += p.tvLambda * lap;
        }
        float delta = clamp(-p.eta * (gTot / denom), -p.maxStep, p.maxStep);
        tex[idx] = clamp(val + delta, -0.75f, 0.75f);
    }
}

// ============================================================================
// 10. Pillar 3: Post-Stage-1 per-surfel Nyquist demand & residual energy pass
// ============================================================================
kernel void accumSurfelDiag(
    const device ProjectedSplat* proj    [[buffer(0)]],
    const device uint* sortedIds         [[buffer(1)]],
    const device uint2* tileRanges       [[buffer(2)]],
    const device float4* outColorAlpha   [[buffer(3)]],
    const device float4* outNormal       [[buffer(4)]],
    const device float4* gtRgbEdge       [[buffer(5)]],
    const device ProjectedTexFrame* tfs  [[buffer(6)]],
    device SurfelDiag* diags             [[buffer(7)]],
    constant CameraUniforms& u           [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    uint pix = gid.y * u.width + gid.x;
    uint tileId = tgid.y * u.tilesX + tgid.x;
    uint2 range = tileRanges[tileId];
    uint contrib = uint(outNormal[pix].w);
    if (contrib == 0 || range.x >= range.y) return;

    // Pillar 3 High-Frequency Residual Energy Theorem:
    // DC color bias is already captured by 0-byte SH0; true texture RD distortion
    // is driven by spatial AC gradient energy ||grad(I_gt - I_stage1)||^2!
    int px = int(gid.x), py = int(gid.y);
    int W = int(u.width), H = int(u.height);
    uint pL = uint(py) * u.width + uint(max(0, px - 1));
    uint pR = uint(py) * u.width + uint(min(W - 1, px + 1));
    uint pU = uint(max(0, py - 1)) * u.width + uint(px);
    uint pD = uint(min(H - 1, py + 1)) * u.width + uint(px);
    float3 eL = outColorAlpha[pL].rgb - gtRgbEdge[pL].rgb;
    float3 eR = outColorAlpha[pR].rgb - gtRgbEdge[pR].rgb;
    float3 eU = outColorAlpha[pU].rgb - gtRgbEdge[pU].rgb;
    float3 eD = outColorAlpha[pD].rgb - gtRgbEdge[pD].rgb;
    float3 deX = 0.5f * (eR - eL);
    float3 deY = 0.5f * (eD - eU);
    float err2 = dot(deX, deX) + dot(deY, deY);
    float2 pxf = float2(float(gid.x) + 0.5f, float(gid.y) + 0.5f);
    float3 ray = float3((pxf.x - u.cx) / u.fx, (u.cy - pxf.y) / u.fy, -1.0f);
    float3 rayUnit = normalize(ray);

    float T = 1.0f;
    uint endK = min(range.y, range.x + contrib);
    for (uint k = range.x; k < endK; ++k) {
        uint sid = sortedIds[k];
        ProjectedSplat s = proj[sid];
        float2 d = pxf - s.mean2dRad.xy;
        float3 conic = s.conicOpac.xyz;
        float power = -0.5f * (conic.x * d.x * d.x + 2.0f * conic.y * d.x * d.y + conic.z * d.y * d.y);
        if (power > 0.0f || power < -4.5f) continue;
        float alpha = min(0.99f, s.conicOpac.w * exp(power));
        if (alpha < (1.0f / 255.0f)) continue;
        float nextT = T * (1.0f - alpha);
        if (nextT < 1e-4f) break;

        float w = T * alpha;
        ProjectedTexFrame tf = tfs[sid];
        float denom = dot(ray, tf.nCam.xyz);
        float cosInc = fabs(dot(rayUnit, tf.nCam.xyz));
        float wTex = smoothstep(0.12f, 0.30f, cosInc);
        if (wTex > 0.0f && fabs(denom) > 1e-4f) {
            float tHit = tf.camPosAndD.w / denom;
            if (tHit > 0.0f) {
                float we = w * wTex;
                atomic_fetch_add_explicit(&diags[sid].errEnergy, we * we * err2, memory_order_relaxed);
                atomic_fetch_add_explicit(&diags[sid].weightSum, we, memory_order_relaxed);
                atomic_fetch_add_explicit(&diags[sid].hitCount, 1u, memory_order_relaxed);
                if (we > 0.05f) {
                    // Exact optical Nyquist pixel span across surfel [-1, 1] diameter along both tangent axes
                    float invDen = 1.0f / denom;
                    float ru = dot(ray, tf.uCam.xyz);
                    float rv = dot(ray, tf.vCam.xyz);
                    float ax = tf.nCam.x * invDen;
                    float ay = tf.nCam.y * invDen;
                    float sx =  tHit / max(1.0f, u.fx);
                    float sy = -tHit / max(1.0f, u.fy);
                    float2 jx = sx * float2(tf.uCam.x - ax * ru, tf.vCam.x - ax * rv);
                    float2 jy = sy * float2(tf.uCam.y - ay * ru, tf.vCam.y - ay * rv);
                    float duPerPx = sqrt(jx.x * jx.x + jy.x * jy.x);
                    float dvPerPx = sqrt(jx.y * jx.y + jy.y * jy.y);
                    float spanU = 2.0f / max(1e-4f, duPerPx);
                    float spanV = 2.0f / max(1e-4f, dvPerPx);
                    float nyq = clamp(max(spanU, spanV), 0.0f, 128.0f);
                    atomic_fetch_max_explicit(&diags[sid].maxNyquistBits, as_type<uint>(nyq), memory_order_relaxed);
                }
            }
        }
        T = nextT;
    }
}
