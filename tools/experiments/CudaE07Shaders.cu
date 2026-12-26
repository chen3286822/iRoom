// Clean-room CUDA port of tools/experiments/MetalE03Shaders.metal for Windows RTX 3070 (and CUDA GPUs).
// Compiled at runtime via NVRTC (bundled with PyTorch CUDA) — zero MSVC or CUDA Toolkit installation required.
// Shares exact FP32 forward, loss, backward, and Adam / Sparse Tex Adam math with MetalE03Shaders.metal.

typedef unsigned int uint;
typedef unsigned long long ulong;
typedef unsigned char uchar;

#define TILE_SIZE 16u
#define SH_COEFFS 16u

struct CameraUniforms {
    float view[16];      // column-major world -> cam (OpenGL: +X right, +Y up, -Z forward)
    float fx;
    float fy;
    float cx;
    float cy;
    uint width;
    uint height;
    uint tilesX;
    uint tilesY;
    uint numSplats;
    uint shDegree;       // 0..3
    float depthLambda;
    float freeLambda;
    float normalLambda;
    float surfNormalLambda;
    float ssimWeight;
    float scaleFlatLambda;
    float scaleMaxLambda;
    float scaleMaxThresh;
    uint useEdgeWeight;  // 1 = EdgeAwareLogL1, 0 = plain LogL1
    float normalEdgeMin; // apply normal losses only where edgeW >= normalEdgeMin
    uint texRes;         // 0 = disabled, e.g. 4 or 16 per-splat RGB residual texture
    float texWeight;     // ramp 0..1 for texture residual contribution
    float tightLambda;   // per-splat depth concentration loss: sum w_i |z_i - z_gt|
    float padTight;
};

struct alignas(16) ProjectedTexFrame {
    float4 camPosAndD;   // xyz = camPos, w = dot(camPos, nCam)
    float4 uCam;         // xyz = (W * R[axU]) / (1.8 * sc[axU]), w = 0
    float4 vCam;         // xyz = (W * R[axV]) / (1.8 * sc[axV]), w = 0
    float4 nCam;         // xyz = unit normal in cam space facing camera, w = 0
};

struct alignas(16) ProjectedSplat {
    float4 mean2dRad;    // xy = mean2d, z = radius, w = zCam (16B: 0..15)
    float4 conicOpac;    // xyz = conic, w = opacity           (16B: 16..31)
    float4 colorSign;    // xyz = color, w = normalSign        (16B: 32..47)
    float4 normalPad;    // xyz = normalCam, w = 0             (16B: 48..63)
    int4 bbox;           // [tx0, ty0, tx1, ty1)               (16B: 64..79)
    uint4 meta;          // x = tileCount, y = minAxis, z = valid, w = 0 (16B: 80..95)
};

struct SplatGrad2D {
    float dMeanX;
    float dMeanY;
    float dConicX;
    float dConicY;
    float dConicZ;
    float dZCam;
    float dColorR;
    float dColorG;
    float dColorB;
    float dOpacity;
    float dNormalX;
    float dNormalY;
    float dNormalZ;
    uint hitPixels;
    uint pad0;
    uint pad1;
};

struct AdamParams {
    float lr;
    float beta1;
    float beta2;
    float eps;
    float bc1;
    float bc2;
    uint count;
};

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
};

// ============================================================================
// Vector & matrix helpers (matching Metal stdlib semantics)
// ============================================================================
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float sigmoidf(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float3 f3(float x, float y, float z) { return make_float3(x, y, z); }
__device__ __forceinline__ float3 f3(float v) { return make_float3(v, v, v); }
__device__ __forceinline__ float4 f4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
__device__ __forceinline__ float4 f4(float3 v, float w) { return make_float4(v.x, v.y, v.z, w); }

__device__ __forceinline__ float3 add3(float3 a, float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 sub3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 mul3(float3 a, float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float3 mul3s(float3 a, float s) { return make_float3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float3 div3s(float3 a, float s) { return make_float3(a.x / s, a.y / s, a.z / s); }
__device__ __forceinline__ float3 neg3(float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float len3(float3 a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ float3 norm3(float3 a) {
    float l = len3(a);
    return l > 0.0f ? div3s(a, l) : make_float3(0.0f, 0.0f, 0.0f);
}
__device__ __forceinline__ float3 cross3(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}
__device__ __forceinline__ float3 clamp3(float3 a, float lo, float hi) {
    return make_float3(clampf(a.x, lo, hi), clampf(a.y, lo, hi), clampf(a.z, lo, hi));
}
__device__ __forceinline__ float3 max3s(float3 a, float lo) {
    return make_float3(fmaxf(a.x, lo), fmaxf(a.y, lo), fmaxf(a.z, lo));
}

struct mat3 {
    float3 c0, c1, c2; // columns, matching Metal float3x3
};

__device__ __forceinline__ float3 mat3_mul(mat3 m, float3 v) {
    return add3(add3(mul3s(m.c0, v.x), mul3s(m.c1, v.y)), mul3s(m.c2, v.z));
}

__device__ __forceinline__ float3 mat3_tmul(mat3 m, float3 v) {
    return make_float3(dot3(m.c0, v), dot3(m.c1, v), dot3(m.c2, v));
}

__device__ __forceinline__ float3 view_rot_mul(const float v[16], float3 p) {
    return make_float3(
        v[0] * p.x + v[4] * p.y + v[8]  * p.z,
        v[1] * p.x + v[5] * p.y + v[9]  * p.z,
        v[2] * p.x + v[6] * p.y + v[10] * p.z
    );
}

__device__ __forceinline__ float3 view_rot_tmul(const float v[16], float3 p) {
    return make_float3(
        v[0] * p.x + v[1] * p.y + v[2]  * p.z,
        v[4] * p.x + v[5] * p.y + v[6]  * p.z,
        v[8] * p.x + v[9] * p.y + v[10] * p.z
    );
}

__device__ __forceinline__ float3 view_transform_pt(const float v[16], float3 p) {
    return make_float3(
        v[0] * p.x + v[4] * p.y + v[8]  * p.z + v[12],
        v[1] * p.x + v[5] * p.y + v[9]  * p.z + v[13],
        v[2] * p.x + v[6] * p.y + v[10] * p.z + v[14]
    );
}

__device__ __forceinline__ void shBasis(float3 dir, float b[16]) {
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

__device__ __forceinline__ mat3 quatToMat(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    mat3 m;
    m.c0 = make_float3(1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y + w * z),       2.0f * (x * z - w * y));
    m.c1 = make_float3(2.0f * (x * y - w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z + w * x));
    m.c2 = make_float3(2.0f * (x * z + w * y),        2.0f * (y * z - w * x),        1.0f - 2.0f * (x * x + y * y));
    return m;
}

__device__ __forceinline__ float3 mat3_col(mat3 m, int col) {
    return col == 0 ? m.c0 : (col == 1 ? m.c1 : m.c2);
}

// ============================================================================
// 1. Forward projection per Gaussian
// ============================================================================
extern "C" __global__ void projectForward(
    const float* __restrict__ positions,      // N * 3
    const float* __restrict__ logScales,      // N * 3
    const float4* __restrict__ rotations,     // N
    const float* __restrict__ opacLogits,     // N
    const float* __restrict__ shCoeffs,       // N * 48
    ProjectedSplat* __restrict__ proj,        // N
    uint* __restrict__ tileCounts,            // N
    CameraUniforms u,
    ProjectedTexFrame* __restrict__ texFrames // N (when texRes > 0)
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= u.numSplats) return;

    ProjectedSplat out;
    out.mean2dRad = f4(0.0f, 0.0f, 0.0f, 0.0f);
    out.conicOpac = f4(0.0f, 0.0f, 0.0f, 0.0f);
    out.colorSign = f4(0.0f, 0.0f, 0.0f, 1.0f);
    out.normalPad = f4(0.0f, 0.0f, 1.0f, 0.0f);
    out.bbox = make_int4(0, 0, 0, 0);
    out.meta = make_uint4(0u, 0u, 0u, 0u);

    float3 pos = f3(positions[3 * idx + 0], positions[3 * idx + 1], positions[3 * idx + 2]);
    float3 camPos = view_transform_pt(u.view, pos);
    float z = -camPos.z;
    if (z <= 0.15f) {
        proj[idx] = out;
        tileCounts[idx] = 0u;
        return;
    }

    float op = sigmoidf(opacLogits[idx]);
    if (op < 1.0f / 255.0f) {
        proj[idx] = out;
        tileCounts[idx] = 0u;
        return;
    }

    float uPx = u.fx * (camPos.x / z) + u.cx;
    float vPx = u.cy - u.fy * (camPos.y / z);

    float3 ls = clamp3(f3(logScales[3 * idx + 0], logScales[3 * idx + 1], logScales[3 * idx + 2]), -12.0f, 2.0f);
    float3 sc = f3(expf(ls.x), expf(ls.y), expf(ls.z));
    float4 qRaw = rotations[idx];
    float qLen = fmaxf(1e-7f, sqrtf(qRaw.x * qRaw.x + qRaw.y * qRaw.y + qRaw.z * qRaw.z + qRaw.w * qRaw.w));
    float4 q = f4(qRaw.x / qLen, qRaw.y / qLen, qRaw.z / qLen, qRaw.w / qLen);
    mat3 R = quatToMat(q);
    mat3 M;
    M.c0 = mul3s(R.c0, sc.x);
    M.c1 = mul3s(R.c1, sc.y);
    M.c2 = mul3s(R.c2, sc.z);

    float xMin = (0.0f - u.cx) / fmaxf(1.0f, u.fx);
    float xMax = (float(u.width) - u.cx) / fmaxf(1.0f, u.fx);
    float padX = 0.15f * (xMax - xMin);
    float yMin = (u.cy - float(u.height)) / fmaxf(1.0f, u.fy);
    float yMax = u.cy / fmaxf(1.0f, u.fy);
    float padY = 0.15f * (yMax - yMin);
    float tx = clampf(camPos.x / z, xMin - padX, xMax + padX) * z;
    float ty = clampf(camPos.y / z, yMin - padY, yMax + padY) * z;

    float3 j0 = f3(u.fx / z, 0.0f, u.fx * tx / (z * z));
    float3 j1 = f3(0.0f, -u.fy / z, -u.fy * ty / (z * z));
    float3 t0 = view_rot_tmul(u.view, j0);
    float3 t1 = view_rot_tmul(u.view, j1);

    float3 a0 = f3(dot3(t0, M.c0), dot3(t0, M.c1), dot3(t0, M.c2));
    float3 a1 = f3(dot3(t1, M.c0), dot3(t1, M.c1), dot3(t1, M.c2));

    float cov_a = dot3(a0, a0) + 0.3f;
    float cov_b = dot3(a0, a1);
    float cov_d = dot3(a1, a1) + 0.3f;
    float det = cov_a * cov_d - cov_b * cov_b;
    if (det <= 1e-6f) {
        proj[idx] = out;
        tileCounts[idx] = 0u;
        return;
    }

    float invDet = 1.0f / det;
    float3 conic = f3(cov_d * invDet, -cov_b * invDet, cov_a * invDet);

    float mid = 0.5f * (cov_a + cov_d);
    float disc = sqrtf(fmaxf(0.0f, mid * mid - det));
    float lam1 = mid + disc;
    float rad = fminf(220.0f, ceilf(3.0f * sqrtf(fmaxf(0.1f, lam1))));

    int tx0 = max(0, int(floorf((uPx - rad) / float(TILE_SIZE))));
    int ty0 = max(0, int(floorf((vPx - rad) / float(TILE_SIZE))));
    int tx1 = min(int(u.tilesX), int(ceilf((uPx + rad) / float(TILE_SIZE))));
    int ty1 = min(int(u.tilesY), int(ceilf((vPx + rad) / float(TILE_SIZE))));
    if (tx0 >= tx1 || ty0 >= ty1) {
        proj[idx] = out;
        tileCounts[idx] = 0u;
        return;
    }

    float3 dirW = norm3(view_rot_tmul(u.view, camPos));
    float b[16];
    shBasis(dirW, b);
    uint nBasis = (u.shDegree + 1u) * (u.shDegree + 1u);
    const float* sh = shCoeffs + idx * (SH_COEFFS * 3u);
    float3 rgb = f3(0.5f);
    for (uint k = 0; k < nBasis; ++k) {
        rgb = add3(rgb, mul3s(f3(sh[3u * k], sh[3u * k + 1u], sh[3u * k + 2u]), b[k]));
    }
    rgb = max3s(rgb, 0.0f);

    int minAxis = 0;
    if (sc.y < sc.x && sc.y <= sc.z) minAxis = 1;
    else if (sc.z < sc.x && sc.z < sc.y) minAxis = 2;
    float3 nCam = view_rot_mul(u.view, mat3_col(R, minAxis));
    float nSign = (dot3(nCam, neg3(camPos)) < 0.0f) ? -1.0f : 1.0f;
    nCam = mul3s(nCam, nSign);

    if (u.texRes > 0u) {
        int axU = (minAxis + 1) % 3;
        int axV = (minAxis + 2) % 3;
        float su = fmaxf(1e-4f, 1.8f * ((axU == 0) ? sc.x : ((axU == 1) ? sc.y : sc.z)));
        float sv = fmaxf(1e-4f, 1.8f * ((axV == 0) ? sc.x : ((axV == 1) ? sc.y : sc.z)));
        float3 uCam = div3s(view_rot_mul(u.view, mat3_col(R, axU)), su);
        float3 vCam = div3s(view_rot_mul(u.view, mat3_col(R, axV)), sv);
        ProjectedTexFrame tf;
        tf.camPosAndD = f4(camPos, dot3(camPos, nCam));
        tf.uCam = f4(uCam, 0.0f);
        tf.vCam = f4(vCam, 0.0f);
        tf.nCam = f4(nCam, 0.0f);
        texFrames[idx] = tf;
    }

    uint count = uint((tx1 - tx0) * (ty1 - ty0));
    out.mean2dRad = f4(uPx, vPx, rad, z);
    out.conicOpac = f4(conic, op);
    out.colorSign = f4(rgb, nSign);
    out.normalPad = f4(nCam, 0.0f);
    out.bbox = make_int4(tx0, ty0, tx1, ty1);
    out.meta = make_uint4(count, uint(minAxis), 1u, 0u);

    proj[idx] = out;
    tileCounts[idx] = count;
}

// ============================================================================
// 2. Emit (tile_key, splat_idx) pairs and build tileRanges on GPU
// ============================================================================
extern "C" __global__ void emitPairs(
    const ProjectedSplat* __restrict__ proj,
    const uint* __restrict__ offsets,
    ulong* __restrict__ keys,
    uint* __restrict__ values,
    CameraUniforms u
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= u.numSplats) return;
    ProjectedSplat p = proj[idx];
    if (p.meta.z == 0u || p.meta.x == 0u) return;

    uint depthBits = __float_as_uint(p.mean2dRad.w);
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

extern "C" __global__ void buildTileRanges(
    const ulong* __restrict__ sortedKeys,
    uint2* __restrict__ tileRanges,
    uint pairCount
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= pairCount) return;
    uint tile = uint(sortedKeys[idx] >> 32);
    if (idx == 0u) {
        tileRanges[tile].x = 0u;
    } else {
        uint prev = uint(sortedKeys[idx - 1u] >> 32);
        if (tile != prev) {
            tileRanges[prev].y = idx;
            tileRanges[tile].x = idx;
        }
    }
    if (idx + 1u == pairCount) {
        tileRanges[tile].y = pairCount;
    }
}

// ============================================================================
// 3. Forward tiled rasterization
// ============================================================================
__device__ __forceinline__ bool computeTexUV(
    float3 ray, float3 rayUnit, ProjectedTexFrame tf, uint T,
    float& gx, float& gy, float& wTex
) {
    float3 n = f3(tf.nCam.x, tf.nCam.y, tf.nCam.z);
    float denom = dot3(ray, n);
    float cosInc = fabsf(dot3(rayUnit, n));
    wTex = smoothstepf(0.12f, 0.30f, cosInc);
    if (wTex <= 0.0f || fabsf(denom) < 1e-4f) return false;
    float tHit = tf.camPosAndD.w / denom;
    if (tHit <= 0.0f) return false;
    float3 delta = sub3(mul3s(ray, tHit), f3(tf.camPosAndD.x, tf.camPosAndD.y, tf.camPosAndD.z));
    float xi  = dot3(delta, f3(tf.uCam.x, tf.uCam.y, tf.uCam.z));
    float eta = dot3(delta, f3(tf.vCam.x, tf.vCam.y, tf.vCam.z));
    gx = clampf(xi  * 0.5f + 0.5f, 0.0f, 1.0f) * float(T - 1u);
    gy = clampf(eta * 0.5f + 0.5f, 0.0f, 1.0f) * float(T - 1u);
    return true;
}

extern "C" __global__ void rasterizeForward(
    const ProjectedSplat* __restrict__ proj,
    const uint* __restrict__ sortedIds,
    const uint2* __restrict__ tileRanges,
    const float* __restrict__ gtDepth,
    const uchar* __restrict__ gtDepthMask,
    float4* __restrict__ outColorAlpha,
    float4* __restrict__ outDepthFree,
    float4* __restrict__ outNormal,
    CameraUniforms u,
    const ProjectedTexFrame* __restrict__ tfs,
    const float* __restrict__ splatTex
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;

    uint pix = gidy * u.width + gidx;
    uint tileId = blockIdx.y * u.tilesX + blockIdx.x;
    uint2 range = tileRanges[tileId];

    float2 pxf = make_float2(float(gidx) + 0.5f, float(gidy) + 0.5f);
    float3 ray = f3((pxf.x - u.cx) / u.fx, (u.cy - pxf.y) / u.fy, -1.0f);
    float3 rayUnit = norm3(ray);
    float gtz = gtDepth[pix];
    bool checkFree = (gtDepthMask[pix] != 0) && (gtz > 0.0f);
    float zCut = checkFree ? (gtz - fmaxf(0.06f, 0.05f * gtz)) : -1.0f;

    float3 rgb = f3(0.0f);
    float depthNum = 0.0f;
    float freeAlpha = 0.0f;
    float tightErr = 0.0f;
    float3 normAcc = f3(0.0f);
    float T = 1.0f;
    uint contrib = 0u;
    uint texStride = u.texRes * u.texRes * 3u;

    for (uint k = range.x; k < range.y; ++k) {
        uint sid = sortedIds[k];
        ProjectedSplat s = proj[sid];
        float dx = pxf.x - s.mean2dRad.x;
        float dy = pxf.y - s.mean2dRad.y;
        float cx = s.conicOpac.x, cy = s.conicOpac.y, cz = s.conicOpac.z;
        float power = -0.5f * (cx * dx * dx + 2.0f * cy * dx * dy + cz * dy * dy);
        if (power > 0.0f || power < -4.5f) continue;
        float alpha = fminf(0.99f, s.conicOpac.w * expf(power));
        if (alpha < (1.0f / 255.0f)) continue;

        float nextT = T * (1.0f - alpha);
        if (nextT < 1e-4f) break;

        float3 sCol = f3(s.colorSign.x, s.colorSign.y, s.colorSign.z);
        if (u.texRes > 0u && u.texWeight > 0.0f) {
            float gx, gy, wTex;
            if (computeTexUV(ray, rayUnit, tfs[sid], u.texRes, gx, gy, wTex)) {
                uint x0 = uint(floorf(gx));
                uint y0 = uint(floorf(gy));
                uint x1 = min(x0 + 1u, u.texRes - 1u);
                uint y1 = min(y0 + 1u, u.texRes - 1u);
                float fx = gx - float(x0);
                float fy = gy - float(y0);
                const float* tb = splatTex + ulong(sid) * ulong(texStride);
                uint i00 = (y0 * u.texRes + x0) * 3u;
                uint i10 = (y0 * u.texRes + x1) * 3u;
                uint i01 = (y1 * u.texRes + x0) * 3u;
                uint i11 = (y1 * u.texRes + x1) * 3u;
                float3 c00 = f3(tb[i00], tb[i00 + 1u], tb[i00 + 2u]);
                float3 c10 = f3(tb[i10], tb[i10 + 1u], tb[i10 + 2u]);
                float3 c01 = f3(tb[i01], tb[i01 + 1u], tb[i01 + 2u]);
                float3 c11 = f3(tb[i11], tb[i11 + 1u], tb[i11 + 2u]);
                float3 dTex = add3(
                    add3(mul3s(c00, (1.0f - fx) * (1.0f - fy)), mul3s(c10, fx * (1.0f - fy))),
                    add3(mul3s(c01, (1.0f - fx) * fy),          mul3s(c11, fx * fy))
                );
                sCol = clamp3(add3(sCol, mul3s(dTex, u.texWeight * wTex)), 0.0f, 1.0f);
            }
        }

        float w = T * alpha;
        float zCam = s.mean2dRad.w;
        rgb = add3(rgb, mul3s(sCol, w));
        depthNum += w * zCam;
        normAcc = add3(normAcc, mul3s(f3(s.normalPad.x, s.normalPad.y, s.normalPad.z), w));
        if (checkFree) {
            if (zCam < zCut) freeAlpha += w;
            tightErr += w * fabsf(zCam - gtz);
        }
        T = nextT;
        contrib = (k - range.x) + 1u;
    }

    float alphaSum = 1.0f - T;
    float expDepth = (alphaSum > 1e-4f) ? (depthNum / (alphaSum + 1e-6f)) : 0.0f;

    outColorAlpha[pix] = f4(rgb, alphaSum);
    outDepthFree[pix]  = f4(expDepth, tightErr, freeAlpha, T);
    outNormal[pix]     = f4(normAcc, float(contrib));
}

// ============================================================================
// 4a. Per-pixel RGB L1, Depth, Free-Space, Tight, Gaussian Normal losses
// ============================================================================
extern "C" __global__ void computePixelLosses(
    const float4* __restrict__ outColorAlpha,
    const float4* __restrict__ outDepthFree,
    const float4* __restrict__ outNormal,
    const float4* __restrict__ gtRgbEdge,
    const float* __restrict__ gtDepth,
    const uchar* __restrict__ gtDepthMask,
    const float4* __restrict__ gtNormalPlan,
    float4* __restrict__ dRgbAndFree,
    float4* __restrict__ dDepthAndAlpha,
    float4* __restrict__ dNormAndAux,
    CameraUniforms u
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    uint pix = gidy * u.width + gidx;
    float invHW = 1.0f / float(u.width * u.height);

    float4 ca = outColorAlpha[pix];
    float4 df = outDepthFree[pix];
    float4 nm = outNormal[pix];
    float4 gtC = gtRgbEdge[pix];

    float3 predRgb = f3(ca.x, ca.y, ca.z);
    float alphaSum = ca.w;
    float3 gtRgb = f3(gtC.x, gtC.y, gtC.z);
    float edgeW = (u.useEdgeWeight != 0u) ? gtC.w : 1.0f;

    float l1Weight = (1.0f - u.ssimWeight) * invHW / 3.0f;
    float3 diff = sub3(predRgb, gtRgb);
    float rgbL1 = (fabsf(diff.x) + fabsf(diff.y) + fabsf(diff.z)) / 3.0f;
    float3 dRgb = mul3s(f3(
        diff.x > 0.0f ? 1.0f : (diff.x < 0.0f ? -1.0f : 0.0f),
        diff.y > 0.0f ? 1.0f : (diff.y < 0.0f ? -1.0f : 0.0f),
        diff.z > 0.0f ? 1.0f : (diff.z < 0.0f ? -1.0f : 0.0f)
    ), l1Weight);

    float dExpDepth = 0.0f;
    float dFree = 0.0f;
    float geomLoss = 0.0f;
    float gtz = gtDepth[pix];
    bool hasDepth = (gtDepthMask[pix] != 0) && (gtz > 0.0f);

    if (hasDepth && u.depthLambda > 0.0f && alphaSum > 0.05f) {
        float ez = df.x;
        float dz = ez - gtz;
        float absDz = fabsf(dz);
        float w = u.depthLambda * edgeW * invHW;
        geomLoss += w * logf(1.0f + absDz);
        float sgn = dz > 0.0f ? 1.0f : (dz < 0.0f ? -1.0f : 0.0f);
        dExpDepth += w * sgn / (1.0f + absDz);
    }

    if (hasDepth && u.freeLambda > 0.0f) {
        float w = u.freeLambda * invHW;
        geomLoss += w * df.z;
        dFree = w;
    }
    if (hasDepth && u.tightLambda > 0.0f) {
        float w = u.tightLambda * edgeW * invHW;
        geomLoss += w * df.y;
    }

    float3 dNormAcc = f3(0.0f);
    float4 gn = gtNormalPlan[pix];
    if (u.normalLambda > 0.0f && gn.w > 0.5f && alphaSum > 0.25f && edgeW >= u.normalEdgeMin) {
        float3 acc = f3(nm.x, nm.y, nm.z);
        float len = len3(acc);
        if (len > 1e-4f) {
            float3 nHat = div3s(acc, len);
            float3 nGt = f3(gn.x, gn.y, gn.z);
            float cosSim = dot3(nHat, nGt);
            float3 ndiff = sub3(nHat, nGt);
            float w = u.normalLambda * edgeW * invHW;
            geomLoss += w * ((1.0f - cosSim) + 0.5f * (fabsf(ndiff.x) + fabsf(ndiff.y) + fabsf(ndiff.z)));
            float3 dNHat = mul3s(add3(neg3(nGt), mul3s(f3(
                ndiff.x > 0.0f ? 1.0f : (ndiff.x < 0.0f ? -1.0f : 0.0f),
                ndiff.y > 0.0f ? 1.0f : (ndiff.y < 0.0f ? -1.0f : 0.0f),
                ndiff.z > 0.0f ? 1.0f : (ndiff.z < 0.0f ? -1.0f : 0.0f)
            ), 0.5f)), w);
            dNormAcc = div3s(sub3(dNHat, mul3s(nHat, dot3(dNHat, nHat))), len);
        }
    }

    dRgbAndFree[pix]    = f4(dRgb, dFree);
    dDepthAndAlpha[pix] = f4(dExpDepth, 0.0f, 0.0f, (1.0f - u.ssimWeight) * rgbL1 * invHW);
    dNormAndAux[pix]    = f4(dNormAcc, geomLoss);
}

// ============================================================================
// 4b. Exact differentiable 5x5 box SSIM
// ============================================================================
extern "C" __global__ void ssimWindowStats(
    const float4* __restrict__ outColorAlpha,
    const float4* __restrict__ gtRgbEdge,
    float4* __restrict__ winA,
    float* __restrict__ ssimLossOut,
    CameraUniforms u
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    uint pix = gidy * u.width + gidx;
    if (u.ssimWeight <= 0.0f) {
        ssimLossOut[pix] = 0.0f;
        return;
    }

    const int R = 2;
    const float invN = 1.0f / 25.0f;
    const float C1 = 0.01f * 0.01f;
    const float C2 = 0.03f * 0.03f;
    float invHW = 1.0f / float(u.width * u.height);

    float3 sumX = f3(0.0f), sumY = f3(0.0f);
    for (int dy = -R; dy <= R; ++dy) {
        int yy = min(max(int(gidy) + dy, 0), int(u.height) - 1);
        for (int dx = -R; dx <= R; ++dx) {
            int xx = min(max(int(gidx) + dx, 0), int(u.width) - 1);
            uint q = uint(yy) * u.width + uint(xx);
            float4 cx = outColorAlpha[q];
            float4 cy = gtRgbEdge[q];
            sumX = add3(sumX, f3(cx.x, cx.y, cx.z));
            sumY = add3(sumY, f3(cy.x, cy.y, cy.z));
        }
    }
    float3 muX = mul3s(sumX, invN);
    float3 muY = mul3s(sumY, invN);

    float3 varX = f3(0.0f), varY = f3(0.0f), covXY = f3(0.0f);
    for (int dy = -R; dy <= R; ++dy) {
        int yy = min(max(int(gidy) + dy, 0), int(u.height) - 1);
        for (int dx = -R; dx <= R; ++dx) {
            int xx = min(max(int(gidx) + dx, 0), int(u.width) - 1);
            uint q = uint(yy) * u.width + uint(xx);
            float4 cx = outColorAlpha[q];
            float4 cy = gtRgbEdge[q];
            float3 dxv = sub3(f3(cx.x, cx.y, cx.z), muX);
            float3 dyv = sub3(f3(cy.x, cy.y, cy.z), muY);
            varX  = add3(varX,  mul3(dxv, dxv));
            varY  = add3(varY,  mul3(dyv, dyv));
            covXY = add3(covXY, mul3(dxv, dyv));
        }
    }
    varX  = mul3s(varX,  invN);
    varY  = mul3s(varY,  invN);
    covXY = mul3s(covXY, invN);

    float3 num1 = add3(mul3s(mul3(muX, muY), 2.0f), f3(C1));
    float3 num2 = add3(mul3s(covXY, 2.0f), f3(C2));
    float3 den1 = add3(add3(mul3(muX, muX), mul3(muY, muY)), f3(C1));
    float3 den2 = add3(add3(varX, varY), f3(C2));

    float3 ssim = f3(
        (num1.x * num2.x) / (den1.x * den2.x),
        (num1.y * num2.y) / (den1.y * den2.y),
        (num1.z * num2.z) / (den1.z * den2.z)
    );
    float w = u.ssimWeight * invHW / 3.0f;
    ssimLossOut[pix] = w * ((1.0f - ssim.x) + (1.0f - ssim.y) + (1.0f - ssim.z));

    float3 dSsim_dMuX = f3(
        ((2.0f * muY.x * den1.x - 2.0f * muX.x * num1.x) / (den1.x * den1.x)) * (num2.x / den2.x),
        ((2.0f * muY.y * den1.y - 2.0f * muX.y * num1.y) / (den1.y * den1.y)) * (num2.y / den2.y),
        ((2.0f * muY.z * den1.z - 2.0f * muX.z * num1.z) / (den1.z * den1.z)) * (num2.z / den2.z)
    );
    float3 dSsim_dVarX = f3(
        -(num1.x * num2.x) / (den1.x * den2.x * den2.x),
        -(num1.y * num2.y) / (den1.y * den2.y * den2.y),
        -(num1.z * num2.z) / (den1.z * den2.z * den2.z)
    );
    float3 dSsim_dCov = f3(
        (2.0f * num1.x) / (den1.x * den2.x),
        (2.0f * num1.y) / (den1.y * den2.y),
        (2.0f * num1.z) / (den1.z * den2.z)
    );

    float3 aMu  = mul3s(dSsim_dMuX,  -w * invN);
    float3 aVar = mul3s(dSsim_dVarX, -w * (2.0f * invN));
    float3 aCov = mul3s(dSsim_dCov,  -w * invN);

    float3 c0 = sub3(sub3(aMu, mul3(aVar, muX)), mul3(aCov, muY));
    winA[3u * pix + 0u] = f4(c0, 0.0f);
    winA[3u * pix + 1u] = f4(aVar, 0.0f);
    winA[3u * pix + 2u] = f4(aCov, 0.0f);
}

extern "C" __global__ void ssimGatherGrads(
    const float4* __restrict__ outColorAlpha,
    const float4* __restrict__ gtRgbEdge,
    const float4* __restrict__ winA,
    float4* __restrict__ dRgbAndFree,
    CameraUniforms u
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    if (u.ssimWeight <= 0.0f) return;
    uint pix = gidy * u.width + gidx;
    float4 ca = outColorAlpha[pix];
    float4 gt = gtRgbEdge[pix];
    float3 x = f3(ca.x, ca.y, ca.z);
    float3 y = f3(gt.x, gt.y, gt.z);

    const int R = 2;
    int px = int(gidx), py = int(gidy);
    int W = int(u.width), H = int(u.height);
    float3 acc = f3(0.0f);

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
            float4 c0_4 = winA[3u * q + 0u];
            float4 av_4 = winA[3u * q + 1u];
            float4 ac_4 = winA[3u * q + 2u];
            float3 term = add3(add3(f3(c0_4.x, c0_4.y, c0_4.z), mul3(f3(av_4.x, av_4.y, av_4.z), x)),
                               mul3(f3(ac_4.x, ac_4.y, ac_4.z), y));
            acc = add3(acc, mul3s(term, mult));
        }
    }
    float4 prev = dRgbAndFree[pix];
    dRgbAndFree[pix] = f4(prev.x + acc.x, prev.y + acc.y, prev.z + acc.z, prev.w);
}

// ============================================================================
// 4c. Depth-derived surface normal loss & finalizeDepthGrads
// ============================================================================
extern "C" __global__ void surfNormalAndDepthChain(
    const float4* __restrict__ outColorAlpha,
    const float4* __restrict__ outDepthFree,
    const float4* __restrict__ gtNormalPlan,
    const float4* __restrict__ gtRgbEdge,
    float4* __restrict__ surfGradTmp,
    float* __restrict__ surfLossOut,
    CameraUniforms u
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    uint pix = gidy * u.width + gidx;
    surfGradTmp[pix] = f4(0.0f, 0.0f, 0.0f, 0.0f);
    surfLossOut[pix] = 0.0f;

    if (u.surfNormalLambda <= 0.0f) return;
    if (gidx < 1u || gidx + 1u >= u.width || gidy < 1u || gidy + 1u >= u.height) return;

    float4 gn = gtNormalPlan[pix];
    if (gn.w < 0.5f) return;

    uint pL = pix - 1u, pR = pix + 1u, pU = pix - u.width, pD = pix + u.width;
    if (outColorAlpha[pL].w < 0.35f || outColorAlpha[pR].w < 0.35f ||
        outColorAlpha[pU].w < 0.35f || outColorAlpha[pD].w < 0.35f) return;

    float zL = outDepthFree[pL].x;
    float zR = outDepthFree[pR].x;
    float zU = outDepthFree[pU].x;
    float zD = outDepthFree[pD].x;
    if (zL <= 0.1f || zR <= 0.1f || zU <= 0.1f || zD <= 0.1f) return;

    float x = float(gidx) + 0.5f;
    float y = float(gidy) + 0.5f;
    float3 rL = f3((x - 1.0f - u.cx) / u.fx, (u.cy - y) / u.fy, -1.0f);
    float3 rR = f3((x + 1.0f - u.cx) / u.fx, (u.cy - y) / u.fy, -1.0f);
    float3 rU = f3((x - u.cx) / u.fx, (u.cy - (y - 1.0f)) / u.fy, -1.0f);
    float3 rD = f3((x - u.cx) / u.fx, (u.cy - (y + 1.0f)) / u.fy, -1.0f);

    float3 du = sub3(mul3s(rR, zR), mul3s(rL, zL));
    float3 dv = sub3(mul3s(rD, zD), mul3s(rU, zU));
    float3 nRaw = cross3(dv, du);
    float nLen = len3(nRaw);
    if (nLen < 1e-6f) return;

    float3 nHat = div3s(nRaw, nLen);
    float3 nGt = f3(gn.x, gn.y, gn.z);
    float edgeW = (u.useEdgeWeight != 0u) ? gtRgbEdge[pix].w : 1.0f;
    if (edgeW < u.normalEdgeMin) return;
    float w = u.surfNormalLambda * edgeW / float(u.width * u.height);
    surfLossOut[pix] = w * (1.0f - dot3(nHat, nGt));

    float3 dNHat = mul3s(nGt, -w);
    float3 dNRaw = div3s(sub3(dNHat, mul3s(nHat, dot3(dNHat, nHat))), nLen);
    float3 dDv = cross3(du, dNRaw);
    float3 dDu = cross3(dNRaw, dv);

    float dzR =  dot3(dDu, rR);
    float dzL = -dot3(dDu, rL);
    float dzD =  dot3(dDv, rD);
    float dzU = -dot3(dDv, rU);
    surfGradTmp[pix] = f4(dzL, dzR, dzU, dzD);
}

extern "C" __global__ void finalizeDepthGrads(
    const float4* __restrict__ outColorAlpha,
    const float4* __restrict__ outDepthFree,
    const float4* __restrict__ surfGradTmp,
    float4* __restrict__ dDepthAndAlpha,
    CameraUniforms u
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    uint pix = gidy * u.width + gidx;

    float dExpDepth = dDepthAndAlpha[pix].x;
    if (u.surfNormalLambda > 0.0f) {
        if (gidx + 1u < u.width)  dExpDepth += surfGradTmp[pix + 1u].x;
        if (gidx >= 1u)           dExpDepth += surfGradTmp[pix - 1u].y;
        if (gidy + 1u < u.height) dExpDepth += surfGradTmp[pix + u.width].z;
        if (gidy >= 1u)           dExpDepth += surfGradTmp[pix - u.width].w;
    }

    float alphaSum = outColorAlpha[pix].w;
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
// 5. Backward tiled rasterization
// ============================================================================
extern "C" __global__ void rasterizeBackward(
    const ProjectedSplat* __restrict__ proj,
    const uint* __restrict__ sortedIds,
    const uint2* __restrict__ tileRanges,
    const float* __restrict__ gtDepth,
    const uchar* __restrict__ gtDepthMask,
    const float4* __restrict__ outDepthFree,
    const float4* __restrict__ outNormal,
    const float4* __restrict__ dRgbAndFree,
    const float4* __restrict__ dDepthAndAlpha,
    const float4* __restrict__ dNormAndAux,
    SplatGrad2D* __restrict__ grads2d,
    CameraUniforms u,
    const ProjectedTexFrame* __restrict__ tfs,
    const float* __restrict__ splatTex,
    float* __restrict__ gSplatTex,
    const float4* __restrict__ gtRgbEdge
) {
    uint gidx = blockIdx.x * TILE_SIZE + threadIdx.x;
    uint gidy = blockIdx.y * TILE_SIZE + threadIdx.y;
    if (gidx >= u.width || gidy >= u.height) return;
    uint pix = gidy * u.width + gidx;
    uint tileId = blockIdx.y * u.tilesX + blockIdx.x;
    uint2 range = tileRanges[tileId];
    uint contrib = uint(outNormal[pix].w);
    if (contrib == 0u || range.x >= range.y) return;

    float2 pxf = make_float2(float(gidx) + 0.5f, float(gidy) + 0.5f);
    float3 ray = f3((pxf.x - u.cx) / u.fx, (u.cy - pxf.y) / u.fy, -1.0f);
    float3 rayUnit = norm3(ray);
    float gtz = gtDepth[pix];
    bool checkFree = (gtDepthMask[pix] != 0) && (gtz > 0.0f);
    float zCut = checkFree ? (gtz - fmaxf(0.06f, 0.05f * gtz)) : -1.0f;

    float T_final = outDepthFree[pix].w;
    float T = T_final;

    float4 drf = dRgbAndFree[pix];
    float4 dda = dDepthAndAlpha[pix];
    float4 dna = dNormAndAux[pix];
    float3 gRgb  = f3(drf.x, drf.y, drf.z);
    float  gFree = drf.w;
    float  gDNum = dda.y;
    float  gASum = dda.z;
    float3 gNorm = f3(dna.x, dna.y, dna.z);
    float  edgeW = (u.useEdgeWeight != 0u) ? gtRgbEdge[pix].w : 1.0f;
    float  gTight = (checkFree && u.tightLambda > 0.0f) ? (u.tightLambda * edgeW / float(u.width * u.height)) : 0.0f;

    float3 accumRgb   = f3(0.0f);
    float  accumDNum  = 0.0f;
    float  accumFree  = 0.0f;
    float  accumTight = 0.0f;
    float3 accumNorm  = f3(0.0f);
    uint texStride = u.texRes * u.texRes * 3u;

    uint endK = min(range.y, range.x + contrib);
    for (int k = int(endK) - 1; k >= int(range.x); --k) {
        uint sid = sortedIds[k];
        ProjectedSplat s = proj[sid];
        float dx = pxf.x - s.mean2dRad.x;
        float dy = pxf.y - s.mean2dRad.y;
        float cx = s.conicOpac.x, cy = s.conicOpac.y, cz = s.conicOpac.z;
        float power = -0.5f * (cx * dx * dx + 2.0f * cy * dx * dy + cz * dy * dy);
        if (power > 0.0f || power < -4.5f) continue;
        float G = expf(power);
        float rawAlpha = s.conicOpac.w * G;
        float alpha = fminf(0.99f, rawAlpha);
        if (alpha < (1.0f / 255.0f)) continue;

        float oneMinusA = fmaxf(1e-6f, 1.0f - alpha);
        T = T / oneMinusA;
        float w = T * alpha;

        float zCam = s.mean2dRad.w;
        float3 sCol = f3(s.colorSign.x, s.colorSign.y, s.colorSign.z);
        float3 dColBase = mul3s(gRgb, w);

        if (u.texRes > 0u && u.texWeight > 0.0f) {
            float gx, gy, wTex;
            if (computeTexUV(ray, rayUnit, tfs[sid], u.texRes, gx, gy, wTex)) {
                uint x0 = uint(floorf(gx));
                uint y0 = uint(floorf(gy));
                uint x1 = min(x0 + 1u, u.texRes - 1u);
                uint y1 = min(y0 + 1u, u.texRes - 1u);
                float fx = gx - float(x0);
                float fy = gy - float(y0);
                ulong baseOff = ulong(sid) * ulong(texStride);
                const float* tb = splatTex + baseOff;
                uint i00 = (y0 * u.texRes + x0) * 3u;
                uint i10 = (y0 * u.texRes + x1) * 3u;
                uint i01 = (y1 * u.texRes + x0) * 3u;
                uint i11 = (y1 * u.texRes + x1) * 3u;
                float3 c00 = f3(tb[i00], tb[i00 + 1u], tb[i00 + 2u]);
                float3 c10 = f3(tb[i10], tb[i10 + 1u], tb[i10 + 2u]);
                float3 c01 = f3(tb[i01], tb[i01 + 1u], tb[i01 + 2u]);
                float3 c11 = f3(tb[i11], tb[i11 + 1u], tb[i11 + 2u]);
                float3 dTex = add3(
                    add3(mul3s(c00, (1.0f - fx) * (1.0f - fy)), mul3s(c10, fx * (1.0f - fy))),
                    add3(mul3s(c01, (1.0f - fx) * fy),          mul3s(c11, fx * fy))
                );
                float effW = u.texWeight * wTex;
                float3 rawC = add3(sCol, mul3s(dTex, effW));
                sCol = clamp3(rawC, 0.0f, 1.0f);
                float3 maskC = f3(
                    (rawC.x > 0.0f && rawC.x < 1.0f) ? 1.0f : 0.0f,
                    (rawC.y > 0.0f && rawC.y < 1.0f) ? 1.0f : 0.0f,
                    (rawC.z > 0.0f && rawC.z < 1.0f) ? 1.0f : 0.0f
                );
                dColBase = mul3(dColBase, maskC);
                float3 dTexG = mul3s(dColBase, effW);
                float w00 = (1.0f - fx) * (1.0f - fy);
                float w10 = fx * (1.0f - fy);
                float w01 = (1.0f - fx) * fy;
                float w11 = fx * fy;
                float* gb = gSplatTex + baseOff;
                atomicAdd(&gb[i00 + 0u], dTexG.x * w00);
                atomicAdd(&gb[i00 + 1u], dTexG.y * w00);
                atomicAdd(&gb[i00 + 2u], dTexG.z * w00);
                atomicAdd(&gb[i10 + 0u], dTexG.x * w10);
                atomicAdd(&gb[i10 + 1u], dTexG.y * w10);
                atomicAdd(&gb[i10 + 2u], dTexG.z * w10);
                atomicAdd(&gb[i01 + 0u], dTexG.x * w01);
                atomicAdd(&gb[i01 + 1u], dTexG.y * w01);
                atomicAdd(&gb[i01 + 2u], dTexG.z * w01);
                atomicAdd(&gb[i11 + 0u], dTexG.x * w11);
                atomicAdd(&gb[i11 + 1u], dTexG.y * w11);
                atomicAdd(&gb[i11 + 2u], dTexG.z * w11);
            }
        }

        float3 sNorm = f3(s.normalPad.x, s.normalPad.y, s.normalPad.z);
        float fFree = (checkFree && zCam < zCut) ? 1.0f : 0.0f;
        float eTight = checkFree ? fabsf(zCam - gtz) : 0.0f;
        float sTight = (checkFree && zCam > gtz) ? 1.0f : ((checkFree && zCam < gtz) ? -1.0f : 0.0f);

        float3 dCol = dColBase;
        float  dZ   = w * (gDNum + gTight * sTight);
        float3 dN   = mul3s(gNorm, w);

        float dAlpha = 0.0f;
        dAlpha += dot3(gRgb,  mul3s(sub3(sCol,  accumRgb),  T));
        dAlpha += gDNum  * (T * (zCam   - accumDNum));
        dAlpha += gFree  * (T * (fFree  - accumFree));
        dAlpha += gTight * (T * (eTight - accumTight));
        dAlpha += dot3(gNorm, mul3s(sub3(sNorm, accumNorm), T));
        dAlpha += gASum  * (T_final / oneMinusA);

        accumRgb   = add3(mul3s(sCol, alpha),  mul3s(accumRgb,  1.0f - alpha));
        accumDNum  = alpha * zCam   + (1.0f - alpha) * accumDNum;
        accumFree  = alpha * fFree  + (1.0f - alpha) * accumFree;
        accumTight = alpha * eTight + (1.0f - alpha) * accumTight;
        accumNorm  = add3(mul3s(sNorm, alpha), mul3s(accumNorm, 1.0f - alpha));

        float dRawAlpha = (rawAlpha < 0.99f) ? dAlpha : 0.0f;
        float dOp = dRawAlpha * G;
        float dPower = dRawAlpha * rawAlpha;

        float dDx = -dPower * (cx * dx + cy * dy);
        float dDy = -dPower * (cy * dx + cz * dy);
        float dMeanX = -dDx;
        float dMeanY = -dDy;
        float dConicX = -0.5f * dPower * dx * dx;
        float dConicY = -1.0f * dPower * dx * dy;
        float dConicZ = -0.5f * dPower * dy * dy;

        SplatGrad2D& g = grads2d[sid];
        atomicAdd(&g.dMeanX,   dMeanX);
        atomicAdd(&g.dMeanY,   dMeanY);
        atomicAdd(&g.dConicX,  dConicX);
        atomicAdd(&g.dConicY,  dConicY);
        atomicAdd(&g.dConicZ,  dConicZ);
        atomicAdd(&g.dZCam,    dZ);
        atomicAdd(&g.dColorR,  dCol.x);
        atomicAdd(&g.dColorG,  dCol.y);
        atomicAdd(&g.dColorB,  dCol.z);
        atomicAdd(&g.dOpacity, dOp);
        atomicAdd(&g.dNormalX, dN.x);
        atomicAdd(&g.dNormalY, dN.y);
        atomicAdd(&g.dNormalZ, dN.z);
        atomicAdd(&g.hitPixels, 1u);
    }
}

// ============================================================================
// 6. Backward projection per Gaussian
// ============================================================================
extern "C" __global__ void projectBackward(
    const float* __restrict__ positions,
    const float* __restrict__ logScales,
    const float4* __restrict__ rotations,
    const float* __restrict__ opacLogits,
    const float* __restrict__ shCoeffs,
    const ProjectedSplat* __restrict__ proj,
    const SplatGrad2D* __restrict__ grads2d,
    float* __restrict__ gPositions,
    float* __restrict__ gLogScales,
    float4* __restrict__ gRotations,
    float* __restrict__ gOpacLogits,
    float* __restrict__ gShCoeffs,
    float* __restrict__ grad2dAccum,
    uint* __restrict__ grad2dCount,
    CameraUniforms u
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= u.numSplats) return;

    gPositions[3 * idx + 0] = 0.0f;
    gPositions[3 * idx + 1] = 0.0f;
    gPositions[3 * idx + 2] = 0.0f;
    gLogScales[3 * idx + 0] = 0.0f;
    gLogScales[3 * idx + 1] = 0.0f;
    gLogScales[3 * idx + 2] = 0.0f;
    gRotations[idx] = f4(0.0f, 0.0f, 0.0f, 0.0f);
    gOpacLogits[idx] = 0.0f;
    float* gSh = gShCoeffs + idx * (SH_COEFFS * 3u);
    for (uint k = 0; k < SH_COEFFS * 3u; ++k) gSh[k] = 0.0f;

    float3 rawLs = f3(logScales[3 * idx + 0], logScales[3 * idx + 1], logScales[3 * idx + 2]);
    float3 ls = clamp3(rawLs, -12.0f, 2.0f);
    float3 sc = f3(expf(ls.x), expf(ls.y), expf(ls.z));
    float invN = 1.0f / float(max(1u, u.numSplats));

    float3 regLogScaleGrad = f3(0.0f);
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

    ProjectedSplat p = proj[idx];
    if (p.meta.z == 0u) {
        gLogScales[3 * idx + 0] = regLogScaleGrad.x;
        gLogScales[3 * idx + 1] = regLogScaleGrad.y;
        gLogScales[3 * idx + 2] = regLogScaleGrad.z;
        return;
    }

    const SplatGrad2D g2 = grads2d[idx];
    if (g2.hitPixels == 0u) {
        gLogScales[3 * idx + 0] = regLogScaleGrad.x;
        gLogScales[3 * idx + 1] = regLogScaleGrad.y;
        gLogScales[3 * idx + 2] = regLogScaleGrad.z;
        return;
    }

    float2 dMean = make_float2(g2.dMeanX, g2.dMeanY);
    float3 dConic = f3(g2.dConicX, g2.dConicY, g2.dConicZ);
    float dZCam = g2.dZCam;
    float3 dCol = f3(g2.dColorR, g2.dColorG, g2.dColorB);
    float dOp = g2.dOpacity;
    float3 dNormCam = f3(g2.dNormalX, g2.dNormalY, g2.dNormalZ);

    float dNdcX = dMean.x * (0.5f * float(u.width));
    float dNdcY = dMean.y * (0.5f * float(u.height));
    grad2dAccum[idx] += sqrtf(dNdcX * dNdcX + dNdcY * dNdcY);
    grad2dCount[idx] += 1u;

    float op = p.conicOpac.w;
    gOpacLogits[idx] = dOp * op * (1.0f - op);

    float3 pos = f3(positions[3 * idx + 0], positions[3 * idx + 1], positions[3 * idx + 2]);
    float3 camPos = view_transform_pt(u.view, pos);
    float z = -camPos.z;

    float4 qRaw = rotations[idx];
    float qLen = fmaxf(1e-7f, sqrtf(qRaw.x * qRaw.x + qRaw.y * qRaw.y + qRaw.z * qRaw.z + qRaw.w * qRaw.w));
    float4 q = f4(qRaw.x / qLen, qRaw.y / qLen, qRaw.z / qLen, qRaw.w / qLen);
    mat3 R = quatToMat(q);
    mat3 M;
    M.c0 = mul3s(R.c0, sc.x);
    M.c1 = mul3s(R.c1, sc.y);
    M.c2 = mul3s(R.c2, sc.z);

    float3 dirW = norm3(view_rot_tmul(u.view, camPos));
    float b[16];
    shBasis(dirW, b);
    uint nBasis = (u.shDegree + 1u) * (u.shDegree + 1u);
    const float* sh = shCoeffs + idx * (SH_COEFFS * 3u);
    float3 rawRgb = f3(0.5f);
    for (uint k = 0; k < nBasis; ++k) {
        rawRgb = add3(rawRgb, mul3s(f3(sh[3u * k], sh[3u * k + 1u], sh[3u * k + 2u]), b[k]));
    }
    float3 dRawRgb = f3(
        rawRgb.x > 0.0f ? dCol.x : 0.0f,
        rawRgb.y > 0.0f ? dCol.y : 0.0f,
        rawRgb.z > 0.0f ? dCol.z : 0.0f
    );
    for (uint k = 0; k < nBasis; ++k) {
        gSh[3u * k + 0u] = dRawRgb.x * b[k];
        gSh[3u * k + 1u] = dRawRgb.y * b[k];
        gSh[3u * k + 2u] = dRawRgb.z * b[k];
    }

    float cx = p.conicOpac.x, cy = p.conicOpac.y, cz = p.conicOpac.z;
    float gcx = dConic.x, gcy = 0.5f * dConic.y, gcz = dConic.z;
    float t00 = cx * gcx + cy * gcy;
    float t01 = cx * gcy + cy * gcz;
    float t10 = cy * gcx + cz * gcy;
    float t11 = cy * gcy + cz * gcz;
    float gs00 = -(t00 * cx + t01 * cy);
    float gs01 = -(t00 * cy + t01 * cz);
    float gs11 = -(t10 * cy + t11 * cz);
    float gCovA = gs00;
    float gCovB = 2.0f * gs01;
    float gCovD = gs11;

    float xMin = (0.0f - u.cx) / fmaxf(1.0f, u.fx);
    float xMax = (float(u.width) - u.cx) / fmaxf(1.0f, u.fx);
    float padX = 0.15f * (xMax - xMin);
    float yMin = (u.cy - float(u.height)) / fmaxf(1.0f, u.fy);
    float yMax = u.cy / fmaxf(1.0f, u.fy);
    float padY = 0.15f * (yMax - yMin);
    float rx = camPos.x / z;
    float ry = camPos.y / z;
    bool clampX = (rx < (xMin - padX) || rx > (xMax + padX));
    bool clampY = (ry < (yMin - padY) || ry > (yMax + padY));
    float tx = clampf(rx, xMin - padX, xMax + padX) * z;
    float ty = clampf(ry, yMin - padY, yMax + padY) * z;

    float3 j0 = f3(u.fx / z, 0.0f, u.fx * tx / (z * z));
    float3 j1 = f3(0.0f, -u.fy / z, -u.fy * ty / (z * z));
    float3 t0 = view_rot_tmul(u.view, j0);
    float3 t1 = view_rot_tmul(u.view, j1);

    float3 a0 = f3(dot3(t0, M.c0), dot3(t0, M.c1), dot3(t0, M.c2));
    float3 a1 = f3(dot3(t1, M.c0), dot3(t1, M.c1), dot3(t1, M.c2));

    float3 dA0 = add3(mul3s(a0, 2.0f * gCovA), mul3s(a1, gCovB));
    float3 dA1 = add3(mul3s(a0, gCovB),        mul3s(a1, 2.0f * gCovD));

    float3 dT0 = add3(add3(mul3s(M.c0, dA0.x), mul3s(M.c1, dA0.y)), mul3s(M.c2, dA0.z));
    float3 dT1 = add3(add3(mul3s(M.c0, dA1.x), mul3s(M.c1, dA1.y)), mul3s(M.c2, dA1.z));
    float3 dJ0 = view_rot_mul(u.view, dT0);
    float3 dJ1 = view_rot_mul(u.view, dT1);

    float3 dM0 = add3(mul3s(t0, dA0.x), mul3s(t1, dA1.x));
    float3 dM1 = add3(mul3s(t0, dA0.y), mul3s(t1, dA1.y));
    float3 dM2 = add3(mul3s(t0, dA0.z), mul3s(t1, dA1.z));

    float3 dLogScale = add3(f3(
        (rawLs.x > -12.0f && rawLs.x < 2.0f) ? sc.x * dot3(R.c0, dM0) : 0.0f,
        (rawLs.y > -12.0f && rawLs.y < 2.0f) ? sc.y * dot3(R.c1, dM1) : 0.0f,
        (rawLs.z > -12.0f && rawLs.z < 2.0f) ? sc.z * dot3(R.c2, dM2) : 0.0f
    ), regLogScaleGrad);
    gLogScales[3 * idx + 0] = dLogScale.x;
    gLogScales[3 * idx + 1] = dLogScale.y;
    gLogScales[3 * idx + 2] = dLogScale.z;

    float3 dR0 = mul3s(dM0, sc.x);
    float3 dR1 = mul3s(dM1, sc.y);
    float3 dR2 = mul3s(dM2, sc.z);
    float3 dNormWorld = mul3s(view_rot_tmul(u.view, dNormCam), p.colorSign.w);
    if (p.meta.y == 0u) dR0 = add3(dR0, dNormWorld);
    else if (p.meta.y == 1u) dR1 = add3(dR1, dNormWorld);
    else dR2 = add3(dR2, dNormWorld);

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
    float dqDotQ = dqw * qw + dqx * qx + dqy * qy + dqz * qz;
    gRotations[idx] = f4(
        (dqw - qw * dqDotQ) / qLen,
        (dqx - qx * dqDotQ) / qLen,
        (dqy - qy * dqDotQ) / qLen,
        (dqz - qz * dqDotQ) / qLen
    );

    float invZ = 1.0f / z;
    float invZ2 = invZ * invZ;
    float3 dCamPos = f3(
        dMean.x * (u.fx * invZ),
        dMean.y * (-u.fy * invZ),
        dMean.x * (u.fx * camPos.x * invZ2) + dMean.y * (-u.fy * camPos.y * invZ2) - dZCam
    );

    float dzFromJ = 0.0f;
    dzFromJ += dJ0.x * (-u.fx * invZ2);
    dzFromJ += dJ1.y * ( u.fy * invZ2);
    if (!clampX) {
        dCamPos.x += dJ0.z * (u.fx * invZ2);
        dzFromJ   += dJ0.z * (-2.0f * u.fx * tx * invZ2 * invZ);
    } else {
        dzFromJ   += dJ0.z * (-u.fx * tx * invZ2 * invZ);
    }
    if (!clampY) {
        dCamPos.y += dJ1.z * (-u.fy * invZ2);
        dzFromJ   += dJ1.z * (2.0f * u.fy * ty * invZ2 * invZ);
    } else {
        dzFromJ   += dJ1.z * (u.fy * ty * invZ2 * invZ);
    }
    dCamPos.z -= dzFromJ;

    if (u.shDegree > 0u) {
        float3 camDirW = view_rot_tmul(u.view, camPos);
        float rLen = len3(camDirW);
        if (rLen > 1e-6f) {
            float x = dirW.x, y = dirW.y, zw = dirW.z;
            float3 db[16];
            db[0]  = f3(0.0f);
            db[1]  = f3(0.0f, -0.4886025119f, 0.0f);
            db[2]  = f3(0.0f, 0.0f,  0.4886025119f);
            db[3]  = f3(-0.4886025119f, 0.0f, 0.0f);
            db[4]  = f3(1.0925484306f * y, 1.0925484306f * x, 0.0f);
            db[5]  = f3(0.0f, -1.0925484306f * zw, -1.0925484306f * y);
            db[6]  = f3(-0.6307831306f * x, -0.6307831306f * y, 1.2615662612f * zw);
            db[7]  = f3(-1.0925484306f * zw, 0.0f, -1.0925484306f * x);
            db[8]  = f3(1.0925484306f * x, -1.0925484306f * y, 0.0f);
            db[9]  = f3(-3.5402615394f * x * y, -0.5900435899f * (3.0f * x * x - 3.0f * y * y), 0.0f);
            db[10] = f3(2.8906114426f * y * zw, 2.8906114426f * x * zw, 2.8906114426f * x * y);
            db[11] = f3(0.9140915990f * x * y, -0.4570457995f * (4.0f * zw * zw - x * x - 3.0f * y * y), -3.6563663960f * y * zw);
            db[12] = f3(-2.2390579956f * x * zw, -2.2390579956f * y * zw, 0.3731763326f * (6.0f * zw * zw - 3.0f * x * x - 3.0f * y * y));
            db[13] = f3(-0.4570457995f * (4.0f * zw * zw - 3.0f * x * x - y * y), 0.9140915990f * x * y, -3.6563663960f * x * zw);
            db[14] = f3(2.8906114426f * x * zw, -2.8906114426f * y * zw, 1.4453057213f * (x * x - y * y));
            db[15] = f3(-0.5900435899f * (3.0f * x * x - 3.0f * y * y), 3.5402615394f * x * y, 0.0f);
            float3 dDirW = f3(0.0f);
            for (uint k = 1u; k < nBasis; ++k) {
                float cdot = dot3(dRawRgb, f3(sh[3u * k], sh[3u * k + 1u], sh[3u * k + 2u]));
                dDirW = add3(dDirW, mul3s(db[k], cdot));
            }
            float3 dCamDirW = div3s(sub3(dDirW, mul3s(dirW, dot3(dDirW, dirW))), rLen);
            dCamPos = add3(dCamPos, view_rot_mul(u.view, dCamDirW));
        }
    }

    float3 gPos = view_rot_tmul(u.view, dCamPos);
    gPositions[3 * idx + 0] = gPos.x;
    gPositions[3 * idx + 1] = gPos.y;
    gPositions[3 * idx + 2] = gPos.z;
}

// ============================================================================
// 7. Fused Adam, SH Sparse Adam, and Sparse Texture Adam
// ============================================================================
extern "C" __global__ void adamStep(
    float* __restrict__ param,
    const float* __restrict__ grad,
    float* __restrict__ mBuf,
    float* __restrict__ vBuf,
    AdamParams p
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= p.count) return;
    float g = grad[idx];
    if (!isfinite(g)) return;
    float m = p.beta1 * mBuf[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * vBuf[idx] + (1.0f - p.beta2) * g * g;
    mBuf[idx] = m;
    vBuf[idx] = v;
    float mHat = m / p.bc1;
    float vHat = v / p.bc2;
    param[idx] -= p.lr * mHat / (sqrtf(vHat) + p.eps);
}

extern "C" __global__ void shAdamStep(
    float* __restrict__ sh,
    const float* __restrict__ grad,
    float* __restrict__ mBuf,
    float* __restrict__ vBuf,
    uint numSplats,
    uint nCoeffs,
    float lrDc,
    float lrRest,
    float beta1,
    float beta2,
    float eps,
    float bc1,
    float bc2
) {
    uint idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint total = numSplats * nCoeffs;
    if (idx >= total) return;
    uint sid = idx / nCoeffs;
    uint k = idx - sid * nCoeffs;
    uint off = sid * 48u + k;
    float g = grad[off];
    if (!isfinite(g) || g == 0.0f) return;
    float m = beta1 * mBuf[off] + (1.0f - beta1) * g;
    float v = beta2 * vBuf[off] + (1.0f - beta2) * g * g;
    mBuf[off] = m;
    vBuf[off] = v;
    float lr = (k < 3u) ? lrDc : lrRest;
    sh[off] -= lr * (m / bc1) / (sqrtf(v / bc2) + eps);
}

extern "C" __global__ void texAdamStep(
    float* __restrict__ tex,
    const float* __restrict__ grad,
    float* __restrict__ mBuf,
    float* __restrict__ vBuf,
    TexAdamParams p
) {
    ulong texelCount = ulong(p.texRes) * ulong(p.texRes);
    ulong stride = texelCount * 3ull;
    ulong total = ulong(p.numSplats) * stride;
    ulong idx = ulong(blockIdx.x) * ulong(blockDim.x) + ulong(threadIdx.x);
    if (idx >= total) return;

    ulong sid = idx / stride;
    uint rem = uint(idx - sid * stride);
    uint texel = rem / 3u;
    uint ch = rem - texel * 3u;
    uint ty = texel / p.texRes;
    uint tx = texel - ty * p.texRes;

    float val = tex[idx];
    float g = grad[idx];
    if (!isfinite(g) || g == 0.0f) return;

    g += p.l2Lambda * val;
    if (p.tvLambda > 0.0f) {
        ulong base = sid * stride;
        float lap = 0.0f;
        if (tx > 0u)            lap += val - tex[base + (ty * p.texRes + (tx - 1u)) * 3u + ch];
        if (tx + 1u < p.texRes) lap += val - tex[base + (ty * p.texRes + (tx + 1u)) * 3u + ch];
        if (ty > 0u)            lap += val - tex[base + ((ty - 1u) * p.texRes + tx) * 3u + ch];
        if (ty + 1u < p.texRes) lap += val - tex[base + ((ty + 1u) * p.texRes + tx) * 3u + ch];
        g += p.tvLambda * lap;
    }

    float m = p.beta1 * mBuf[idx] + (1.0f - p.beta1) * g;
    float v = p.beta2 * vBuf[idx] + (1.0f - p.beta2) * g * g;
    mBuf[idx] = m;
    vBuf[idx] = v;
    float mHat = m / p.bc1;
    float vHat = v / p.bc2;
    tex[idx] = clampf(val - p.lr * mHat / (sqrtf(vHat) + p.eps), -0.75f, 0.75f);
}
