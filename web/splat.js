// Zero-dependency WebGL2 3D Gaussian Splatting (.splat) renderer for iRoom.
// Works completely offline under `default-src 'self'` CSP with no CDN or npm deps.

const VS_SRC = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aQuad;
layout(location = 1) in vec3 aPos;
layout(location = 2) in vec3 aScale;
layout(location = 3) in vec4 aColor;
layout(location = 4) in vec4 aRot;

uniform mat4 uView;
uniform mat4 uProj;
uniform vec2 uViewport;
uniform vec2 uFocal;
uniform highp sampler2D uSH;
uniform bool uHasSH;

vec3 evaluateSH(int idx, vec3 dir) {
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
  vec3 rgb = vec3(0.5);
  int width = textureSize(uSH, 0).x;
  for (int i = 0; i < 16; ++i) {
    int p = 16*idx + i;
    rgb += b[i] * texelFetch(uSH, ivec2(p % width, p / width), 0).rgb;
  }
  return max(rgb, vec3(0.0));
}

out vec4 vColor;
out vec2 vLocal;

void main() {
  gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  vColor = vec4(0.0);
  vLocal = vec2(0.0);

  vec4 camPos4 = uView * vec4(aPos, 1.0);
  vec3 c = camPos4.xyz;
  if (c.z >= -0.15) return;

  vec4 clip = uProj * camPos4;
  if (clip.w <= 0.0) return;
  float lim = 1.35 * clip.w;
  if (abs(clip.x) > lim || abs(clip.y) > lim) return;

  vec4 q = aRot;
  float ql = max(1e-6, length(q));
  q /= ql;
  float w = q.x, x = q.y, y = q.z, z = q.w;
  mat3 R = mat3(
    1.0 - 2.0*(y*y + z*z), 2.0*(x*y + w*z),       2.0*(x*z - w*y),
    2.0*(x*y - w*z),       1.0 - 2.0*(x*x + z*z), 2.0*(y*z + w*x),
    2.0*(x*z + w*y),       2.0*(y*z - w*x),       1.0 - 2.0*(x*x + y*y)
  );
  mat3 M = mat3(R[0] * aScale.x, R[1] * aScale.y, R[2] * aScale.z);
  mat3 cov3D = M * transpose(M);

  float tz = c.z;
  float lx = 1.3 * (uViewport.x * 0.5 / max(1.0, uFocal.x));
  float ly = 1.3 * (uViewport.y * 0.5 / max(1.0, uFocal.y));
  float tx = clamp(c.x / tz, -lx, lx) * tz;
  float ty = clamp(c.y / tz, -ly, ly) * tz;
  mat3 W = mat3(uView);
  vec3 j0 = vec3(uFocal.x / tz, 0.0, -uFocal.x * tx / (tz * tz));
  vec3 j1 = vec3(0.0, uFocal.y / tz, -uFocal.y * ty / (tz * tz));
  vec3 t0 = transpose(W) * j0;
  vec3 t1 = transpose(W) * j1;

  float a = dot(t0, cov3D * t0) + 0.3;
  float b = dot(t0, cov3D * t1);
  float d = dot(t1, cov3D * t1) + 0.3;
  float mid = 0.5 * (a + d);
  float disc = sqrt(max(0.0, mid * mid - (a * d - b * b)));
  float lam1 = mid + disc;
  float lam2 = max(0.05, mid - disc);
  vec2 evRaw = vec2(b, lam1 - a);
  float evLen = length(evRaw);
  vec2 v1 = (evLen > 1e-6) ? (evRaw / evLen) : vec2(1.0, 0.0);
  vec2 v2 = vec2(-v1.y, v1.x);

  float r1 = min(220.0, sqrt(lam1) * 2.6);
  float r2 = min(220.0, sqrt(lam2) * 2.6);
  if (r1 < 0.35 && r2 < 0.35) return;
  vec2 offsetPx = aQuad.x * v1 * r1 + aQuad.y * v2 * r2;
  vec2 ndc = clip.xy / clip.w + offsetPx * vec2(2.0 / uViewport.x, 2.0 / uViewport.y);
  gl_Position = vec4(ndc, clip.z / clip.w, 1.0);
  vColor = aColor;
  if (uHasSH) vColor.rgb = evaluateSH(int(aColor.r), normalize(transpose(W) * c));
  vLocal = aQuad * 2.6;
}
`;

const FS_SRC = `#version 300 es
precision highp float;
in vec4 vColor;
in vec2 vLocal;
out vec4 outColor;
void main() {
  float r2 = dot(vLocal, vLocal);
  if (r2 > 6.76) discard;
  float alpha = min(0.99, vColor.a * exp(-0.5 * r2));
  if (alpha < 1.0 / 255.0) discard;
  outColor = vec4(vColor.rgb * alpha, alpha);
}
`;

const F16_LUT = new Float32Array(65536);
(function initF16LUT() {
  for (let h = 0; h < 65536; h++) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7c00) >> 10;
    const f = h & 0x03ff;
    let val;
    if (e === 0) val = (f / 1024) * Math.pow(2, -14);
    else if (e === 31) val = f ? NaN : Infinity;
    else val = (1 + f / 1024) * Math.pow(2, e - 15);
    F16_LUT[h] = s ? -val : val;
  }
})();

function compile(gl, type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}

function buildViewProj(walk, aspect) {
  const fovY = (aspect < 1 ? 80 : 62) * Math.PI / 180;
  const f = 1 / Math.tan(fovY / 2);
  const near = 0.08, far = 60;
  const proj = new Float32Array([
    f / aspect, 0, 0, 0,
    0, f, 0, 0,
    0, 0, (far + near) / (near - far), -1,
    0, 0, (2 * far * near) / (near - far), 0,
  ]);
  const cy = Math.cos(walk.yaw), sy = Math.sin(walk.yaw);
  const cp = Math.cos(walk.pitch), sp = Math.sin(walk.pitch);
  // Camera-to-world R = Ry(yaw) * Rx(pitch), then invert (transpose for rotation)
  const r00 = cy, r01 = sy * sp, r02 = sy * cp;
  const r10 = 0,  r11 = cp,      r12 = -sp;
  const r20 = -sy, r21 = cy * sp, r22 = cy * cp;
  const tx = walk.x, ty = walk.y, tz = walk.z;
  const view = new Float32Array([
    r00, r01, r02, 0,
    r10, r11, r12, 0,
    r20, r21, r22, 0,
    -(r00*tx + r10*ty + r20*tz),
    -(r01*tx + r11*ty + r21*tz),
    -(r02*tx + r12*ty + r22*tz),
    1,
  ]);
  const fwd = [-r02, -r12, -r22];
  return { view, proj, fwd };
}

export function createSplatRenderer(canvas, mediaLoader) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, powerPreference: "high-performance" });
  if (!gl) return null;

  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VS_SRC));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, FS_SRC));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.warn("Splat shader link error", gl.getProgramInfoLog(prog));
    return null;
  }

  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
  const quadBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

  const instBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
  // Expanded float32 layout (56B/splat): pos(3f) + scale(3f) + color(4f) + rot(4f)
  const STRIDE = 56;
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, STRIDE, 0);
  gl.vertexAttribDivisor(1, 1);
  gl.enableVertexAttribArray(2);
  gl.vertexAttribPointer(2, 3, gl.FLOAT, false, STRIDE, 12);
  gl.vertexAttribDivisor(2, 1);
  gl.enableVertexAttribArray(3);
  gl.vertexAttribPointer(3, 4, gl.FLOAT, false, STRIDE, 24);
  gl.vertexAttribDivisor(3, 1);
  gl.enableVertexAttribArray(4);
  gl.vertexAttribPointer(4, 4, gl.FLOAT, false, STRIDE, 40);
  gl.vertexAttribDivisor(4, 1);
  gl.bindVertexArray(null);

  const uView = gl.getUniformLocation(prog, "uView");
  const uProj = gl.getUniformLocation(prog, "uProj");
  const uViewport = gl.getUniformLocation(prog, "uViewport");
  const uFocal = gl.getUniformLocation(prog, "uFocal");

  const shTexture = gl.createTexture();
  const uHasSH = gl.getUniformLocation(prog, "uHasSH");
  let hasSH = false;
  let activeId = null;
  let count = 0;
  let rawFloats = null;
  let sortedFloats = null;
  let positions = null;
  let lastSort = null;

  async function ensureLoaded(id) {
    if (activeId === id) return;
    activeId = id;
    count = 0;
    const url = await mediaLoader(id);
    if (!url || activeId !== id) return;
    const resp = await fetch(url);
    const buf = await resp.arrayBuffer();
    if (activeId !== id || buf.byteLength < 32 || buf.byteLength % 32 !== 0) return;
    const magic = new Uint8Array(buf, 0, 4);
    const isIRGS = buf.byteLength >= 64 && magic[0] === 73 && magic[1] === 82 && magic[2] === 71 && magic[3] === 83;
    const header = isIRGS ? 32 : 0;
    const dv = new DataView(buf);
    const version = isIRGS ? dv.getUint32(4, true) : 0;
    let n = 0;
    let stride = 32;
    if (isIRGS && version === 3) {
      n = dv.getUint32(8, true);
      const texRes = dv.getUint32(12, true);
      const flags = dv.getUint32(16, true);
      if (n <= 0 || ![0, 4, 8, 16].includes(texRes) || (flags & ~1) !== 0) return;
      hasSH = (flags & 1) !== 0;
      stride = hasSH ? 128 : 32;
      const rawLen = 32 + n * stride + n * texRes * texRes * 3;
      const expected = rawLen + ((32 - (rawLen % 32)) % 32);
      if (buf.byteLength !== expected) return;
    } else {
      hasSH = version === 2;
      stride = hasSH ? 128 : 32;
      n = (buf.byteLength - header) / stride;
      if (isIRGS && (![1, 2].includes(version) || dv.getUint32(8, true) !== n)) return;
    }
    const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    const width = hasSH ? Math.min(limit, 8192, 16*n) : 1;
    const height = hasSH ? Math.ceil(n*16 / width) : 1;
    if (height > limit) return;
    const sh = new Uint16Array(width * height * 3);
    const half = new Uint16Array(buf);
    count = n;
    rawFloats = new Float32Array(count * 14);
    sortedFloats = new Float32Array(count * 14);
    positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const off = header + i * stride;
      const dst = i * 14;
      const x = dv.getFloat32(off, true);
      const y = dv.getFloat32(off + 4, true);
      const z = dv.getFloat32(off + 8, true);
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
      rawFloats[dst] = x;
      rawFloats[dst + 1] = y;
      rawFloats[dst + 2] = z;
      if (isIRGS) {
        rawFloats[dst + 3] = F16_LUT[dv.getUint16(off + 12, true)];
        rawFloats[dst + 4] = F16_LUT[dv.getUint16(off + 14, true)];
        rawFloats[dst + 5] = F16_LUT[dv.getUint16(off + 16, true)];
        // SH data stays on the GPU. Sort the original index in the unused red slot.
        if (hasSH) sh.set(half.subarray(off/2 + 16, off/2 + 64), i*48);
        rawFloats[dst + 6] = hasSH ? i : dv.getUint8(off + 28) / 255;
        rawFloats[dst + 7] = dv.getUint8(off + 29) / 255;
        rawFloats[dst + 8] = dv.getUint8(off + 30) / 255;
        rawFloats[dst + 9] = F16_LUT[dv.getUint16(off + 18, true)];
        rawFloats[dst + 10] = F16_LUT[dv.getUint16(off + 20, true)];
        rawFloats[dst + 11] = F16_LUT[dv.getUint16(off + 22, true)];
        rawFloats[dst + 12] = F16_LUT[dv.getUint16(off + 24, true)];
        rawFloats[dst + 13] = F16_LUT[dv.getUint16(off + 26, true)];
      } else {
        rawFloats[dst + 3] = dv.getFloat32(off + 12, true);
        rawFloats[dst + 4] = dv.getFloat32(off + 16, true);
        rawFloats[dst + 5] = dv.getFloat32(off + 20, true);
        rawFloats[dst + 6] = dv.getUint8(off + 24) / 255;
        rawFloats[dst + 7] = dv.getUint8(off + 25) / 255;
        rawFloats[dst + 8] = dv.getUint8(off + 26) / 255;
        rawFloats[dst + 9] = dv.getUint8(off + 27) / 255;
        rawFloats[dst + 10] = (dv.getUint8(off + 28) - 128) / 128;
        rawFloats[dst + 11] = (dv.getUint8(off + 29) - 128) / 128;
        rawFloats[dst + 12] = (dv.getUint8(off + 30) - 128) / 128;
        rawFloats[dst + 13] = (dv.getUint8(off + 31) - 128) / 128;
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, rawFloats, gl.DYNAMIC_DRAW);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 2);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB16F, width, height, 0, gl.RGB, gl.HALF_FLOAT, sh);
    lastSort = null;
  }

  function sortBackToFront(walk, fwd) {
    if (!count || !positions) return;
    const buckets = 32768;
    const depths = new Float32Array(count);
    let minD = Infinity, maxD = -Infinity;
    const cx = walk.x, cy = walk.y, cz = walk.z;
    const fx = fwd[0], fy = fwd[1], fz = fwd[2];
    for (let i = 0; i < count; i++) {
      const d = (positions[i * 3] - cx) * fx + (positions[i * 3 + 1] - cy) * fy + (positions[i * 3 + 2] - cz) * fz;
      depths[i] = d;
      if (d < minD) minD = d;
      if (d > maxD) maxD = d;
    }
    const invSpan = (buckets - 1) / Math.max(1e-4, maxD - minD);
    const counts = new Int32Array(buckets);
    for (let i = 0; i < count; i++) {
      const b = Math.max(0, Math.min(buckets - 1, buckets - 1 - ((depths[i] - minD) * invSpan | 0)));
      counts[b]++;
    }
    const offsets = new Int32Array(buckets);
    let sum = 0;
    for (let b = 0; b < buckets; b++) { offsets[b] = sum; sum += counts[b]; }
    for (let i = 0; i < count; i++) {
      const b = Math.max(0, Math.min(buckets - 1, buckets - 1 - ((depths[i] - minD) * invSpan | 0)));
      const dstIdx = offsets[b]++ * 14;
      const srcIdx = i * 14;
      for (let k = 0; k < 14; k++) sortedFloats[dstIdx + k] = rawFloats[srcIdx + k];
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, sortedFloats);
    lastSort = { x: walk.x, y: walk.y, z: walk.z, fx, fy, fz };
  }

  return {
    render(id, w, h, ratio, walk) {
      if (activeId !== id) ensureLoaded(id);
      const scale = Math.min(ratio, 2, 2880 / Math.max(w, h));
      const pw = Math.round(w * scale), ph = Math.round(h * scale);
      if (canvas.width !== pw || canvas.height !== ph) {
        canvas.width = pw;
        canvas.height = ph;
      }
      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0.08, 0.09, 0.10, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      if (!count) return false;

      const { view, proj, fwd } = buildViewProj(walk, pw / ph);
      const moved = !lastSort || Math.hypot(walk.x - lastSort.x, walk.y - lastSort.y, walk.z - lastSort.z) > 0.04;
      const turned = !lastSort || (1 - (fwd[0] * lastSort.fx + fwd[1] * lastSort.fy + fwd[2] * lastSort.fz)) > 0.003;
      if (moved || turned) sortBackToFront(walk, fwd);

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, shTexture);
      gl.uniform1i(uHasSH, hasSH ? 1 : 0);
      gl.uniformMatrix4fv(uView, false, view);
      gl.uniformMatrix4fv(uProj, false, proj);
      gl.uniform2f(uViewport, pw, ph);
      gl.uniform2f(uFocal, proj[0] * pw * 0.5, proj[5] * ph * 0.5);
      gl.bindVertexArray(vao);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
      gl.bindVertexArray(null);
      return true;
    },
    dispose() {
      gl.deleteTexture(shTexture);
      gl.deleteBuffer(quadBuf);
      gl.deleteBuffer(instBuf);
      gl.deleteVertexArray(vao);
      gl.deleteProgram(prog);
    },
  };
}
