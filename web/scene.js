"use strict";

// 房间与家具统一使用米制世界坐标。视角只影响投影，不改写采集数据。
function footprint({ x, z, yaw }, { width, depth }) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => ({
    x: x + (a * width * c + b * depth * s) / 2,
    z: z + (b * depth * c - a * width * s) / 2
  }));
}

function contains(points, x, y) {
  let inside = false;
  points.forEach(([a, b], i) => {
    const [c, d] = points[(i + 1) % points.length];
    if ((b > y) !== (d > y) && x < a + (y - b) * (c - a) / (d - b)) inside = !inside;
  });
  return inside;
}

function roomFloor(room) {
  const walls = room.surfaces.filter(s => s.kind === "wall").map(s => s.pose.y - s.size.height / 2).sort((a, b) => a - b);
  if (walls.length) return walls[Math.floor(walls.length / 2)];
  const openings = room.surfaces.filter(s => s.kind === "door" || s.kind === "opening").map(s => s.pose.y - s.size.height / 2);
  if (openings.length) return Math.min(...openings);
  return Math.min(0, ...room.furniture.map(f => f.pose.y - f.size.height / 2));
}

function roomCenter(polygon) {
  if (!polygon.length) return { x: 0, z: 0 };
  let area = 0, cx = 0, cz = 0;
  for (let i = 0; i < polygon.length; i++) {
    const a = polygon[i], b = polygon[(i + 1) % polygon.length];
    const c = a.x * b.z - b.x * a.z;
    area += c;
    cx += (a.x + b.x) * c;
    cz += (a.z + b.z) * c;
  }
  if (Math.abs(area) < 1e-6) {
    return {
      x: polygon.reduce((s, p) => s + p.x, 0) / polygon.length,
      z: polygon.reduce((s, p) => s + p.z, 0) / polygon.length
    };
  }
  return { x: cx / (3 * area), z: cz / (3 * area) };
}

function pointInPoly(poly, x, z) {
  return contains(poly.map(p => [p.x, p.z]), x, z);
}

// 将世界坐标偏移转换到 surface 局部坐标系（x 沿墙宽，z 沿墙法线）。
function surfaceOffset(surface, pose) {
  const dx = pose.x - surface.pose.x, dz = pose.z - surface.pose.z;
  const c = Math.cos(surface.pose.yaw), s = Math.sin(surface.pose.yaw);
  return { x: dx * c - dz * s, y: pose.y - surface.pose.y, z: dx * s + dz * c };
}

// 在墙的局部 x-y 平面裁出门窗和开口，返回实心矩形面板数组。
function wallPanels(surface, apertures) {
  let panels = [{
    x0: -surface.size.width / 2, x1: surface.size.width / 2,
    y0: -surface.size.height / 2, y1: surface.size.height / 2
  }];
  const depthTol = Math.max(0.14, surface.size.depth / 2 + 0.04);
  for (const ap of apertures) {
    const d = surfaceOffset(surface, ap.pose);
    if (Math.abs(d.z) > depthTol || Math.abs(Math.cos(ap.pose.yaw - surface.pose.yaw)) < 0.96) continue;
    const hx0 = d.x - ap.size.width / 2, hx1 = d.x + ap.size.width / 2;
    const hy0 = d.y - ap.size.height / 2, hy1 = d.y + ap.size.height / 2;
    const next = [];
    for (const p of panels) {
      const cx0 = Math.max(p.x0, hx0), cx1 = Math.min(p.x1, hx1);
      const cy0 = Math.max(p.y0, hy0), cy1 = Math.min(p.y1, hy1);
      if (cx0 >= cx1 || cy0 >= cy1) {
        next.push(p);
        continue;
      }
      if (cx0 - p.x0 > 0.005) next.push({ x0: p.x0, x1: cx0, y0: p.y0, y1: p.y1 });
      if (p.x1 - cx1 > 0.005) next.push({ x0: cx1, x1: p.x1, y0: p.y0, y1: p.y1 });
      if (cy0 - p.y0 > 0.005) next.push({ x0: cx0, x1: cx1, y0: p.y0, y1: cy0 });
      if (p.y1 - cy1 > 0.005) next.push({ x0: cx0, x1: cx1, y0: cy1, y1: p.y1 });
    }
    panels = next;
  }
  return panels;
}

function surfaceToWorld(surface, lx, ly, lz) {
  const c = Math.cos(surface.pose.yaw), s = Math.sin(surface.pose.yaw);
  return {
    x: surface.pose.x + lx * c + lz * s,
    y: surface.pose.y + ly,
    z: surface.pose.z - lx * s + lz * c
  };
}

function polyCross(a, b, c) {
  return (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);
}

function segCrosses(a, b, c, d) {
  const s1 = polyCross(a, b, c), s2 = polyCross(a, b, d);
  const s3 = polyCross(c, d, a), s4 = polyCross(c, d, b);
  return ((s1 > 1e-6 && s2 < -1e-6) || (s1 < -1e-6 && s2 > 1e-6)) &&
    ((s3 > 1e-6 && s4 < -1e-6) || (s3 < -1e-6 && s4 > 1e-6));
}

function polygonsOverlap(a, b) {
  for (let i = 0; i < a.length; i++) {
    const p1 = a[i], p2 = a[(i + 1) % a.length];
    for (let j = 0; j < b.length; j++) {
      const q1 = b[j], q2 = b[(j + 1) % b.length];
      if (segCrosses(p1, p2, q1, q2)) return true;
    }
  }
  const ca = roomCenter(a), cb = roomCenter(b);
  if (pointInPoly(b, ca.x, ca.z) || pointInPoly(a, cb.x, cb.z)) return true;
  const inset = poly => {
    const c = roomCenter(poly);
    return poly.map(p => ({ x: p.x + (c.x - p.x) * 0.04, z: p.z + (c.z - p.z) * 0.04 }));
  };
  return inset(a).some(p => pointInPoly(b, p.x, p.z)) || inset(b).some(p => pointInPoly(a, p.x, p.z));
}

function findSpawnPoint(room) {
  const floor = roomFloor(room);
  const center = roomCenter(room.polygon);
  const xs = room.polygon.map(p => p.x), zs = room.polygon.map(p => p.z);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minZ = Math.min(...zs), maxZ = Math.max(...zs);
  function isClear(x, z, pad = 0.38) {
    if (!pointInPoly(room.polygon, x, z)) return false;
    for (const f of room.furniture) {
      const dx = x - f.pose.x, dz = z - f.pose.z;
      const c = Math.cos(f.pose.yaw), s = Math.sin(f.pose.yaw);
      const lx = dx * c - dz * s, lz = dx * s + dz * c;
      if (Math.abs(lx) < f.size.width / 2 + pad && Math.abs(lz) < f.size.depth / 2 + pad) return false;
    }
    return true;
  }
  let best = { x: center.x, z: center.z, y: floor + 1.6 };
  if (room.sampleSpawn && isClear(room.sampleSpawn.x, room.sampleSpawn.z)) {
    return { ...room.sampleSpawn, y: floor + 1.6 };
  }
  if (isClear(center.x, center.z, 0.38)) return best;
  for (const pad of [0.38, 0.25]) {
    let bestDist = Infinity;
    let found = false;
    for (let gx = minX + 0.35; gx <= maxX - 0.35; gx += 0.28) {
      for (let gz = minZ + 0.35; gz <= maxZ - 0.35; gz += 0.28) {
        if (isClear(gx, gz, pad)) {
          const d = Math.hypot(gx - center.x, gz - center.z);
          if (d < bestDist) {
            bestDist = d;
            best = { x: gx, z: gz, y: floor + 1.6 };
            found = true;
          }
        }
      }
    }
    if (found) return best;
  }
  return best;
}

function mixHex(a, b, t) {
  const k = Math.max(0, Math.min(1, t));
  const pa = [1, 3, 5].map(i => parseInt(a.slice(i, i + 2), 16));
  const pb = [1, 3, 5].map(i => parseInt(b.slice(i, i + 2), 16));
  return "#" + [0, 1, 2].map(i => Math.round(pa[i] + (pb[i] - pa[i]) * k).toString(16).padStart(2, "0")).join("");
}

function hexRgb(hex) {
  return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
}

// 耳切法剖分任意简单多边形（含 L 型等凹房间），返回顶点索引三元组。
function earClip(poly) {
  const n = poly.length;
  if (n < 3) return [];
  const cross = (i, j, k) => (poly[j].x - poly[i].x) * (poly[k].z - poly[i].z) -
    (poly[j].z - poly[i].z) * (poly[k].x - poly[i].x);
  const ring = poly.map((_, i) => i);
  let area = 0;
  for (let i = 1; i < n - 1; i++) area += cross(0, i, i + 1);
  if (area > 0) ring.reverse();
  const tris = [];
  const eps = 1e-8;
  while (ring.length >= 3) {
    const len = ring.length;
    let cut = false;
    for (let i = 0; i < len; i++) {
      const a = ring[(i + len - 1) % len], b = ring[i], c = ring[(i + 1) % len];
      const turn = cross(a, b, c);
      if (Math.abs(turn) <= eps) {
        ring.splice(i, 1);
        cut = true;
        break;
      }
      if (turn >= 0) continue;
      let blocked = false;
      for (const p of ring) {
        if (p !== a && p !== b && p !== c &&
            cross(a, b, p) <= eps && cross(b, c, p) <= eps && cross(c, a, p) <= eps) {
          blocked = true;
          break;
        }
      }
      if (!blocked) {
        tris.push(a, b, c);
        ring.splice(i, 1);
        cut = true;
        break;
      }
    }
    if (!cut) return [];
  }
  return tris;
}

// 精确 3D 射线与旋转包围盒（OBB）求交，用于 WebGL 漫游模式点选家具。
function pickFurniture3D(px, py, w, h, walk, rooms, active, poses) {
  const focal = (h / 2) / Math.tan(Math.PI / 6);
  const cx = (px - w / 2) / focal;
  const cy_s = -(py - h / 2) / focal;
  const cz = 1;
  const cp = Math.cos(walk.pitch), sp = Math.sin(walk.pitch);
  const hy = cy_s * cp + cz * sp;
  const hz = -cy_s * sp + cz * cp;
  const cy = Math.cos(walk.yaw), sy = Math.sin(walk.yaw);
  const dx = cx * cy - hz * sy;
  const dz = -cx * sy - hz * cy;
  const dy = hy;
  const len = Math.hypot(dx, dy, dz) || 1;
  const rd = { x: dx / len, y: dy / len, z: dz / len };
  const ro = { x: walk.x, y: walk.y, z: walk.z };

  let best = null, bestT = Infinity;
  for (const r of rooms) {
    const floor = roomFloor(r);
    for (const f of r.furniture) {
      const moved = r === active && poses && Object.hasOwn(poses, f.id);
      const pose = moved ? poses[f.id] : f.pose;
      const baseY = Math.max(floor, pose.y - f.size.height / 2);
      const centerY = baseY + f.size.height / 2;
      const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
      const ox = ro.x - pose.x, oy = ro.y - centerY, oz = ro.z - pose.z;
      const lo = [ox * c - oz * s, oy, ox * s + oz * c];
      const ld = [rd.x * c - rd.z * s, rd.y, rd.x * s + rd.z * c];
      const half = [f.size.width / 2, f.size.height / 2, f.size.depth / 2];
      let tmin = 0.08, tmax = bestT;
      let hit = true;
      for (let i = 0; i < 3; i++) {
        if (Math.abs(ld[i]) < 1e-6) {
          if (lo[i] < -half[i] || lo[i] > half[i]) { hit = false; break; }
        } else {
          let t1 = (-half[i] - lo[i]) / ld[i];
          let t2 = (half[i] - lo[i]) / ld[i];
          if (t1 > t2) { const tmp = t1; t1 = t2; t2 = tmp; }
          tmin = Math.max(tmin, t1);
          tmax = Math.min(tmax, t2);
          if (tmin > tmax) { hit = false; break; }
        }
      }
      if (hit && tmin < bestT) {
        bestT = tmin;
        best = { room: r, f };
      }
    }
  }
  return best;
}

// 零依赖 WebGL 1.0 PBR 写实建筑渲染器（GGX 镜面反射、程序化纹理、多部件家具、每房间暖光点光源、软接触阴影、ACES 色调映射）。
function createWebGLWalk(overlayCanvas) {
  const parent = overlayCanvas.parentElement;
  if (!parent || typeof document.createElement !== "function") return null;
  const glCanvas = document.createElement("canvas");
  glCanvas.className = "walk-gl";
  glCanvas.hidden = true;
  if (typeof glCanvas.setAttribute === "function") glCanvas.setAttribute("aria-hidden", "true");
  const gl = glCanvas.getContext && (glCanvas.getContext("webgl", { antialias: true, alpha: false }) ||
    glCanvas.getContext("experimental-webgl", { antialias: true, alpha: false }));
  if (!gl) return null;
  if (typeof parent.insertBefore === "function") parent.insertBefore(glCanvas, overlayCanvas);
  else if (typeof parent.append === "function") parent.append(glCanvas);

  const highFrag = !!(gl.getShaderPrecisionFormat && gl.getShaderPrecisionFormat(gl.FRAGMENT_SHADER, gl.HIGH_FLOAT)?.precision);
  const fPrec = highFrag ? "highp" : "mediump";

  const vertSrc = `
    precision ${fPrec} float;
    attribute vec3 aPos;
    attribute vec3 aNorm;
    attribute vec2 aUV;
    attribute vec4 aCol;
    uniform vec3 uCamPos;
    uniform vec2 uYaw;
    uniform vec2 uPitch;
    uniform float uAspect;
    varying vec3 vWorldPos;
    varying vec3 vNorm;
    varying vec2 vUV;
    varying vec4 vCol;
    varying float vDist;
    void main() {
      vec3 r = aPos - uCamPos;
      float hx = r.x * uYaw.x - r.z * uYaw.y;
      float hz = -r.x * uYaw.y - r.z * uYaw.x;
      float vy = r.y * uPitch.x - hz * uPitch.y;
      float vz = r.y * uPitch.y + hz * uPitch.x;
      float f = 1.7320508; // 60 deg vertical FOV
      float near = 0.08;
      float far = 60.0;
      float cx = hx * (f / uAspect);
      float cy = vy * f;
      float cz = vz * ((far + near) / (far - near)) - (2.0 * far * near) / (far - near);
      gl_Position = vec4(cx, cy, cz, vz);
      vWorldPos = aPos;
      vNorm = aNorm;
      vUV = aUV;
      vCol = aCol;
      vDist = length(r);
    }
  `;
  const fragSrc = `
    precision ${fPrec} float;
    uniform sampler2D uTex;
    uniform vec3 uCamPos;
    uniform float uRough;
    uniform float uMetal;
    uniform float uEmissive;
    uniform float uUnlit;
    uniform float uCeilY;
    uniform float uFloorY;
    uniform vec4 uLights[8];
    varying vec3 vWorldPos;
    varying vec3 vNorm;
    varying vec2 vUV;
    varying vec4 vCol;
    varying float vDist;

    vec3 acesFilm(vec3 x) {
      return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
    }

    float ggxSpec(vec3 n, vec3 v, vec3 l, float rough) {
      vec3 h = normalize(v + l);
      float ndh = max(dot(n, h), 0.0);
      float a = rough * rough;
      float a2 = max(a * a, 0.002);
      float denom = ndh * ndh * (a2 - 1.0) + 1.0;
      return a2 / max(3.14159 * denom * denom, 0.001);
    }

    void main() {
      vec4 texSample = texture2D(uTex, vUV);
      if (uUnlit > 0.5) {
        gl_FragColor = vec4(texSample.rgb * vCol.rgb, texSample.a * vCol.a);
        return;
      }

      vec3 albedo = pow(max(texSample.rgb * vCol.rgb, vec3(0.001)), vec3(2.2));
      float alpha = texSample.a * vCol.a;
      vec3 n = normalize(vNorm + vec3(0.0, 0.0001, 0.0));
      vec3 v = normalize(uCamPos - vWorldPos);
      // 保证双面法线朝向相机，避免内墙背光发黑。
      if (dot(n, v) < 0.0) n = -n;

      float rough = clamp(uRough, 0.06, 0.99);
      vec3 f0 = mix(vec3(0.04), albedo, uMetal);
      vec3 diffCol = albedo * (1.0 - uMetal * 0.92);

      // 模拟间接光照（天空冷蓝光 + 木地板暖色反弹）及壁脚/顶角环境光遮蔽（AO）
      float hemi = n.y * 0.5 + 0.5;
      vec3 bounce = mix(vec3(0.38, 0.31, 0.23), vec3(0.54, 0.62, 0.72), hemi);
      float hFrac = clamp(vWorldPos.y - uFloorY, 0.0, 4.0);
      float bottomAO = mix(0.56, 1.0, smoothstep(0.0, 0.48, hFrac));
      float topAO = mix(1.0, 0.68, smoothstep(uCeilY - 0.45, uCeilY, vWorldPos.y));
      float isVert = 1.0 - abs(n.y);
      float ao = mix(1.0, bottomAO * topAO, isVert);

      vec3 lit = diffCol * bounce * 0.62 * ao;

      // 柔和自然日光（主光 + 补光），增强墙面明暗立体感
      vec3 sunDir = normalize(vec3(0.46, 0.74, -0.49));
      float ndlSun = max(dot(n, sunDir), 0.0);
      float specSun = ggxSpec(n, v, sunDir, rough) * (0.32 + 0.68 * uMetal);
      lit += (diffCol * ndlSun * 0.78 + f0 * specSun * ndlSun * 0.75) * vec3(1.10, 1.00, 0.86);

      vec3 fillDir = normalize(vec3(-0.56, 0.34, 0.62));
      float ndlFill = max(dot(n, fillDir), 0.0);
      lit += diffCol * ndlFill * 0.24 * vec3(0.78, 0.89, 1.0);

      // 每房间暖光筒灯点光源（真实距离衰减 + 高光）
      for (int i = 0; i < 8; i++) {
        float intensity = uLights[i].w;
        vec3 toL = uLights[i].xyz - vWorldPos;
        float dist2 = dot(toL, toL) + 0.35;
        vec3 lDir = toL * inversesqrt(dist2);
        float ndl = max(dot(n, lDir), 0.0);
        float atten = intensity / (1.0 + dist2 * 0.40);
        float spec = ggxSpec(n, v, lDir, rough);
        lit += (diffCol * ndl + f0 * spec * ndl * 0.95) * vec3(1.08, 0.92, 0.72) * atten;
      }

      // 简化环境反射，让金属龙头、镜面、电视屏、大理石和瓷砖呈现通透质感
      vec3 rDir = reflect(-v, n);
      float envH = rDir.y * 0.5 + 0.5;
      vec3 envCol = mix(vec3(0.40, 0.33, 0.26), vec3(0.84, 0.92, 1.0), envH);
      float fresnel = pow(max(1.0 - max(dot(n, v), 0.0), 0.0), 4.0);
      float reflStrength = (1.0 - rough) * (0.30 + 0.70 * max(uMetal, fresnel));
      lit += mix(vec3(0.04), albedo, uMetal) * envCol * reflStrength * 0.92;

      // 自发光（灯罩、筒灯、日光窗景）
      lit += albedo * uEmissive;

      // 轻微空气透视雾，增强大空间纵深感
      float fog = clamp((vDist - 6.5) / 24.0, 0.0, 0.22);
      vec3 fogCol = pow(vec3(0.88, 0.89, 0.86), vec3(2.2));
      lit = mix(lit, fogCol, fog);

      // ACES Filmic 色调映射 + sRGB 伽马校正
      vec3 mapped = acesFilm(lit * 1.18);
      vec3 srgb = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));
      gl_FragColor = vec4(srgb, alpha);
    }
  `;

  function compile(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      if (typeof console !== "undefined" && console.warn) console.warn("WebGL shader error:", gl.getShaderInfoLog(sh));
      return null;
    }
    return sh;
  }
  function fail() {
    if (typeof glCanvas.remove === "function") glCanvas.remove();
    return null;
  }
  const vs = compile(gl.VERTEX_SHADER, vertSrc);
  const fs = compile(gl.FRAGMENT_SHADER, fragSrc);
  if (!vs || !fs) return fail();
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    if (typeof console !== "undefined" && console.warn) console.warn("WebGL link error:", gl.getProgramInfoLog(prog));
    return fail();
  }

  const locPos = gl.getAttribLocation(prog, "aPos");
  const locNorm = gl.getAttribLocation(prog, "aNorm");
  const locUV = gl.getAttribLocation(prog, "aUV");
  const locCol = gl.getAttribLocation(prog, "aCol");
  const uCamPos = gl.getUniformLocation(prog, "uCamPos");
  const uYaw = gl.getUniformLocation(prog, "uYaw");
  const uPitch = gl.getUniformLocation(prog, "uPitch");
  const uAspect = gl.getUniformLocation(prog, "uAspect");
  const uTex = gl.getUniformLocation(prog, "uTex");
  const uRough = gl.getUniformLocation(prog, "uRough");
  const uMetal = gl.getUniformLocation(prog, "uMetal");
  const uEmissive = gl.getUniformLocation(prog, "uEmissive");
  const uUnlit = gl.getUniformLocation(prog, "uUnlit");
  const uCeilY = gl.getUniformLocation(prog, "uCeilY");
  const uFloorY = gl.getUniformLocation(prog, "uFloorY");
  const uLightLocs = Array.from({ length: 8 }, (_, i) => gl.getUniformLocation(prog, `uLights[${i}]`));

  const hasMatLib = typeof createMaterialLibrary === "function";
  const mats = hasMatLib ? createMaterialLibrary(gl) : null;
  const fallbackTex = mats ? null : (() => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));
    return t;
  })();

  let batches = [];
  let roomLights = [];
  let sceneFloorY = 0, sceneCeilY = 2.8;
  let lastKey = "";

  function pushVert(arr, x, y, z, nx, ny, nz, u, v, r, g, b, a) {
    arr.push(x, y, z, nx, ny, nz, u, v, r, g, b, a);
  }
  function pushQuadUV(arr, p0, p1, p2, p3, n, uScale, vScale, rgb, a = 1) {
    pushVert(arr, p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0, rgb[0], rgb[1], rgb[2], a);
    pushVert(arr, p1[0], p1[1], p1[2], n[0], n[1], n[2], uScale, 0, rgb[0], rgb[1], rgb[2], a);
    pushVert(arr, p2[0], p2[1], p2[2], n[0], n[1], n[2], uScale, vScale, rgb[0], rgb[1], rgb[2], a);
    pushVert(arr, p0[0], p0[1], p0[2], n[0], n[1], n[2], 0, 0, rgb[0], rgb[1], rgb[2], a);
    pushVert(arr, p2[0], p2[1], p2[2], n[0], n[1], n[2], uScale, vScale, rgb[0], rgb[1], rgb[2], a);
    pushVert(arr, p3[0], p3[1], p3[2], n[0], n[1], n[2], 0, vScale, rgb[0], rgb[1], rgb[2], a);
  }

  function pushBox(arr, c, size, yaw, rgb, tileScale = 1, alpha = 1, fitUV = false) {
    const hw = size[0] / 2, hh = size[1] / 2, hd = size[2] / 2;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const pt = (lx, ly, lz) => [c[0] + lx * cy + lz * sy, c[1] + ly, c[2] - lx * sy + lz * cy];
    const p000 = pt(-hw, -hh, -hd), p100 = pt(hw, -hh, -hd), p101 = pt(hw, -hh, hd), p001 = pt(-hw, -hh, hd);
    const p010 = pt(-hw, hh, -hd), p110 = pt(hw, hh, -hd), p111 = pt(hw, hh, hd), p011 = pt(-hw, hh, hd);
    const uX = fitUV ? 1 : size[0] * tileScale;
    const uY = fitUV ? 1 : size[1] * tileScale;
    const uZ = fitUV ? 1 : size[2] * tileScale;
    pushQuadUV(arr, p001, p101, p111, p011, [sy, 0, cy], uX, uY, rgb, alpha);
    pushQuadUV(arr, p100, p000, p010, p110, [-sy, 0, -cy], uX, uY, rgb, alpha);
    pushQuadUV(arr, p101, p100, p110, p111, [cy, 0, -sy], uZ, uY, rgb, alpha);
    pushQuadUV(arr, p000, p001, p011, p010, [-cy, 0, sy], uZ, uY, rgb, alpha);
    pushQuadUV(arr, p011, p111, p110, p010, [0, 1, 0], uX, uZ, rgb, alpha);
    pushQuadUV(arr, p000, p100, p101, p001, [0, -1, 0], uX, uZ, rgb, alpha);
  }

  function rebuild(rooms, active, selected, poses) {
    // 释放旧缓冲避免切换房间或选中时泄漏显存
    for (const b of batches) gl.deleteBuffer(b.buf);
    batches = [];
    roomLights = [];

    const buckets = new Map();
    const bucketOf = matName => {
      if (!buckets.has(matName)) buckets.set(matName, []);
      return buckets.get(matName);
    };
    const matInfo = matName => (mats && mats[matName]) || { tex: fallbackTex, rough: 0.7, metal: 0.0, emissive: 0.0, tileScale: 1.0 };

    const addPart = (center, size, yaw, matName, tint = null) => {
      const m = matInfo(matName);
      const fit = ["screen", "darkGlass", "mirror", "windowGlass", "books", "rug", "art1"].includes(matName);
      const col = tint || m.tint || [1, 1, 1];
      pushBox(bucketOf(matName), center, size, yaw, col, m.tileScale, m.alpha || 1, fit);
    };

    const addDecal = (cx, y, cz, w, d, yaw, matName) => {
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const hw = w / 2, hd = d / 2;
      const pt = (lx, lz) => [cx + lx * cy + lz * sy, y, cz - lx * sy + lz * cy];
      pushQuadUV(bucketOf(matName), pt(-hw, -hd), pt(hw, -hd), pt(hw, hd), pt(-hw, hd), [0, 1, 0], 1, 1, [1, 1, 1], 1);
    };
    const addShadow = (cx, y, cz, w, d, yaw) => addDecal(cx, y, cz, w, d, yaw, "shadow");

    let minFloor = Infinity, maxCeil = -Infinity;
    for (const r of rooms) {
      const floorY = roomFloor(r);
      const wall = r.surfaces.find(s => s.kind === "wall");
      const ceilY = wall ? wall.pose.y + wall.size.height / 2 : floorY + 2.8;
      minFloor = Math.min(minFloor, floorY);
      maxCeil = Math.max(maxCeil, ceilY);

      const isWet = /厨|卫|厕|浴/.test(r.name || "");
      const floorMat = isWet ? "tile" : "woodFloor";
      const fm = matInfo(floorMat);
      const cm = matInfo("ceiling");
      const tris = earClip(r.polygon);
      for (let i = 0; i < tris.length; i += 3) {
        const a = r.polygon[tris[i]], b = r.polygon[tris[i + 1]], c = r.polygon[tris[i + 2]];
        const fa = bucketOf(floorMat);
        for (const p of [a, b, c]) {
          pushVert(fa, p.x, floorY, p.z, 0, 1, 0, p.x * fm.tileScale, p.z * fm.tileScale, 1, 1, 1, 1);
        }
        const ca = bucketOf("ceiling");
        for (const p of [a, b, c]) {
          pushVert(ca, p.x, ceilY, p.z, 0, -1, 0, p.x * cm.tileScale, p.z * cm.tileScale, 1, 1, 1, 1);
        }
      }

      // 实体墙面（温润微水泥艺术漆 + 实木踢脚线 + 门窗框 + 晴空窗景）
      const aps = r.surfaces.filter(s => s.kind !== "wall");
      for (const s of r.surfaces) {
        if (s.kind === "wall") {
          const depth = Math.max(0.024, s.size.depth);
          const testIn = surfaceToWorld(s, 0, 0, 0.15);
          const inwardSign = pointInPoly(r.polygon, testIn.x, testIn.z) ? 1 : -1;
          const lzOff = s.size.depth < 0.02 ? inwardSign * (depth * 0.56) : 0;
          for (const p of wallPanels(s, aps)) {
            const w = p.x1 - p.x0, h = p.y1 - p.y0;
            const center = surfaceToWorld(s, (p.x0 + p.x1) / 2, (p.y0 + p.y1) / 2, lzOff);
            addPart([center.x, center.y, center.z], [w, h, depth], s.pose.yaw, isWet ? "tile" : "plaster");
            if (p.y0 < -s.size.height / 2 + 0.04) {
              const bc = surfaceToWorld(s, (p.x0 + p.x1) / 2, p.y0 + 0.048, lzOff + inwardSign * 0.011);
              addPart([bc.x, bc.y, bc.z], [w, 0.096, 0.018], s.pose.yaw, isWet ? "cabinetWhite" : "woodDark");
            }
          }
        } else {
          const isWin = s.kind === "window";
          if (r.group === "exampleHome" && s.id === "exLivEntry") {
            addPart([s.pose.x, s.pose.y, s.pose.z], [s.size.width, s.size.height, .075], s.pose.yaw, "woodDark");
          }
          const frameMat = isWin ? "metalDark" : "woodDark";
          const hw = s.size.width / 2, hh = s.size.height / 2;
          const bar = 0.055, dep = Math.max(0.068, s.size.depth + 0.032);
          for (const side of [-1, 1]) {
            const sc = surfaceToWorld(s, side * (hw - bar / 2), 0, 0);
            addPart([sc.x, sc.y, sc.z], [bar, s.size.height, dep], s.pose.yaw, frameMat);
          }
          if (s.kind !== "opening") {
            const tc = surfaceToWorld(s, 0, hh - bar / 2, 0);
            addPart([tc.x, tc.y, tc.z], [s.size.width, bar, dep], s.pose.yaw, frameMat);
          }
          if (isWin) {
            const bc = surfaceToWorld(s, 0, -hh + bar / 2, 0);
            addPart([bc.x, bc.y, bc.z], [s.size.width, bar, dep + 0.03], s.pose.yaw, "marble");
            // 窗格中挺
            if (s.size.width > 1.2) {
              const mc = surfaceToWorld(s, 0, 0, 0);
              addPart([mc.x, mc.y, mc.z], [0.032, s.size.height - bar * 2, 0.04], s.pose.yaw, frameMat);
            }
            const p0 = surfaceToWorld(s, -hw + bar, -hh + bar, 0);
            const p1 = surfaceToWorld(s, hw - bar, -hh + bar, 0);
            const p2 = surfaceToWorld(s, hw - bar, hh - bar, 0);
            const p3 = surfaceToWorld(s, -hw + bar, hh - bar, 0);
            const n = [Math.sin(s.pose.yaw), 0, Math.cos(s.pose.yaw)];
            pushQuadUV(bucketOf("windowGlass"),
              [p0.x, p0.y, p0.z], [p1.x, p1.y, p1.z], [p2.x, p2.y, p2.z], [p3.x, p3.y, p3.z],
              n, 1, 1, [1, 1, 1], 0.85);
          }
        }
      }

      // 软装与照明（地毯、窗前阳光斑、筒灯、落地绿植）
      if (typeof buildRoomDecor === "function") {
        const lights = buildRoomDecor(r, floorY, ceilY, addPart, addShadow, addDecal);
        for (const pos of lights) {
          if (roomLights.length < 8) roomLights.push([pos[0], pos[1], pos[2], 0.88]);
        }
      }

      // 真实多部件家具与家电模型
      for (const f of r.furniture) {
        const moved = r === active && poses && Object.hasOwn(poses, f.id);
        const pose = moved ? poses[f.id] : f.pose;
        const chosen = f === selected;
        if (typeof buildFurnitureModel === "function" && mats) {
          buildFurnitureModel(r, f, pose, floorY, chosen, addPart, addShadow);
        } else {
          const baseY = Math.max(floorY, pose.y - f.size.height / 2);
          const col = chosen ? [0.91, 0.60, 0.35] : [0.68, 0.72, 0.68];
          pushBox(bucketOf("plaster"), [pose.x, baseY + f.size.height / 2, pose.z],
            [f.size.width, f.size.height, f.size.depth], pose.yaw, col, 1, 1, false);
        }
      }
    }

    sceneFloorY = Number.isFinite(minFloor) ? minFloor : 0;
    sceneCeilY = Number.isFinite(maxCeil) ? maxCeil : 2.8;

    for (const [matName, data] of buckets.entries()) {
      if (!data.length) continue;
      const m = matInfo(matName);
      const buf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
      const pass = m.isShadow ? 1 : (m.isAdditive ? 2 : (m.alpha && m.alpha < 1 ? 3 : 0));
      batches.push({ matName, buf, count: data.length / 12, m, pass });
    }
    batches.sort((a, b) => a.pass - b.pass);
  }

  function bindBatch(buf) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    const stride = 48;
    gl.enableVertexAttribArray(locPos);
    gl.vertexAttribPointer(locPos, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(locNorm);
    gl.vertexAttribPointer(locNorm, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(locUV);
    gl.vertexAttribPointer(locUV, 2, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(locCol);
    gl.vertexAttribPointer(locCol, 4, gl.FLOAT, false, stride, 32);
  }

  return {
    show(on) {
      glCanvas.hidden = !on;
    },
    render(w, h, ratio, rooms, active, selected, poses, currentRoom, walk) {
      glCanvas.hidden = false;
      if (typeof overlayCanvas.setAttribute === "function") overlayCanvas.setAttribute("data-renderer", "webgl-pbr");
      const pw = Math.round(w * ratio), ph = Math.round(h * ratio);
      if (glCanvas.width !== pw || glCanvas.height !== ph) {
        glCanvas.width = pw;
        glCanvas.height = ph;
      }
      const key = `${rooms.map(r => r.id).join(",")}|${active?.id || ""}|${selected?.id || ""}|${poses ? JSON.stringify(poses) : ""}`;
      if (key !== lastKey) {
        lastKey = key;
        rebuild(rooms, active, selected, poses);
      }
      gl.viewport(0, 0, pw, ph);
      gl.clearColor(0.84, 0.90, 0.94, 1.0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(prog);
      gl.uniform3f(uCamPos, walk.x, walk.y, walk.z);
      gl.uniform2f(uYaw, Math.cos(walk.yaw), Math.sin(walk.yaw));
      gl.uniform2f(uPitch, Math.cos(walk.pitch), Math.sin(walk.pitch));
      gl.uniform1f(uAspect, Math.max(0.1, w / Math.max(1, h)));
      gl.uniform1f(uFloorY, sceneFloorY);
      gl.uniform1f(uCeilY, sceneCeilY);
      gl.uniform1i(uTex, 0);
      for (let i = 0; i < 8; i++) {
        const l = roomLights[i] || [0, 0, 0, 0];
        gl.uniform4f(uLightLocs[i], l[0], l[1], l[2], l[3]);
      }

      gl.enable(gl.DEPTH_TEST);
      gl.depthFunc(gl.LEQUAL);
      gl.activeTexture(gl.TEXTURE0);

      for (const b of batches) {
        if (b.pass === 0) {
          gl.disable(gl.BLEND);
          gl.depthMask(true);
          gl.uniform1f(uUnlit, 0.0);
        } else if (b.pass === 1) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
          gl.uniform1f(uUnlit, 1.0);
        } else if (b.pass === 2) {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
          gl.depthMask(false);
          gl.uniform1f(uUnlit, 1.0);
        } else {
          gl.enable(gl.BLEND);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.depthMask(false);
          gl.uniform1f(uUnlit, 0.0);
        }
        gl.bindTexture(gl.TEXTURE_2D, b.m.tex);
        gl.uniform1f(uRough, b.m.rough);
        gl.uniform1f(uMetal, b.m.metal);
        gl.uniform1f(uEmissive, b.m.emissive);
        bindBatch(b.buf);
        gl.drawArrays(gl.TRIANGLES, 0, b.count);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    },
    invalidate() { lastKey = ""; }
  };
}

function makeScene(canvas, select, onWalkState, previewRenderer = null, fetchMedia = null) {
  const ctx = canvas.getContext("2d");
  let glWalk, loadingWalk = false;
  let splatWalk = null, splatCanvas = null, loadingSplat = false;
  const relitRooms = new Set();
  function ensureSplatWalk() {
    if (splatWalk || loadingSplat || !fetchMedia || typeof WebGL2RenderingContext === "undefined") return;
    loadingSplat = true;
    import("./splat.js").then(mod => {
      if (!splatCanvas) {
        splatCanvas = document.createElement("canvas");
        splatCanvas.className = "gl-walk splat-walk";
        splatCanvas.hidden = true;
        splatCanvas.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;";
        canvas.parentElement?.insertBefore(splatCanvas, canvas);
      }
      splatWalk = mod.createSplatRenderer(splatCanvas, fetchMedia);
    }).catch(err => console.warn("3DGS 初始化失败", err)).finally(() => { loadingSplat = false; schedule(); });
  }
  function useLegacyWalk() {
    glWalk = createWebGLWalk(canvas);
    previewRenderer?.status(glWalk ? "WebGL 1 兼容模式" : "二维示意模式 · 三维渲染不可用");
    schedule();
  }
  function useAlternateWalk() {
    if (previewRenderer) glWalk = previewRenderer.create(canvas, schedule, useLegacyWalk);
    else useLegacyWalk();
  }
  function loadWalk() {
    if (loadingWalk) return;
    loadingWalk = true;
    if (previewRenderer?.force || typeof WebGL2RenderingContext === "undefined") {
      useAlternateWalk();
      return;
    }
    previewRenderer?.status("正在加载三维模型和材质…", true);
    import("./interior.js")
      .then(module => { glWalk = module.createInterior(canvas, schedule, fetchMedia); })
      .catch(error => {
        console.warn("WebGL 2 初始化失败", error);
        useAlternateWalk();
      }).finally(schedule);
  }
  let rooms = [], active, selected, poses, hits = [];
  let angle, elevation, zoom, dx, dy, top, viewMode = "orbit", drag, pending;
  // 第一人称漫游相机状态（eye height 约 1.6m，yaw=0 朝向 -Z）。
  let walk = { x: 0, z: 0, y: 1.6, yaw: 0, pitch: -0.05, eye: 1.6, roomId: null, collide: true, initialized: false };
  let keys = new Set();
  let holdMove = { forward: 0, right: 0, turn: 0 };
  let walkLoopId = null, lastTime = 0, miniBox = null;
  let lastNotifiedRoomId = null;

  function reset() {
    angle = -.57;
    elevation = .75;
    zoom = 1;
    dx = dy = 0;
  }
  reset();

  function schedule() {
    if (!pending) pending = requestAnimationFrame(draw);
  }

  function locateWalkRoom() {
    if (!rooms.length) return null;
    for (const r of rooms) {
      if (pointInPoly(r.polygon, walk.x, walk.z)) return r;
    }
    return rooms.reduce((best, r) => {
      const c = roomCenter(r.polygon), bc = roomCenter(best.polygon);
      return Math.hypot(c.x - walk.x, c.z - walk.z) < Math.hypot(bc.x - walk.x, bc.z - walk.z) ? r : best;
    }, rooms[0]);
  }

  function initWalk(targetRoom) {
    const r = targetRoom || active || rooms[0];
    if (!r) return;
    const spawn = findSpawnPoint(r);
    const floor = roomFloor(r);
    // 朝向距离出生点最远的主要家具（避免小空间一进来就面对墙角）。
    let targetYaw = 0;
    const c = roomCenter(r.polygon);
    if (r.furniture.length) {
      const f = r.furniture.reduce((best, o) =>
        Math.hypot(o.pose.x - spawn.x, o.pose.z - spawn.z) > Math.hypot(best.pose.x - spawn.x, best.pose.z - spawn.z) ? o : best,
        r.furniture[0]);
      targetYaw = Math.atan2(-(f.pose.x - spawn.x), -(f.pose.z - spawn.z));
    } else if (Math.hypot(c.x - spawn.x, c.z - spawn.z) > 0.2) {
      targetYaw = Math.atan2(-(c.x - spawn.x), -(c.z - spawn.z));
    }
    walk.x = spawn.x;
    walk.z = spawn.z;
    walk.y = floor + walk.eye;
    walk.yaw = targetYaw;
    const focus = r.sampleTarget;
    if (focus) walk.yaw = Math.atan2(spawn.x - focus.x, spawn.z - focus.z);
    walk.pitch = focus ? -0.34 : -0.14;
    walk.roomId = r.id;
    walk.initialized = true;
    notifyWalk();
  }

  function notifyWalk() {
    if (viewMode !== "walk" || typeof onWalkState !== "function") return;
    const cur = locateWalkRoom();
    const id = cur?.id || null;
    if (id !== lastNotifiedRoomId) {
      lastNotifiedRoomId = id;
      onWalkState(cur);
    }
  }

  function solidWallsForCollision() {
    const segs = [];
    for (const r of rooms) {
      const floor = roomFloor(r);
      const aps = r.surfaces.filter(s => (s.kind === "door" && !(r.group === "exampleHome" && s.id === "exLivEntry")) || s.kind === "opening");
      for (const s of r.surfaces) {
        if (s.kind !== "wall") continue;
        for (const p of wallPanels(s, aps)) {
          const wy0 = s.pose.y + p.y0, wy1 = s.pose.y + p.y1;
          // 仅阻挡从脚底到头顶有重叠的实心墙段，门洞上方过梁不挡人。
          if (wy1 <= floor + 0.35 || wy0 >= floor + 1.85) continue;
          const a = surfaceToWorld(s, p.x0, 0, 0);
          const b = surfaceToWorld(s, p.x1, 0, 0);
          segs.push([a.x, a.z, b.x, b.z, Math.max(0.06, s.size.depth / 2)]);
        }
      }
    }
    return segs;
  }

  function isWalkBlocked(nx, nz, radius = 0.22) {
    if (!walk.collide) return false;
    const walls = solidWallsForCollision();
    for (const [ax, az, bx, bz, halfD] of walls) {
      const vx = bx - ax, vz = bz - az;
      const len2 = vx * vx + vz * vz;
      const t = len2 > 1e-8 ? Math.max(0, Math.min(1, ((nx - ax) * vx + (nz - az) * vz) / len2)) : 0;
      const px = ax + vx * t, pz = az + vz * t;
      if (Math.hypot(nx - px, nz - pz) < radius + halfD) return true;
    }
    for (const r of rooms) {
      for (const f of r.furniture) {
        const moved = r === active && poses && Object.hasOwn(poses, f.id);
        const pose = moved ? poses[f.id] : f.pose;
        const dx = nx - pose.x, dz = nz - pose.z;
        const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
        const lx = dx * c - dz * s, lz = dx * s + dz * c;
        if (Math.abs(lx) < f.size.width / 2 + radius * 0.6 && Math.abs(lz) < f.size.depth / 2 + radius * 0.6) {
          return true;
        }
      }
    }
    return false;
  }

  function stepWalk(forward, right, turn, dt) {
    if (!rooms.length || viewMode !== "walk") return false;
    let changed = false;
    if (Math.abs(turn) > 0.001) {
      walk.yaw += turn * 1.9 * dt;
      changed = true;
    }
    const speed = (keys.has("ShiftLeft") || keys.has("ShiftRight") ? 3.2 : 1.95) * dt;
    if (Math.abs(forward) > 0.001 || Math.abs(right) > 0.001) {
      const mag = Math.hypot(forward, right);
      const nf = mag > 1 ? forward / mag : forward;
      const nr = mag > 1 ? right / mag : right;
      const fx = -Math.sin(walk.yaw), fz = -Math.cos(walk.yaw);
      const rx = Math.cos(walk.yaw), rz = -Math.sin(walk.yaw);
      const mx = (fx * nf + rx * nr) * speed;
      const mz = (fz * nf + rz * nr) * speed;
      if (!isWalkBlocked(walk.x + mx, walk.z)) {
        walk.x += mx;
        changed = true;
      }
      if (!isWalkBlocked(walk.x, walk.z + mz)) {
        walk.z += mz;
        changed = true;
      }
      const cur = locateWalkRoom();
      if (cur) {
        const targetY = roomFloor(cur) + walk.eye;
        walk.y += (targetY - walk.y) * Math.min(1, dt * 8);
      }
    }
    if (changed) notifyWalk();
    return changed;
  }

  function stopWalkLoop() {
    if (walkLoopId != null && typeof cancelAnimationFrame === "function") {
      cancelAnimationFrame(walkLoopId);
    }
    walkLoopId = null;
    lastTime = 0;
  }

  function tickWalk(now) {
    if (viewMode !== "walk" || !rooms.length) {
      stopWalkLoop();
      return;
    }
    const dt = lastTime ? Math.min(0.08, Math.max(0.001, (now - lastTime) / 1000)) : 0.016;
    lastTime = now;
    let f = holdMove.forward, r = holdMove.right, t = holdMove.turn;
    if (keys.has("KeyW") || keys.has("ArrowUp")) f += 1;
    if (keys.has("KeyS") || keys.has("ArrowDown")) f -= 1;
    if (keys.has("KeyD") || keys.has("ArrowRight")) r += 1;
    if (keys.has("KeyA") || keys.has("ArrowLeft")) r -= 1;
    if (keys.has("KeyQ")) t += 1;
    if (keys.has("KeyE")) t -= 1;
    if (stepWalk(f, r, t, dt)) schedule();
    if (f !== 0 || r !== 0 || t !== 0) {
      walkLoopId = requestAnimationFrame(tickWalk);
    } else {
      stopWalkLoop();
    }
  }

  function ensureWalkLoop() {
    if (viewMode !== "walk" || walkLoopId != null) return;
    if (typeof requestAnimationFrame !== "function") return;
    lastTime = 0;
    walkLoopId = requestAnimationFrame(tickWalk);
  }

  function clipNear(poly, near) {
    const out = [];
    for (let i = 0; i < poly.length; i++) {
      const a = poly[i], b = poly[(i + 1) % poly.length];
      const ai = a.z >= near, bi = b.z >= near;
      if (ai && bi) out.push(b);
      else if (ai && !bi) {
        const t = (near - a.z) / (b.z - a.z);
        out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: near });
      } else if (!ai && bi) {
        const t = (near - a.z) / (b.z - a.z);
        out.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: near });
        out.push(b);
      }
    }
    return out;
  }

  function drawFirstPerson(w, h, ratio = 1) {
    hits = [];
    miniBox = null;
    if (!walk.initialized || !rooms.length) initWalk(active || rooms[0]);
    const cy = Math.cos(walk.yaw), sy = Math.sin(walk.yaw);
    const cp = Math.cos(walk.pitch), sp = Math.sin(walk.pitch);
    const near = 0.08;
    const focal = (h / 2) / Math.tan(Math.PI / 6); // 60° 垂直视野

    function toCam(p) {
      const rx = p.x - walk.x, ry = p.y - walk.y, rz = p.z - walk.z;
      const hx = rx * cy - rz * sy;
      const hz = -rx * sy - rz * cy;
      return {
        x: hx,
        y: ry * cp - hz * sp,
        z: ry * sp + hz * cp
      };
    }

    function projectCam(p) {
      return [w / 2 + (p.x / p.z) * focal, h / 2 - (p.y / p.z) * focal];
    }

    const currentRoom = locateWalkRoom();
    loadWalk();
    let renderedGL = false;
    const activeSplat = currentRoom?.splat && fetchMedia && !relitRooms.has(currentRoom.id)
      ? currentRoom.splat : null;
    if (activeSplat) {
      ensureSplatWalk();
      if (splatWalk && splatCanvas) {
        if (glWalk) glWalk.show(false);
        const ok = splatWalk.render(activeSplat, w, h, ratio, walk);
        splatCanvas.hidden = !ok;
        renderedGL = ok;
      }
    } else if (splatCanvas) {
      splatCanvas.hidden = true;
    }
    if (!renderedGL && glWalk) {
      try {
        renderedGL = glWalk.render(w, h, ratio, rooms, active, selected, poses, currentRoom, walk) !== false;
      } catch (error) {
        if (!previewRenderer || !glWalk.isInterior) throw error;
        console.warn("WebGL 2 绘制失败", error);
        glWalk.show(false);
        glWalk.invalidate();
        useAlternateWalk();
        schedule();
      }
      if (renderedGL && glWalk.isInterior) {
        previewRenderer?.status(["本机 WebGL 2 渲染", glWalk.deviceName].filter(Boolean).join(" · "));
      }
    }

    function drawPoly3D(worldPts, fill, stroke, line = 1, alpha = 1, meta = null) {
      const camPts = worldPts.map(toCam);
      const clipped = clipNear(camPts, near);
      if (clipped.length < 3) return null;
      const screen = clipped.map(projectCam);
      if (!screen.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y))) return null;
      ctx.save();
      if (alpha < 1) ctx.globalAlpha = alpha;
      ctx.beginPath();
      ctx.moveTo(screen[0][0], screen[0][1]);
      for (let i = 1; i < screen.length; i++) ctx.lineTo(screen[i][0], screen[i][1]);
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = line;
        ctx.lineJoin = "round";
        ctx.stroke();
      }
      ctx.restore();
      if (meta) hits.push({ outline: screen, ...meta });
      return screen;
    }

    if (!renderedGL) {
    // 天空 / 天花板背景梯度
    const horizon = Math.max(0, Math.min(h, h / 2 + Math.tan(walk.pitch) * focal));
    const sky = ctx.createLinearGradient(0, 0, 0, Math.max(1, horizon));
    sky.addColorStop(0, "#dbe8e2");
    sky.addColorStop(1, "#f4f6f0");
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, w, Math.max(0, horizon));
    const ground = ctx.createLinearGradient(0, horizon, 0, h);
    ground.addColorStop(0, "#e9e6dd");
    ground.addColorStop(1, "#d5cbb8");
    ctx.fillStyle = ground;
    ctx.fillRect(0, Math.max(0, horizon), w, h - Math.max(0, horizon));

    // 先绘制地面与天花板轮廓线（避免深度排序穿插）
    for (const r of rooms) {
      const floor = roomFloor(r);
      const isCur = r === currentRoom;
      const floorPts = r.polygon.map(p => ({ x: p.x, y: floor, z: p.z }));
      drawPoly3D(floorPts, isCur ? "#f2e7d3" : "#e9e1d2", "#c8b79d", 1.2);
      // 1米地板参考线增强行走空间感
      const xs = r.polygon.map(p => p.x), zs = r.polygon.map(p => p.z);
      const x0 = Math.floor(Math.min(...xs)), x1 = Math.ceil(Math.max(...xs));
      const z0 = Math.floor(Math.min(...zs)), z1 = Math.ceil(Math.max(...zs));
      ctx.save();
      ctx.beginPath();
      const floorScreen = clipNear(floorPts.map(toCam), near).map(projectCam);
      if (floorScreen.length >= 3) {
        ctx.moveTo(floorScreen[0][0], floorScreen[0][1]);
        for (let i = 1; i < floorScreen.length; i++) ctx.lineTo(floorScreen[i][0], floorScreen[i][1]);
        ctx.closePath();
        ctx.clip();
        ctx.strokeStyle = "#8a6d4522";
        ctx.lineWidth = 1;
        for (let gx = x0; gx <= x1; gx += 0.8) {
          const seg = clipNear([toCam({ x: gx, y: floor, z: z0 }), toCam({ x: gx, y: floor, z: z1 })], near);
          if (seg.length === 2) {
            const p0 = projectCam(seg[0]), p1 = projectCam(seg[1]);
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          }
        }
        for (let gz = z0; gz <= z1; gz += 0.8) {
          const seg = clipNear([toCam({ x: x0, y: floor, z: gz }), toCam({ x: x1, y: floor, z: gz })], near);
          if (seg.length === 2) {
            const p0 = projectCam(seg[0]), p1 = projectCam(seg[1]);
            ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
          }
        }
      }
      ctx.restore();

      const wall = r.surfaces.find(s => s.kind === "wall");
      const ceilY = wall ? wall.pose.y + wall.size.height / 2 : floor + 2.8;
      const ceilPts = r.polygon.map(p => ({ x: p.x, y: ceilY, z: p.z }));
      drawPoly3D(ceilPts, "#f9faf6", "#cdd8d0", 0.8, 0.42);
    }

    // 收集所有墙面、门窗、家具面，先做近裁剪与背面剔除，再按裁剪后质心距离由远及近排序
    const faces = [];
    const fogColor = "#eef2ec";

    function lerp3(a, b, t) {
      return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, z: a.z + (b.z - a.z) * t };
    }

    function pushQuad(worldPts, baseColor, strokeColor, line = 1, alpha = 1, meta = null, shade = 0, edgeMask = null) {
      const camPts = worldPts.map(toCam);
      const clipped = clipNear(camPts, near);
      if (clipped.length < 3) return;
      const n = clipped.length;
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < n; i++) {
        cx += clipped[i].x;
        cy += clipped[i].y;
        cz += clipped[i].z;
      }
      cx /= n; cy /= n; cz /= n;
      const dist = Math.hypot(cx, cy, cz);
      const fog = Math.min(0.42, Math.max(0, (dist - 4.0) / 14));
      let color = baseColor;
      if (color && color.startsWith("#") && color.length === 7) {
        if (shade > 0) color = mixHex(color, "#ffffff", shade);
        else if (shade < 0) color = mixHex(color, "#253b34", -shade);
        color = mixHex(color, fogColor, fog);
      }
      const screen = clipped.map(projectCam);
      if (!screen.every(([x, y]) => Number.isFinite(x) && Number.isFinite(y))) return;
      const edges = [];
      if (strokeColor && edgeMask) {
        for (let i = 0; i < 4; i++) {
          if (!edgeMask[i]) continue;
          const seg = clipNear([camPts[i], camPts[(i + 1) % 4]], near);
          if (seg.length === 2) {
            const p0 = projectCam(seg[0]), p1 = projectCam(seg[1]);
            if (Number.isFinite(p0[0] + p0[1] + p1[0] + p1[1])) edges.push([p0, p1]);
          }
        }
      }
      faces.push({
        dist,
        screen,
        color,
        strokeColor: edgeMask ? null : strokeColor,
        edgeStroke: edgeMask ? strokeColor : null,
        edges,
        line,
        alpha,
        meta
      });
    }

    // 细分矩形面，消除长墙/大柜体与近处家具的画家算法穿插，并通过 edgeMask 仅绘制真实外边框。
    function pushSubQuad(p0, p1, p2, p3, uSteps, vSteps, baseColor, strokeColor, line, alpha, meta, shade) {
      for (let u = 0; u < uSteps; u++) {
        const u0 = u / uSteps, u1 = (u + 1) / uSteps;
        const b0 = lerp3(p0, p1, u0), b1 = lerp3(p0, p1, u1);
        const t0 = lerp3(p3, p2, u0), t1 = lerp3(p3, p2, u1);
        for (let v = 0; v < vSteps; v++) {
          const v0 = v / vSteps, v1 = (v + 1) / vSteps;
          const q0 = lerp3(b0, t0, v0), q1 = lerp3(b1, t1, v0);
          const q2 = lerp3(b1, t1, v1), q3 = lerp3(b0, t0, v1);
          const mask = [v === 0, u === uSteps - 1, v === vSteps - 1, u === 0];
          pushQuad([q0, q1, q2, q3], baseColor, strokeColor, line, alpha, meta, shade, mask);
        }
      }
    }

    for (const r of rooms) {
      const aps = r.surfaces.filter(s => s.kind !== "wall");
      for (const s of r.surfaces) {
        if (s.kind === "wall") {
          const panels = wallPanels(s, aps);
          const nrm = { x: Math.sin(s.pose.yaw), z: Math.cos(s.pose.yaw) };
          const facing = Math.abs(nrm.x * 0.65 + nrm.z * 0.76);
          const wallColor = mixHex("#dce4dc", "#eef1eb", facing * 0.55);
          for (const p of panels) {
            const uSteps = Math.max(1, Math.ceil((p.x1 - p.x0) / 0.65));
            const vSteps = Math.max(1, Math.ceil((p.y1 - p.y0) / 1.0));
            pushSubQuad(
              surfaceToWorld(s, p.x0, p.y0, 0),
              surfaceToWorld(s, p.x1, p.y0, 0),
              surfaceToWorld(s, p.x1, p.y1, 0),
              surfaceToWorld(s, p.x0, p.y1, 0),
              uSteps, vSteps, wallColor, "#b6c4b8", 0.8, 1, null, 0
            );
            if (p.y0 < -s.size.height / 2 + 0.04) {
              pushSubQuad(
                surfaceToWorld(s, p.x0, p.y0, 0.008),
                surfaceToWorld(s, p.x1, p.y0, 0.008),
                surfaceToWorld(s, p.x1, p.y0 + 0.09, 0.008),
                surfaceToWorld(s, p.x0, p.y0 + 0.09, 0.008),
                uSteps, 1, "#b7ab97", null, 0, 1, null, 0
              );
            }
          }
        } else {
          const isWin = s.kind === "window";
          const hw = s.size.width / 2, hh = s.size.height / 2;
          const trim = isWin ? "#5f9eb5" : "#aa6e3e";
          const bar = 0.06;
          // 左、右门窗框
          pushSubQuad(surfaceToWorld(s, -hw, -hh, 0), surfaceToWorld(s, -hw + bar, -hh, 0),
            surfaceToWorld(s, -hw + bar, hh, 0), surfaceToWorld(s, -hw, hh, 0), 1, 2, trim, "#7b5a3d", 0.6, 1, null, 0);
          pushSubQuad(surfaceToWorld(s, hw - bar, -hh, 0), surfaceToWorld(s, hw, -hh, 0),
            surfaceToWorld(s, hw, hh, 0), surfaceToWorld(s, hw - bar, hh, 0), 1, 2, trim, "#7b5a3d", 0.6, 1, null, 0);
          if (s.kind !== "opening") {
            pushQuad([surfaceToWorld(s, -hw, hh - bar, 0), surfaceToWorld(s, hw, hh - bar, 0),
              surfaceToWorld(s, hw, hh, 0), surfaceToWorld(s, -hw, hh, 0)], trim, "#7b5a3d", 0.6, 1);
          }
          if (isWin) {
            pushQuad([surfaceToWorld(s, -hw, -hh, 0), surfaceToWorld(s, hw, -hh, 0),
              surfaceToWorld(s, hw, -hh + bar, 0), surfaceToWorld(s, -hw, -hh + bar, 0)], trim, "#7b5a3d", 0.6, 1);
            pushSubQuad(surfaceToWorld(s, -hw, -hh, 0), surfaceToWorld(s, hw, -hh, 0),
              surfaceToWorld(s, hw, hh, 0), surfaceToWorld(s, -hw, hh, 0), 2, 1, "#b4dce8", "#7db1c4", 1, 0.34, null, 0);
          }
        }
      }

      const floor = roomFloor(r);
      for (const f of r.furniture) {
        const moved = r === active && poses && Object.hasOwn(poses, f.id);
        const pose = moved ? poses[f.id] : f.pose;
        const chosen = f === selected;
        const baseColor = chosen || moved ? "#e79859" : (f.movable ? "#8ebea7" : "#c6b7a2");
        const edgeColor = chosen || moved ? "#8c3c1b" : (f.movable ? "#466e5d" : "#7e6e58");
        const baseY = Math.max(floor, pose.y - f.size.height / 2);
        const topY = baseY + f.size.height;
        const pts = footprint(pose, f.size);
        const meta = { room: r, f };
        const wSteps = Math.max(1, Math.ceil(f.size.width / 0.52));
        const dSteps = Math.max(1, Math.ceil(f.size.depth / 0.52));
        const hSteps = Math.max(1, Math.ceil(f.size.height / 0.62));
        // 顶面：仅当相机高于顶面时可见（背面剔除）
        if (walk.y > topY) {
          pushSubQuad(
            { x: pts[0].x, y: topY, z: pts[0].z },
            { x: pts[1].x, y: topY, z: pts[1].z },
            { x: pts[2].x, y: topY, z: pts[2].z },
            { x: pts[3].x, y: topY, z: pts[3].z },
            wSteps, dSteps, baseColor, edgeColor, chosen ? 1.8 : 0.9, 1, meta, 0.14
          );
        }
        // 四个侧面：仅当外法线朝向相机时绘制（背面剔除）
        for (let i = 0; i < 4; i++) {
          const j = (i + 1) % 4;
          const nx = pts[j].z - pts[i].z, nz = -(pts[j].x - pts[i].x);
          const mx = (pts[i].x + pts[j].x) / 2, mz = (pts[i].z + pts[j].z) / 2;
          if ((walk.x - mx) * nx + (walk.z - mz) * nz <= 0) continue;
          pushSubQuad(
            { x: pts[i].x, y: baseY, z: pts[i].z },
            { x: pts[j].x, y: baseY, z: pts[j].z },
            { x: pts[j].x, y: topY, z: pts[j].z },
            { x: pts[i].x, y: topY, z: pts[i].z },
            i % 2 ? dSteps : wSteps, hSteps,
            baseColor, edgeColor, chosen ? 1.6 : 0.85, 1, meta, i % 2 ? -0.10 : -0.22
          );
        }
      }
    }

    faces.sort((a, b) => b.dist - a.dist);
    for (const face of faces) {
      const screen = face.screen;
      ctx.save();
      if (face.alpha < 1) ctx.globalAlpha = face.alpha;
      ctx.beginPath();
      ctx.moveTo(screen[0][0], screen[0][1]);
      for (let i = 1; i < screen.length; i++) ctx.lineTo(screen[i][0], screen[i][1]);
      ctx.closePath();
      if (face.color) {
        ctx.fillStyle = face.color;
        ctx.fill();
        // 对细分面补一条同色细描边，避免子片之间出现抗锯齿细缝。
        if (!face.strokeColor && face.alpha === 1) {
          ctx.strokeStyle = face.color;
          ctx.lineWidth = 0.6;
          ctx.stroke();
        }
      }
      if (face.strokeColor) {
        ctx.strokeStyle = face.strokeColor;
        ctx.lineWidth = face.line;
        ctx.lineJoin = "round";
        ctx.stroke();
      }
      if (face.edgeStroke && face.edges.length) {
        ctx.strokeStyle = face.edgeStroke;
        ctx.lineWidth = face.line;
        ctx.lineCap = "round";
        ctx.beginPath();
        for (const [p0, p1] of face.edges) {
          ctx.moveTo(p0[0], p0[1]);
          ctx.lineTo(p1[0], p1[1]);
        }
        ctx.stroke();
      }
      ctx.restore();
      if (face.meta) hits.push({ outline: screen, ...face.meta });
    }
    } // end if (!renderedGL)

    // 选中家具的 3D 锚点标签（仅在同一房间或无实墙遮挡时显示，避免标签穿墙飘浮）
    if (selected) {
      for (const r of rooms) {
        const f = r.furniture.find(item => item.id === selected.id);
        if (!f) continue;
        const moved = r === active && poses && Object.hasOwn(poses, f.id);
        const pose = moved ? poses[f.id] : f.pose;
        const blocked = r !== currentRoom && solidWallsForCollision().some(([ax, az, bx, bz]) =>
          segCrosses({ x: walk.x, z: walk.z }, { x: pose.x, z: pose.z }, { x: ax, z: az }, { x: bx, z: bz }));
        if (blocked) break;
        const p = toCam({ x: pose.x, y: pose.y + f.size.height / 2 + 0.25, z: pose.z });
        if (p.z > near + 0.1) {
          const [tx, ty] = projectCam(p);
          if (Number.isFinite(tx) && Number.isFinite(ty)) {
            const text = f.name.length > 16 ? f.name.slice(0, 15) + "…" : f.name;
            ctx.font = "600 12px system-ui, sans-serif";
            const tw = Math.ceil(ctx.measureText(text).width) + 16;
            const bx = Math.max(tw / 2 + 6, Math.min(w - tw / 2 - 6, tx));
            let by = Math.max(24, Math.min(h - 24, ty));
            if (w > 300 && h > 220) {
              const mw = Math.min(150, Math.max(108, Math.round(w * 0.2)));
              const mh = Math.min(126, Math.max(92, Math.round(h * 0.24)));
              const mx = w - mw - 14, my = 58;
              if (bx + tw / 2 > mx - 4 && by - 14 < my + mh + 4 && by + 14 > my - 4) {
                by = Math.min(h - 24, my + mh + 20);
              }
            }
            ctx.fillStyle = "#9d4927ee";
            ctx.beginPath();
            ctx.roundRect ? ctx.roundRect(bx - tw / 2, by - 12, tw, 24, 12) : ctx.rect(bx - tw / 2, by - 12, tw, 24);
            ctx.fill();
            ctx.fillStyle = "#fff";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(text, bx, by);
          }
        }
        break;
      }
    }

    // 中心轻准星
    ctx.save();
    ctx.strokeStyle = "#20594c88";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(w / 2, h / 2, 4, 0, Math.PI * 2);
    ctx.stroke();
    ctx.restore();

    // 右上角交互式小地图（显示多房间格局、门洞、自身朝向锥，点击即可瞬移）
    const mw = Math.min(150, Math.max(108, Math.round(w * 0.2)));
    const mh = Math.min(126, Math.max(92, Math.round(h * 0.24)));
    const mx = w - mw - 14, my = 58;
    if (w > 300 && h > 220) {
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
      for (const r of rooms) {
        for (const p of r.polygon) {
          x0 = Math.min(x0, p.x); x1 = Math.max(x1, p.x);
          z0 = Math.min(z0, p.z); z1 = Math.max(z1, p.z);
        }
      }
      const pad = 12;
      const scale = Math.min((mw - pad * 2) / Math.max(0.5, x1 - x0), (mh - pad * 2) / Math.max(0.5, z1 - z0));
      const midX = (x0 + x1) / 2, midZ = (z0 + z1) / 2;
      const mapPt = (x, z) => [mx + mw / 2 + (x - midX) * scale, my + mh / 2 + (z - midZ) * scale];
      const unmapPt = (sx, sy) => ({ x: midX + (sx - (mx + mw / 2)) / scale, z: midZ + (sy - (my + mh / 2)) / scale });
      miniBox = { x: mx, y: my, w: mw, h: mh, unmapPt };

      ctx.save();
      ctx.fillStyle = "#fffefae8";
      ctx.strokeStyle = "#cfd8ce";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(mx, my, mw, mh, 12) : ctx.rect(mx, my, mw, mh);
      ctx.fill();
      ctx.stroke();

      for (const r of rooms) {
        const pts = r.polygon.map(p => mapPt(p.x, p.z));
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        pts.slice(1).forEach(pt => ctx.lineTo(pt[0], pt[1]));
        ctx.closePath();
        ctx.fillStyle = r === currentRoom ? "#e8f2ec" : "#f3efe7";
        ctx.fill();
        ctx.strokeStyle = "#6c877c";
        ctx.lineWidth = 1.2;
        ctx.stroke();
        for (const s of r.surfaces) {
          if (s.kind !== "door" && s.kind !== "opening") continue;
          const a = surfaceToWorld(s, -s.size.width / 2, 0, 0);
          const b = surfaceToWorld(s, s.size.width / 2, 0, 0);
          const pa = mapPt(a.x, a.z), pb = mapPt(b.x, b.z);
          ctx.beginPath();
          ctx.moveTo(pa[0], pa[1]);
          ctx.lineTo(pb[0], pb[1]);
          ctx.strokeStyle = "#c9854a";
          ctx.lineWidth = 2.4;
          ctx.stroke();
        }
        for (const f of r.furniture) {
          const moved = r === active && poses && Object.hasOwn(poses, f.id);
          const pose = moved ? poses[f.id] : f.pose;
          const fpts = footprint(pose, f.size).map(p => mapPt(p.x, p.z));
          ctx.beginPath();
          ctx.moveTo(fpts[0][0], fpts[0][1]);
          fpts.slice(1).forEach(pt => ctx.lineTo(pt[0], pt[1]));
          ctx.closePath();
          ctx.fillStyle = f === selected ? "#e79859" : "#9db8a9";
          ctx.fill();
        }
      }
      // 视角扇形与位置圆点
      const [px, py] = mapPt(walk.x, walk.z);
      const coneLen = 18;
      const dirLeft = walk.yaw + 0.45, dirRight = walk.yaw - 0.45;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px - Math.sin(dirLeft) * coneLen, py - Math.cos(dirLeft) * coneLen);
      ctx.lineTo(px - Math.sin(dirRight) * coneLen, py - Math.cos(dirRight) * coneLen);
      ctx.closePath();
      ctx.fillStyle = "#20594c38";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(px, py, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = "#20594c";
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.restore();
    }
  }

  function draw() {
    pending = null;
    hits = [];
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h || !rooms.length) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2.5);
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
      canvas.width = Math.round(w * ratio);
      canvas.height = Math.round(h * ratio);
    }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (viewMode === "walk") {
      drawFirstPerson(w, h, ratio);
      return;
    }
    if (glWalk) glWalk.show(false);

    const a = top ? 0 : angle;
    const c = Math.cos(a), s = Math.sin(a);
    const tilt = top ? 1 : Math.sin(elevation);
    const rise = top ? 0 : Math.cos(elevation);
    const u = p => p.x * c + p.z * s;
    const v = p => p.z * c - p.x * s;
    let left = Infinity, right = -Infinity, back = Infinity, front = -Infinity;
    function include(p, y = 0) {
      left = Math.min(left, u(p));
      right = Math.max(right, u(p));
      back = Math.min(back, v(p) * tilt - y * rise);
      front = Math.max(front, v(p) * tilt - y * rise);
    }
    const objects = [];
    const walls = [];
    for (const room of rooms) {
      room.polygon.forEach(p => include(p));
      const floor = roomFloor(room);
      for (const f of room.furniture) {
        const moved = room === active && poses && Object.hasOwn(poses, f.id);
        const pose = moved ? poses[f.id] : f.pose;
        const base = Math.max(0, pose.y - f.size.height / 2 - floor);
        const height = base + f.size.height;
        const points = footprint(pose, f.size);
        points.forEach(p => include(p, height));
        objects.push({ room, f, points, base, height, pose, moved });
      }
      for (const surface of room.surfaces) {
        const points = footprint(surface.pose, { width: surface.size.width, depth: 0 });
        const height = Math.min(.46, surface.size.height);
        include(points[0], height);
        include(points[1], height);
        walls.push({ kind: surface.kind, points: points.slice(0, 2), height });
      }
    }

    const scale = zoom * Math.min((w - 58) / Math.max(.5, right - left),
      (h - 140) / Math.max(.5, front - back));
    const project = (p, y = 0) => [
      w / 2 + dx + (u(p) - (left + right) / 2) * scale,
      h / 2 + dy + (v(p) * tilt - y * rise - (back + front) / 2) * scale
    ];
    function shape(points, fill, stroke, line = 1) {
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      points.slice(1).forEach(p => ctx.lineTo(...p));
      ctx.closePath();
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.lineJoin = "round";
        ctx.lineWidth = line;
        ctx.strokeStyle = stroke;
        ctx.stroke();
      }
    }
    function tag([x, y], label, bg, fg) {
      const text = label.length > 18 ? label.slice(0, 17) + "…" : label;
      ctx.font = "600 13px system-ui, sans-serif";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const width = Math.ceil(ctx.measureText(text).width) + 22;
      x = Math.min(w - width / 2 - 4, Math.max(width / 2 + 4, x));
      ctx.beginPath();
      ctx.moveTo(x - width / 2 + 13, y);
      ctx.lineTo(x + width / 2 - 13, y);
      ctx.lineCap = "round";
      ctx.lineWidth = 26;
      ctx.strokeStyle = bg;
      ctx.stroke();
      ctx.lineCap = "butt";
      ctx.fillStyle = fg;
      ctx.fillText(text, x, y);
    }
    const labels = [];
    for (const room of rooms) {
      const outline = room.polygon.map(p => project(p));
      const current = room === active;
      ctx.save();
      ctx.shadowColor = "#29453824";
      ctx.shadowBlur = 12 * ratio;
      ctx.shadowOffsetY = 8 * ratio;
      shape(outline, current ? "#f6e6cd" : "#ece6da", "#c9b596", 2);
      ctx.restore();
      hits.push({ outline, room });
      ctx.save();
      shape(outline);
      ctx.clip();
      const xs = room.polygon.map(p => p.x), zs = room.polygon.map(p => p.z);
      const x1 = Math.min(...xs), x2 = Math.max(...xs), z1 = Math.min(...zs), z2 = Math.max(...zs);
      for (let x = x1; x < x2; x += Math.max(.24, (x2 - x1) / 180)) {
        shape([project({ x, z: z1 }), project({ x, z: z2 })], null, "#8a673219", .8);
      }
      ctx.restore();
      if (rooms.length > 1) labels.push([project({ x: (x1 + x2) / 2, z: (z1 + z2) / 2 }), room]);
    }
    // 低剖墙保留开口提示，同时让家具不被前景遮挡。
    for (const { kind, points: [a, b], height } of walls) {
      if (kind !== "wall") continue;
      if (!top) shape([project(a), project(b), project(b, height), project(a, height)], "#d7e1d7", "#abbcaf");
      shape([project(a, height), project(b, height)], null, top ? "#749489" : "#fafdf8", 5);
    }
    for (const { kind, points: [a, b] } of walls) {
      if (kind === "wall") continue;
      const color = kind === "window" ? "#68a7bf" : "#b97642";
      if (!top) shape([project(a), project(b), project(b, .46), project(a, .46)], "#fdf9ef", color, 1.5);
      if (kind === "opening") ctx.setLineDash([4, 3]);
      shape([project(a, .46), project(b, .46)], null, color, 5);
      ctx.setLineDash([]);
    }
    objects.sort((a, b) => v(a.pose) - v(b.pose) || a.base - b.base);
    for (const { points, moved, f } of objects) {
      if (moved) {
        ctx.setLineDash([5, 3]);
        shape(footprint(f.pose, f.size).map(p => project(p)), "#bd69491c", "#9a542d", 2);
        ctx.setLineDash([]);
      }
      shape(points.map(p => project(p)), "#5638211c");
    }
    let marker;
    for (const { room, f, points, base, height, pose, moved } of objects) {
      const chosen = f === selected;
      const [lid, side, edge, line] = chosen || moved
        ? ["#f5ad70", "#d47e4d", "#bb6037", "#993f20"]
        : f.movable ? ["#aed0be", "#80a996", "#648f7d", "#4e7a6b"]
          : ["#d7c9b6", "#b8a890", "#a39179", "#8e7d67"];
      const upper = points.map(p => project(p, height));
      const lower = points.map(p => project(p, base));
      function face(outline, color) {
        shape(outline, color, line, chosen ? 1.6 : .8);
        hits.push({ outline, room, f });
      }
      if (!top) {
        points.forEach((_, i) => {
          const j = (i + 1) % 4;
          if (upper[j][0] < upper[i][0]) face([lower[i], lower[j], upper[j], upper[i]], i % 2 ? side : edge);
        });
      }
      face(upper, lid);
      if (chosen) {
        const [x, y] = project(pose, height);
        marker = [x, y - 24];
        shape([[x, y], [x, y - 18]], null, "#994426", 2);
      }
    }
    for (const [point, room] of labels) {
      if (room !== active || !marker) tag(point, room.name, room === active ? "#20594ce8" : "#fffefade", room === active ? "#fff" : "#23594c");
    }
    if (marker) tag(marker, selected.name, "#9d4927", "#fff");
  }

  function magnify(factor) {
    if (viewMode === "walk") {
      walk.eye = Math.max(0.85, Math.min(2.2, walk.eye * (factor > 1 ? 0.94 : 1.06)));
      const cur = locateWalkRoom();
      if (cur) walk.y = roomFloor(cur) + walk.eye;
      schedule();
      return;
    }
    zoom = Math.min(5, Math.max(.45, zoom * factor));
    schedule();
  }

  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    if (viewMode === "walk") {
      stepWalk(event.deltaY < 0 ? 1 : -1, 0, 0, 0.14);
      schedule();
      return;
    }
    magnify(event.deltaY < 0 ? 1.12 : 1 / 1.12);
  }, { passive: false });

  canvas.addEventListener("pointerdown", event => {
    if (drag || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    drag = {
      id: event.pointerId, x: event.clientX, y: event.clientY,
      angle, elevation, dx, dy, yaw: walk.yaw, pitch: walk.pitch,
      pan: top || event.shiftKey
    };
  });

  canvas.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const x = event.clientX - drag.x, y = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(x, y) < 4) return;
    drag.moved = true;
    if (viewMode === "walk") {
      walk.yaw = drag.yaw - x * 0.0055;
      walk.pitch = Math.max(-1.05, Math.min(1.05, drag.pitch - y * 0.0045));
    } else if (drag.pan) {
      dx = drag.dx + x;
      dy = drag.dy + y;
    } else {
      angle = drag.angle + x * .009;
      elevation = Math.max(.27, Math.min(1.49, drag.elevation + y * .006));
    }
    schedule();
  });

  canvas.addEventListener("pointerup", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const click = !drag.moved;
    drag = null;
    if (!click) return;
    const rect = canvas.getBoundingClientRect();
    const px = event.clientX - rect.left, py = event.clientY - rect.top;
    if (viewMode === "walk" && miniBox &&
        px >= miniBox.x && px <= miniBox.x + miniBox.w &&
        py >= miniBox.y && py <= miniBox.y + miniBox.h) {
      const world = miniBox.unmapPt(px, py);
      walk.x = world.x;
      walk.z = world.z;
      const cur = locateWalkRoom();
      if (cur) walk.y = roomFloor(cur) + walk.eye;
      notifyWalk();
      schedule();
      return;
    }
    if (viewMode === "walk" && glWalk) {
      const hit = pickFurniture3D(px, py, canvas.clientWidth, canvas.clientHeight, walk, rooms, active, poses);
      if (hit) select(hit.room, hit.f);
      return;
    }
    for (let i = hits.length - 1; i >= 0; i--) {
      const { outline, room, f } = hits[i];
      if (contains(outline, px, py)) {
        select(room, f);
        return;
      }
    }
  });

  canvas.addEventListener("lostpointercapture", event => {
    if (drag && event.pointerId === drag.id) drag = null;
  });

  if (typeof window.addEventListener === "function") {
    const typing = target => target && ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
    window.addEventListener("keydown", event => {
      if (viewMode !== "walk" || typing(event.target)) return;
      if (["KeyW", "KeyA", "KeyS", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "KeyQ", "KeyE", "ShiftLeft", "ShiftRight"].includes(event.code)) {
        event.preventDefault();
        keys.add(event.code);
        ensureWalkLoop();
      } else if (event.code === "KeyR") {
        initWalk(locateWalkRoom() || active);
        schedule();
      }
    });
    window.addEventListener("keyup", event => {
      keys.delete(event.code);
    });
    window.addEventListener("blur", () => {
      keys.clear();
      holdMove = { forward: 0, right: 0, turn: 0 };
      stopWalkLoop();
    });
  }

  new ResizeObserver(schedule).observe(canvas);
  return {
    update(visible, room, furniture, preview, overhead, mode = overhead ? "top" : "orbit") {
      const enteringWalk = mode === "walk" && viewMode !== "walk";
      const roomsChanged = visible.length !== rooms.length || visible.some((r, i) => r.id !== rooms[i]?.id || r.group !== rooms[i]?.group);
      rooms = visible;
      active = room;
      selected = furniture;
      poses = preview;
      top = overhead;
      viewMode = mode;
      if (mode === "walk") {
        if (enteringWalk || roomsChanged || !walk.initialized) {
          initWalk(room);
        } else {
          notifyWalk();
        }
      } else {
        if (glWalk) glWalk.show(false);
        if (splatCanvas) splatCanvas.hidden = true;
        stopWalkLoop();
        keys.clear();
        holdMove = { forward: 0, right: 0, turn: 0 };
        lastNotifiedRoomId = null;
      }
      schedule();
    },
    fit() {
      if (viewMode === "walk") initWalk(active || rooms[0]);
      else reset();
      schedule();
    },
    teleport(targetRoom) {
      if (!targetRoom) return;
      initWalk(targetRoom);
      schedule();
    },
    setHoldMove(forward, right, turn = 0) {
      holdMove = { forward, right, turn };
      if (forward || right || turn) ensureWalkLoop();
    },
    toggleCollision() {
      walk.collide = !walk.collide;
      return walk.collide;
    },
    isCollisionEnabled: () => walk.collide,
    isMeshLightingEnabled: id => relitRooms.has(id),
    toggleMeshLighting(id) {
      if (relitRooms.has(id)) relitRooms.delete(id);
      else relitRooms.add(id);
      schedule();
    },
    getWalkRoom: locateWalkRoom,
    clear() {
      relitRooms.clear();
      if (glWalk) {
        glWalk.show(false);
        glWalk.invalidate();
      }
      if (splatCanvas) splatCanvas.hidden = true;
      stopWalkLoop();
      keys.clear();
      holdMove = { forward: 0, right: 0, turn: 0 };
      walk.initialized = false;
      active = selected = poses = drag = miniBox = null;
      hits = [];
      rooms = [];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      reset();
    },
    magnify
  };
}
