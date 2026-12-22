"use strict";

// 零依赖程序化 PBR 材质纹理库与多部件真实感 3D 家具生成器（WebGL 第一人称漫游专用）。

function createMaterialLibrary(gl) {
  function seeded(seed) {
    let s = seed >>> 0;
    return () => {
      s = (s * 1664525 + 1013904223) >>> 0;
      return s / 4294967296;
    };
  }

  function makeCanvas(size = 256) {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    return [c, c.getContext("2d")];
  }

  function upload(canvas, repeat = true) {
    if (!gl) return canvas;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.generateMipmap(gl.TEXTURE_2D);
    const aniso = gl.getExtension("EXT_texture_filter_anisotropic") ||
      gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");
    if (aniso) {
      const max = gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, max));
    }
    return tex;
  }

  function makeWhiteTex() {
    const [c, g] = makeCanvas(4);
    g.fillStyle = "#ffffff";
    g.fillRect(0, 0, 4, 4);
    return upload(c, true);
  }

  function makeWood(baseRGB, grainRGB, plankRows, seed, vertical = false) {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const rand = seeded(seed);
    g.fillStyle = `rgb(${baseRGB.join(",")})`;
    g.fillRect(0, 0, S, S);

    if (plankRows > 0) {
      const rh = S / plankRows;
      for (let r = 0; r < plankRows; r++) {
        const y0 = r * rh;
        const offset = (r * 97) % S;
        const splits = [offset, (offset + 128) % S];
        for (let b = 0; b < 2; b++) {
          const tint = (rand() - 0.5) * 18;
          g.fillStyle = `rgb(${Math.round(baseRGB[0] + tint)},${Math.round(baseRGB[1] + tint * 0.85)},${Math.round(baseRGB[2] + tint * 0.7)})`;
          const x0 = splits[b];
          g.fillRect(x0, y0, 128, rh);
          if (x0 + 128 > S) g.fillRect(0, y0, x0 + 128 - S, rh);
        }
        // 木纹纤维
        for (let i = 0; i < 28; i++) {
          const ly = y0 + rand() * rh;
          g.strokeStyle = `rgba(${grainRGB.join(",")},${(0.08 + rand() * 0.14).toFixed(3)})`;
          g.lineWidth = 0.8 + rand() * 1.4;
          g.beginPath();
          const amp = 1.2 + rand() * 2.4;
          const freq = 0.025 + rand() * 0.04;
          const phase = rand() * Math.PI * 2;
          for (let x = 0; x <= S; x += 8) {
            const yy = ly + Math.sin(x * freq + phase) * amp;
            if (x === 0) g.moveTo(x, yy);
            else g.lineTo(x, yy);
          }
          g.stroke();
        }
        // 拼缝暗线
        g.fillStyle = `rgba(${Math.round(grainRGB[0] * 0.6)},${Math.round(grainRGB[1] * 0.6)},${Math.round(grainRGB[2] * 0.6)},0.48)`;
        g.fillRect(0, y0, S, 1.5);
        g.fillStyle = "rgba(255,255,255,0.08)";
        g.fillRect(0, y0 + 1.5, S, 1);
        for (const sx of splits) {
          g.fillStyle = `rgba(${Math.round(grainRGB[0] * 0.6)},${Math.round(grainRGB[1] * 0.6)},${Math.round(grainRGB[2] * 0.6)},0.42)`;
          g.fillRect(sx, y0, 1.4, rh);
        }
      }
    } else {
      for (let i = 0; i < 90; i++) {
        const ly = rand() * S;
        g.strokeStyle = `rgba(${grainRGB.join(",")},${(0.06 + rand() * 0.16).toFixed(3)})`;
        g.lineWidth = 0.7 + rand() * 1.8;
        g.beginPath();
        const amp = 1.5 + rand() * 3.5;
        const freq = 0.02 + rand() * 0.03;
        const phase = rand() * Math.PI * 2;
        for (let t = 0; t <= S; t += 8) {
          const u = ly + Math.sin(t * freq + phase) * amp;
          if (vertical) {
            if (t === 0) g.moveTo(u, t);
            else g.lineTo(u, t);
          } else {
            if (t === 0) g.moveTo(t, u);
            else g.lineTo(t, u);
          }
        }
        g.stroke();
      }
    }
    return upload(c, true);
  }

  function makeTile(baseRGB, groutRGB, count, seed) {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const rand = seeded(seed);
    g.fillStyle = `rgb(${groutRGB.join(",")})`;
    g.fillRect(0, 0, S, S);
    const step = S / count;
    const gap = 3;
    for (let r = 0; r < count; r++) {
      for (let col = 0; col < count; col++) {
        const tint = (rand() - 0.5) * 10;
        const x = col * step + gap / 2, y = r * step + gap / 2;
        const w = step - gap, h = step - gap;
        g.fillStyle = `rgb(${Math.round(baseRGB[0] + tint)},${Math.round(baseRGB[1] + tint)},${Math.round(baseRGB[2] + tint)})`;
        g.fillRect(x, y, w, h);
        // 细腻石纹斑点
        for (let i = 0; i < 16; i++) {
          g.fillStyle = `rgba(140,136,128,${(0.03 + rand() * 0.04).toFixed(3)})`;
          g.beginPath();
          g.arc(x + rand() * w, y + rand() * h, 4 + rand() * 14, 0, Math.PI * 2);
          g.fill();
        }
        g.strokeStyle = "rgba(255,255,255,0.22)";
        g.lineWidth = 1;
        g.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
      }
    }
    return upload(c, true);
  }

  function makePlaster(baseRGB, seed) {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const rand = seeded(seed);
    g.fillStyle = `rgb(${baseRGB.join(",")})`;
    g.fillRect(0, 0, S, S);
    for (let i = 0; i < 240; i++) {
      const v = rand() > 0.5 ? 255 : 155;
      g.fillStyle = `rgba(${v},${v},${v - 5},${(0.015 + rand() * 0.028).toFixed(3)})`;
      g.beginPath();
      g.arc(rand() * S, rand() * S, 6 + rand() * 24, 0, Math.PI * 2);
      g.fill();
    }
    return upload(c, true);
  }

  function makeMarble(seed) {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const rand = seeded(seed);
    g.fillStyle = "#efeee9";
    g.fillRect(0, 0, S, S);
    for (let i = 0; i < 14; i++) {
      g.strokeStyle = `rgba(142,146,150,${(0.08 + rand() * 0.14).toFixed(3)})`;
      g.lineWidth = 1 + rand() * 3.5;
      let x = rand() * S, y = 0;
      g.beginPath();
      g.moveTo(x, y);
      for (let s = 1; s <= 12; s++) {
        x += (rand() - 0.45) * 28;
        y = (s / 12) * S;
        g.lineTo(x, y);
      }
      g.stroke();
    }
    return upload(c, true);
  }

  function makeFabric(baseRGB, seed) {
    const S = 128;
    const [c, g] = makeCanvas(S);
    const rand = seeded(seed);
    g.fillStyle = `rgb(${baseRGB.join(",")})`;
    g.fillRect(0, 0, S, S);
    for (let y = 0; y < S; y += 2) {
      for (let x = 0; x < S; x += 2) {
        const checker = ((x + y) / 2) % 2 === 0;
        const delta = (checker ? 8 : -8) + (rand() - 0.5) * 8;
        g.fillStyle = `rgb(${Math.max(0, Math.min(255, Math.round(baseRGB[0] + delta)))},${Math.max(0, Math.min(255, Math.round(baseRGB[1] + delta)))},${Math.max(0, Math.min(255, Math.round(baseRGB[2] + delta)))})`;
        g.fillRect(x, y, 2, 2);
      }
    }
    return upload(c, true);
  }

  function makeMetal(baseRGB) {
    const S = 128;
    const [c, g] = makeCanvas(S);
    const rand = seeded(77);
    g.fillStyle = `rgb(${baseRGB.join(",")})`;
    g.fillRect(0, 0, S, S);
    for (let y = 0; y < S; y++) {
      const a = 0.01 + rand() * 0.022;
      g.fillStyle = rand() > 0.5 ? `rgba(255,255,255,${a.toFixed(3)})` : `rgba(40,44,48,${a.toFixed(3)})`;
      g.fillRect(0, y, S, 1);
    }
    return upload(c, true);
  }

  function makeRug() {
    const S = 1024;
    const [c,g] = makeCanvas(S);
    const rand = seeded(303);
    const cloth = g.createImageData(S,S);
    for (let y=0; y<S; y++) {
      const yarn = 10*(rand()-.5);
      for (let x=0; x<S; x++) {
        const edge = Math.min(x,y,S-1-x,S-1-y);
        const border = edge<5 || (edge>23 && edge<28) || (edge>37 && edge<40);
        const stitch = ((x>>1)+(y>>2))%2;
        const fiber = yarn + 54*(rand()-.5) + (stitch ? 6 : -6);
        const tone = (border ? 119 : 206) + fiber;
        const k = 4*(y*S+x);
        cloth.data[k] = tone;
        cloth.data[k+1] = tone-12;
        cloth.data[k+2] = tone-29;
        cloth.data[k+3] = 255;
      }
    }
    g.putImageData(cloth,0,0);
    return upload(c, false);
  }

  function makeBooks() {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const rand = seeded(909);
    g.fillStyle = "#3a2e25";
    g.fillRect(0, 0, S, S);
    const palette = ["#355c50", "#8e513a", "#c9a87a", "#3f5368", "#d8d1c2", "#6b7d64", "#9e6b4d", "#4a4e57"];
    let x = 2;
    while (x < S - 8) {
      const bw = 9 + Math.floor(rand() * 14);
      const bh = Math.floor(S * (0.68 + rand() * 0.28));
      g.fillStyle = palette[Math.floor(rand() * palette.length)];
      g.fillRect(x, S - bh, bw - 1, bh);
      g.fillStyle = "rgba(255,255,255,0.22)";
      g.fillRect(x + 2, S - bh + 12, bw - 5, 3);
      g.fillRect(x + 2, S - 18, bw - 5, 2);
      x += bw;
    }
    return upload(c, true);
  }

  function makeScreen() {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const grad = g.createLinearGradient(0, 0, S, S);
    grad.addColorStop(0, "#10171d");
    grad.addColorStop(0.42, "#1c2833");
    grad.addColorStop(0.55, "#2b3b49");
    grad.addColorStop(1, "#0d1216");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);
    // 柔和高光斜带模拟玻璃反光
    g.fillStyle = "rgba(255,255,255,0.06)";
    g.beginPath();
    g.moveTo(0, 40); g.lineTo(130, 0); g.lineTo(185, 0); g.lineTo(0, 95);
    g.closePath();
    g.fill();
    return upload(c, false);
  }

  function makeWindowSky() {
    const S = 256;
    const [c, g] = makeCanvas(S);
    const grad = g.createLinearGradient(0, 0, 0, S);
    grad.addColorStop(0, "#4f9ad4");
    grad.addColorStop(0.45, "#8bc5e8");
    grad.addColorStop(0.74, "#dceef8");
    grad.addColorStop(0.84, "#efe9d8");
    grad.addColorStop(1, "#c2cfba");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);
    // 柔和白云
    const clouds = [[56, 74, 34, 14], [92, 68, 28, 12], [182, 92, 40, 15], [212, 86, 26, 12]];
    for (const [cx, cy, rx, ry] of clouds) {
      g.fillStyle = "rgba(255,255,255,0.45)";
      g.beginPath();
      g.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      g.fill();
    }
    // 远景树线与低层轮廓
    g.fillStyle = "rgba(116,138,112,0.52)";
    g.beginPath();
    g.moveTo(0, S);
    for (let x = 0; x <= S; x += 16) {
      const h = 210 + Math.sin(x * 0.08) * 10 + Math.cos(x * 0.21) * 6;
      g.lineTo(x, h);
    }
    g.lineTo(S, S);
    g.closePath();
    g.fill();
    return upload(c, false);
  }

  function makeContactShadow() {
    const S = 128;
    const [c, g] = makeCanvas(S);
    const grad = g.createRadialGradient(S / 2, S / 2, S * 0.14, S / 2, S / 2, S * 0.5);
    grad.addColorStop(0, "rgba(24,20,16,0.42)");
    grad.addColorStop(0.55, "rgba(24,20,16,0.20)");
    grad.addColorStop(1, "rgba(24,20,16,0.0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);
    return upload(c, false);
  }

  function makeSunPatch() {
    const S = 128;
    const [c, g] = makeCanvas(S);
    const grad = g.createLinearGradient(0, 0, 0, S);
    grad.addColorStop(0, "rgba(255,244,214,0.28)");
    grad.addColorStop(0.7, "rgba(255,240,200,0.12)");
    grad.addColorStop(1, "rgba(255,240,200,0.0)");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);
    return upload(c, false);
  }

  function makeMirrorTex() {
    const S = 128;
    const [c, g] = makeCanvas(S);
    const grad = g.createLinearGradient(0, 0, S, S);
    grad.addColorStop(0, "#cfdbe2");
    grad.addColorStop(0.5, "#e8eff2");
    grad.addColorStop(1, "#bac8d0");
    g.fillStyle = grad;
    g.fillRect(0, 0, S, S);
    g.fillStyle = "rgba(255,255,255,0.28)";
    g.beginPath();
    g.moveTo(0, 26); g.lineTo(74, 0); g.lineTo(106, 0); g.lineTo(0, 60);
    g.closePath();
    g.fill();
    return upload(c, false);
  }

  function makeArt() {
    const S = 256;
    const [c, g] = makeCanvas(S);
    g.fillStyle = "#efe9dd";
    g.fillRect(0, 0, S, S);
    g.fillStyle = "#c9855a";
    g.beginPath();
    g.arc(92, 92, 56, 0, Math.PI * 2);
    g.fill();
    g.fillStyle = "#355d51";
    g.fillRect(102, 118, 122, 110);
    g.fillStyle = "#d8c3a5";
    g.beginPath();
    g.moveTo(32, 228); g.lineTo(160, 122); g.lineTo(224, 228);
    g.closePath();
    g.fill();
    g.strokeStyle = "rgba(38,42,38,0.45)";
    g.lineWidth = 4;
    g.strokeRect(18, 18, S - 36, S - 36);
    return upload(c, false);
  }

  const white = makeWhiteTex();
  return {
    woodFloor:   { tex: makeWood([182, 144, 102], [104, 72, 42], 6, 11), rough: 0.36, metal: 0.0, emissive: 0.0, tileScale: 0.55 },
    tile:        { tex: makeTile([218, 214, 206], [164, 158, 148], 2, 22), rough: 0.24, metal: 0.0, emissive: 0.0, tileScale: 0.85 },
    plaster:     { tex: makePlaster([224, 220, 210], 33), rough: 0.90, metal: 0.0, emissive: 0.0, tileScale: 0.5 },
    ceiling:     { tex: makePlaster([242, 240, 234], 44), rough: 0.95, metal: 0.0, emissive: 0.02, tileScale: 0.5 },
    woodDark:    { tex: makeWood([104, 68, 44], [48, 28, 16], 0, 55, false), rough: 0.42, metal: 0.0, emissive: 0.0, tileScale: 0.9 },
    woodLight:   { tex: makeWood([200, 166, 124], [128, 96, 62], 0, 66, false), rough: 0.44, metal: 0.0, emissive: 0.0, tileScale: 0.9 },
    cabinetWhite:{ tex: makePlaster([244, 242, 238], 77), rough: 0.32, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    cabinetGrey: { tex: makePlaster([178, 184, 182], 88), rough: 0.38, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    cabinetSage: { tex: makePlaster([148, 168, 154], 89), rough: 0.46, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    fabricCream: { tex: makeFabric([222, 214, 198], 101), rough: 0.95, metal: 0.0, emissive: 0.0, tileScale: 1.4 },
    fabricGrey:  { tex: makeFabric([148, 154, 154], 102), rough: 0.95, metal: 0.0, emissive: 0.0, tileScale: 1.4 },
    fabricTeal:  { tex: makeFabric([84, 122, 114], 103), rough: 0.95, metal: 0.0, emissive: 0.0, tileScale: 1.4 },
    fabricWarm:  { tex: makeFabric([206, 152, 112], 104), rough: 0.92, metal: 0.0, emissive: 0.0, tileScale: 1.4 },
    leather:     { tex: makeFabric([158, 96, 58], 105), rough: 0.44, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    marble:      { tex: makeMarble(202), rough: 0.16, metal: 0.0, emissive: 0.0, tileScale: 0.7 },
    ceramic:     { tex: makePlaster([248, 248, 246], 203), rough: 0.12, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    metal:       { tex: makeMetal([186, 190, 194]), rough: 0.26, metal: 0.88, emissive: 0.0, tileScale: 1.0 },
    metalDark:   { tex: makeMetal([56, 60, 64]), rough: 0.30, metal: 0.84, emissive: 0.0, tileScale: 1.0 },
    chrome:      { tex: makeMetal([226, 230, 234]), rough: 0.10, metal: 0.96, emissive: 0.0, tileScale: 1.0 },
    brass:       { tex: makeMetal([206, 170, 102]), rough: 0.22, metal: 0.90, emissive: 0.0, tileScale: 1.0 },
    darkGlass:   { tex: makeScreen(), rough: 0.07, metal: 0.38, emissive: 0.03, tileScale: 1.0 },
    screen:      { tex: makeScreen(), rough: 0.05, metal: 0.28, emissive: 0.08, tileScale: 1.0 },
    mirror:      { tex: makeMirrorTex(), rough: 0.04, metal: 0.92, emissive: 0.04, tileScale: 1.0 },
    windowGlass: { tex: makeWindowSky(), rough: 0.05, metal: 0.08, emissive: 0.38, tileScale: 1.0, alpha: 0.92 },
    books:       { tex: makeBooks(), rough: 0.76, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    rug:         { tex: makeRug(), rough: 0.96, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    plant:       { tex: makePlaster([66, 112, 68], 304), rough: 0.56, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    plantDark:   { tex: makePlaster([42, 78, 46], 305), rough: 0.52, metal: 0.0, emissive: 0.0, tileScale: 1.0 },
    lampGlow:    { tex: white, rough: 0.4, metal: 0.0, emissive: 1.25, tileScale: 1.0, tint: [1.0, 0.90, 0.70] },
    highlight:   { tex: white, rough: 0.45, metal: 0.0, emissive: 0.20, tileScale: 1.0, tint: [0.95, 0.58, 0.30] },
    shadow:      { tex: makeContactShadow(), rough: 1.0, metal: 0.0, emissive: 0.0, tileScale: 1.0, isShadow: true },
    sunPatch:    { tex: makeSunPatch(), rough: 1.0, metal: 0.0, emissive: 0.85, tileScale: 1.0, isAdditive: true },
    water:       { tex: makeMirrorTex(), rough: 0.04, metal: 0.22, emissive: 0.14, tileScale: 1.0, alpha: 0.74 },
    art1:        { tex: makeArt(), rough: 0.65, metal: 0.0, emissive: 0.04, tileScale: 1.0 },
  };
}

// 智能朝向：让家具的局部 +Z（正面）朝向室内开阔区域（远离最近墙面，沙发面向电视，椅子面向桌子）。
function detectFurnitureTransform(room, f, pose) {
  const poly = room.polygon;
  let extraYaw = 0;
  let swapWD = false;

  // 沙发优先朝向同房间最近的电视；餐椅/办公椅优先朝向最近的桌子。
  if (f.category === "sofa") {
    const tv = room.furniture.find(o => o.category === "television");
    if (tv) {
      const dx = tv.pose.x - pose.x, dz = tv.pose.z - pose.z;
      if (Math.abs(dx) > Math.abs(dz)) {
        extraYaw = dx >= 0 ? Math.PI / 2 : -Math.PI / 2;
        swapWD = f.size.depth > f.size.width;
      } else {
        extraYaw = dz >= 0 ? 0 : Math.PI;
      }
      return { yaw: extraYaw, w: swapWD ? f.size.depth : f.size.width, d: swapWD ? f.size.width : f.size.depth };
    }
  }
  if (f.category === "chair") {
    const tables = room.furniture.filter(o => o.category === "table");
    if (tables.length) {
      const t = tables.reduce((b, o) => Math.hypot(o.pose.x - pose.x, o.pose.z - pose.z) < Math.hypot(b.pose.x - pose.x, b.pose.z - pose.z) ? o : b, tables[0]);
      const dx = t.pose.x - pose.x, dz = t.pose.z - pose.z;
      if (Math.hypot(dx, dz) < 2.2) {
        return { yaw: Math.atan2(dx, dz), w: f.size.width, d: f.size.depth };
      }
    }
  }

  // 计算距最近多边形边界的方向，正面朝向远离墙的一侧。
  let minD = Infinity, bestOut = { x: 0, z: 1 };
  for (let i = 0; i < poly.length; i++) {
    const a = poly[i], b = poly[(i + 1) % poly.length];
    const abx = b.x - a.x, abz = b.z - a.z;
    const len2 = abx * abx + abz * abz;
    const t = len2 > 1e-8 ? Math.max(0, Math.min(1, ((pose.x - a.x) * abx + (pose.z - a.z) * abz) / len2)) : 0;
    const px = a.x + abx * t, pz = a.z + abz * t;
    const dist = Math.hypot(pose.x - px, pose.z - pz);
    if (dist < minD) {
      minD = dist;
      const nx = pose.x - px, nz = pose.z - pz;
      const nl = Math.hypot(nx, nz) || 1;
      bestOut = { x: nx / nl, z: nz / nl };
    }
  }

  // 选出与室内方向最接近的局部轴（+Z, -Z, +X, -X）
  const c = Math.cos(pose.yaw), s = Math.sin(pose.yaw);
  const axes = [
    { extra: 0, swap: false, dir: { x: s, z: c } },
    { extra: Math.PI, swap: false, dir: { x: -s, z: -c } },
    { extra: Math.PI / 2, swap: true, dir: { x: c, z: -s } },
    { extra: -Math.PI / 2, swap: true, dir: { x: -c, z: s } }
  ];
  let chosen = axes[0], bestDot = -Infinity;
  for (const ax of axes) {
    const dot = ax.dir.x * bestOut.x + ax.dir.z * bestOut.z;
    if (dot > bestDot) {
      bestDot = dot;
      chosen = ax;
    }
  }
  return {
    yaw: pose.yaw + chosen.extra,
    w: chosen.swap ? f.size.depth : f.size.width,
    d: chosen.swap ? f.size.width : f.size.depth
  };
}

// 为每件家具生成精细多部件 3D 模型（局部坐标系：+Z 为正面，y=0 为地面）。
function buildFurnitureModel(room, f, pose, floorY, isSelected, addPart, addShadow) {
  const { yaw, w: W, d: D } = detectFurnitureTransform(room, f, pose);
  const H = f.size.height;
  const baseY = Math.max(floorY, pose.y - H / 2);
  const cy = Math.cos(yaw), sy = Math.sin(yaw);

  const toWorld = (lx, ly, lz) => [
    pose.x + lx * cy + lz * sy,
    baseY + ly,
    pose.z - lx * sy + lz * cy
  ];
  const noTint = new Set(["screen", "mirror", "darkGlass", "lampGlow", "windowGlass", "water", "art1"]);
  const box = (lx, ly, lz, sx, sy_, sz, mat, tint = null) => {
    const selTint = isSelected && !noTint.has(mat) ? [1.0, 0.82, 0.64] : tint;
    addPart(toWorld(lx, ly, lz), [sx, sy_, sz], yaw, mat, selTint);
  };
  const leg = (lx, lz, h, r = 0.028, mat = "woodDark") => box(lx, h / 2, lz, r * 2, h, r * 2, mat);

  // 落地软接触阴影（AO），极大增强家具与地面贴合的真实感。
  addShadow(pose.x, floorY + 0.004, pose.z, W * 1.18 + 0.14, D * 1.18 + 0.14, yaw);

  const cat = f.category;
  const name = f.name || "";

  if (cat === "sofa") {
    const legH = 0.11;
    const baseH = 0.16;
    const seatH = 0.16;
    const backD = Math.min(0.24, D * 0.28);
    const armW = Math.min(0.16, W * 0.09);
    // 实木锥形脚 + 底座框
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) leg(sx * (W / 2 - 0.1), sz * (D / 2 - 0.1), legH, 0.026, "woodDark");
    box(0, legH + baseH / 2, 0, W, baseH, D, "woodLight");
    // 靠背 + 左右扶手
    box(0, legH + baseH + (H - legH - baseH) * 0.5, -D / 2 + backD / 2, W, H - legH - baseH, backD, "fabricCream");
    for (const sx of [-1, 1]) {
      box(sx * (W / 2 - armW / 2), legH + baseH + 0.20, 0.02, armW, 0.36, D - 0.04, "fabricCream");
    }
    // 3 块分体坐垫与靠枕
    const innerW = W - armW * 2;
    const nC = Math.max(2, Math.round(innerW / 0.72));
    const cw = (innerW - 0.02 * (nC - 1)) / nC;
    const seatD = D - backD - 0.02;
    for (let i = 0; i < nC; i++) {
      const cx = -innerW / 2 + cw / 2 + i * (cw + 0.02);
      box(cx, legH + baseH + seatH / 2, -D / 2 + backD + seatD / 2 + 0.01, cw, seatH, seatD, "fabricCream");
      const pillowMat = i % 2 === 0 ? "fabricTeal" : "fabricWarm";
      box(cx, legH + baseH + seatH + 0.19, -D / 2 + backD + 0.11, cw * 0.76, 0.34, 0.14, pillowMat);
    }
    return;
  }

  if (cat === "bed") {
    const legH = 0.09;
    const frameH = 0.18;
    const mattH = 0.20;
    const headH = Math.max(H + 0.38, 1.02);
    const headD = 0.12;
    // 床架与软包床头
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) leg(sx * (W / 2 - 0.08), sz * (D / 2 - 0.08), legH, 0.032, "woodDark");
    box(0, legH + frameH / 2, 0, W, frameH, D, "woodDark");
    box(0, headH / 2 + 0.02, -D / 2 + headD / 2, W + 0.04, headH, headD, "fabricGrey");
    // 床垫（白色床单）
    const mD = D - headD - 0.05;
    box(0, legH + frameH + mattH / 2, headD / 2 + 0.01, W - 0.08, mattH, mD, "cabinetWhite");
    // 被子（折叠覆盖 68%）
    const qD = mD * 0.68;
    const qMat = name.includes("主") ? "fabricTeal" : "fabricWarm";
    box(0, legH + frameH + mattH + 0.04, D / 2 - qD / 2 - 0.03, W - 0.03, 0.09, qD, qMat);
    // 枕头
    const pCount = W >= 1.6 ? 2 : 1;
    const pW = (W - 0.26) / pCount;
    for (let i = 0; i < pCount; i++) {
      const px = -W / 2 + 0.13 + pW / 2 + i * pW;
      box(px, legH + frameH + mattH + 0.075, -D / 2 + headD + 0.22, pW - 0.06, 0.14, 0.36, "cabinetWhite");
    }
    return;
  }

  if (cat === "table") {
    const isCoffee = name.includes("茶几") || H < 0.56;
    const isDesk = name.includes("书桌") || name.includes("梳妆");
    const topT = isCoffee ? 0.045 : 0.04;
    const topMat = name.includes("餐桌") ? "woodDark" : "woodLight";
    // 桌面
    box(0, H - topT / 2, 0, W, topT, D, topMat);
    // 四条桌腿
    for (const sx of [-1, 1]) {
      for (const sz of [-1, 1]) {
        leg(sx * (W / 2 - 0.08), sz * (D / 2 - 0.07), H - topT, isCoffee ? 0.025 : 0.028, topMat);
      }
    }
    if (isCoffee) {
      // 茶几下层抽屉箱 + 拉手
      box(0, H - topT - 0.09, 0, W - 0.12, 0.16, D - 0.10, "woodDark");
      box(0, H - topT - 0.09, D / 2 - 0.045, 0.22, 0.018, 0.02, "brass");
      // 台面小花瓶
      box(W * 0.25, H + 0.07, 0, 0.10, 0.14, 0.10, "ceramic");
      box(W * 0.25, H + 0.18, 0, 0.16, 0.14, 0.16, "plant");
    } else if (isDesk) {
      // 抽屉下沿
      box(0, H - topT - 0.055, 0, W - 0.10, 0.10, D - 0.12, topMat);
      box(-W * 0.28, H - topT - 0.055, D / 2 - 0.055, 0.14, 0.016, 0.018, "metal");
      box(W * 0.28, H - topT - 0.055, D / 2 - 0.055, 0.14, 0.016, 0.018, "metal");
      if (name.includes("书桌") && W >= 1.1) {
        // 显示器 + 底座 + 键盘 + 暖光台灯
        box(0, H + 0.02, -D * 0.24, 0.20, 0.02, 0.16, "metalDark");
        box(0, H + 0.14, -D * 0.28, 0.05, 0.22, 0.04, "metalDark");
        box(0, H + 0.26, -D * 0.25, 0.62, 0.36, 0.03, "metalDark");
        box(0, H + 0.26, -D * 0.233, 0.59, 0.33, 0.008, "screen");
        box(0, H + 0.012, 0.06, 0.36, 0.018, 0.13, "cabinetWhite");
        // 台灯
        box(-W * 0.36, H + 0.015, -D * 0.18, 0.14, 0.025, 0.14, "brass");
        box(-W * 0.36, H + 0.20, -D * 0.18, 0.025, 0.36, 0.025, "brass");
        box(-W * 0.36, H + 0.38, -D * 0.12, 0.20, 0.11, 0.20, "lampGlow");
      } else {
        // 梳妆镜
        box(0, H + 0.22, -D * 0.28, 0.42, 0.42, 0.03, "brass");
        box(0, H + 0.22, -D * 0.262, 0.37, 0.37, 0.01, "mirror");
      }
    } else {
      // 餐桌摆设（水果盘/杯具）
      box(-0.18, H + 0.03, 0, 0.24, 0.05, 0.24, "ceramic");
      box(0.22, H + 0.045, 0.12, 0.08, 0.09, 0.08, "ceramic");
    }
    return;
  }

  if (cat === "chair") {
    const isOffice = name.includes("工学") || name.includes("办公");
    const isLounge = name.includes("休闲");
    if (isOffice) {
      // 五星脚轮底座 + 气压杆 + 座垫 + 网布靠背 + 扶手 + 头枕
      box(0, 0.06, 0, W * 0.85, 0.04, 0.06, "metalDark");
      box(0, 0.06, 0, 0.06, 0.04, W * 0.85, "metalDark");
      box(0, 0.25, 0, 0.06, 0.36, 0.06, "chrome");
      box(0, 0.46, 0.02, W * 0.80, 0.08, D * 0.78, "fabricGrey");
      box(0, 0.78, -D * 0.32, W * 0.74, 0.56, 0.06, "metalDark");
      box(0, H - 0.09, -D * 0.32, 0.26, 0.14, 0.06, "fabricGrey");
      for (const sx of [-1, 1]) {
        box(sx * (W * 0.40), 0.58, 0, 0.04, 0.22, 0.04, "metalDark");
        box(sx * (W * 0.40), 0.68, 0.02, 0.06, 0.03, 0.24, "metalDark");
      }
      return;
    }
    if (isLounge) {
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) leg(sx * (W * 0.36), sz * (D * 0.36), 0.26, 0.025, "woodDark");
      box(0, 0.36, 0.02, W * 0.90, 0.20, D * 0.86, "leather");
      box(0, 0.62, -D * 0.32, W * 0.88, 0.44, 0.16, "leather");
      for (const sx of [-1, 1]) box(sx * (W * 0.40), 0.52, 0.02, 0.11, 0.26, D * 0.72, "leather");
      return;
    }
    // 餐椅
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) leg(sx * (W * 0.38), sz * (D * 0.38), 0.44, 0.020, "woodDark");
    box(0, 0.46, 0, W * 0.92, 0.06, D * 0.90, "fabricGrey");
    box(0, 0.68, -D * 0.38, W * 0.88, H - 0.50, 0.05, "woodDark");
    return;
  }

  if (cat === "television") {
    // 超薄电视机机身 + 金属边框 + 光滑反光屏（紧贴墙面内侧）
    box(0, H / 2, -0.012, W, H, 0.036, "metalDark");
    box(0, H / 2, 0.012, W - 0.036, H - 0.036, 0.012, "screen");
    return;
  }

  if (cat === "refrigerator") {
    // 双门冰箱：不锈钢机身、左右对开分门、竖长镀铬拉手
    box(0, H / 2, -0.02, W, H, D - 0.04, "metal");
    const doorW = (W - 0.03) / 2;
    box(-doorW / 2 - 0.008, H / 2, D / 2 - 0.025, doorW, H - 0.06, 0.05, "metal");
    box(doorW / 2 + 0.008, H / 2, D / 2 - 0.025, doorW, H - 0.06, 0.05, "metal");
    box(-0.045, H * 0.52, D / 2 + 0.018, 0.022, H * 0.42, 0.03, "chrome");
    box(0.045, H * 0.52, D / 2 + 0.018, 0.022, H * 0.42, 0.03, "chrome");
    // 冷饮屏
    box(-doorW / 2, H * 0.66, D / 2 + 0.005, 0.14, 0.22, 0.012, "screen");
    return;
  }

  if (cat === "stove") {
    box(0, (H - 0.05) / 2, 0, W, H - 0.05, D, "cabinetGrey");
    box(0, H - 0.025, 0, W + 0.02, 0.05, D + 0.02, "marble");
    // 钢化玻璃面板 + 双灶头 + 金属旋钮
    box(0, H + 0.012, -0.02, W * 0.84, 0.024, D * 0.72, "darkGlass");
    for (const sx of [-1, 1]) {
      box(sx * W * 0.22, H + 0.035, -0.02, 0.18, 0.025, 0.18, "metalDark");
      box(sx * W * 0.22, H + 0.028, D * 0.26, 0.04, 0.03, 0.04, "chrome");
    }
    // 柜门分缝拉手
    box(0, H * 0.48, D / 2 + 0.012, W * 0.35, 0.018, 0.022, "metal");
    return;
  }

  if (cat === "oven") {
    box(0, H / 2, 0, W, H, D, "cabinetGrey");
    box(0, H * 0.48, D / 2 + 0.008, W * 0.88, H * 0.56, 0.02, "darkGlass");
    box(0, H * 0.80, D / 2 + 0.008, W * 0.88, H * 0.14, 0.02, "metalDark");
    box(0, H * 0.70, D / 2 + 0.032, W * 0.68, 0.025, 0.03, "chrome");
    box(0, H - 0.02, 0, W + 0.01, 0.04, D + 0.01, "marble");
    return;
  }

  if (cat === "dishwasher") {
    box(0, H / 2, 0, W, H, D, "metal");
    box(0, H * 0.84, D / 2 + 0.008, W * 0.88, H * 0.10, 0.02, "metalDark");
    box(0, H * 0.72, D / 2 + 0.028, W * 0.66, 0.022, 0.026, "chrome");
    box(0, H - 0.02, 0, W + 0.01, 0.04, D + 0.01, "marble");
    return;
  }

  if (cat === "washerDryer") {
    box(0, H / 2, 0, W, H, D, "cabinetGrey");
    // 顶部控制面板 + 洗涤盒 + 滚筒玻璃舷窗
    box(0, H - 0.11, D / 2 + 0.008, W * 0.90, 0.14, 0.02, "metalDark");
    box(0, H - 0.11, D / 2 + 0.022, 0.06, 0.06, 0.025, "chrome");
    box(0, H * 0.44, D / 2 + 0.012, W * 0.64, W * 0.64, 0.04, "metalDark");
    box(0, H * 0.44, D / 2 + 0.026, W * 0.50, W * 0.50, 0.024, "darkGlass");
    return;
  }

  if (cat === "sink") {
    const isBath = name.includes("洗手") || name.includes("双台盆");
    // 浴柜/橱柜 + 岩板台面 + 陶瓷盆 + 金属鹅颈龙头
    box(0, (H - 0.06) / 2, -0.01, W * 0.96, H - 0.06, D * 0.92, isBath ? "woodLight" : "cabinetGrey");
    box(0, H - 0.03, 0, W + 0.02, 0.06, D + 0.02, "marble");
    const basins = name.includes("双台盆") ? [-W * 0.25, W * 0.25] : [0];
    for (const bx of basins) {
      box(bx, H + 0.01, 0.03, Math.min(0.48, W * 0.45), 0.02, D * 0.60, "ceramic");
      box(bx, H + 0.12, -D * 0.30, 0.028, 0.22, 0.028, "chrome");
      box(bx, H + 0.22, -D * 0.20, 0.026, 0.028, 0.20, "chrome");
    }
    if (isBath) {
      // 浴室发光镜面
      box(0, H + 0.52, -D / 2 + 0.04, W * 0.88, 0.72, 0.04, "cabinetWhite");
      box(0, H + 0.52, -D / 2 + 0.065, W * 0.84, 0.68, 0.012, "mirror");
      box(0, H + 0.90, -D / 2 + 0.08, W * 0.72, 0.03, 0.04, "lampGlow");
    }
    return;
  }

  if (cat === "toilet") {
    // 智能马桶：水箱 + 底座 + 陶瓷座圈/盖板
    box(0, H * 0.52, -D * 0.30, W * 0.88, H * 0.96, D * 0.34, "ceramic");
    box(0, 0.20, D * 0.08, W * 0.76, 0.40, D * 0.64, "ceramic");
    box(0, 0.43, D * 0.10, W * 0.84, 0.06, D * 0.66, "ceramic");
    box(0, H + 0.008, -D * 0.30, 0.09, 0.016, 0.05, "chrome");
    return;
  }

  if (cat === "bathtub") {
    // 厚壁独立浴缸 + 内部浅蓝水体 + 落地金属龙头
    const t = 0.08;
    box(0, 0.07, 0, W, 0.14, D, "ceramic");
    box(0, H / 2, -D / 2 + t / 2, W, H, t, "ceramic");
    box(0, H / 2, D / 2 - t / 2, W, H, t, "ceramic");
    box(-W / 2 + t / 2, H / 2, 0, t, H, D, "ceramic");
    box(W / 2 - t / 2, H / 2, 0, t, H, D, "ceramic");
    box(0, H * 0.70, 0, W - t * 2 - 0.02, 0.04, D - t * 2 - 0.02, "water");
    box(-W * 0.32, H + 0.18, -D * 0.35, 0.036, 0.36, 0.036, "brass");
    box(-W * 0.32, H + 0.35, -D * 0.24, 0.03, 0.03, 0.22, "brass");
    return;
  }

  // storage：根据名称细分书柜、衣柜、电视柜、鞋柜、餐边柜、浴室柜、厨房橱柜、床头柜。
  if (name.includes("书柜") || name.includes("书架")) {
    box(0, H / 2, -D * 0.42, W, H, D * 0.12, "woodDark");
    for (const sx of [-1, 1]) box(sx * (W / 2 - 0.025), H / 2, 0, 0.05, H, D, "woodDark");
    const rows = Math.max(4, Math.floor(H / 0.42));
    for (let i = 0; i <= rows; i++) {
      const y = (i / rows) * (H - 0.04) + 0.02;
      box(0, y, 0, W, 0.035, D, "woodDark");
      if (i < rows) {
        const sh = (H - 0.04) / rows - 0.08;
        box(0, y + sh / 2 + 0.02, -0.02, W - 0.12, sh, D * 0.72, "books");
      }
    }
    return;
  }

  if (name.includes("衣柜") || name.includes("大衣柜")) {
    box(0, H / 2, -0.02, W, H, D - 0.04, "cabinetWhite");
    const doors = W >= 1.8 ? 3 : 2;
    const dw = (W - 0.04) / doors;
    for (let i = 0; i < doors; i++) {
      const dx = -W / 2 + 0.02 + dw / 2 + i * dw;
      box(dx, H / 2, D / 2 - 0.02, dw - 0.015, H - 0.08, 0.035, i % 2 === 0 ? "cabinetWhite" : "woodLight");
      box(dx + (i === 0 ? dw * 0.34 : -dw * 0.34), H * 0.48, D / 2 + 0.012, 0.018, 0.42, 0.022, "brass");
    }
    return;
  }

  if (name.includes("床头柜")) {
    for (const sx of [-1, 1]) for (const sz of [-1, 1]) leg(sx * (W / 2 - 0.05), sz * (D / 2 - 0.05), 0.08, 0.018, "woodDark");
    box(0, (H - 0.08) / 2 + 0.08, 0, W, H - 0.08, D, "woodLight");
    box(0, H * 0.65, D / 2 + 0.008, W * 0.88, H * 0.30, 0.016, "cabinetWhite");
    box(0, H * 0.33, D / 2 + 0.008, W * 0.88, H * 0.30, 0.016, "cabinetWhite");
    box(0, H * 0.65, D / 2 + 0.022, 0.12, 0.016, 0.018, "brass");
    box(0, H * 0.33, D / 2 + 0.022, 0.12, 0.016, 0.018, "brass");
    // 床头暖光小台灯
    box(0, H + 0.06, 0, 0.12, 0.12, 0.12, "ceramic");
    box(0, H + 0.20, 0, 0.22, 0.16, 0.22, "lampGlow");
    return;
  }

  if (name.includes("电视柜")) {
    for (const sx of [-1, 0, 1]) leg(sx * (W / 2 - 0.12), 0, 0.08, 0.02, "woodDark");
    box(0, (H - 0.08) / 2 + 0.08, 0, W, H - 0.08, D, "woodDark");
    const segs = 3;
    const sw = (W - 0.06) / segs;
    for (let i = 0; i < segs; i++) {
      const sx = -W / 2 + 0.03 + sw / 2 + i * sw;
      box(sx, H * 0.56, D / 2 + 0.008, sw - 0.018, H - 0.14, 0.02, "cabinetWhite");
      box(sx, H * 0.56, D / 2 + 0.022, 0.14, 0.016, 0.02, "brass");
    }
    return;
  }

  if (name.includes("料理台") || name.includes("橱柜")) {
    box(0, (H - 0.06) / 2, 0, W, H - 0.06, D, "cabinetGrey");
    box(0, H - 0.03, 0, W + 0.02, 0.06, D + 0.02, "marble");
    const doors = Math.max(2, Math.round(W / 0.55));
    const dw = (W - 0.04) / doors;
    for (let i = 0; i < doors; i++) {
      const dx = -W / 2 + 0.02 + dw / 2 + i * dw;
      box(dx, H * 0.48, D / 2 + 0.008, dw - 0.02, H - 0.14, 0.018, "cabinetWhite");
      box(dx, H * 0.72, D / 2 + 0.022, 0.12, 0.018, 0.02, "metal");
    }
    // 台面电饭煲
    box(W * 0.25, H + 0.11, -0.05, 0.26, 0.22, 0.26, "cabinetWhite");
    box(W * 0.25, H + 0.23, -0.05, 0.22, 0.03, 0.22, "metalDark");
    return;
  }

  // 通用储物柜/餐边柜/鞋柜/浴室柜
  const isBathCab = name.includes("浴") || name.includes("镜柜");
  const bodyMat = isBathCab ? "cabinetWhite" : (name.includes("餐边") || name.includes("阅读") ? "woodLight" : "cabinetWhite");
  box(0, H / 2, 0, W, H, D, bodyMat);
  if (name.includes("餐边") || name.includes("鞋柜") || name.includes("阅读")) {
    box(0, H - 0.02, 0, W + 0.02, 0.04, D + 0.02, "woodDark");
  }
  const doors = Math.max(2, Math.round(W / 0.55));
  const dw = (W - 0.04) / doors;
  for (let i = 0; i < doors; i++) {
    const dx = -W / 2 + 0.02 + dw / 2 + i * dw;
    box(dx, H * 0.48, D / 2 + 0.008, dw - 0.02, H - 0.10, 0.018, isBathCab && i < doors ? "mirror" : bodyMat);
    box(dx + (i % 2 === 0 ? dw * 0.3 : -dw * 0.3), H * 0.52, D / 2 + 0.022, 0.016, 0.20, 0.02, "brass");
  }
  if (name.includes("餐边")) {
    // 台面茶具摆件
    box(-W * 0.22, H + 0.08, 0, 0.16, 0.16, 0.16, "ceramic");
    box(W * 0.24, H + 0.10, 0, 0.09, 0.20, 0.09, "plant");
  }
}

// 为整屋添加软装氛围细节（客厅地毯、窗前阳光光斑、天花板筒灯、绿植、挂画）。
function buildRoomDecor(room, floorY, ceilY, addPart, addShadow, addDecal, customPlant = false) {
  const name = room.name || "";
  const center = roomCenter(room.polygon);
  const xs = room.polygon.map(p => p.x), zs = room.polygon.map(p => p.z);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minZ = Math.min(...zs), maxZ = Math.max(...zs);

  // 天花板嵌入式暖光筒灯
  const lightPositions = [];
  if (maxX - minX > 4.2 && maxZ - minZ > 6.5) {
    lightPositions.push([center.x, ceilY - 0.015, minZ + (maxZ - minZ) * 0.26]);
    lightPositions.push([center.x, ceilY - 0.015, minZ + (maxZ - minZ) * 0.72]);
  } else {
    lightPositions.push([center.x, ceilY - 0.015, center.z]);
  }
  for (const [lx, ly, lz] of lightPositions) {
    addPart([lx, ly, lz], [0.22, 0.025, 0.22], 0, "chrome", null);
    addPart([lx, ly - 0.015, lz], [0.16, 0.012, 0.16], 0, "lampGlow", null);
  }

  // 窗户投射到地面的柔和阳光光斑
  for (const s of room.surfaces) {
    if (s.kind !== "window") continue;
    const hw = s.size.width * 0.48;
    const inward = { x: Math.sin(s.pose.yaw), z: Math.cos(s.pose.yaw) };
    const test = { x: s.pose.x + inward.x * 0.3, z: s.pose.z + inward.z * 0.3 };
    const dir = pointInPoly(room.polygon, test.x, test.z) ? inward : { x: -inward.x, z: -inward.z };
    const px = s.pose.x + dir.x * 0.95;
    const pz = s.pose.z + dir.z * 0.95;
    const angle = Math.atan2(dir.x, dir.z);
    addDecal(px, floorY + 0.005, pz, hw * 2.0, 1.9, angle, "sunPatch");
  }

  // 开放式客厅：柔软大地毯 + 墙角龟背竹绿植 + 装饰挂画
  if (name.includes("客厅") && !name.includes("卫生间")) {
    const sofa = room.furniture.find(f => f.category === "sofa");
    const ct = room.furniture.find(f => f.name.includes("茶几"));
    if (sofa && ct) {
      const rx = (sofa.pose.x + ct.pose.x) / 2 + 0.15;
      const rz = sofa.pose.z;
      addPart([rx, floorY + 0.008, rz], [2.4, 0.014, 3.0], 0, "rug", null);
    }
    if (!customPlant) {
      // 客厅窗边落地绿植（双层陶瓷花盆 + 土壤 + 放射状层叠叶片）
      const px = minX + 0.56, pz = minZ + 0.56;
      addShadow(px, floorY + 0.004, pz, 0.68, 0.68, 0);
      addPart([px, floorY + 0.14, pz], [0.28, 0.28, 0.28], 0, "ceramic", null);
      addPart([px, floorY + 0.31, pz], [0.34, 0.14, 0.34], 0, "ceramic", null);
      addPart([px, floorY + 0.39, pz], [0.30, 0.03, 0.30], 0, "woodDark", null);
      const leaves = [
        [0.0, 0.72, 0.0, 0.04, 0.66, 0.04, 0.0, "woodDark"],
        [-0.14, 0.68, 0.12, 0.28, 0.03, 0.18, 0.65, "plant"],
        [0.16, 0.74, 0.10, 0.30, 0.03, 0.19, -0.55, "plantDark"],
        [-0.12, 0.84, -0.14, 0.32, 0.03, 0.20, 2.35, "plantDark"],
        [0.14, 0.90, -0.10, 0.28, 0.03, 0.18, -2.45, "plant"],
        [0.0, 0.98, 0.15, 0.28, 0.03, 0.18, 0.15, "plant"],
        [-0.08, 1.06, -0.02, 0.26, 0.03, 0.17, 1.15, "plantDark"],
        [0.06, 1.14, 0.04, 0.22, 0.03, 0.15, -1.05, "plant"]
      ];
      for (const [ox, oy, oz, sx, sy_, sz, ry, mat] of leaves) {
        addPart([px + ox, floorY + oy, pz + oz], [sx, sy_, sz], ry, mat, null);
      }
    }
    // 客厅实墙装饰挂画（避开门洞）
    const eastArtX = maxX - 0.048;
    addPart([eastArtX, floorY + 1.54, minZ + 0.95], [0.028, 0.72, 0.92], 0, "woodDark", null);
    addPart([eastArtX - 0.016, floorY + 1.54, minZ + 0.95], [0.012, 0.64, 0.84], 0, "art1", null);
    const westArtX = minX + 0.048;
    addPart([westArtX, floorY + 1.54, maxZ - 1.15], [0.028, 0.76, 1.04], 0, "woodDark", null);
    addPart([westArtX + 0.016, floorY + 1.54, maxZ - 1.15], [0.012, 0.68, 0.96], 0, "art1", null);
  }
  return lightPositions.map(([x, y, z]) => [x, y - 0.12, z]);
}
