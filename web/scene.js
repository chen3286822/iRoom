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

function makeScene(canvas, select) {
  const ctx = canvas.getContext("2d");
  let rooms = [], active, selected, poses, hits = [];
  let angle, elevation, zoom, dx, dy, top, drag, pending;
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
      const wall = room.surfaces.find(p => p.kind === "wall");
      const floor = wall ? wall.pose.y - wall.size.height / 2 :
        Math.min(0, ...room.furniture.map(f => f.pose.y - f.size.height / 2));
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
    zoom = Math.min(5, Math.max(.45, zoom * factor));
    schedule();
  }
  canvas.addEventListener("wheel", event => {
    event.preventDefault();
    magnify(event.deltaY < 0 ? 1.12 : 1 / 1.12);
  }, { passive: false });
  canvas.addEventListener("pointerdown", event => {
    if (drag || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    drag = { id: event.pointerId, x: event.clientX, y: event.clientY, angle, elevation, dx, dy, pan: top || event.shiftKey };
  });
  canvas.addEventListener("pointermove", event => {
    if (!drag || event.pointerId !== drag.id) return;
    const x = event.clientX - drag.x, y = event.clientY - drag.y;
    if (!drag.moved && Math.hypot(x, y) < 4) return;
    drag.moved = true;
    if (drag.pan) {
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
    for (let i = hits.length - 1; i >= 0; i--) {
      const { outline, room, f } = hits[i];
      if (contains(outline, event.clientX - rect.left, event.clientY - rect.top)) {
        select(room, f);
        return;
      }
    }
  });
  canvas.addEventListener("lostpointercapture", event => {
    if (drag && event.pointerId === drag.id) drag = null;
  });
  new ResizeObserver(schedule).observe(canvas);
  return {
    update(visible, room, furniture, preview, overhead) {
      rooms = visible;
      active = room;
      selected = furniture;
      poses = preview;
      top = overhead;
      schedule();
    },
    fit() { reset(); schedule(); },
    clear() {
      active = selected = poses = drag = null;
      hits = [];
      rooms = [];
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      reset();
    },
    magnify
  };
}
