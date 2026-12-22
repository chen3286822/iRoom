"use strict";

// Only the local example preview supplies this renderer. The main app and
// user rooms never send a camera pose to the preview server.
function createFrameViewer(overlay, redraw, failed) {
  const canvas = document.createElement("canvas");
  canvas.className = "walk-gl";
  canvas.hidden = true;
  canvas.setAttribute("aria-hidden", "true");
  overlay.before(canvas);
  const ctx = canvas.getContext("2d", {alpha:false});
  const status = document.querySelector("#renderer");
  function report(text, busy) {
    if (status.textContent === text) return;
    status.textContent = text;
    status.setAttribute("aria-busy", String(busy));
  }
  report("正在准备服务端三维画面…", true);
  let active = true, lastView, pending, inFlight = false, settle;
  let currentRoom, first = true;

  // Keep one request in flight. Coalesce input so old camera positions
  // never queue behind an expensive full-resolution frame.
  async function pump() {
    if (!active || !pending || inFlight) return;
    inFlight = true;
    const view = pending;
    pending = null;
    if (!first) report(view[8] ? "正在更新视角…" : "正在生成高清画面…", true);
    try {
      const response = await fetch("/frame.jpg?" + view.join(","), {
        headers: {"X-iRoom-Tour":"1"}
      });
      if (!response.ok) throw Error("HTTP " + response.status);
      const bitmap = await createImageBitmap(await response.blob());
      if (active && view[0] === currentRoom) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        ctx.drawImage(bitmap, 0, 0);
        canvas.hidden = false;
        if (!pending && !view[8]) report("服务端三维渲染", false);
        overlay.dataset.pipeline = "server";
        if (first) {
          first = false;
          redraw();
        }
      }
      bitmap.close();
    } catch (error) {
      if (active) {
        console.warn("服务端未能生成画面", error);
        active = false;
        canvas.remove();
        clearTimeout(settle);
        failed();
      }
    } finally {
      inFlight = false;
      if (active && pending) pump();
    }
  }

  return {
    show(on) { canvas.hidden = !on || first; },
    invalidate() {
      clearTimeout(settle);
      lastView = pending = null;
    },
    render(w,h,ratio,rooms,room,selected,poses,current,walk) {
      if (!current) return false;
      const pose = [current.id, walk.x, walk.y, walk.z, walk.yaw, walk.pitch];
      const key = [...pose, w, h].join(",");
      if (key === lastView) return !first;
      const moving = currentRoom === current.id;
      currentRoom = current.id;
      lastView = key;
      function send(fast) {
        const scale = Math.min(ratio, (fast ? 448 : 1080)/w, (fast ? 300 : 768)/h);
        pending = [...pose, Math.max(1,Math.round(w*scale)), Math.max(1,Math.round(h*scale)), +fast];
        pump();
      }
      clearTimeout(settle);
      send(moving);
      if (moving) settle = setTimeout(() => send(false), 240);
      return !first;
    }
  };
}
