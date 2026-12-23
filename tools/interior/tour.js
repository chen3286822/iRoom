"use strict";

async function startTour() {
  const response = await fetch("/example.json");
  if (!response.ok) throw Error(response.status);
  const {rooms} = await response.json();
  const label = document.querySelector("#room");
  const buttons = new Map();
  const force = new URLSearchParams(location.search).get("render") === "server";
  const link = document.querySelector("#switch");
  if (force) {
    link.href = "/";
    link.textContent = "恢复自动选择";
  }
  const tour = makeScene(document.querySelector("#scene"), (room, item) => {
    tour.update(rooms, room, item, null, false, "walk");
  }, current => {
    if (!current) return;
    label.textContent = current.name;
    const photo = document.querySelector("#photo");
    photo.href = "/" + current.id.slice(2).toLowerCase() + "-cycles.jpg";
    photo.textContent = current.name + " · Cycles 效果图";
    for (const [room, button] of buttons) button.setAttribute("aria-pressed", String(current === room));
  }, {
    force,
    status(text, busy = false) {
      const output = document.querySelector("#renderer");
      if (output.textContent !== text) {
        output.textContent = text;
        output.setAttribute("aria-busy", String(busy));
      }
    },
    create(canvas, redraw, failed) {
      if (!force) {
        link.href = "/";
        link.textContent = "重试本机渲染";
      }
      return createFrameViewer(canvas, redraw, failed);
    }
  });
  for (const room of rooms) {
    const button = document.createElement("button");
    button.textContent = room.name;
    button.className = "walk-pill";
    button.onclick = () => {
      tour.update(rooms, room, null, null, false, "walk");
      tour.teleport(room);
    };
    buttons.set(room, button);
    document.querySelector("#rooms").append(button);
  }
  for (const [key, forward, right, turn] of [
    ["↺",0,0,1], ["W",1,0,0], ["↻",0,0,-1], ["A",0,-1,0], ["S",-1,0,0], ["D",0,1,0]
  ]) {
    const button = document.createElement("button");
    button.textContent = key;
    button.onpointerdown = event => {
      button.setPointerCapture(event.pointerId);
      tour.setHoldMove(forward,right,turn);
    };
    button.onlostpointercapture = () => tour.setHoldMove(0,0,0);
    document.querySelector(".walk-pad").append(button);
  }
  tour.update(rooms, rooms[0], null, null, false, "walk");
}
startTour().catch(error => {
  console.error(error);
  document.querySelector("#room").textContent = "载入失败，请刷新页面";
});
