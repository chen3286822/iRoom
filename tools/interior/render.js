// Private rendering page. Only the 3D layer is sent to the viewer. Input,
// picking, the minimap and text remain local and at native resolution.
import {createInterior} from "./interior.js";

const {rooms} = await (await fetch("/example.json")).json();
const overlay = document.querySelector("#scene");
let loaded;
const ready = new Promise(resolve => { loaded = resolve; });
const renderer = createInterior(overlay, () => {
  if (draw()) loaded();
});
const output = document.querySelector(".walk-gl");
let camera = {x:0, y:1.6, z:0, yaw:0, pitch:0};
function draw() {
  return renderer.render(32, 32, 1, rooms, rooms[0], null, null, rooms[0], camera, true) !== false;
}
if (draw()) loaded();
await ready;
window.drawFrame = ([roomId, x, y, z, yaw, pitch, width, height, fast]) => {
  camera = {x,y,z,yaw,pitch};
  const current = rooms.find(r => r.id === roomId);
  renderer.render(width,height,1,rooms,current,null,null,current,camera,Boolean(fast));
  // Read the drawing buffer before returning to the event loop.
  return output.toDataURL("image/jpeg", fast ? .75 : .94);
};
overlay.dataset.ready = "true";
