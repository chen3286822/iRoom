import {createSplatRenderer} from "./splat.js";

const canvas = document.querySelector("canvas"), status = document.querySelector("#state");
const keys = new Set();
const camera = {x:0,y:0,z:0,yaw:0,pitch:0};
const start = {...camera};
const host = (event) => window.chrome?.webview?.postMessage(event);
const reset = () => { dirty=true; keys.clear(); Object.assign(camera,start); };
const held = (...codes) => Number(codes.some(k=>keys.has(k)));
const clamp = (v,a,b) => Math.max(a,Math.min(b,v));
let drag, dirty=true, ready=false, failed=false, frame=0;
window.addEventListener("resize",()=>dirty=true);
window.chrome?.webview?.addEventListener("message",e=>{
  document.querySelector("#full").textContent=e.data ? "退出全屏" : "全屏";
});
function fail(){
  failed=true;
  status.hidden=false;
  status.textContent="无法显示实景，请检查模型文件和显卡的 WebGL 2 支持。";
  host("failed");
}
window.addEventListener("unhandledrejection",fail);
canvas.addEventListener("webglcontextlost", fail);
document.querySelector("#reset").onclick=reset;
document.querySelector("#exit").onclick=()=>host("exit");
document.querySelector("#full").onclick=()=>host("fullscreen");
window.addEventListener("keydown",e=>{
  if(e.code==="KeyR") reset();
  if(e.code==="Escape") host("exit");
  if(e.code.startsWith("Arrow")) e.preventDefault();
  keys.add(e.code);
});
window.addEventListener("keyup",e=>keys.delete(e.code));
window.addEventListener("blur",()=>{keys.clear();drag=null;});
for (const button of document.querySelectorAll("[data-key]")) {
  button.onpointerdown=e=>{button.setPointerCapture(e.pointerId);keys.add(button.dataset.key);};
  button.onlostpointercapture=()=>keys.delete(button.dataset.key);
}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=e;};
canvas.onlostpointercapture=()=>drag=null;
canvas.onpointermove=e=>{
  if(!drag)return;
  dirty=true;
  camera.yaw-=(e.clientX-drag.clientX)*.005;
  camera.pitch=clamp(camera.pitch-(e.clientY-drag.clientY)*.005,-1.51,1.51);
  drag=e;
};
function move(f,r,up){
  if(!f && !r && !up)return;
  dirty=true;
  const s=Math.sin(camera.yaw), c=Math.cos(camera.yaw);
  camera.x+=r*c-f*s;
  camera.z-=f*c+r*s;
  camera.y+=up;
}
canvas.onwheel=e=>move(-Math.sign(e.deltaY)*.13,0,0);

async function run(){
  // Nerfstudio camera-to-world transform. Forward is the negative Z column.
  const res=await fetch("pose.json");
  if(res.ok){
    const m=(await res.json()).frames?.[0]?.transform_matrix;
    if(m?.length===4){
      Object.assign(start,{x:m[0][3],y:m[1][3],z:m[2][3],
        yaw:Math.atan2(m[0][2],m[2][2]),pitch:Math.asin(clamp(-m[1][2],-1,1))});
    }
  }
  reset();
  const splats=createSplatRenderer(canvas,async()=>"room.splat");
  if(!splats) return fail();
  let last=performance.now();
  function tick(now){
    if(failed)return;
    const dt=Math.min(.06,(now-last)/1000);
    last=now;
    const f=held("KeyW","ArrowUp")-held("KeyS","ArrowDown");
    const r=held("KeyD","ArrowRight")-held("KeyA","ArrowLeft");
    const distance=dt*(held("ShiftLeft")?2.6:1.1)/Math.max(1,Math.hypot(f,r));
    move(f*distance,r*distance,(held("KeyE")-held("KeyQ"))*distance);
    if(dirty && splats.render("room",innerWidth,innerHeight,devicePixelRatio,camera)) {
      dirty=false;
      if(!ready){ready=true;status.hidden=true;host("ready");}
    }
    frame=requestAnimationFrame(tick);
  }
  window.addEventListener("pagehide",()=>{cancelAnimationFrame(frame);splats.dispose();});
  frame=requestAnimationFrame(tick);
}
run().catch(fail);
