const {chromium} = require("playwright-core");
const seconds = 8;

async function checkTrim(page) {
  await page.goto("http://127.0.0.1:3000/render.html");
  await page.waitForFunction(()=>window.drawFrame!==undefined);
  const result = await page.evaluate(async()=>{
    const canvas = document.createElement("canvas");
    canvas.width = 960;
    canvas.height = 540;
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    let worst = 0, jump = 0, previous;
    // Track the center of the shared baseboard between study and bedroom.
    for (let i=-12; i<=12; i++) {
      // Slightly oblique views expose overlapping depth values.
      const dz = i*.025;
      const pic = new Image();
      pic.src = drawFrame(["exLiving",6.7,1.6,3.3+dz,-1.571,-.44,960,540,0]);
      await pic.decode();
      ctx.drawImage(pic,0,0);
      const row = ctx.getImageData(Math.round(420-145*dz),297,120,1).data;
      const gray = [];
      for (let x=0;x<row.length;x+=4) gray.push(row[x+1]);
      const mean = gray.reduce((a,b)=>a+b)/gray.length;
      const sd = Math.sqrt(gray.reduce((a,b)=>a+(b-mean)**2,0)/gray.length);
      worst = Math.max(worst,sd);
      if (previous) jump = Math.max(jump,Math.abs(mean-previous));
      previous = mean;
    }
    return {worst,jump};
  });
  console.log("trim",result);
  if (result.worst>10 || result.jump>8) throw Error("Unstable shared trim");
}

async function benchmark(browser) {
  const page = await browser.newPage({viewport:{width:2560,height:1440}});
  page.on("pageerror", error => { throw error; });
  page.on("console", msg => {
    if (/Shader Error|INVALID_OPERATION|FRAMEBUFFER_INCOMPLETE/.test(msg.text())) throw Error(msg.text());
  });
  await page.addInitScript(() => {
    const proto = WebGL2RenderingContext.prototype;
    const draw = proto.drawElements;
    let queued = false, timer;
    window.samples = [];
    proto.drawElements = function(...args) {
      if (!queued && window.recording) {
        queued = true;
        if (timer === undefined) timer = this.getExtension("EXT_disjoint_timer_query_webgl2");
        const query = timer && this.createQuery();
        if (query) this.beginQuery(timer.TIME_ELAPSED_EXT,query);
        // Fence after all synchronous passes, once per rendered frame.
        queueMicrotask(() => {
          queued = false;
          if (query) this.endQuery(timer.TIME_ELAPSED_EXT);
          const sample = {start:performance.now(), width:this.drawingBufferWidth,
                          height:this.drawingBufferHeight};
          window.samples.push(sample);
          const sync = this.fenceSync(this.SYNC_GPU_COMMANDS_COMPLETE,0);
          this.flush();
          const poll = () => {
            const state = this.clientWaitSync(sync,0,0);
            if (state === this.TIMEOUT_EXPIRED) return requestAnimationFrame(poll);
            if (state === this.WAIT_FAILED) throw Error("GPU sync failed");
            this.deleteSync(sync);
            if (query) {
              if (this.getQueryParameter(query,this.QUERY_RESULT_AVAILABLE) &&
                  !this.getParameter(timer.GPU_DISJOINT_EXT)) {
                sample.gpu = this.getQueryParameter(query,this.QUERY_RESULT)/1e6;
              }
              this.deleteQuery(query);
            }
            sample.end = performance.now();
          };
          requestAnimationFrame(poll);
        });
      }
      return draw.apply(this,args);
    };
  });
  await page.goto("http://127.0.0.1:3000/");
  await page.waitForSelector('#scene[data-pipeline="three-gtao"]',{state:"attached"});
  console.log(await page.innerText("#renderer"));
  for (const button of await page.locator("#rooms button").all()) {
    await button.click();
    const name = await button.textContent();
    await page.waitForFunction(n => document.querySelector("#room").textContent === n,name);
    await page.keyboard.down("q");
    await page.waitForTimeout(750);
    await page.evaluate(() => { window.samples = []; window.recording = true; });
    await page.keyboard.down("w");
    await page.waitForTimeout(seconds*1000+100);
    await page.evaluate(() => { window.recording = false; });
    await page.keyboard.up("w");
    await page.keyboard.up("q");
    await page.waitForFunction(() => window.samples.every(s => s.end));
    const data = await page.evaluate(() => window.samples);
    if (!data.length || data.some(s => s.width!==2560 || s.height!==1440))
      throw Error("Unexpected drawing buffer");
    const elapsed = data.at(-1).end - data[0].start;
    const fps = Math.round(1000*data.length/elapsed);
    const times = data.slice(1).map((s,i)=>s.start-data[i].start).sort((a,b)=>a-b);
    const gpu = data.map(s=>s.gpu).filter(t=>t>0).sort((a,b)=>a-b);
    const slowest = Math.min(...Array.from({length:seconds},(_,i)=>data.filter(s=>
      s.end>=data[0].start+1000*i && s.end<data[0].start+1000*(i+1)).length));
    console.log(name, {fps, minSecond:slowest, p95ms:+times[Math.floor(times.length*.95)].toFixed(2),
      gpuP95ms:gpu.length ? +gpu[Math.floor(gpu.length*.95)].toFixed(2) : null,
      overBudget:times.filter(t=>t>1000/60).length});
    if (slowest < 60) process.exitCode = 1;
  }
  await checkTrim(page);
}

(async () => {
  const browser = await chromium.launch({channel:"msedge",args:["--use-angle=d3d11","--enable-gpu"]});
  try { await benchmark(browser); }
  finally { await browser.close(); }
})();
