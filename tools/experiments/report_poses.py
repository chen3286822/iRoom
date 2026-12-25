"""Local comparison page. Keep it next to the private experiment files."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(folder):
    rows = []
    for source in sorted(folder.glob("*/split.json")):
        case = source.parent
        plan = json.loads(source.read_text())
        reference = json.loads((case/"reference/transforms.json").read_text())["frames"]
        ba = json.loads((case/"ba/refinement.json").read_text())
        row = dict(case=case.name, geometry=ba, ids=plan["evaluation"],
                   images=[r["file_path"] for r in reference], seeds=plan["seeds"])
        for arm in ("raw", "ba"):
            runs = []
            for seed in plan["seeds"]:
                scores = json.loads((case/f"{arm}{seed}"/"scores.json").read_text())
                if [v["frame"] for v in scores["views"]] != plan["evaluation"] or scores["seed"] != seed or scores["arm"] != arm:
                    raise ValueError("Inconsistent reference set or run identity")
                runs.append(scores["views"])
            row[arm] = runs
        summary = {}
        for region in ("full", "crop"):
            for metric in ("psnr_db", "ssim"):
                values = {arm: [median(v[region][metric] for v in run) for run in row[arm]]
                          for arm in ("raw", "ba")}
                delta = [b-a for a, b in zip(values["raw"], values["ba"])]
                summary[region+"_"+metric] = dict(raw=median(values["raw"]), ba=median(values["ba"]),
                                                  delta=median(delta), low=min(delta), high=max(delta))
        row["summary"] = summary
        rows.append(row)
    if not rows:
        raise ValueError("No experiments")
    return rows


PAGE = """<!doctype html><html lang=zh-CN><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>iRoom · 位姿精修对照</title>
<style>
body{margin:4vw;background:#102126;color:#f3f6f4;font:16px system-ui}h1{font-size:28px}
p,small{color:#bfcccb}section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
figure{margin:0}img{display:block;width:100%}div{overflow:hidden}body.crop img{transform:scale(2)}
select,button{font:inherit;padding:6px;margin:6px;background:#d3f9ed;border:none;border-radius:5px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:9px;border-bottom:1px solid #46636a;text-align:right}
@media(max-width:700px){section{grid-template-columns:1fr}table{font-size:12px}td,th{padding:4px}}
</style><small>iRoom / Mac · 私有开发数据 · 每次训练 300 步</small>
<h1>相机位姿精修能让画面更清楚吗？</h1>
<p>表中每个种子取 3 个视角的中位数，再取 3 个种子的中位数。PSNR 和 SSIM 越高越好。几何误差越低越好。</p>
<table><thead><tr><th>包</th><th>几何误差 px</th><th>PSNR dB</th><th>SSIM</th><th>中央 PSNR dB</th></tr></thead><tbody></tbody></table>
<p>左值为原始位姿，右值为精修位姿。星号表示优化达到迭代上限。使用开发包内预留视角，未做独立场景验收。</p>
包<select id="scene"></select> 帧<select id="frame"></select> 种子<select id="seed"></select>
<button id="zoom">切换中央放大</button><section></section>
<p>原图已缩至 640×480。模型经 IRGS2 导出并用 iRoom Metal 着色器回读。黑区保留计分。缩放只改变显示。</p>
<script>
const data=DATA, q=s=>document.querySelector(s), select=(s,items,idx=0)=>{
 q(s).replaceChildren(...items.map((item,i)=>new Option(item,i)));q(s).selectedIndex=idx};
const fmt=(a,b,n=2)=>a.toFixed(n)+' → '+b.toFixed(n);
for(const r of data){
 const g=r.geometry,v=[r.case+(g.termination==='CONVERGENCE'?'':'*'),fmt(g.before_px,g.after_px)];
 for(const m of ['full_psnr_db','full_ssim','crop_psnr_db']){
 const t=r.summary[m];v.push(fmt(t.raw,t.ba,m==='full_ssim'?4:2))}
 const tr=q('tbody').insertRow();for(const x of v)tr.insertCell().textContent=x}
function draw(){
 const r=data[q('#scene').value],i=q('#frame').value,j=q('#seed').value;
 q('section').replaceChildren();
 for(const [a,title] of [['reference','原始照片'],['raw','原始位姿'],['ba','COLMAP 精修']]){
 const f=document.createElement('figure'),d=document.createElement('div'),im=new Image();
 im.src=r.case+'/'+(a==='reference'?'reference/'+r.images[i]:a+r.seeds[j]+'/view'+i+'.png');
 d.append(im); f.append(d,title);
 if(a!=='reference'){const m=r[a][j][i][document.body.classList.contains('crop')?'crop':'full'];
 f.append(' · '+m.psnr_db.toFixed(2)+' dB · '+m.ssim.toFixed(4))}
 q('section').append(f)}}
function change(){const r=data[q('#scene').value];select('#frame',r.ids,1);select('#seed',r.seeds);draw()}
select('#scene',data.map(r=>r.case));change();q('#scene').onchange=change;
q('#frame').onchange=q('#seed').onchange=draw;q('#zoom').onclick=()=>{document.body.classList.toggle('crop');draw()}
</script></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    report = summarize(root)
    (root/"results.json").write_text(json.dumps(report, indent=2))
    (root/"compare.html").write_text(PAGE.replace("DATA", json.dumps(report).replace("<", r"\u003c")), encoding="utf8")
