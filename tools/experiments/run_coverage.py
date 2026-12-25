"""Reproduce an E01 comparison in a fresh private directory."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path
from statistics import median

from PIL import Image

from tools.experiments.coverage_views import prepare
from tools.experiments.score_poses import build_renderer, evaluate
from tools.experiments.train_poses import train
from tools.studio.core import bundled_brush

ARMS = ("raw", "uniform", "cover", "hybrid")


def report(out):
    plan = json.loads((out/"raw.json").read_text())
    summary = {}
    for arm in ARMS:
        runs = []
        for seed in plan["seeds"]:
            data = json.loads((out/f"{arm}{seed}"/"scores.json").read_text())
            if data["arm"] != arm or data["seed"] != seed or [v["frame"] for v in data["views"]] != plan["evaluation"]:
                raise ValueError("Mismatched model or view")
            for i in range(len(data["views"])):
                folder = out/f"{arm}{seed}"
                with Image.open(folder/f"alpha{i}.png") as alpha:
                    overlay = Image.new("RGBA", alpha.size, "#ff354c")
                    overlay.putalpha(alpha.point(lambda a: 190 if a < 25.5 else 0))
                    overlay.save(folder/f"holes{i}.png")
            runs.append(data["views"])
        values = {"holes_pct": lambda v: v["hole_fraction"]*100,
                  "black_pct": lambda v: v["black_fraction"]*100,
                  "psnr_db": lambda v: v["full"]["psnr_db"], "ssim": lambda v: v["full"]["ssim"]}
        metrics = {}
        for key, fn in values.items():
            by_seed = [median(map(fn, run)) for run in runs]
            all_views = [fn(v) for run in runs for v in run]
            metrics[key] = dict(median=median(by_seed), by_seed=by_seed, low=min(all_views), high=max(all_views),
                                by_frame=[median(map(fn, group)) for group in zip(*runs)])
        summary[arm] = dict(metrics=metrics, runs=runs)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    page = Path(__file__).with_name("coverage.html").read_text()
    (out/"compare.html").write_text(page.replace("__RESULTS__", json.dumps(summary).replace("<", r"\u003c")))


def run(source, frozen, out):
    brush = bundled_brush().resolve()
    prepare(source, frozen, out)
    plan = json.loads((frozen/"split.json").read_text())
    shutil.copy(frozen/"split.json", out/"raw.json")
    for folder in ("reference", "raw"):
        shutil.copytree(frozen/folder, out/folder)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        tmp = Path(temp)
        build_renderer(tmp)
        for seed in plan["seeds"]:
            for arm in ARMS:
                if arm == "raw":
                    dest = out/f"raw{seed}"
                    dest.mkdir()
                    shutil.copy(frozen/dest.name/"model_300.ply", dest)
                else:
                    train(out, brush, plan, arm, seed)
                evaluate(out, arm, seed, tmp, frozen=frozen)
    report(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "frozen", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source.resolve(), args.frozen.resolve(), args.out.resolve())
