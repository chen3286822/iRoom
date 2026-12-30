"""Tight FixedRes controls: calibrate the common long edge on training bytes only."""

import argparse
import json
from pathlib import Path

from .tala21 import (
    DIMS,
    ROOT,
    _resize_chart_max_dim,
    bake_multichart_p2,
    package,
    save_multichart_atlas,
    training_data,
)


def coded_size(d):
    meta = json.loads((d / "charts_meta.json").read_text())
    return sum((d / m[k]).stat().st_size for m in meta["charts"] for k in ("mask", "jpg"))


def calibrate(root, scene):
    planes, views = training_data(scene)
    folder = root / scene
    d = folder / "dense"
    d.mkdir(exist_ok=True)
    plans = json.loads((folder / "guarded/plans.json").read_text())
    costs = {k: coded_size(folder / f"multi_{k}") for k in DIMS}
    out = {}
    for b in (1, 2):
        target = plans[f"b{b}_joint_dp"]["bytes"]
        for _ in range(6):
            lo = max(k for k, v in costs.items() if v <= target)
            hi = min(k for k, v in costs.items() if v > target)
            if costs[lo] >= target * 0.995 or hi - lo <= 1:
                break
            # Interpolate between measured file sizes. Never optimize test OCR.
            dim = round(lo + (hi - lo) * (target - costs[lo]) / (costs[hi] - costs[lo]))
            dim = max(lo + 1, min(dim, hi - 1))
            path = folder / f"multi_{dim}"
            if not (path / "charts_meta.json").exists():
                grids = [_resize_chart_max_dim(c, dim) for c in planes]
                baked, _ = bake_multichart_p2(grids, views, "top1")
                save_multichart_atlas(baked, path)
            costs[dim] = coded_size(path)
            print(scene, b, dim, costs[dim], target, flush=True)
        dim = max((k for k in costs if costs[k] <= target), key=costs.get)
        label = f"b{b}_dense_fixed"
        info = package(scene, [folder / f"multi_{dim}"] * len(planes), d / f"{label}.ihyb")
        out[label] = dict(
            bytes=info["atlas_bytes"],
            total=info["file_bytes"],
            payload=info["sha256"],
            target=target,
            dim=dim,
        )
    (d / "plans.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    from .tala21_eval import evaluate, build_v2_binaries, STEP1_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for sc in ("S2_tea_table", "S1_bookshelf"):
        calibrate(args.root, sc)
        evaluate(
            args.root / sc / "dense",
            ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python",
            build_v2_binaries(STEP1_ROOT / "bin"),
        )
