"""Native-score, spatially varying TALA control using v2's disjoint subcharts."""

import argparse
import json
from pathlib import Path

import numpy as np

from .stage_b_adaptive_budget import build_tile_adaptive_charts, _estimate_chart_disk_bytes
from .tala21 import training_data, bake_multichart_p2, MIB, ROOT, PRIVATE
from .hybrid_container import pack_hybrid_ihyb


def spatial_records(planes, profiles):
    """Rank 10 cm cells by resolvable source detail and multi-view support."""
    records = []
    for i, (p, tiles) in enumerate(zip(planes, profiles, strict=True)):
        for t in tiles:
            x, y = t["i"], t["j"]
            x0, y0 = round(x * 0.10 / p.texel_m), round(y * 0.10 / p.texel_m)
            x1 = min(p.width, round((x + 1) * 0.10 / p.texel_m))
            y1 = min(p.height, round((y + 1) * 0.10 / p.texel_m))
            score = t["detail"] * t["support"] * min(t["gsd"], 6.0)
            records.append(
                dict(
                    plane_idx=i,
                    probe_w=p.width,
                    probe_h=p.height,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    valid_area_m2=t["area"],
                    score=score,
                    u0=p.u_min + x0 * p.texel_m,
                    u1=p.u_min + x1 * p.texel_m,
                    v0=p.v_min + y0 * p.texel_m,
                    v1=p.v_min + y1 * p.texel_m,
                )
            )
    return records


def bake(scene, root):
    folder = root / scene
    planes, views = training_data(scene)
    recs = spatial_records(planes, json.loads((folder / "native.json").read_text()))
    priority = np.array([t["score"] for t in recs])
    # Reserve fine samples for the upper tail; the rest remain represented.
    qmid, qhigh = np.percentile(priority, [60, 90])
    base = np.where(priority >= qhigh, 0.32, np.where(priority >= qmid, 0.65, 1.6))
    results = {}
    out = folder / "spatial"
    out.mkdir(exist_ok=True)
    for b in (1, 2):
        cap = b * MIB - 12000
        best = None
        scale = 1.45 / np.sqrt(b)
        for trial in range(5):
            scales = (base * scale).clip(0.20, 1.50).tolist()
            grids = build_tile_adaptive_charts(planes, recs, scales)
            charts, _ = bake_multichart_p2(grids, views, "top1")
            size = sum(_estimate_chart_disk_bytes(c.rgb, c.mask, 95) for c in charts)
            print(scene, b, trial, scale, size, flush=True)
            if size <= cap:
                if best is None or best[0] < size:
                    best = (size, charts, scale)
                if size >= cap * 0.90:
                    break
            scale *= (size / (cap * 0.93)) ** 0.62
        if best is None:
            raise ValueError("No feasible spatial solution")
        label = f"b{b}_spatial"
        info = pack_hybrid_ihyb(
            PRIVATE / "p0_hybrid_matrix_20261230/models" / scene / "cheap_3dgs/model_1000.ply",
            best[1],
            out / f"{label}.ihyb",
            has_sh3=False,
        )
        if info["file_bytes"] - info["bg_bytes"] > b * MIB:
            raise ValueError("Oversize encoded atlas")
        results[label] = dict(
            bytes=info["atlas_bytes"],
            total=info["file_bytes"],
            payload=info["sha256"],
            scale=best[2],
            charts=len(best[1]),
        )
    (out / "plans.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    from .tala21_eval import evaluate, build_v2_binaries, STEP1_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for sc in ("S2_tea_table", "S1_bookshelf"):
        bake(sc, args.root)
        evaluate(
            args.root / sc / "spatial",
            ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python",
            build_v2_binaries(STEP1_ROOT / "bin"),
        )
