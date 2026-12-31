"""Separate atlas support from source selection on the same frozen plane grids."""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from .e3_multichart_atlas import (
    load_colmap_training_data, load_multichart_atlas, save_multichart_atlas,
)
from .ihyb_cpu_roi import background_roi, composite_roi, load_sh0, padded_roi
from .p0_hybrid_ablation import _sharpness_proxy
from .p1_p2_competitors_and_seam import _project_views_onto_chart
from .tala_box_eval import (
    OFFSETS, PROTOCOL, SCENES, camera_file, digest, metrics, orient, photo, quad_pixels,
    read, recognize, write,
)


ARMS = ("single", "restricted", "fill", "multi")


def factor_chart(chart, projections):
    """The first projection maximizes summed quality; per-texel ties prefer it."""
    if not projections:
        raise ValueError(f"No training support for chart {chart.chart_id}")
    base = projections[0]
    best = np.zeros_like(base["score"])
    color = np.zeros_like(base["rgb"])
    for p in projections:
        take = p["mask"] & (p["score"] > best)
        color[take] = p["rgb"][take]
        best[take] = p["score"][take]
    single, union = base["mask"], best > 0
    if np.any(single & ~union) or np.any(union & ~chart.mask):
        raise ValueError("Invalid projected support")
    return {
        "single": replace(chart, rgb=base["rgb"], mask=single),
        "restricted": replace(chart, rgb=np.where(single[..., None], color, 0), mask=single),
        "fill": replace(chart, rgb=np.where(single[..., None], base["rgb"], color), mask=union),
        "multi": replace(chart, rgb=color, mask=union),
    }


def model(root, scene, budget):
    folder = root / "mac/tala21_20261230" / scene / "guarded"
    label = f"b{budget}_multi_dp"
    info, charts, bg = load_sh0(folder / f"{label}.ihyb")
    if info["sha256"] != read(folder / "plans.json")[label]["payload"]:
        raise ValueError("Changed plane grid")
    return info, charts, bg


def project(root, scene, budgets=(1, 2)):
    """Training pass. Only chart geometry and occupied support are reused."""
    folder = root / "datasets" / scene / scene / "colmap_full4k"
    _, views = load_colmap_training_data(folder)
    if not views or any(not v["name"].startswith("train_still_") for v in views):
        raise ValueError("Only training stills may be projected")
    scores = np.array([_sharpness_proxy(v["image"]) for v in views])
    weights = np.clip(scores / max(np.median(scores), 1e-6), .3, 3.).tolist()
    hashes = {v["name"]: digest(folder / "images" / v["name"]) for v in views}
    for budget in budgets:
        info, charts, _ = model(root, scene, budget)
        arms = {k: [] for k in ARMS}
        selections = []
        for chart in charts:
            candidates = _project_views_onto_chart(chart, charts, views, weights, max_views=len(views))
            factors = factor_chart(chart, candidates)
            for name, result in factors.items():
                arms[name].append(result)
            selections.append(dict(chart=chart.chart_id, chosen=candidates[0]["name"],
                                   views=len(candidates), support=int(chart.mask.sum()),
                                   single=int(factors["single"].mask.sum()),
                                   union=int(factors["multi"].mask.sum())))
            del candidates
            print(scene, budget, selections[-1], flush=True)
        yield budget, arms, dict(payload=info["sha256"], stills=hashes, selections=selections)


def bake(root, scene, out):
    for budget, arms, info in project(root, scene):
        dest = out / scene / f"b{budget}"
        dest.mkdir(parents=True)
        sizes = {}
        for name, group in arms.items():
            stats = save_multichart_atlas(group, dest / name, jpeg_quality=95)
            sizes[name] = stats["disk_bytes"]
        write(dest / "bake.json", dict(info, atlas_bytes=sizes))


def line_error(gt, images, lines):
    """Pool squared RGB errors on the union, counting overlaps only once."""
    mask = np.zeros(gt.shape[:2], bool)
    for line in lines:
        mask.flat[quad_pixels(line["quad"], mask.shape)] = True
    err = {}
    for label, image in images.items():
        if image.shape != gt.shape:
            raise ValueError("Image size mismatch")
        delta = image[mask].astype(np.int32) - gt[mask]
        err[label] = int(np.sum(delta * delta, dtype=np.int64))
    return dict(pixels=int(mask.sum()), sse=err)


def pooled_psnr(views):
    n = sum(v["pixels"] for v in views)
    if not n:
        raise ValueError("No eligible pixels")
    result = {}
    for k in views[0]["sse"]:
        total = sum(v["sse"][k] for v in views)
        result[k] = 10 * math.log10(255**2 * 3 * n / total) if total else None
    return result


def score(root, scene, out, refs, engine=None):
    path = camera_file(root, scene)
    frozen = read(refs)
    if frozen["protocol"] != PROTOCOL or digest(path) != frozen["scenes"][scene]["camera_sha256"]:
        raise ValueError("Reference protocol mismatch")
    meta = read(path)
    roi = meta["roi"]
    for budget in (1, 2):
        dest = out / scene / f"b{budget}"
        info, charts, bg = model(root, scene, budget)
        if info["sha256"] != read(dest / "bake.json")["payload"]:
            raise ValueError("Frozen background or planes changed")
        arms = {name: load_multichart_atlas(dest / name) for name in ARMS}
        for group in arms.values():
            if [ch.to_meta() for ch in group] != [ch.to_meta() for ch in charts]:
                raise ValueError("Different chart geometry")
        rows = {f"{dx},{dy}": [] for dx, dy in OFFSETS}
        coverage = []
        photo_errors = []
        for v, entry in zip(meta["views"], frozen["scenes"][scene]["views"], strict=True):
            if entry["index"] != v["index"]:
                raise ValueError("Reference pose order changed")
            view = dict(v, w2c_cv=v["shared_aligned"]["w2c_cv"])
            bg_roi = background_roi(bg, view, padded_roi(view, roi))
            masks, images = {}, {}
            for name, group in arms.items():
                image, masks[name] = composite_roi(group, view, roi, bg_roi)
                images[name] = orient(image, meta)
            for a, b in (("single", "restricted"), ("fill", "multi")):
                if not np.array_equal(masks[a], masks[b]):
                    raise ValueError("Coverage changed within a fixed-support pair")
            coverage.append({k: float(m.mean()) for k, m in masks.items()})
            if engine is None:
                gt = path.parent / "gt_views" / v["image"]
                if digest(gt) != entry["sha256"]:
                    raise ValueError("Reference photo changed")
                for label in ("matched", "multi_dp", "dense_fixed", "joint_dp"):
                    png = out.parent / scene / f"b{budget}_{label}_{v['index']}.png"
                    with Image.open(png) as im:
                        images[label] = np.asarray(im.convert("RGB"))
                photo_errors.append(line_error(photo(gt, meta, v), images, entry["lines"]))
                continue
            for dx, dy in OFFSETS:
                shifted = [dict(t, quad=np.asarray(t["quad"]) + [dx, dy]) for t in entry["lines"]]
                batch = [dict(ref=t["ref"], target=t["target"], view=v["index"], line=i, pred={})
                         for i, t in enumerate(entry["lines"])]
                for name, image in images.items():
                    for row, pred in zip(batch, recognize(engine, image, shifted), strict=True):
                        row["pred"][name] = pred
                rows[f"{dx},{dy}"].extend(batch)
        if engine is None:
            psnr = pooled_psnr(photo_errors)
            write(dest / "photo.json", dict(reference_sha256=digest(refs), views=photo_errors, psnr=psnr))
            print(scene, budget, psnr, flush=True)
            continue
        offsets = {key: {k: metrics(batch, k) for k in ARMS} for key, batch in rows.items()}
        scores = offsets["0,0"]
        write(dest / "factor.json", dict(reference_sha256=digest(refs), rows=rows,
                                         coverage=coverage, scores=scores, offsets=offsets))
        print(scene, budget, {k: s["edits"] for k, s in scores.items()}, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("bake", "score", "photo"))
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    out = args.out / "factor"
    if args.action == "bake":
        for scene in SCENES:
            bake(args.data, scene, out)
    elif args.action == "photo":
        for scene in SCENES:
            score(args.data, scene, out, args.out / "references.json")
    else:
        from rapidocr_onnxruntime import RapidOCR

        if version("rapidocr-onnxruntime") != PROTOCOL["engine"]:
            raise ValueError("RapidOCR version mismatch")
        engine = RapidOCR()
        for scene in SCENES:
            score(args.data, scene, out, args.out / "references.json", engine)


if __name__ == "__main__":
    main()
