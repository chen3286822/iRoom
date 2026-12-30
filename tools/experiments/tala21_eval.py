"""Evaluate frozen TALA plans using only encoded .ihyb files for rendering."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .eval_competitor_renders_mac import eval_rgb_metrics
from .hybrid_container import validate_hybrid_ihyb
from .ihyb_strict_eval import render_ihyb_poses_strict
from .mac_p0_dual_ocr import SCANS_DIR, STEP1_ROOT, V1_ROOT, run_vision_ocr_batch
from .s1_attribution_eval import _run_rapidocr_batch, score_ocr_extended
from .v2_ablation_mac import ROOT, build_v2_binaries


def evaluate(folder, ocr_python, bins):
    scene = folder.parent.name if folder.name in ("guarded", "dense", "spatial") else folder.name
    plans = json.loads((folder / "plans.json").read_text())
    data = ROOT.parent / "iRoom-data/datasets" / scene / scene / "eval_heldout/eval_poses.json"
    poses = [
        dict(v, w2c_cv=v["shared_aligned"]["w2c_cv"]) for v in json.loads(data.read_text())["views"]
    ]
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
    x, y, r, b = spec["roi"]
    ref = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref / "transforms.json").read_text())["frames"]
    if len(poses) != len(frames):
        raise ValueError("Pose and reference counts differ")
    gt = [np.asarray(Image.open(ref / f["file_path"]).convert("RGB")) for f in frames]
    _, renderer, shader, vision = bins
    results, rendered, inputs = {}, {}, {}
    crops = folder / "eval_crops"
    crops.mkdir(exist_ok=True)

    def add(label, imgs, masks):
        inputs[label] = []
        results[label]["coverage"] = [float(mask.mean()) for mask in masks]
        for i, rgb in enumerate(imgs):
            path = crops / f"{label}_{i}.png"
            Image.fromarray(rgb).rotate(spec.get("rotate_ccw", 0), expand=True).save(path)
            inputs[label].append(str(path))

    cache = {}
    for label, rec in plans.items():
        if "payload" not in rec:
            continue
        ihyb = folder / f"{label}.ihyb"
        info = validate_hybrid_ihyb(ihyb)
        key = info["sha256"]
        if key != rec["payload"]:
            raise ValueError("Plan hash mismatch")
        if key not in cache:
            out = render_ihyb_poses_strict(ihyb, poses, renderer, shader, use_mipmap=False)
            metrics = [eval_rgb_metrics(a, g, spec["roi"]) for a, g in zip(out["rgbs"], gt, strict=True)]
            cache[key] = (
                [a[y:b, x:r].copy() for a in out["rgbs"]],
                [m[y:b, x:r].copy() for m in out["masks"]],
                {k: float(np.median([v[k] for v in metrics])) for k in ("full_psnr", "full_ssim")},
            )
            del out
        images, masks, stats = cache[key]
        results[label] = dict(stats, atlas_bytes=info["atlas_bytes"], total_bytes=info["file_bytes"])
        rendered[label] = (images, masks)
        add(label, images, masks)
        print("decoded", scene, label, flush=True)

    for a, bname in [
        ("original_multi", "original_single"),
        ("b1_multi_dp", "b1_matched"),
        ("b2_multi_dp", "b2_matched"),
    ]:
        if a not in rendered or bname not in rendered:
            continue
        shared = [u & v for u, v in zip(rendered[a][1], rendered[bname][1], strict=True)]
        for name in (a, bname):
            label = name + "_common"
            results[label] = {}
            add(
                label,
                [
                    np.where(m[..., None], im, 128).astype(np.uint8)
                    for im, m in zip(rendered[name][0], shared, strict=True)
                ],
                shared,
            )

    paths = [p for group in inputs.values() for p in group]
    for engine, scores in (
        ("vision", run_vision_ocr_batch(paths, vision)),
        ("rapid", _run_rapidocr_batch(paths, ocr_python=ocr_python)[0]),
    ):
        for label, items in inputs.items():
            vals = [score_ocr_extended(scores[p]["text"], spec["gt_text"]) for p in items]
            results[label][engine] = [round(v["legacy_ocr_pct"], 3) for v in vals]
            results[label][engine + "_hits"] = [v["exact_phrases_matched"] for v in vals]
    (folder / "results.json").write_text(json.dumps(results, indent=2))
    for k, v in results.items():
        print(scene, k, *(round(float(np.median(v[i])), 3) for i in ("vision", "rapid", "coverage")))


def metal_controls(root, ocr_python):
    """Evaluate both fixed controls and the same selected package on native Metal."""
    from .metal_hybrid_bench import build_metal_hybrid_binary, run_metal_hybrid_cli

    binary = build_metal_hybrid_binary()
    vision = build_v2_binaries(STEP1_ROOT / "bin")[3]
    rows = []
    for scene in ("S2_tea_table", "S1_bookshelf"):
        spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
        data = ROOT.parent / "iRoom-data/datasets" / scene / scene / "eval_heldout/eval_poses.json"
        poses = [
            dict(v, w2c_cv=v["shared_aligned"]["w2c_cv"]) for v in json.loads(data.read_text())["views"]
        ]
        groups = []
        for budget in (1, 2):
            for sub, method in (("guarded", "fixed"), ("dense", "dense_fixed"), ("guarded", "joint_dp")):
                model = root / scene / sub / f"b{budget}_{method}.ihyb"
                dest = root / "metal_fixed" / scene / f"b{budget}_{method}"
                _, images = run_metal_hybrid_cli(
                    binary, model, poses, dest, dump_pngs=True, use_mipmap=False
                )
                paths = []
                for i, a in enumerate(images):
                    p = dest / f"crop{i}.png"
                    Image.fromarray(a).crop(tuple(spec["roi"])).rotate(
                        spec.get("rotate_ccw", 0), expand=True
                    ).save(p)
                    paths.append(str(p))
                groups.append((budget, method, paths))
        paths = [p for _, _, group in groups for p in group]
        v = run_vision_ocr_batch(paths, vision)
        r, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)
        for budget, method, paths in groups:
            row = dict(scene=scene, budget=budget, method=method)
            for m, e in (("vis", v), ("rap", r)):
                row[m] = [
                    round(score_ocr_extended(e[k]["text"], spec["gt_text"])["legacy_ocr_pct"], 2)
                    for k in paths
                ]
            rows.append(row)
    (root / "metal_fixed.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--scenes", nargs="+", default=["S2_tea_table", "S1_bookshelf"])
    p.add_argument(
        "--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python"
    )
    p.add_argument("--metal-controls", action="store_true")
    args = p.parse_args()
    if args.metal_controls:
        metal_controls(args.root, args.ocr_python)
        raise SystemExit(0)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    for scene in args.scenes:
        evaluate(args.root / scene, args.ocr_python, bins)
        evaluate(args.root / scene / "guarded", args.ocr_python, bins)
