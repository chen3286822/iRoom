"""Freeze reference-only text lines, then compare intact crops across archived models.

All outputs, including the automatic transcriptions, belong in private storage.
The reference is RapidOCR on camera photos, not a human line annotation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from .ihyb_cpu_roi import background_roi, composite_roi, load_sh0, padded_roi
from .paper_eval_mac import _norm_ocr_alnum as normalize
from .s1_attribution_eval import score_ocr_extended
from .v2_step1_diag import _levenshtein_ids


SCENES = ("S1_bookshelf", "S2_tea_table")
PAIRS = (("matched", "multi_dp"), ("dense_fixed", "joint_dp"))
PROTOCOL = {"engine": "1.4.4", "min_score": .90, "min_chars": 2, "coverage": [1., .95]}
OFFSETS = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def camera_file(root, scene):
    return root / "datasets" / scene / scene / "eval_heldout/eval_poses.json"


def orient(array, meta):
    angle = meta.get("rotate_ccw", 0)
    if angle not in (0, 90, 180, 270):
        raise ValueError("Expected a quarter-turn rotation")
    return np.rot90(array, angle // 90).copy()


def photo(path, meta, view):
    with Image.open(path) as im:
        if im.size != (view["w"], view["h"]):
            raise ValueError(f"Unexpected size: {path}")
        return orient(np.asarray(im.convert("RGB").crop(meta["roi"])), meta)


def reference_lines(detections, targets):
    phrases = {normalize(t) for t in targets.split("|")}
    lines = []
    for quad, raw, conf in detections or []:
        text = normalize(raw)
        if len(text) < PROTOCOL["min_chars"] or not PROTOCOL["min_score"] <= conf <= 1:
            continue
        lines.append(dict(quad=quad, ref=text, confidence=float(conf), target=text in phrases))
    return lines


def freeze(root, engine):
    """No candidate model, mask, render or score is read during selection."""
    refs = {}
    for scene in SCENES:
        path = camera_file(root, scene)
        meta = read(path)
        views = []
        for v in meta["views"]:
            gt = path.parent / "gt_views" / v["image"]
            detections, _ = engine(photo(gt, meta, v)[:, :, ::-1].copy())
            lines = reference_lines(detections, meta["gt_text"])
            views.append(dict(index=v["index"], sha256=digest(gt), lines=lines))
        refs[scene] = dict(camera_sha256=digest(path), views=views)
        print(scene, "reference lines by view:", [len(v["lines"]) for v in views], flush=True)
    return dict(protocol=PROTOCOL, scenes=refs)


def quad_pixels(quad, shape):
    import cv2

    pts = np.rint(quad).astype(np.int32)
    if pts.shape != (4, 2) or not cv2.isContourConvex(pts):
        raise ValueError("Invalid reference polygon")
    if (pts < 0).any() or (pts > np.array(shape[::-1])).any():
        raise ValueError("Reference polygon outside ROI")
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, pts, 1)
    pixels = np.flatnonzero(mask)
    if not len(pixels):
        raise ValueError("Empty reference polygon")
    return pixels


def recognize(engine, rgb, lines):
    if not lines:
        return []
    # Use RapidOCR's own quadrilateral rectification, angle classifier and recognizer.
    # No detection, mask fill, enhancement or confidence rejection on a candidate.
    crops = engine.get_crop_img_list(rgb[:, :, ::-1].copy(), [np.float32(t["quad"]) for t in lines])
    crops, _, _ = engine.text_cls(crops)
    predictions, _ = engine.text_rec(crops, False)
    return [normalize(p[0]) for p in predictions]


def metrics(rows, name):
    n = len(rows)
    length = sum(len(r["ref"]) for r in rows)
    distances = [_levenshtein_ids(r["ref"], r["pred"][name]) for r in rows]
    counts = {k: sum(d[k] for d in distances) for k in ("sub", "dele", "ins")}
    errors = sum(counts.values())
    hits = sum(r["ref"] == r["pred"][name] for r in rows)
    return dict(n=n, chars=length, exact=hits, edits=errors, **counts, cer=errors / length if length else None)


def group_pairs(rows, left, right, threshold):
    groups = {key: [] for key in ("both", "right_only", "left_only", "neither")}
    for row in rows:
        a, b = (row["coverage"][name] >= threshold for name in (left, right))
        key = ("both" if b else "left_only") if a else ("right_only" if b else "neither")
        groups[key].append(row)
    return {
        key: {name: metrics(group, name) for name in (left, right)}
        for key, group in dict(all=rows, **groups).items()
    }


def aggregate(rows):
    result = {}
    for budget in (1, 2):
        for a, b in PAIRS:
            left, right = f"b{budget}_{a}", f"b{budget}_{b}"
            for threshold in PROTOCOL["coverage"]:
                key = f"{left}:{right}@{threshold}"
                result[key] = group_pairs(rows, left, right, threshold)
    return result


def stress(root, scene, frozen, engine, dest):
    """Fixed translations of all boxes; never maximize over offsets or redetect."""
    path = camera_file(root, scene)
    meta = read(path)
    results = read(dest / "results.json")
    if digest(path) != frozen["camera_sha256"] or results["reference_sha256"] != digest(dest.parent / "references.json"):
        raise ValueError("Reference data changed")
    rows = {f"{dx},{dy}": [] for dx, dy in OFFSETS}
    hashes = {}
    labels = ("b1_matched", "b1_multi_dp", "b2_matched", "b2_multi_dp",
              "b1_dense_fixed", "b1_joint_dp", "b2_dense_fixed", "b2_joint_dp")
    for v, entry in zip(meta["views"], frozen["views"], strict=True):
        idx = v["index"]
        gt = path.parent / "gt_views" / v["image"]
        if entry["index"] != idx or digest(gt) != entry["sha256"]:
            raise ValueError("Mismatched stress-test view")
        images = {"gt": photo(gt, meta, v)}
        for name in ("openmvs_stills_only", "openmvs_textured"):
            png = root / "win" / scene / "competitors_mesh_hybrid" / name / f"shared_aligned_{idx}.png"
            hashes.setdefault(name, []).append(digest(png))
            images[name] = photo(png, meta, v)
        for label in labels:
            with Image.open(dest / f"{label}_{idx}.png") as im:
                images[label] = np.asarray(im.convert("RGB"))
        anchor = [r for r in results["rows"] if r["view"] == idx]
        for dx, dy in OFFSETS:
            shifted = [dict(t, quad=np.asarray(t["quad"]) + [dx, dy]) for t in entry["lines"]]
            batch = [dict(view=idx, line=r["line"], ref=r["ref"], target=r["target"],
                          coverage=r["coverage"], pred={}) for r in anchor]
            for name, image in images.items():
                preds = recognize(engine, image, shifted)
                for row, old, text in zip(batch, anchor, preds, strict=True):
                    if (dx, dy) == (0, 0) and name in old["pred"] and old["pred"][name] != text:
                        raise ValueError(f"Center prediction changed: {scene}/{name}/{idx}")
                    row["pred"][name] = text
            rows[f"{dx},{dy}"].extend(batch)
        print(scene, "finished perturbations for view", idx, flush=True)
    return dict(
        reference_sha256=results["reference_sha256"], png_sha256=hashes,
        offsets={k: dict(scores={name: metrics(batch, name) for name in ("gt", *hashes, *labels)},
                         pairs=aggregate(batch), rows=batch) for k, batch in rows.items()},
    )


def evaluate(root, scene, frozen, engine, out):
    path = camera_file(root, scene)
    meta = read(path)
    roi = meta["roi"]
    if digest(path) != frozen["camera_sha256"]:
        raise ValueError("Camera or evaluation protocol changed")
    model_root = root / "mac/tala21_20261230" / scene
    frames, rows, models = [], [], {}
    for v, entry in zip(meta["views"], frozen["views"], strict=True):
        gt = path.parent / "gt_views" / v["image"]
        if entry["index"] != v["index"] or digest(gt) != entry["sha256"]:
            raise ValueError("Reference view changed")
        rgb = photo(gt, meta, v)
        lines = entry["lines"]
        pixels = [quad_pixels(t["quad"], rgb.shape[:2]) for t in lines]
        batch = [
            dict(view=v["index"], line=i, ref=t["ref"], target=t["target"], coverage={}, pred={})
            for i, t in enumerate(lines)
        ]
        rows.extend(batch)
        frames.append((dict(v, w2c_cv=v["shared_aligned"]["w2c_cv"]), lines, pixels, batch))

        tg = "tg/16x16_full4k_7k" if scene == SCENES[0] else "tg16_7k/S2_tg16_full4k_7k"
        sources = {"gt": rgb}
        for name, sub in (("tg16", tg), ("a2tg_e1", "a2tg_e1_7k/a2tg_e1_7k")):
            png = root / "win" / scene / sub / "int8" / f"shared_aligned_{v['index']}.png"
            sources[name] = photo(png, meta, v)
            models.setdefault(name, {"png_sha256": []})["png_sha256"].append(digest(png))
        for name, image in sources.items():
            for row, pred in zip(batch, recognize(engine, image, lines), strict=True):
                row["pred"][name] = pred

    background = None
    for budget in (1, 2):
        for pair in PAIRS:
            sizes = []
            for method in pair:
                label = f"b{budget}_{method}"
                folder = model_root / ("dense" if method == "dense_fixed" else "guarded")
                plan = read(folder / "plans.json")[label]
                mac = read(folder / "results.json")[label]
                info, charts, bg = load_sh0(folder / f"{label}.ihyb")
                if info["sha256"] != plan["payload"] or info["atlas_bytes"] != plan["bytes"]:
                    raise ValueError(f"Frozen plan mismatch: {label}")
                sizes.append(info["atlas_bytes"])
                if background is None:
                    background = bg
                    layers = [background_roi(bg, v, padded_roi(v, roi)) for v, *_ in frames]
                if bg != background:
                    raise ValueError("Compared methods must share the identical SH0 background")
                checks = []
                for i, (v, lines, pixels, batch) in enumerate(frames):
                    image, hit = composite_roi(charts, v, roi, layers[i])
                    image, hit = orient(image, meta), orient(hit, meta)
                    delta = float(hit.mean()) - mac["coverage"][i]
                    if abs(delta) > 1e-4:
                        raise ValueError(f"ROI coverage drift: {scene}/{label}/{i}: {delta}")
                    Image.fromarray(image).save(out / f"{label}_{i}.png")
                    Image.fromarray(hit).save(out / f"{label}_{i}_mask.png")
                    det, _ = engine(image[:, :, ::-1].copy())
                    full = score_ocr_extended("".join(t[1] for t in (det or [])), meta["gt_text"])
                    checks.append(dict(coverage=float(hit.mean()), delta=delta,
                                       rapid=full["legacy_ocr_pct"], mac_rapid=mac["rapid"][i]))
                    preds = recognize(engine, image, lines)
                    for row, pix, pred in zip(batch, pixels, preds, strict=True):
                        row["pred"][label] = pred
                        row["coverage"][label] = float(hit.ravel()[pix].mean())
                models[label] = dict(payload=info["sha256"], atlas_bytes=info["atlas_bytes"],
                                     file_bytes=info["file_bytes"], checks=checks)
                print(scene, label, "max coverage delta", max(abs(c["delta"]) for c in checks), flush=True)
            if abs(sizes[0] - sizes[1]) > .005 * min(sizes):
                raise ValueError(f"Unmatched atlas budgets: {sizes}")

    def report(subset):
        return dict(scores={k: metrics(subset, k) for k in ["gt", *models]}, pairs=aggregate(subset))

    return dict(models=models, rows=rows, all=report(rows),
                targets=report([r for r in rows if r["target"]]),
                by_view=[report([r for r in rows if r["view"] == v["index"]]) for v, *_ in frames])


def main():
    from rapidocr_onnxruntime import RapidOCR

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "score", "stress"))
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if version("rapidocr-onnxruntime") != PROTOCOL["engine"]:
        raise ValueError("Requires rapidocr-onnxruntime==1.4.4")
    engine = RapidOCR()
    refs = args.out / "references.json"
    if args.action == "freeze":
        args.out.mkdir(parents=True, exist_ok=False)
        write(refs, freeze(args.data, engine))
        print("Reference SHA-256:", digest(refs))
        return
    frozen = read(refs)
    if frozen["protocol"] != PROTOCOL:
        raise ValueError("Reference protocol changed")
    for scene in SCENES:
        dest = args.out / scene
        if args.action == "stress":
            write(dest / "stress.json", stress(args.data, scene, frozen["scenes"][scene], engine, dest))
            continue
        dest.mkdir()
        result = evaluate(args.data, scene, frozen["scenes"][scene], engine, dest)
        result["reference_sha256"] = digest(refs)
        write(dest / "results.json", result)


if __name__ == "__main__":
    main()
