"""Spend a 1 MiB atlas budget on the frozen larger grids, not on JPEG quality."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from .hybrid_container import IHYB_HEADER, IHYB_MAGIC, IHYB_VERSION, _encode_chart_blobs
from .ihyb_cpu_roi import background_roi, composite_roi, load_sh0, padded_roi
from .tala_box_eval import (
    OFFSETS, PROTOCOL, SCENES, camera_file, digest, metrics, orient, photo, read, recognize, write,
)
from .tala_view_factor import line_error, model, pooled_psnr, project


def fit(charts, bg, count, target):
    """Descending search on actual encoded bytes. Preserve the original SH0 bytes."""
    trials = {}
    for quality in range(95, 0, -1):
        entries, atlas = _encode_chart_blobs(charts, jpeg_quality=quality)
        doc = dict(format="IHYB_v1", jpeg_quality=quality, charts=entries,
                   bg=dict(irgs_version=3, count=count, tex_res=0, has_sh3=False,
                           sha256=hashlib.sha256(bg).hexdigest()))
        meta = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        size = IHYB_HEADER.size + len(bg) + len(meta) + len(atlas)
        trials[quality] = len(atlas)
        if (len(atlas) > target["atlas_bytes"] or size > target["file_bytes"]
                or len(atlas) + len(meta) > 1048576):
            continue
        payload = bg + meta + atlas
        off = IHYB_HEADER.size
        header = IHYB_HEADER.pack(IHYB_MAGIC, IHYB_VERSION, 0, off, len(bg), off + len(bg),
                                  len(meta), off + len(bg) + len(meta), len(atlas),
                                  hashlib.sha256(payload).digest())
        return quality, header + payload, trials
    raise ValueError("No JPEG quality fits this grid")


def build(data, scene, folder):
    target, _, bg = model(data, scene, 1)
    _, arms, source = next(project(data, scene, (2,)))
    if bg != model(data, scene, 2)[2]:
        raise ValueError("The two plans have different backgrounds")
    folder.mkdir(parents=True)
    models = {}
    for k in ("single", "multi"):
        q, blob, trials = fit(arms[k], bg, target["bg_count"], target)
        path = folder / f"{k}.ihyb"
        path.write_bytes(blob)
        info, charts, decoded = load_sh0(path)
        if decoded != bg or info["atlas_bytes"] != trials[q]:
            raise ValueError("IHYB readback mismatch")
        for new, old in zip(charts, arms[k], strict=True):
            if new.to_meta() != old.to_meta() or not np.array_equal(new.mask, old.mask):
                raise ValueError("Grid or support changed")
        models[k] = dict(info, quality=q, trials=trials, file_sha256=digest(path))
        print(scene, k, q, info["atlas_bytes"], info["file_bytes"], flush=True)
    write(folder / "plan.json", dict(target=target, source=source, models=models))


def score(data, scene, folder, boxes, dest, engine):
    plan = read(folder / "plan.json")
    refs = read(boxes / "references.json")
    camera = camera_file(data, scene)
    frozen = refs["scenes"][scene]
    if refs["protocol"] != PROTOCOL or digest(camera) != frozen["camera_sha256"]:
        raise ValueError("Camera or OCR protocol mismatch")
    target, _, bg = model(data, scene, 1)
    if any(target[k] != plan["target"][k] for k in ("sha256", "atlas_bytes", "file_bytes")):
        raise ValueError("Byte cap changed")
    models = {}
    for k, saved in plan["models"].items():
        path = folder / f"{k}.ihyb"
        info, models[k], decoded = load_sh0(path)
        if digest(path) != saved["file_sha256"] or decoded != bg or info["sha256"] != saved["sha256"]:
            raise ValueError("Changed model")
    meta = read(camera)
    roi = meta["roi"]
    errors, hashes = [], []
    batches = {f"{x},{y}": [] for x, y in OFFSETS}
    dest.mkdir(parents=True)
    for v, entry in zip(meta["views"], frozen["views"], strict=True):
        gt = camera.parent / "gt_views" / v["image"]
        if entry["index"] != v["index"] or digest(gt) != entry["sha256"]:
            raise ValueError("Mismatched held-out reference")
        view = dict(v, w2c_cv=v["shared_aligned"]["w2c_cv"])
        layers = background_roi(bg, view, padded_roi(view, roi))
        images = {}
        for k, group in models.items():
            images[k] = orient(composite_roi(group, view, roi, layers)[0], meta)
            path = dest / f"{k}_{v['index']}.png"
            Image.fromarray(images[k]).save(path)
            hashes.append((path.name, digest(path)))
        errors.append(line_error(photo(gt, meta, v), images, entry["lines"]))
        for dx, dy in OFFSETS:
            shifted = [dict(t, quad=np.asarray(t["quad"]) + [dx, dy]) for t in entry["lines"]]
            rows = [dict(view=v["index"], line=i, ref=t["ref"], target=t["target"], pred={})
                    for i, t in enumerate(entry["lines"])]
            for k, image in images.items():
                for row, text in zip(rows, recognize(engine, image, shifted), strict=True):
                    row["pred"][k] = text
            batches[f"{dx},{dy}"].extend(rows)
    offsets = {key: dict(rows=rows, scores={k: metrics(rows, k) for k in models})
               for key, rows in batches.items()}
    write(dest / "results.json", dict(plan=plan, reference_sha256=digest(boxes / "references.json"),
                                      png_sha256=hashes, offsets=offsets, errors=errors,
                                      psnr=pooled_psnr(errors)))
    print(scene, offsets["0,0"]["scores"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build", "score"))
    p.add_argument("data", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("--boxes", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.action == "build":
        for scene in SCENES:
            build(args.data, scene, args.models / scene)
    else:
        from rapidocr_onnxruntime import RapidOCR

        if not args.boxes or not args.out or version("rapidocr-onnxruntime") != PROTOCOL["engine"]:
            p.error("score requires --boxes, --out and the frozen RapidOCR version")
        engine = RapidOCR()
        for scene in SCENES:
            score(args.data, scene, args.models / scene, args.boxes, args.out / scene, engine)


if __name__ == "__main__":
    main()
