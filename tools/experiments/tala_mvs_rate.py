"""Texture-only rate controls for the frozen W2 still-textured OpenMVS meshes.

Run render on Linux with the W2 rasterizer, then score in the OCR environment.
Only aggregate tables can leave private storage.
"""

from __future__ import annotations

import argparse
import io
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .tala_box_eval import (
    OFFSETS, PROTOCOL, SCENES, camera_file, digest, metrics, photo, read, recognize, write,
)


QUALITIES = (35, 65, 95)


def encode_at_rate(images, target, quality):
    """Uniform Lanczos resizing. Select by byte count alone, never by a test score."""
    widths = {im.size for im in images}
    if len(widths) != 1 or images[0].width != images[0].height or target <= 0:
        raise ValueError("Expected equal square texture maps and a positive target")
    lo, hi = 1, images[0].width
    best = None
    trials = {}
    while lo <= hi:
        side = (lo + hi) // 2
        blobs = []
        for im in images:
            buf = io.BytesIO()
            scaled = im.resize((side, side), Image.Resampling.LANCZOS, reducing_gap=2.)
            scaled.save(buf, format="JPEG", quality=quality, subsampling=0)
            blobs.append(buf.getvalue())
        size = sum(map(len, blobs))
        trials[side] = size
        if size > target:
            hi = side - 1
        else:
            if best is None or size > best[0]:
                best = size, side, blobs
            lo = side + 1
    if not best or best[0] < .99 * target:
        raise ValueError(f"Cannot match target within 1%: {target}, {trials}")
    return best[1], best[2], trials


def render(data, boxes, work, out, scene):
    from .win_w2_mesh_eval import render_obj_at_eval_poses

    native = data / "win" / scene / "competitors_mesh_hybrid/openmvs_stills_only"
    baseline = read(native / "disk_footprint.json")
    src = work / scene / "omvs_stills"
    obj = src / baseline["obj_file"]
    maps = [src / t["file"] for t in baseline["textures"]]
    if digest(obj) != baseline["obj_sha256"] or any(
        digest(p) != t["sha256"] for p, t in zip(maps, baseline["textures"], strict=True)
    ):
        raise ValueError("Unexpected native mesh or texture")
    camera = camera_file(data, scene)
    meta = read(camera)
    refs = read(boxes / "references.json")
    base = read(boxes / scene / "results.json")
    if (digest(camera) != refs["scenes"][scene]["camera_sha256"]
            or digest(boxes / "references.json") != base["reference_sha256"]):
        raise ValueError("The evaluation protocol changed")
    folder = out / scene
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(reference_sha256=base["reference_sha256"], native=baseline,
                  mtl_sha256=digest(obj.with_suffix(".mtl")), pillow=version("Pillow"), arms={})
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        scratch = Path(tmp)
        original = render_obj_at_eval_poses(obj, camera.parent, scratch / "original")
        if original["footprint"]["texture_bytes"] != baseline["texture_bytes"]:
            raise ValueError("Incomplete native mesh")
        for v in meta["views"]:
            png = f"shared_aligned_{v['index']}.png"
            with Image.open(native / png) as a, Image.open(scratch / "original" / png) as b:
                if not np.array_equal(np.asarray(a), np.asarray(b)):
                    raise ValueError("Native rasterization differs from W2")
        report["native_replay_views"] = len(meta["views"])
        images = [stack.enter_context(Image.open(p)) for p in maps]
        if any(im.mode != "RGB" for im in images):
            raise ValueError("Unexpected texture channels")
        for b in (1, 2):
            target = base["models"][f"b{b}_multi_dp"]["atlas_bytes"]
            for q in QUALITIES:
                name = f"b{b}_q{q}"
                side, blobs, trials = encode_at_rate(images, target, q)
                arm = scratch / name
                arm.mkdir()
                for file in (obj, obj.with_suffix(".mtl")):
                    (arm / file.name).symlink_to(file.resolve())
                for path, blob in zip(maps, blobs, strict=True):
                    (arm / path.name).write_bytes(blob)
                result = render_obj_at_eval_poses(arm / obj.name, camera.parent, arm)
                fp = result["footprint"]
                if (fp["obj_sha256"] != baseline["obj_sha256"] or fp["mtl_bytes"] != baseline["mtl_bytes"]
                        or fp["texture_bytes"] != trials[side] or len(fp["textures"]) != len(maps)):
                    raise ValueError("Rendered files differ from the rate control")
                crops = []
                for v in meta["views"]:
                    img = photo(arm / f"shared_aligned_{v['index']}.png", meta, v)
                    crop = folder / f"{name}_{v['index']}.png"
                    Image.fromarray(img).save(crop)
                    crops.append(digest(crop))
                report["arms"][name] = dict(target=target, side=side, quality=q, trials=trials,
                                            png_sha256=crops, footprint=fp, scores=result["mesh_scores"])
                print(scene, name, side, fp["texture_bytes"], target, flush=True)
    write(folder / "rates.json", report)


def score(boxes, out, scene, engine):
    folder = out / scene
    rates = read(folder / "rates.json")
    refs = read(boxes / "references.json")
    if rates["reference_sha256"] != digest(boxes / "references.json") or refs["protocol"] != PROTOCOL:
        raise ValueError("Reference mismatch")
    offsets = {}
    for dx, dy in OFFSETS:
        rows = []
        for i, v in enumerate(refs["scenes"][scene]["views"]):
            shifted = [dict(t, quad=np.asarray(t["quad"]) + [dx, dy]) for t in v["lines"]]
            batch = [dict(view=v["index"], line=j, ref=t["ref"], target=t["target"], pred={})
                     for j, t in enumerate(v["lines"])]
            for name, arm in rates["arms"].items():
                png = folder / f"{name}_{v['index']}.png"
                if digest(png) != arm["png_sha256"][i]:
                    raise ValueError("Changed render")
                with Image.open(png) as im:
                    preds = recognize(engine, np.asarray(im.convert("RGB")), shifted)
                for row, pred in zip(batch, preds, strict=True):
                    row["pred"][name] = pred
            rows.extend(batch)
        scores = {name: metrics(rows, name) for name in rates["arms"]}
        offsets[f"{dx},{dy}"] = dict(rows=rows, scores=scores)
        print(scene, dx, dy, {k: v["edits"] for k, v in scores.items()}, flush=True)
    write(folder / "recognition.json", dict(reference_sha256=rates["reference_sha256"], offsets=offsets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("render", "score"))
    parser.add_argument("boxes", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.action == "render":
        if not args.data or not args.work:
            parser.error("render requires --data and --work")
        for scene in SCENES:
            render(args.data, args.boxes, args.work, args.out, scene)
    else:
        from rapidocr_onnxruntime import RapidOCR

        if version("rapidocr-onnxruntime") != PROTOCOL["engine"]:
            raise ValueError("RapidOCR version mismatch")
        engine = RapidOCR()
        for scene in SCENES:
            score(args.boxes, args.out, scene, engine)


if __name__ == "__main__":
    main()
