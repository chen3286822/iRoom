"""Run the CUDA E07 mixed baseline on isolated training pools. No held-out scoring."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile
from unittest.mock import patch
import zipfile

from AITest.IndependentScenes.verify_views import verify
from tools.experiments.cuda_e07_backend import TrainConfig, run_cuda_train
from tools.splat.metal_trainer import prepare_metal_dataset
from tools.splat.ply_to_splat import pack_irgs_v3, validate_irgs_v3


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def freeze(run, out):
    audit = json.loads((run / "review/audit.json").read_bytes())["scenes"]
    if sorted(k[:2] for k in audit) != [f"N{i}" for i in range(1, 9)]:
        raise ValueError("Expected N1–N8")
    splits = {}
    for scene, result in audit.items():
        scan = run / (scene + ".iroomscan")
        draft_path = run / "review" / scene / "draft.json"
        draft = json.loads(draft_path.read_bytes())
        if digest(draft_path) != result["draft_sha256"] or digest(scan) != draft["scan_sha256"]:
            raise ValueError(f"Changed input: {scene}")
        with zipfile.ZipFile(scan) as source:
            verify(json.loads(source.read("capture.json"))["frames"], draft)
        folder = out / scene
        folder.mkdir()
        save(folder / "split.json", dict(
            scene=scene, scan_sha256=draft["scan_sha256"], draft_sha256=result["draft_sha256"],
            train=draft["candidate_pool"], train_stills=draft["pool_still_triggers"],
            evaluation=draft["views"], roaming=draft["path"], excluded=draft["excluded"]))
        splits[scene] = digest(folder / "split.json")
    cfg = TrainConfig(steps=1500, sh_degree=3, max_splats=50000, init_scale=.0045,
                      surfel_init=True, surfel_flat_ratio=.08, split_scale_thresh=.0065,
                      max_per_refine=5000, depth_lambda=.12, free_lambda=.60,
                      normal_lambda=.15, surf_normal_lambda=.025, scale_flat_lambda=.15,
                      scale_max_lambda=.25, scale_max_thresh=.065, depth_decay_start=150,
                      refine_stop=400, reset_opac_step=0, still_prob=.60, tex_res=16,
                      tex_start=450, lr_tex=.022, tex_freeze_geom=True)
    save(out / "protocol.json", dict(
        phase="training_only_no_formal_scores", seeds=[42, 43, 44], config=asdict(cfg),
        preprocessing="prepare_metal_dataset(max_frames=56); shared across seeds",
        split_sha256=splits, negative="N8", qr="N4 full RGB-D frame, ZXing, exact payload",
        human_labels="pending; do not open model renders before independent annotation",
        sources={str(p): digest(Path(p)) for p in (
            "AITest/IndependentScenes/train_baseline.py", "tools/splat/metal_trainer.py",
            "tools/experiments/cuda_e07_backend.py", "tools/experiments/CudaE07Shaders.cu",
            "tools/splat/ply_to_splat.py")}))
    return digest(out / "protocol.json")


def isolate(scan, split, folder):
    if digest(scan) != split["scan_sha256"]:
        raise ValueError("Source changed")
    with zipfile.ZipFile(scan) as source:
        rows = json.loads(source.read("capture.json"))["frames"]
        indices = split["train"]
        if sorted(indices + split["evaluation"] + split["roaming"] + split["excluded"]) != list(range(len(rows))):
            raise ValueError("Invalid split")
        if [i for i in indices if "still" in rows[i]] != split["train_stills"]:
            raise ValueError("Still list mismatch")
        for kind in ("images", "depth", "stills"):
            (folder / kind).mkdir()
        for i in indices:
            name = f"frame_{i:04d}"
            if rows[i]["photo"] != name:
                raise ValueError("Capture order changed")
            for kind, ext in (("images", "jpg"), ("depth", "bin"), ("stills", "jpg")):
                if kind == "stills" and i not in split["train_stills"]:
                    continue
                rel = f"{kind}/{name}.{ext}"
                (folder / rel).write_bytes(source.read(rel))
        save(folder / "capture.json", dict(version=2, frames=[rows[i] for i in indices]))


def train(run, out, lock):
    import ctypes
    import pycolmap
    import torch

    if digest(out / "protocol.json") != lock or pycolmap.__version__ != "3.13.0":
        raise ValueError("Protocol or BA dependency changed")
    plan = json.loads((out / "protocol.json").read_bytes())
    for path, expected in plan["sources"].items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Training source changed: {path}")
    print("Training protocol", lock, torch.__version__, pycolmap.__version__, flush=True)
    for scene in sorted(plan["split_sha256"], key=lambda s: (not s.startswith("N4_"), s)):
        folder = out / scene
        if digest(folder / "split.json") != plan["split_sha256"][scene]:
            raise ValueError("Frozen split changed")
        split = json.loads((folder / "split.json").read_bytes())
        print("PREP", scene, len(split["train"]), len(split["train_stills"]), flush=True)
        with tempfile.TemporaryDirectory(prefix="iroom-private-") as tmp:
            raw, ds = Path(tmp), Path(tmp) / "dataset"
            isolate(run / (scene + ".iroomscan"), split, raw)
            prep = prepare_metal_dataset(raw, ds, max_frames=56,
                                         on_progress=lambda stage, msg, pct: print(stage, msg, flush=True))
            prep["cloud_sha256"] = digest(ds / "points3d.ply")
            prep["views_sha256"] = digest(ds / "views.json")
            save(folder / "prep.json", prep)
            print("PREPARED", scene, prep, flush=True)
            reason = prep["joint_ba"].get("reason", "")
            if not prep["joint_ba"]["enabled"] and not reason.startswith(
                    ("mapping_empty", "insufficient_ba_reg_", "bad_sim3_scale_")):
                raise RuntimeError(f"Unexpected BA failure: {reason}")
            for seed in plan["seeds"]:
                dest = folder / str(seed)
                dest.mkdir()
                cfg = TrainConfig(**dict(plan["config"], seed=seed))
                ply, tex = dest / "model.ply", dest / "model.itex"
                print("TRAIN", scene, seed, cfg.steps, flush=True)
                cdll = ctypes.CDLL
                def load(name, *args, **kwargs):
                    return cdll("libnvrtc.so.12" if name == "libnvrtc.so" else name, *args, **kwargs)
                with patch.object(ctypes, "CDLL", load):
                    run_cuda_train(torch, ds, ply, tex, dest / "stats.json", cfg, "cuda")
                stats = json.loads((dest / "stats.json").read_bytes())
                if stats["peak_vram_mib"] >= 8192 or not all(math.isfinite(stats[k]) for k in
                        ("final_rgb_loss", "final_geom_loss")):
                    raise RuntimeError("Invalid losses or exceeded allocation budget")
                model = dest / "model.splat"
                pack_irgs_v3(ply, model, itex_path=tex, has_sh3=True)
                info = validate_irgs_v3(model)
                if info["count"] != stats["visible_splats"] or info["tex_res"] != 16 or not info["has_sh3"]:
                    raise ValueError("Invalid exported model")
                save(dest / "verified.json", dict(protocol=lock, scene=scene, seed=seed, model=info))
                print("VERIFIED", scene, seed, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--protocol-sha256")
    args = parser.parse_args()
    if args.protocol_sha256:
        train(args.run, args.out, args.protocol_sha256)
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        print(freeze(args.run, args.out))
