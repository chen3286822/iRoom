"""W3a: 4K-stills-only Stage-2 A^2TG (7k, near-iso-texel config, zero edit to /opt/A2TG @ 90108a6).

Keeps the EXACT colmap_full4k Parser (100% identical norm_tf to the Stage-1 2DGS 7k checkpoint)
and filters runner.trainset.indices strictly to `train_still_*` 4K images before Stage-2 training.
Never modifies /opt/A2TG. Never touches eval_heldout during training.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path("/mnt/d/GitProjects/iRoom")
A2_REPO = Path("/opt/A2TG")
for p in (str(REPO_ROOT), str(A2_REPO / "examples"), str(A2_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

if "a2tg.cuda._backend" not in sys.modules:
    sys.modules["a2tg.cuda._backend"] = types.SimpleNamespace(
        _C=importlib.import_module("a2tg.csrc")
    )

import trainer as mod
from datasets.normalize import transform_cameras
from tools.experiments.s1_competitors_win import _median_metrics, eval_rgb_metrics


def render_eval_heldout(runner, cfg, eval_dir: Path, out_dir: Path) -> dict:
    eval_meta = json.loads((eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    norm_tf = runner.parser.transform
    gt_dir = eval_dir / "gt_views"
    if not gt_dir.exists():
        gt_dir = eval_dir
    scores = {}
    with torch.no_grad():
        for pose_tag in ("shared_aligned", "raw_arkit"):
            rows = []
            for v in eval_meta["views"]:
                idx = int(v["index"])
                W, H = int(v["w"]), int(v["h"])
                K = np.array(
                    [[v["fx"], 0.0, v["cx"]], [0.0, v["fy"], v["cy"]], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                c2w_cv = np.linalg.inv(np.array(v[pose_tag]["w2c_cv"], dtype=np.float64))
                c2w_norm = transform_cameras(norm_tf, c2w_cv[None])[0]
                out = runner.rasterize_splats(
                    camtoworlds=torch.from_numpy(c2w_norm).float().to(runner.device)[None],
                    Ks=torch.from_numpy(K).float().to(runner.device)[None],
                    width=W,
                    height=H,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    render_mode="RGB+ED",
                )
                pr_u8 = (out[0][0, ..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(pr_u8).save(out_dir / f"{pose_tag}_{idx}.png")
                with Image.open(gt_dir / v["image"]) as gim:
                    gt_u8 = np.asarray(gim.convert("RGB"))
                m = eval_rgb_metrics(pr_u8, gt_u8, roi)
                m["view"] = idx
                m["frame"] = int(v["frame"])
                rows.append(m)
            scores[pose_tag] = {"views": rows, "median": _median_metrics(rows)}
            med = scores[pose_tag]["median"]
            print(
                f"  [W3a A2TG+E1 {pose_tag:14s}] PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} "
                f"| rPSNR={med['roi_psnr']:.3f} EW={med['edge_w']:.2f} sharp={med['sharp']:.3f}",
                flush=True,
            )
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--pretrained", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--pts", type=int, default=43500)
    ap.add_argument("--tex-res", type=int, default=12)
    ap.add_argument("--max-tex-res", type=int, default=48)
    ap.add_argument("--upscale-grad2d", type=float, default=2e-5)
    ap.add_argument("--upscale-start-iter", type=int, default=0)
    ap.add_argument("--upscale-stop-iter", type=int, default=1002)
    ap.add_argument("--upscale-every", type=int, default=500)
    ap.add_argument("--tag", default="a2tg_e1_7k")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = mod.Config(strategy=mod.MCMCStrategy())
    cfg.data_dir = str(args.data_dir.resolve())
    cfg.data_factor = 1
    cfg.result_dir = str(args.out_dir.resolve())
    cfg.test_every = 999999
    cfg.max_steps = args.steps
    cfg.save_steps = [args.steps]
    cfg.eval_steps = [1_000_000]
    cfg.disable_viewer = True
    cfg.model_type = "a2tg"
    cfg.init_type = "pretrained"
    cfg.pretrained_path = str(args.pretrained.resolve())
    cfg.init_num_pts = args.pts
    cfg.strategy.cap_max = args.pts
    cfg.strategy.refine_start_iter = 1_000_000_000_000
    cfg.texture_resolution = args.tex_res
    cfg.textured_rgb = True
    cfg.textured_alpha = True
    cfg.absgrad = True
    cfg.max_tex_res = args.max_tex_res
    cfg.upscale_grad2d = args.upscale_grad2d
    cfg.upscale_start_iter = args.upscale_start_iter
    cfg.upscale_stop_iter = args.upscale_stop_iter
    cfg.upscale_every = args.upscale_every
    mod.cfg = cfg

    runner = mod.Runner(cfg)
    orig_n = len(runner.trainset.indices)
    kept = [
        i
        for i in runner.trainset.indices
        if Path(runner.parser.image_paths[i]).name.startswith("train_still_")
    ]
    if not kept:
        raise RuntimeError("No train_still_* frames found in trainset!")
    runner.trainset.indices = np.array(kept, dtype=runner.trainset.indices.dtype)
    print(
        f"[W3a {args.tag}] Filtered trainset: {orig_n} -> {len(runner.trainset.indices)} sharp 4K stills only "
        f"(norm_tf unchanged, pts={args.pts}, tex={args.tex_res}->{args.max_tex_res}, grad2d={args.upscale_grad2d}).",
        flush=True,
    )

    runner.render_traj = lambda step: None
    runner.eval = lambda step, stage="val": None

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    runner.train()
    elapsed = time.time() - t0
    peak_mib = float(torch.cuda.max_memory_allocated() / 1048576.0)

    scores = render_eval_heldout(runner, cfg, args.eval_dir, args.out_dir)

    ckpt_path = args.out_dir / "ckpts" / f"ckpt_{args.steps - 1}.pt"
    dims_np = runner.constants["texture_dims"].detach().cpu().numpy().astype(np.int32)
    uniq, cnts = np.unique(dims_np, axis=0, return_counts=True)
    dims_hist = [
        {"h": int(h), "w": int(w), "count": int(c), "texels": int(h * w * c)}
        for (h, w), c in zip(uniq.tolist(), cnts.tolist())
    ]
    total_texels = int(np.sum(dims_np[:, 0].astype(np.int64) * dims_np[:, 1].astype(np.int64)))

    stats = {
        "probe": "W3a_a2tg_e1_stills_only_4k",
        "tag": args.tag,
        "a2tg_repo_commit": "90108a6",
        "data_dir": str(args.data_dir),
        "pretrained_path": str(args.pretrained),
        "steps": args.steps,
        "pts": int(runner.splats["means"].shape[0]),
        "texture_resolution_init": args.tex_res,
        "max_tex_res": args.max_tex_res,
        "upscale_grad2d": args.upscale_grad2d,
        "upscale_start_iter": args.upscale_start_iter,
        "upscale_stop_iter": args.upscale_stop_iter,
        "upscale_every": args.upscale_every,
        "absgrad": True,
        "train_images_used": len(kept),
        "train_images_total": orig_n,
        "train_still_names_sample": sorted(
            Path(runner.parser.image_paths[i]).name for i in kept
        )[:5],
        "seconds": round(elapsed, 2),
        "peak_MiB": round(peak_mib, 1),
        "ckpt_fp32_mib": round(ckpt_path.stat().st_size / 1048576.0, 3) if ckpt_path.is_file() else None,
        "total_texels": total_texels,
        "avg_texels_per_pt": round(total_texels / max(1, dims_np.shape[0]), 2),
        "texture_dims_histogram": dims_hist,
    }
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[W3a OK] {args.tag} | {elapsed:.1f}s peak={peak_mib:.0f} MiB | "
        f"texels={total_texels:,} | dims={len(dims_hist)} buckets",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
