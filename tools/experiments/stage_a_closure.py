"""Stage A Closure Experiments (Mac M3 Pro):
  1. Complete 2x2 LiDAR Ablation (optical-only init vs fused init x training LiDAR supervision OFF/ON)
  2. Per-Plane Best-Still Homography + `cheap_3dgs` (`jointZ-v2`) strong simple baseline
  3. Factorized `jointZ-v2` ablation (raw_15mm / margin_only / coherence_only / coherent_full)
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import (
    _binary_dilate_2d,
    _erode_1px_2d,
    _median_3x3_depth,
    extract_multichart_planes,
    load_colmap_training_data,
    load_multichart_atlas,
    render_multichart_view,
    save_multichart_atlas,
)
from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.mac_p0_dual_ocr import (
    SCANS_DIR,
    STEP1_ROOT,
    V1_ROOT,
    export_single_checkpoint,
    run_vision_ocr_batch,
)
from tools.experiments.p0_hybrid_ablation import _decode_s2_qr_payloads
from tools.experiments.p1_p2_competitors_and_seam import _project_views_onto_chart
from tools.experiments.p3_eval_protocol import compute_readability_metrics
from tools.experiments.p0_hybrid_ablation import _sharpness_proxy
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import _run_rapidocr_batch, score_ocr_extended
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

V2_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_mac"
P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
P1P2_ROOT = ROOT / "artifacts/studio/private_runs/p1_p2_20261230"
SCENES = ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]


def _slice_optical_only_ply(fused_ply: Path, optical_count: int, out_ply: Path) -> dict[str, int]:
    """Extract the exact leading `optical_count` vertices from a `_write_fused_cloud` PLY."""
    raw = fused_ply.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:hdr_end].decode("ascii")
    n_tot = [int(l.split()[2]) for l in hdr.splitlines() if l.startswith("element vertex")][0]
    if optical_count <= 0 or optical_count > n_tot:
        raise ValueError(f"Invalid optical_count={optical_count} for total={n_tot}")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    pts = np.frombuffer(raw, dtype=dt, offset=hdr_end, count=optical_count)
    out_ply.parent.mkdir(parents=True, exist_ok=True)
    hdr_out = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {optical_count}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    out_ply.write_bytes(hdr_out + pts.tobytes())
    return {"total_fused": n_tot, "optical_only": optical_count, "lidar_removed": n_tot - optical_count}


def _prepare_optical_dataset(scene: str, out_ds: Path) -> dict[str, int]:
    audit = json.loads((V1_ROOT / scene / "joint_ba_audit.json").read_text(encoding="utf-8"))
    opt_n = int(audit["fusion"]["optical_pts"])
    src_ds = V2_ROOT / scene / "ds_jba_full4k_gated"
    out_ds.mkdir(parents=True, exist_ok=True)
    for item in src_ds.iterdir():
        if item.name == "points3d.ply":
            continue
        dst = out_ds / item.name
        if not dst.exists() and not dst.is_symlink():
            os.symlink(item.resolve(), dst)
    info = _slice_optical_only_ply((src_ds / "points3d.ply").resolve(), opt_n, out_ds / "points3d.ply")
    return info


def run_2x2_lidar_ablation(out_root: Path, ocr_python: Path, scenes: list[str]) -> list[dict[str, Any]]:
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    trainer_bin, _, _, ocr_bin = bins
    l_root = out_root / "lidar_2x2"
    l_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    for scene in scenes:
        opt_ds = l_root / scene / "ds_optical_only"
        cloud_info = _prepare_optical_dataset(scene, opt_ds)
        print(f"[2x2] {scene}: optical={cloud_info['optical_only']} / fused={cloud_info['total_fused']} (removed {cloud_info['lidar_removed']} LiDAR pts)", flush=True)

        # Train the 2 missing optical-init cells
        new_arms = [
            ("v2_F_opt_nolidar", False, "Optical-only + LiDAR OFF"),
            ("v2_F_opt_withlidar", True, "Optical-only + LiDAR ON"),
        ]
        entries: list[tuple[str, str, str, str, Path, float, float]] = []

        # Reuse existing fused-init cells from P0 & P1/P2
        for code, sup, lbl, edir in (
            ("v2_F", "ON", "Fused + LiDAR ON", P0_ROOT / scene / "bg_exports" / "v2_F"),
            ("v2_F_nolidar", "OFF", "Fused + LiDAR OFF", P1P2_ROOT / "v2_nolidar" / scene / "exports" / "v2_F_nolidar"),
        ):
            if (edir / "shared_aligned_0.png").is_file():
                st = json.loads((edir / "stats.json").read_text(encoding="utf-8"))
                entries.append((code, "Fused", sup, lbl, edir, float(st.get("MiB", 0.0)), float(st.get("train_sec") or 0.0)))

        for code, lidar_on, lbl in new_arms:
            mdir = l_root / scene / code
            mdir.mkdir(parents=True, exist_ok=True)
            ply_p = mdir / "model_1500.ply"
            itex_p = mdir / "model_1500.itex"
            stats_p = mdir / "stats.json"
            if not (ply_p.is_file() and itex_p.is_file()):
                cmd = [
                    str(trainer_bin),
                    "--mode", "train",
                    "--shader", str(ROOT / "tools/experiments/MetalV2Shaders.metal"),
                    "--dataset", str(opt_ds),
                    "--out", str(ply_p),
                    "--out-tex", str(itex_p),
                    "--stats", str(stats_p),
                    "--steps", "1500",
                    "--seed", "42",
                    "--sh-degree", "3",
                    "--max-splats", "50000",
                    "--init-scale", "0.0045",
                    "--split-scale-thresh", "0.0065",
                    "--max-per-refine", "5000",
                    "--depth-lambda", "0.12" if lidar_on else "0",
                    "--free-lambda", "0.60" if lidar_on else "0",
                    "--tight-lambda", "0.0",
                    "--normal-lambda", "0.15" if lidar_on else "0",
                    "--surf-normal-lambda", "0.025" if lidar_on else "0",
                    "--normal-edge-min", "0.0",
                    "--scale-flat-lambda", "0.15" if lidar_on else "0",
                    "--scale-max-lambda", "0.25",
                    "--scale-max-thresh", "0.065",
                    "--depth-decay-start", "150",
                    "--refine-stop", "400",
                    "--reset-opac-step", "0",
                    "--still-prob", "0.60",
                    "--stage2-stills-only", "0",
                    "--tex-res", "16",
                    "--tex-start", "450",
                    "--lr-tex", "0.022",
                    "--tex-freeze-geom",
                    "--psf-filter", "1",
                    "--pose-opt", "0",
                    "--photo-affine", "0",
                    "--gn-tex", "1",
                    "--adaptive-rd", "1",
                    "--rd-budget-mib", "0.0",
                    "--rd-nyq-split", "1",
                    "--opac-bin-lambda", "0.0",
                    "--rgb-charb", "1",
                    "--gn-eta-start", "0.85",
                    "--gn-eta-end", "0.35",
                    "--gn-gamma", "0.78",
                    "--gn-lm", "2.5",
                    "--gn-max-step", "0.18",
                    "--gn-tv", "0.015",
                    "--gn-l2", "0.010",
                    "--gn-beta1", "0.0",
                    "--gn-chroma-l2", "0.0",
                    "--gn-chroma-tv", "0.0",
                ]
                if lidar_on:
                    cmd.extend(["--surfel-init", "--surfel-flat-ratio", "0.08"])
                t0 = time.time()
                print(f"  [train-2x2] {scene}/{code} ...", flush=True)
                with (mdir / "train.log").open("w", encoding="utf-8") as lf:
                    subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
                train_sec = round(time.time() - t0, 2)
            else:
                st0 = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
                train_sec = round(float(st0.get("elapsed_sec", 0.0)), 2)

            edir = l_root / scene / "exports" / code
            if not (edir / "shared_aligned_0.png").is_file():
                export_single_checkpoint(
                    scene=scene, name=code, label=lbl, model_dir=mdir, out_dir=edir,
                    psf_eval=1, bins=bins, steps=1500, note=lbl,
                )
            est = json.loads((edir / "stats.json").read_text(encoding="utf-8"))
            entries.append((code, "Optical-only", "ON" if lidar_on else "OFF", lbl, edir, float(est.get("MiB", 0.0)), train_sec))

        # Dual-OCR across all 4 cells of the 2x2 design
        spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
        ref_hd = V1_ROOT / scene / "reference_1920"
        frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
        W, H = int(frames[0]["w"]), int(frames[0]["h"])
        roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
        rx0, ry0, rx1, ry1 = roi
        gt_text = str(spec.get("gt_text") or "")
        rot_ccw = int(spec.get("rotate_ccw") or 0)
        gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
        n_views = len(frames)

        with tempfile.TemporaryDirectory() as td:
            paths, kmap = [], {}
            for code, _, _, _, edir, _, _ in entries:
                for i in range(n_views):
                    im = Image.fromarray(np.asarray(Image.open(edir / f"shared_aligned_{i}.png").convert("RGB"))[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{code}_{i}.png"
                    im.save(p); paths.append(str(p)); kmap[str(p)] = (code, i)
            for i in range(n_views):
                im = Image.fromarray(gt_imgs[i][ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"GT_{i}.png"
                im.save(p); paths.append(str(p)); kmap[str(p)] = ("GT", i)
            vis_res = run_vision_ocr_batch(paths, ocr_bin)
            rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

        gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
        gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
        for code, init_t, sup_t, lbl, edir, mib, tsec in entries:
            psnrs, ssims, rpsnrs, ews, vs, rs, rzh, vw, rw = [], [], [], [], [], [], [], [], []
            for i in range(n_views):
                arr = np.asarray(Image.open(edir / f"shared_aligned_{i}.png").convert("RGB"))
                m = eval_rgb_metrics(arr, gt_imgs[i], roi)
                psnrs.append(m["full_psnr"]); ssims.append(m["full_ssim"]); rpsnrs.append(m["roi_psnr"]); ews.append(m["edge_w"])
                sp = next(k for k, v in kmap.items() if v == (code, i))
                vt, rt = vis_res[sp]["text"], rap_res[sp]["text"]
                vsc = score_ocr_extended(vt, gt_text, gt_vis_n[i] or None)
                rsc = score_ocr_extended(rt, gt_text, gt_rap_n[i] or None)
                vs.append(vsc["legacy_ocr_pct"]); rs.append(rsc["legacy_ocr_pct"]); rzh.append(rsc["zh_char_recall_pct"])
                vw.append(compute_readability_metrics(vt, gt_text)["exact_token_acc_pct"])
                rw.append(compute_readability_metrics(rt, gt_text)["exact_token_acc_pct"])
            all_rows.append({
                "scene": scene, "init_cloud": init_t, "lidar_loss": sup_t, "label": lbl,
                "init_pts": cloud_info["total_fused"] if init_t == "Fused" else cloud_info["optical_only"],
                "mib": round(mib, 2), "train_sec": round(tsec, 1),
                "psnr": round(float(median(psnrs)), 2), "ssim": round(float(median(ssims)), 4),
                "roi_psnr": round(float(median(rpsnrs)), 2),
                "edge_w": round(float(median(x for x in ews if x is not None)), 2) if any(x is not None for x in ews) else None,
                "vis_ocr_pct": round(float(median(vs)), 1), "vis_word_pct": round(float(median(vw)), 1),
                "rap_ocr_pct": round(float(median(rs)), 1), "rap_zh_pct": round(float(median(rzh)), 1), "rap_word_pct": round(float(median(rw)), 1),
            })

    with (l_root / "lidar_2x2_ablation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    (l_root / "lidar_2x2_ablation.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# 2×2 LiDAR 对称消融（初始点云来源 × 训练期 LiDAR 监督，seed 42）",
        "",
        "|场景|初始点云|初始点数|训练期 LiDAR|MiB|耗时 s|PSNR|SSIM|rPSNR|EW px|VisOCR%|VisW%|RapOCR%|RapZh%|RapW%|",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"|`{r['scene']}`|{r['init_cloud']}|{r['init_pts']}|{r['lidar_loss']}|{r['mib']:.2f}|{r['train_sec']:.1f}|"
            f"{r['psnr']:.2f}|{r['ssim']:.4f}|{r['roi_psnr']:.2f}|{r['edge_w']}|"
            f"**{r['vis_ocr_pct']:.1f}%**|{r['vis_word_pct']:.1f}%|**{r['rap_ocr_pct']:.1f}%**|**{r['rap_zh_pct']:.1f}%**|{r['rap_word_pct']:.1f}%|"
        )
    (l_root / "LIDAR_2X2_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return all_rows


def _render_jointz_cell(
    charts, w2c_cv, intr, w, h, bg_rgb, bg_depth, bg_alpha, cell: str
) -> tuple[np.ndarray, np.ndarray, float]:
    """Factorized jointZ-v2 ablation cells: raw_15mm / margin_only / coherence_only / coherent_full."""
    if cell == "raw_15mm":
        rgb, _, hit, occ = render_multichart_view(
            charts, w2c_cv, intr, w, h,
            background_rgb=bg_rgb, background_depth=bg_depth, background_alpha=bg_alpha,
            joint_depth_margin_m=0.015, joint_z_mode="raw", return_occluded_mask=True,
        )
    elif cell == "coherent_full":
        rgb, _, hit, occ = render_multichart_view(
            charts, w2c_cv, intr, w, h,
            background_rgb=bg_rgb, background_depth=bg_depth, background_alpha=bg_alpha,
            joint_depth_margin_m=0.020, joint_z_mode="coherent", return_occluded_mask=True,
        )
    else:
        # Render raw chart-only RGB & Z, then apply exact factorized rejection rule
        cand_rgb, cand_z, cand_hit = render_multichart_view(charts, w2c_cv, intr, w, h)
        bg_z = np.asarray(bg_depth, dtype=np.float32)
        bg_a = np.asarray(bg_alpha, dtype=np.float32)
        cz_safe = np.where(cand_hit, cand_z, 0.0)
        bz_safe = np.where(np.isfinite(bg_z), bg_z, np.inf)
        if cell == "margin_only":
            valid = np.isfinite(bg_z) & (bg_z > 0.05) & (bg_a >= 0.5)
            margin = np.maximum(0.020, 0.025 * cz_safe)
            occ = cand_hit & valid & (bz_safe < (cz_safe - margin))
        elif cell == "coherence_only":
            med_z = _median_3x3_depth(np.where(np.isfinite(bg_z) & (bg_z > 0.05), bg_z, np.nan))
            valid = np.isfinite(bg_z) & (bg_z > 0.05) & (bg_a >= 0.75) & np.isfinite(med_z) & (np.abs(np.where(np.isfinite(bg_z), bg_z, 0.0) - np.where(np.isfinite(med_z), med_z, 0.0)) <= 0.015)
            raw_occ = cand_hit & valid & (bz_safe < (cz_safe - 0.015))
            occ = (_binary_dilate_2d(_erode_1px_2d(raw_occ), radius=1) & raw_occ) if np.any(raw_occ) else raw_occ
        else:
            raise ValueError(cell)
        hit = cand_hit & (~occ)
        rgb = bg_rgb.copy()
        rgb[hit] = cand_rgb[hit]
    tot = int((hit | occ).sum())
    rej_pct = 100.0 * int(occ.sum()) / max(1, tot) if tot > 0 else 0.0
    return rgb, hit, rej_pct


def run_per_plane_best_still_and_jointz_factor(out_root: Path, ocr_python: Path, scenes: list[str]) -> dict[str, Any]:
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    ocr_bin = bins[3]
    barcode_bin = STEP1_ROOT / "bin" / "vision_barcode"
    data_repo = Path("/Users/chenfeifei/Projects/iRoom-data")

    pp_rows: list[dict[str, Any]] = []
    jz_rows: list[dict[str, Any]] = []

    for scene in scenes:
        sc_out = out_root / "baselines_and_jointz" / scene
        sc_out.mkdir(parents=True, exist_ok=True)
        eval_data = json.loads((data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json").read_text(encoding="utf-8"))
        spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
        ref_hd = V1_ROOT / scene / "reference_1920"
        frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
        W, H = int(frames[0]["w"]), int(frames[0]["h"])
        roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
        rx0, ry0, rx1, ry1 = roi
        gt_text = str(spec.get("gt_text") or "")
        rot_ccw = int(spec.get("rotate_ccw") or 0)
        gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
        n_views = len(eval_data["views"])

        bg_dir = P0_ROOT / scene / "bg_exports" / "cheap_3dgs"
        bg_rgb = [np.asarray(Image.open(bg_dir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(n_views)]
        bg_dep = [np.load(bg_dir / f"shared_aligned_{i}_depth.npy") for i in range(n_views)]
        bg_alp = [np.load(bg_dir / f"shared_aligned_{i}_alpha.npy") for i in range(n_views)]

        # 1. Per-Plane Best-Still Homography + cheap_3dgs (jointZ-v2)
        colmap_dir = data_repo / "datasets" / scene / scene / "colmap_full4k"
        pts, stills = load_colmap_training_data(colmap_dir)
        cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
        base_charts = extract_multichart_planes(
            pts, cam_centers, max_planes=6, dist_thresh_m=0.008, min_inliers=250,
            texel_mm=0.45, max_chart_dim=2800, seed=42,
        )
        pp_dir = sc_out / "per_plane_best_still_atlas"
        if not (pp_dir / "charts_meta.json").is_file():
            t0 = time.time()
            sharp_scores = [_sharpness_proxy(s["image"]) for s in stills]
            sh_med = float(np.median(sharp_scores))
            sharp_w = [float(np.clip(s / max(sh_med, 1e-6), 0.3, 3.0)) for s in sharp_scores]
            pp_charts = copy.deepcopy(base_charts)
            for ch in pp_charts:
                proj = _project_views_onto_chart(ch, pp_charts, stills, sharp_w, max_views=1)
                if proj:
                    ch.rgb = proj[0]["rgb"]
                    ch.mask = proj[0]["mask"]
                else:
                    ch.rgb = np.zeros((ch.height, ch.width, 3), dtype=np.uint8)
                    ch.mask = np.zeros((ch.height, ch.width), dtype=bool)
            d_info = save_multichart_atlas(pp_charts, pp_dir, jpeg_quality=95)
            pp_meta = {"atlas_mib": round(d_info["disk_mib"], 4), "atlas_sec": round(time.time() - t0, 2)}
            (pp_dir / "build_stats.json").write_text(json.dumps(pp_meta, indent=2), encoding="utf-8")
        else:
            pp_meta = json.loads((pp_dir / "build_stats.json").read_text(encoding="utf-8"))
        pp_charts_r = load_multichart_atlas(pp_dir)

        mc_top1_r = load_multichart_atlas(P0_ROOT / scene / "mc_atlas_disk")
        mc_gc_dir = P1P2_ROOT / scene / "atlases" / "mc_grad_graphcut"
        mc_gc_r = load_multichart_atlas(mc_gc_dir) if (mc_gc_dir / "charts_meta.json").is_file() else mc_top1_r

        # Render comparison arms
        render_arms = [
            ("per_plane_best_still", "Per-Plane Best-Still", pp_charts_r, "coherent_full", pp_meta["atlas_mib"]),
            ("mc_top1_ref", "MC Top1 (jointZ-v2)", mc_top1_r, "coherent_full", json.loads((P0_ROOT / scene / "mc_atlas_disk" / "build_stats.json").read_text())["atlas_mib"]),
            ("mc_grad_gc_ref", "MC Grad-GC (jointZ-v2)", mc_gc_r, "coherent_full", json.loads((mc_gc_dir / "build_stats.json").read_text())["atlas_mib"] if (mc_gc_dir / "build_stats.json").is_file() else 0.0),
        ]
        jz_cells = ("raw_15mm", "margin_only", "coherence_only", "coherent_full") if scene in ("S1_bookshelf", "S2_tea_table") else ()

        all_rendered: list[tuple[str, str, str, list[np.ndarray], list[np.ndarray], list[float], float]] = []
        for code, lbl, chs, jcell, amib in render_arms:
            imgs, hits, rejs = [], [], []
            for i, vw in enumerate(eval_data["views"]):
                intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
                w2c = np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)
                rgb, hit, rej = _render_jointz_cell(chs, w2c, intr, int(vw["w"]), int(vw["h"]), bg_rgb[i], bg_dep[i], bg_alp[i], jcell)
                imgs.append(rgb); hits.append(hit); rejs.append(rej)
            all_rendered.append(("pp", code, lbl, imgs, hits, rejs, amib))
        for jcell in jz_cells:
            imgs, hits, rejs = [], [], []
            for i, vw in enumerate(eval_data["views"]):
                intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
                w2c = np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)
                rgb, hit, rej = _render_jointz_cell(mc_top1_r, w2c, intr, int(vw["w"]), int(vw["h"]), bg_rgb[i], bg_dep[i], bg_alp[i], jcell)
                imgs.append(rgb); hits.append(hit); rejs.append(rej)
            all_rendered.append(("jz", jcell, jcell, imgs, hits, rejs, render_arms[1][4]))

        with tempfile.TemporaryDirectory() as td:
            paths, kmap = [], {}
            for grp, code, _, imgs, _, _, _ in all_rendered:
                for i in range(n_views):
                    im = Image.fromarray(imgs[i][ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{grp}_{code}_{i}.png"
                    im.save(p); paths.append(str(p)); kmap[str(p)] = (grp, code, i)
            for i in range(n_views):
                im = Image.fromarray(gt_imgs[i][ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"GT_{i}.png"
                im.save(p); paths.append(str(p)); kmap[str(p)] = ("GT", "GT", i)
            vis_res = run_vision_ocr_batch(paths, ocr_bin)
            rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

        gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", "GT", i))]["text"]) for i in range(n_views)]
        gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", "GT", i))]["text"]) for i in range(n_views)]
        for grp, code, lbl, imgs, hits, rejs, amib in all_rendered:
            psnrs, ssims, vs, rs, rzh, rcovs = [], [], [], [], [], []
            for i in range(n_views):
                m = eval_rgb_metrics(imgs[i], gt_imgs[i], roi)
                psnrs.append(m["full_psnr"]); ssims.append(m["full_ssim"])
                rcovs.append(float(hits[i][ry0:ry1, rx0:rx1].mean()))
                sp = next(k for k, v in kmap.items() if v == (grp, code, i))
                vsc = score_ocr_extended(vis_res[sp]["text"], gt_text, gt_vis_n[i] or None)
                rsc = score_ocr_extended(rap_res[sp]["text"], gt_text, gt_rap_n[i] or None)
                vs.append(vsc["legacy_ocr_pct"]); rs.append(rsc["legacy_ocr_pct"]); rzh.append(rsc["zh_char_recall_pct"])
            rec = {
                "scene": scene, "code": code, "label": lbl, "atlas_mib": round(amib, 2),
                "psnr": round(float(median(psnrs)), 2), "ssim": round(float(median(ssims)), 4),
                "vis_ocr_pct": round(float(median(vs)), 1), "rap_ocr_pct": round(float(median(rs)), 1),
                "rap_zh_pct": round(float(median(rzh)), 1),
                "roi_cov": round(float(median(rcovs)), 3),
                "chart_reject_pct": round(float(median(rejs)), 2),
            }
            if grp == "pp":
                pp_rows.append(rec)
            else:
                jz_rows.append(rec)

    b_root = out_root / "baselines_and_jointz"
    with (b_root / "per_plane_best_still.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pp_rows[0].keys())); w.writeheader(); w.writerows(pp_rows)
    with (b_root / "jointz_factor_ablation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(jz_rows[0].keys())); w.writeheader(); w.writerows(jz_rows)
    md = [
        "# Per-Plane Best-Still 强简单基线 & `jointZ-v2` 因子拆解",
        "",
        "## 1. 每平面最佳单静帧投影 vs 逐纹素 `MC Top1` vs `MC Grad-GC`",
        "",
        "|场景|方法|图集 MiB|PSNR|SSIM|VisOCR%|RapOCR%|RapZh%|ROICov|Rej%|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in pp_rows:
        md.append(f"|`{r['scene']}`|`{r['label']}`|{r['atlas_mib']:.2f}|{r['psnr']:.2f}|{r['ssim']:.4f}|**{r['vis_ocr_pct']:.1f}%**|**{r['rap_ocr_pct']:.1f}%**|{r['rap_zh_pct']:.1f}%|{r['roi_cov']:.3f}|{r['chart_reject_pct']:.2f}%|")
    md += [
        "",
        "## 2. `jointZ-v2` 因子拆解（余量 vs 3×3 一致性+开运算）",
        "",
        "> `Rej%` 为背景深度拒绝的图集像素占比（非真值遮挡误差率）。",
        "",
        "|场景|因子组合|PSNR|SSIM|VisOCR%|RapOCR%|ROICov|Rej%|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in jz_rows:
        md.append(f"|`{r['scene']}`|`{r['label']}`|{r['psnr']:.2f}|{r['ssim']:.4f}|{r['vis_ocr_pct']:.1f}%|{r['rap_ocr_pct']:.1f}%|{r['roi_cov']:.3f}|{r['chart_reject_pct']:.2f}%|")
    (b_root / "STAGE_A_BASELINES_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return {"per_plane": pp_rows, "jointz_factor": jz_rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["lidar2x2", "baselines", "all"], default="all")
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/stage_ab_20261230/stage_a")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    args = ap.parse_args(argv)
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.task in ("baselines", "all"):
        run_per_plane_best_still_and_jointz_factor(out_root, args.ocr_python.absolute(), SCENES)
    if args.task in ("lidar2x2", "all"):
        run_2x2_lidar_ablation(out_root, args.ocr_python.absolute(), SCENES)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
