"""Step 4 runner: V2 w/o LiDAR ablation + P1 Strong Competitors + P2 6-Arm Seam/Registration Matrix + jointZ-v2.

Runs on Mac M3 Pro (Apple Vision + RapidOCR 1.4.4 + VisionBarcode), zero leakage, strict disk round-trip.
All outputs saved under `artifacts/studio/private_runs/p1_p2_20261230/`.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import (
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
from tools.experiments.p0_hybrid_ablation import (
    _decode_s2_qr_payloads,
    decompose_psnr_errors,
)
from tools.experiments.p1_p2_competitors_and_seam import (
    bake_multichart_p2,
    build_and_eval_ltbc_mesh_texture,
    cap_charts_resolution,
)
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import (
    _run_rapidocr_batch,
    build_labeled_roi_grid,
    score_ocr_extended,
)
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

V2_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_mac"
P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
SCENES = ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]


def _exact_token_acc(pred_text: str, gt_text: str) -> tuple[float, int]:
    """Compute exact token/word hit accuracy and hallucinated extra-char count against `gt_text`."""
    phrases = [_norm_ocr_alnum(p) for p in gt_text.split("|") if _norm_ocr_alnum(p)]
    # Also split ASCII words vs CJK bigrams/chunks for fine word accuracy
    tokens: list[str] = []
    for raw_p in gt_text.split("|"):
        for tok in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", raw_p):
            nt = _norm_ocr_alnum(tok)
            if nt:
                tokens.append(nt)
    if not tokens:
        tokens = phrases
    pnorm = _norm_ocr_alnum(pred_text)
    hit = sum(1 for t in tokens if t in pnorm)
    ref_len = sum(len(p) for p in phrases)
    extra = max(0, len(pnorm) - ref_len)
    return (100.0 * hit / max(1, len(tokens))), int(extra)


def train_v2_nolidar_suite(out_root: Path, ocr_python: Path, scenes: list[str]) -> list[dict[str, Any]]:
    """Run symmetric V2 w/o LiDAR ablation (`v2_F_nolidar` and `v2_F_e1_nolidar`) on S1/S2/S3."""
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    trainer_bin, _, _, ocr_bin = bins
    nl_root = out_root / "v2_nolidar"
    nl_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    for scene in scenes:
        ds_dir = V2_ROOT / scene / "ds_jba_full4k_gated"
        if not (ds_dir / "views.json").is_file():
            print(f"[skip] missing dataset {ds_dir}", flush=True)
            continue

        arm_configs = [
            ("v2_F_nolidar", 0, "V2 F (no LiDAR, seed 42)"),
            ("v2_F_e1_nolidar", 1, "V2 F+E1 (no LiDAR, stills-only, seed 42)"),
        ]
        export_entries: list[tuple[str, str, Path, dict[str, Any]]] = []
        # Include paired WITH-LiDAR references from P0 cache
        for bkey, blbl in (("v2_F", "V2 F (with LiDAR)"), ("v2_F_e1", "V2 F+E1 (with LiDAR)")):
            bdir = P0_ROOT / scene / "bg_exports" / bkey
            if (bdir / "shared_aligned_2.png").is_file():
                export_entries.append((bkey, blbl, bdir, json.loads((bdir / "stats.json").read_text(encoding="utf-8"))))

        for code, stills_only, lbl in arm_configs:
            mdir = nl_root / scene / code
            mdir.mkdir(parents=True, exist_ok=True)
            ply_p = mdir / "model_1500.ply"
            itex_p = mdir / "model_1500.itex"
            stats_p = mdir / "stats.json"
            if not (ply_p.is_file() and itex_p.is_file()):
                cmd = [
                    str(trainer_bin),
                    "--mode", "train",
                    "--shader", str(ROOT / "tools/experiments/MetalV2Shaders.metal"),
                    "--dataset", str(ds_dir),
                    "--out", str(ply_p),
                    "--out-tex", str(itex_p),
                    "--stats", str(stats_p),
                    "--steps", "1500",
                    "--seed", "42",
                    "--sh-degree", "3",
                    "--max-splats", "50000",
                    "--init-scale", "0.0045",
                    # Zero LiDAR priors: NO --surfel-init, all depth/free/normal/flat lambdas = 0
                    "--split-scale-thresh", "0.0065",
                    "--max-per-refine", "5000",
                    "--depth-lambda", "0",
                    "--free-lambda", "0",
                    "--tight-lambda", "0",
                    "--normal-lambda", "0",
                    "--surf-normal-lambda", "0",
                    "--normal-edge-min", "0",
                    "--scale-flat-lambda", "0",
                    "--scale-max-lambda", "0.25",
                    "--scale-max-thresh", "0.065",
                    "--depth-decay-start", "150",
                    "--refine-stop", "400",
                    "--reset-opac-step", "0",
                    "--still-prob", "0.60",
                    "--stage2-stills-only", str(stills_only),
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
                t0 = time.time()
                print(f"[train-nolidar] {scene}/{code} ...", flush=True)
                with (mdir / "train.log").open("w", encoding="utf-8") as lf:
                    subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, check=True)
                train_sec = round(time.time() - t0, 2)
            else:
                st0 = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
                train_sec = round(float(st0.get("elapsed_sec", 0.0)), 2)

            edir = nl_root / scene / "exports" / code
            if not (edir / "shared_aligned_2_depth.npy").is_file():
                export_single_checkpoint(
                    scene=scene, name=code, label=lbl, model_dir=mdir, out_dir=edir,
                    psf_eval=1, bins=bins, steps=1500, note=lbl,
                )
            est = json.loads((edir / "stats.json").read_text(encoding="utf-8"))
            est["train_sec"] = train_sec
            export_entries.append((code, lbl, edir, est))

        # Dual-OCR + metrics comparison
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
            for code, _, edir, _ in export_entries:
                for i in range(n_views):
                    im = Image.fromarray(np.asarray(Image.open(edir / f"shared_aligned_{i}.png").convert("RGB"))[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{code}_{i}.png"
                    im.save(p)
                    paths.append(str(p))
                    kmap[str(p)] = (code, i)
            for i in range(n_views):
                im = Image.fromarray(gt_imgs[i][ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"GT_{i}.png"
                im.save(p)
                paths.append(str(p))
                kmap[str(p)] = ("GT", i)
            vis_res = run_vision_ocr_batch(paths, ocr_bin)
            rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

        gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
        gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
        scene_rows = []
        for code, lbl, edir, est in export_entries:
            psnrs, ssims, rpsnrs, ews, vis_s, rap_s, vis_tok, rap_tok, vis_ext, rap_ext = [], [], [], [], [], [], [], [], [], []
            for i in range(n_views):
                arr = np.asarray(Image.open(edir / f"shared_aligned_{i}.png").convert("RGB"))
                m = eval_rgb_metrics(arr, gt_imgs[i], roi)
                psnrs.append(m["full_psnr"])
                ssims.append(m["full_ssim"])
                rpsnrs.append(m["roi_psnr"])
                ews.append(m["edge_w"])
                sp = next(k for k, v in kmap.items() if v == (code, i))
                vt, rt = vis_res[sp]["text"], rap_res[sp]["text"]
                vis_s.append(score_ocr_extended(vt, gt_text, gt_vis_n[i] or None))
                rap_s.append(score_ocr_extended(rt, gt_text, gt_rap_n[i] or None))
                va, ve = _exact_token_acc(vt, gt_text)
                ra, re_c = _exact_token_acc(rt, gt_text)
                vis_tok.append(va); vis_ext.append(ve)
                rap_tok.append(ra); rap_ext.append(re_c)
            vh_tot = vis_s[0]["total_target_phrases"]
            row = {
                "scene": scene, "code": code, "label": lbl,
                "mib": round(float(est.get("MiB", 0.0)), 2),
                "train_sec": round(float(est.get("train_sec", 0.0)), 1),
                "psnr": round(float(median(psnrs)), 2),
                "ssim": round(float(median(ssims)), 4),
                "roi_psnr": round(float(median(rpsnrs)), 2),
                "edge_w": round(float(median(x for x in ews if x is not None)), 2) if any(x is not None for x in ews) else None,
                "vis_ocr_pct": round(float(median(x["legacy_ocr_pct"] for x in vis_s)), 1),
                "vis_tok_pct": round(float(median(vis_tok)), 1),
                "vis_hits": f"{int(median(x['exact_phrases_matched'] for x in vis_s))}/{vh_tot}",
                "vis_extra": int(median(vis_ext)),
                "rap_ocr_pct": round(float(median(x["legacy_ocr_pct"] for x in rap_s)), 1),
                "rap_zh_pct": round(float(median(x["zh_char_recall_pct"] for x in rap_s)), 1),
                "rap_tok_pct": round(float(median(rap_tok)), 1),
                "rap_hits": f"{int(median(x['exact_phrases_matched'] for x in rap_s))}/{vh_tot}",
                "rap_extra": int(median(rap_ext)),
            }
            scene_rows.append(row)
            all_rows.append(row)

        md_lines = [
            f"# {scene} V2 对称 LiDAR 消融（seed 42, gn_chroma=0）",
            "",
            "|方法|MiB|耗时 s|PSNR|SSIM|rPSNR|EW px|VisOCR%|VisWord%|VisHit|RapOCR%|RapZh%|RapWord%|RapHit|Extra|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in scene_rows:
            md_lines.append(
                f"|`{r['label']}`|{r['mib']:.2f}|{r['train_sec']:.1f}|{r['psnr']:.2f}|{r['ssim']:.4f}|"
                f"{r['roi_psnr']:.2f}|{r['edge_w'] if r['edge_w'] is not None else '—'}|"
                f"**{r['vis_ocr_pct']:.1f}%**|{r['vis_tok_pct']:.1f}%|{r['vis_hits']}|"
                f"**{r['rap_ocr_pct']:.1f}%**|**{r['rap_zh_pct']:.1f}%**|{r['rap_tok_pct']:.1f}%|{r['rap_hits']}|{r['rap_extra']}|"
            )
        (nl_root / f"v2_lidar_ablation_{scene}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        print("\n".join(md_lines), flush=True)

    with (nl_root / "v2_lidar_ablation_all.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (nl_root / "v2_lidar_ablation_all.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return all_rows


def run_p1_p2_scene(
    *,
    scene: str,
    data_repo: Path,
    out_root: Path,
    ocr_python: Path,
) -> list[dict[str, Any]]:
    sc_out = out_root / scene
    sc_out.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    ocr_bin = bins[3]
    barcode_bin = STEP1_ROOT / "bin" / "vision_barcode"

    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)
    gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]

    # Load training COLMAP & extract frozen E3-MultiChart planes once
    colmap_dir = data_repo / "datasets" / scene / scene / "colmap_full4k"
    eval_poses_p = data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json"
    eval_data = json.loads(eval_poses_p.read_text(encoding="utf-8"))
    n_views = len(eval_data["views"])

    # Reuse cached cheap_3dgs background from P0 matrix
    bg_dir = P0_ROOT / scene / "bg_exports" / "cheap_3dgs"
    bg_stats = json.loads((bg_dir / "stats.json").read_text(encoding="utf-8"))
    bg_rgb = [np.asarray(Image.open(bg_dir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(n_views)]
    bg_depth = [np.load(bg_dir / f"shared_aligned_{i}_depth.npy") for i in range(n_views)]
    bg_alpha = [np.load(bg_dir / f"shared_aligned_{i}_alpha.npy") for i in range(n_views)]
    bg_mib = float(bg_stats["MiB"])
    bg_sec = float(bg_stats["train_sec"] or 0.0)
    pts, stills = load_colmap_training_data(colmap_dir)
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
    base_charts = extract_multichart_planes(
        pts, cam_centers,
        max_planes=6, dist_thresh_m=0.008, min_inliers=250,
        texel_mm=0.45, max_chart_dim=2800, seed=42,
    )
    base_charts_1024 = cap_charts_resolution(base_charts, max_dim=1024)

    # P1: LTBC Mesh+Texture (ECCV 2014 style) on 2.5D height-field
    ltbc_dir = sc_out / "arms" / "ltbc_mesh_tex"
    if not (ltbc_dir / "stats.json").is_file():
        ev_list = [
            {"index": int(vw["index"]), "w": int(vw["w"]), "h": int(vw["h"]),
             "fx": float(vw["fx"]), "fy": float(vw["fy"]), "cx": float(vw["cx"]), "cy": float(vw["cy"]),
             "w2c_cv": vw["shared_aligned"]["w2c_cv"]}
            for vw in eval_data["views"]
        ]
        build_and_eval_ltbc_mesh_texture(pts=pts, stills=stills, eval_views=ev_list, out_dir=ltbc_dir, patch_px=24)
    ltbc_stats = json.loads((ltbc_dir / "stats.json").read_text(encoding="utf-8"))

    # Bake + disk-round-trip helper for all MultiChart-based P1 & P2 arms
    def _build_mc_arm(code: str, charts_src, bake_mode: str, patch_px: int = 24) -> tuple[list, dict[str, Any]]:
        adir = sc_out / "atlases" / code
        s_p = adir / "build_stats.json"
        if not (adir / "charts_meta.json").is_file():
            t0 = time.time()
            baked, b_info = bake_multichart_p2(charts_src, stills, bake_mode, patch_px=patch_px, max_views_per_chart=12)
            d_info = save_multichart_atlas(baked, adir, jpeg_quality=95)
            meta = {
                "atlas_mib": round(d_info["disk_mib"], 4),
                "atlas_sec": round(time.time() - t0, 2),
                "num_charts": d_info["num_charts"],
                "bake": b_info,
            }
            s_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            del baked
        else:
            meta = json.loads(s_p.read_text(encoding="utf-8"))
        return load_multichart_atlas(adir), meta

    def _render_combo(charts_loaded, z_mode: str, margin_m: float) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
        imgs, masks, occs = [], [], []
        for i, vw in enumerate(eval_data["views"]):
            w, h = int(vw["w"]), int(vw["h"])
            intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
            w2c = np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)
            rgb, _, hit, occ = render_multichart_view(
                charts_loaded, w2c, intr, w, h,
                background_rgb=bg_rgb[i], background_depth=bg_depth[i], background_alpha=bg_alpha[i],
                joint_depth_margin_m=margin_m, joint_z_mode=z_mode, return_occluded_mask=True,
            )
            imgs.append(rgb)
            masks.append(hit)
            tot = int((hit | occ).sum())
            occs.append(100.0 * int(occ.sum()) / max(1, tot) if tot > 0 else 0.0)
        return imgs, masks, occs

    arms: list[dict[str, Any]] = []

    def _save_arm(code: str, label: str, imgs: list[np.ndarray], masks: list[np.ndarray],
                  atlas_mib: float, a_bg_mib: float, atlas_sec: float, a_bg_sec: float,
                  occ_pcts: list[float], extra: dict[str, Any] | None = None) -> None:
        ad = sc_out / "arms" / code
        ad.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            Image.fromarray(im).save(ad / f"shared_aligned_{i}.png")
        arms.append({
            "code": code, "label": label, "imgs": imgs, "masks": masks,
            "atlas_mib": atlas_mib, "bg_mib": a_bg_mib, "total_est_mib": atlas_mib + a_bg_mib,
            "atlas_sec": atlas_sec, "bg_sec": a_bg_sec, "e2e_sec": atlas_sec + a_bg_sec,
            "occ_pcts": occ_pcts, "extra": extra or {},
        })

    # P1.1: LTBC Mesh+Texture 2.5D
    _save_arm(
        "ltbc_mesh_tex", "P1: LTBC Mesh+Tex (ECCV14)",
        [np.asarray(Image.open(ltbc_dir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(n_views)],
        [np.load(ltbc_dir / f"shared_aligned_{i}_mask.npy") for i in range(n_views)],
        float(ltbc_stats["MiB"]), 0.0, float(ltbc_stats["train_sec"]), 0.0, [0.0] * n_views, ltbc_stats.get("mrf"),
    )

    # P1.2 & P1.3: Hybrid Mesh-Gaussian (IJCAI 2025 style, 1024 cap)
    for code, lbl, bmode in (
        ("hybrid_mesh_gs_avg", "P1: Hybrid-MG 1024 Avg", "hybrid_avg"),
        ("hybrid_mesh_gs_ltbc", "P1: Hybrid-MG 1024 LTBC", "hybrid_ltbc"),
    ):
        print(f"[bake] {scene}/{code} ...", flush=True)
        ch_l, meta = _build_mc_arm(code, base_charts_1024, bmode, patch_px=24)
        im, mk, occ = _render_combo(ch_l, "coherent", 0.020)
        _save_arm(code, lbl, im, mk, meta["atlas_mib"], bg_mib, meta["atlas_sec"], bg_sec, occ, meta.get("bake"))

    # P2.0: jointZ-raw vs jointZ-v2 coherent comparison on top1
    print(f"[bake] {scene}/mc_top1 ...", flush=True)
    ch_top1, meta_top1 = _build_mc_arm("mc_top1", base_charts, "top1")
    im_raw, mk_raw, occ_raw = _render_combo(ch_top1, "raw", 0.015)
    _save_arm("mc_top1_jointz_raw", "P2: MC Top1 (jointZ-raw)", im_raw, mk_raw, meta_top1["atlas_mib"], bg_mib, meta_top1["atlas_sec"], bg_sec, occ_raw)
    im_coh, mk_coh, occ_coh = _render_combo(ch_top1, "coherent", 0.020)
    _save_arm("mc_top1_jointz_v2", "P2: MC Top1 (jointZ-v2)", im_coh, mk_coh, meta_top1["atlas_mib"], bg_mib, meta_top1["atlas_sec"], bg_sec, occ_coh)

    # P2.1..P2.5: Seam & registration ablation matrix on jointZ-v2
    for code, lbl, bmode in (
        ("mc_top4", "P2: MC Top4 (jointZ-v2)", "top4"),
        ("mc_potts_mrf", "P2: MC Potts-MRF", "potts_mrf"),
        ("mc_grad_graphcut", "P2: MC Grad-GC", "grad_graphcut"),
        ("mc_local_reg_graphcut", "P2: MC LocReg+Grad-GC", "local_reg_graphcut"),
        ("mc_local_reg_poisson", "P2: MC LocReg+Poisson", "local_reg_poisson"),
    ):
        print(f"[bake] {scene}/{code} ...", flush=True)
        ch_l, meta = _build_mc_arm(code, base_charts, bmode, patch_px=24)
        im, mk, occ = _render_combo(ch_l, "coherent", 0.020)
        _save_arm(code, lbl, im, mk, meta["atlas_mib"], bg_mib, meta["atlas_sec"], bg_sec, occ, meta.get("bake"))

    # Dual-OCR + extended word accuracy + extra chars + QR + PSNR error decomp
    all_eval = [{
        "code": "GT", "label": "GT 原图", "imgs": gt_imgs, "masks": [None] * n_views,
        "atlas_mib": None, "bg_mib": None, "total_est_mib": None,
        "atlas_sec": None, "bg_sec": None, "e2e_sec": None, "occ_pcts": [0.0] * n_views,
    }] + arms

    with tempfile.TemporaryDirectory() as td:
        paths, kmap = [], {}
        for a in all_eval:
            for i, arr in enumerate(a["imgs"]):
                im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"{a['code']}_{i}.png"
                im.save(p)
                paths.append(str(p))
                kmap[str(p)] = (a["code"], i)
        vis_res = run_vision_ocr_batch(paths, ocr_bin)
        rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

    gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
    gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
    gt_qr = _decode_s2_qr_payloads(gt_imgs, roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[] for _ in range(n_views)]
    gt_qr_targets = [x[0] for x in gt_qr if x]

    rows: list[dict[str, Any]] = []
    for a in all_eval:
        code = a["code"]
        qr_res = _decode_s2_qr_payloads(a["imgs"], roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[] for _ in range(n_views)]
        qr_hits = sum(1 for x in qr_res if x and (not gt_qr_targets or x[0] == gt_qr_targets[0]))
        views_rgb, views_dec, views_vis, views_rap, fcovs, rcovs = [], [], [], [], [], []
        v_tok, r_tok, v_ext, r_ext = [], [], [], []
        for i in range(n_views):
            sp = next(k for k, v in kmap.items() if v == (code, i))
            vt, rt = vis_res[sp]["text"], rap_res[sp]["text"]
            views_vis.append(score_ocr_extended(vt, gt_text, gt_vis_n[i] or None))
            views_rap.append(score_ocr_extended(rt, gt_text, gt_rap_n[i] or None))
            va, ve = _exact_token_acc(vt, gt_text)
            ra, re_c = _exact_token_acc(rt, gt_text)
            v_tok.append(va); v_ext.append(ve)
            r_tok.append(ra); r_ext.append(re_c)
            if code != "GT":
                views_rgb.append(eval_rgb_metrics(a["imgs"][i], gt_imgs[i], roi))
                views_dec.append(decompose_psnr_errors(a["imgs"][i], gt_imgs[i], roi, a["masks"][i], max_shift=4))
            else:
                views_rgb.append({"full_psnr": None, "full_ssim": 1.0, "roi_psnr": None, "roi_ssim": 1.0})
                views_dec.append({"roi_shift_gain_db": 0.0, "chart_psnr": None, "bg_psnr": None})
            mk = a["masks"][i]
            fcovs.append(float(mk.mean()) if mk is not None else 0.0)
            rcovs.append(float(mk[ry0:ry1, rx0:rx1].mean()) if mk is not None else 0.0)

        def _m(lst, key):
            vals = [x[key] for x in lst if isinstance(x.get(key), (int, float))]
            return float(median(vals)) if vals else None

        vh_tot = views_vis[0]["total_target_phrases"]
        rows.append({
            "code": code, "label": a["label"],
            "atlas_mib": round(a["atlas_mib"], 2) if a["atlas_mib"] is not None else None,
            "bg_mib": round(a["bg_mib"], 2) if a["bg_mib"] is not None else None,
            "total_est_mib": round(a["total_est_mib"], 2) if a["total_est_mib"] is not None else None,
            "atlas_sec": round(a["atlas_sec"], 1) if a["atlas_sec"] is not None else None,
            "bg_sec": round(a["bg_sec"], 1) if a["bg_sec"] is not None else None,
            "e2e_sec": round(a["e2e_sec"], 1) if a["e2e_sec"] is not None else None,
            "psnr": _m(views_rgb, "full_psnr"),
            "ssim": _m(views_rgb, "full_ssim"),
            "roi_psnr": _m(views_rgb, "roi_psnr"),
            "roi_shift_gain_db": _m(views_dec, "roi_shift_gain_db"),
            "chart_psnr": _m(views_dec, "chart_psnr"),
            "bg_psnr": _m(views_dec, "bg_psnr"),
            "vis_ocr_pct": _m(views_vis, "legacy_ocr_pct"),
            "vis_tok_pct": float(median(v_tok)),
            "vis_hits": f"{int(median(x['exact_phrases_matched'] for x in views_vis))}/{vh_tot}",
            "vis_extra": int(median(v_ext)),
            "rap_ocr_pct": _m(views_rap, "legacy_ocr_pct"),
            "rap_zh_pct": _m(views_rap, "zh_char_recall_pct"),
            "rap_tok_pct": float(median(r_tok)),
            "rap_hits": f"{int(median(x['exact_phrases_matched'] for x in views_rap))}/{vh_tot}",
            "rap_extra": int(median(r_ext)),
            "qr_ok": f"{qr_hits}/3" if scene == "S2_tea_table" else "—",
            "qr_payloads": qr_res if scene == "S2_tea_table" else [],
            "full_cov": float(median(fcovs)),
            "roi_cov": float(median(rcovs)),
            "occ_bg_pct": float(median(a["occ_pcts"])),
        })

    # Write CSV / JSON / MD
    csv_keys = [k for k in rows[0].keys() if k != "qr_payloads"]
    with (out_root / f"p1_p2_{scene}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (out_root / f"p1_p2_{scene}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
    md = [
        f"# {scene} P1 强竞品与 P2 消缝/配准矩阵（统一 `cheap_3dgs` 背景 + `jointZ-v2`）",
        "",
        "|方法|Atlas MiB|总MiB|Atlas s|PSNR|SSIM|rPSNR|Shift|ChartP|BgP|VisOCR%|VisW%|VisHit|RapOCR%|RapZh%|RapW%|RapHit|QR|ROICov|OccBg%|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"|`{r['label']}`|{fmt(r['atlas_mib'])}|{fmt(r['total_est_mib'])}|{fmt(r['atlas_sec'], 1)}|"
            f"{fmt(r['psnr'])}|{fmt(r['ssim'], 4)}|{fmt(r['roi_psnr'])}|+{fmt(r['roi_shift_gain_db'])}|"
            f"{fmt(r['chart_psnr'])}|{fmt(r['bg_psnr'])}|"
            f"**{fmt(r['vis_ocr_pct'], 1)}%**|{fmt(r['vis_tok_pct'], 1)}%|{r['vis_hits']}|"
            f"**{fmt(r['rap_ocr_pct'], 1)}%**|**{fmt(r['rap_zh_pct'], 1)}%**|{fmt(r['rap_tok_pct'], 1)}%|{r['rap_hits']}|"
            f"{r['qr_ok']}|{fmt(r['roi_cov'], 3)}|{fmt(r['occ_bg_pct'], 2)}%|"
        )
    if scene == "S2_tea_table":
        md.append("")
        md.append(f"> `S2` GT QR 参考解码：{sum(1 for x in gt_qr if x)}/3 视角")
    md_text = "\n".join(md) + "\n"
    (out_root / f"p1_p2_{scene}.md").write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)

    # Safe ROI-cropped visual grid comparing key P1 & P2 arms
    def _prep(arr: np.ndarray) -> np.ndarray:
        c = arr[ry0:ry1, rx0:rx1]
        return np.asarray(Image.fromarray(c).rotate(rot_ccw, expand=True)) if rot_ccw else c

    pick = [
        "ltbc_mesh_tex", "hybrid_mesh_gs_avg", "hybrid_mesh_gs_ltbc",
        "mc_top1_jointz_v2", "mc_grad_graphcut", "mc_local_reg_graphcut", "mc_local_reg_poisson",
    ]
    by_c = {r["code"]: r for r in rows}
    cols = [{
        "header": "GT 原图", "subheader": f"V:{by_c['GT']['vis_ocr_pct']:.0f}% R:{by_c['GT']['rap_ocr_pct']:.0f}%",
        "accent": (88, 200, 120), "images": [_prep(x) for x in gt_imgs], "captions": ["v0", "v1", "v2"],
    }]
    for pc in pick:
        a = next(x for x in arms if x["code"] == pc)
        r = by_c[pc]
        cols.append({
            "header": r["label"].replace("P1: ", "").replace("P2: ", "")[:20],
            "subheader": f"{r['total_est_mib']:.1f}M | V:{r['vis_ocr_pct']:.0f}% R:{r['rap_ocr_pct']:.0f}%",
            "accent": (90, 155, 255) if pc.startswith("mc_") else (235, 165, 75),
            "images": [_prep(x) for x in a["imgs"]],
            "captions": [f"v{i} | occ {a['occ_pcts'][i]:.1f}%" for i in range(n_views)],
        })
    rh, rw = cols[0]["images"][0].shape[:2]
    build_labeled_roi_grid(
        out_png=out_root / f"fig_p1_p2_{scene}.png",
        title=f"{scene} · P1 强竞品与 P2 消缝/配准矩阵（jointZ-v2）",
        subtitle="严格 ROI 裁剪，零锐化/零增强；对比 ECCV14/IJCAI25 受控基线 vs Top1/Grad-GC/LocReg+GC/Poisson",
        row_labels=[f"v{i}" for i in range(n_views)],
        columns=cols,
        roi=[0, 0, rw, rh],
        col_width=340,
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["nolidar", "matrix", "all"], default="all")
    ap.add_argument("--scene", action="append", choices=SCENES)
    ap.add_argument("--data-repo", type=Path, default=Path("/Users/chenfeifei/Projects/iRoom-data"))
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/p1_p2_20261230")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    args = ap.parse_args(argv)

    scenes = args.scene or SCENES
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ocr_py = args.ocr_python.absolute()

    if args.task in ("nolidar", "all"):
        train_v2_nolidar_suite(out_root, ocr_py, scenes)
    if args.task in ("matrix", "all"):
        parts = []
        for sc in scenes:
            run_p1_p2_scene(scene=sc, data_repo=args.data_repo.resolve(), out_root=out_root, ocr_python=ocr_py)
            parts.append((out_root / f"p1_p2_{sc}.md").read_text(encoding="utf-8"))
        (out_root / "P1_P2_MATRIX_REPORT.md").write_text("\n---\n\n".join(parts), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
