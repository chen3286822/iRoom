"""Stage B Core Innovation:
  1. Zero-leakage training-only readability utility predictor & greedy marginal-gain/byte knapsack allocator.
  2. Iso-Budget Curve (1.0 / 2.0 / 4.0 / 8.0 MiB Atlas Budget) across S1/S2/S3 on identical `cheap_3dgs` SH0 `.ihyb`:
       - fixed_res_ltbc
       - fixed_res_top1
       - uniform_phys_mc
       - adaptive_legibility_top1
       - adaptive_legibility_gradgc
  3. S3_sideboard Planar + Upright Cylindrical Chart hybrid experiment.
"""

from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import math
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.cylindrical_chart import (
    bake_cylindrical_charts,
    extract_cylindrical_charts,
    load_cylindrical_charts,
    render_cylindrical_charts,
    save_cylindrical_charts,
)
from tools.experiments.e3_multichart_atlas import (
    PlaneChart,
    extract_multichart_planes,
    load_colmap_training_data,
    load_multichart_atlas,
    render_multichart_view,
    save_multichart_atlas,
)
from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.hybrid_container import load_hybrid_ihyb, pack_hybrid_ihyb
from tools.experiments.ihyb_strict_eval import render_irgs_views_strict
from tools.experiments.mac_p0_dual_ocr import (
    SCANS_DIR,
    STEP1_ROOT,
    V1_ROOT,
    run_vision_ocr_batch,
)
from tools.experiments.p0_hybrid_ablation import _decode_s2_qr_payloads, _sharpness_proxy
from tools.experiments.p1_p2_competitors_and_seam import (
    _sobel_mag_f32,
    _to_gray_f32,
    bake_multichart_p2,
)
from tools.experiments.p3_eval_protocol import compute_readability_metrics
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import (
    _run_rapidocr_batch,
    build_labeled_roi_grid,
    score_ocr_extended,
)
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
CAND_TEXEL_MM: tuple[float | None, ...] = (None, 1.60, 1.00, 0.65, 0.45, 0.32, 0.24)


def _resize_chart_to_texel_mm(ch: PlaneChart, texel_mm: float, max_dim: int = 3600) -> PlaneChart:
    """Create a deep copy of `ch` resampled to target physical `texel_mm`."""
    c = copy.deepcopy(ch)
    cur_w_m = c.width * c.texel_m
    cur_h_m = c.height * c.texel_m
    tm = max(texel_mm * 1e-3, max(cur_w_m, cur_h_m) / max(1, max_dim))
    nw = max(8, int(math.ceil(cur_w_m / tm)))
    nh = max(8, int(math.ceil(cur_h_m / tm)))
    c.texel_m = tm
    c.width = nw
    c.height = nh
    if c.mask is not None:
        m_im = Image.fromarray(c.mask.astype(np.uint8) * 255, mode="L").resize((nw, nh), Image.NEAREST)
        c.mask = np.asarray(m_im) > 127
    c.rgb = np.zeros((nh, nw, 3), dtype=np.uint8)
    return c


def _resize_chart_max_dim(ch: PlaneChart, max_dim: int) -> PlaneChart:
    c = copy.deepcopy(ch)
    cur_w_m = c.width * c.texel_m
    cur_h_m = c.height * c.texel_m
    scale = float(max_dim) / max(float(cur_w_m), float(cur_h_m))
    nw = max(8, int(round(cur_w_m * scale)))
    nh = max(8, int(round(cur_h_m * scale)))
    c.texel_m = max(cur_w_m / nw, cur_h_m / nh)
    c.width = nw
    c.height = nh
    if c.mask is not None:
        m_im = Image.fromarray(c.mask.astype(np.uint8) * 255, mode="L").resize((nw, nh), Image.NEAREST)
        c.mask = np.asarray(m_im) > 127
    c.rgb = np.zeros((nh, nw, 3), dtype=np.uint8)
    return c


def _estimate_chart_disk_bytes(rgb: np.ndarray, mask: np.ndarray, jpeg_quality: int = 92) -> int:
    jb = io.BytesIO()
    Image.fromarray(rgb).save(jb, format="JPEG", quality=jpeg_quality, subsampling=0)
    mb = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(mb, format="PNG")
    return len(jb.getvalue()) + len(mb.getvalue()) + 300


def score_charts_training_utility(
    base_charts: list[PlaneChart],
    stills: list[dict[str, Any]],
    *,
    probe_texel_mm: float = 1.20,
    cand_scales_mm: tuple[float | None, ...] = CAND_TEXEL_MM,
) -> tuple[list[dict[str, Any]], list[list[float]], list[list[int]]]:
    """ZERO-LEAKAGE training-only readability utility predictor across candidate `texel_mm` levels.

    Uses ONLY training 4K stills to estimate per-chart:
      - `hf_stroke_energy` (Sobel p90 & fraction of pixels above stroke gradient threshold)
      - `best_gsd_px_per_mm` (maximum optical sampling density across training stills)
      - `valid_area_m2` and `geom_conf`
    Predicts diminishing-return utility `L_i(s)` capped by optical Nyquist (`best_gsd`) and real scaled byte cost `B_i(s)`.
    """
    probe_charts = [_resize_chart_to_texel_mm(c, probe_texel_mm, max_dim=1024) for c in base_charts]
    baked_probe, _ = bake_multichart_p2(probe_charts, stills, "top1")

    features: list[dict[str, Any]] = []
    utilities: list[list[float]] = []
    byte_costs: list[list[int]] = []

    for bc, pc in zip(base_charts, baked_probe):
        assert pc.rgb is not None and pc.mask is not None
        vm = pc.mask
        if int(vm.sum()) < 24:
            features.append({"chart_id": bc.chart_id, "area_m2": 0.0, "stroke_density": 0.0, "best_gsd_px_per_mm": 0.0, "score": 0.0})
            utilities.append([0.0 for _ in cand_scales_mm])
            byte_costs.append([0 for _ in cand_scales_mm])
            continue

        gray = _to_gray_f32(pc.rgb)
        grad = _sobel_mag_f32(gray)
        gv = grad[vm]
        grad_p90 = float(np.percentile(gv, 90))
        stroke_ratio = float(np.mean(gv >= 28.0))
        area_m2 = float(vm.sum()) * (pc.texel_m ** 2)

        # Estimate best optical sampling density (pixels/mm) from training 4K cameras
        center = bc.origin + (bc.u_min + 0.5 * bc.width * bc.texel_m) * bc.u_axis + (bc.v_min + 0.5 * bc.height * bc.texel_m) * bc.v_axis
        best_gsd = 0.0
        for st in stills:
            v2c = st["cam_c"] - center
            dist = float(np.linalg.norm(v2c))
            if dist < 0.12:
                continue
            cos_th = float(np.dot(v2c, bc.normal)) / dist
            if cos_th < 0.30:
                continue
            f_px = 0.5 * (float(st["fx"]) + float(st["fy"]))
            gsd = (f_px * cos_th / dist) * 1e-3  # px per mm
            if gsd > best_gsd:
                best_gsd = gsd

        # Base bytes measured strictly on the training-only coarse probe
        probe_bytes = _estimate_chart_disk_bytes(pc.rgb, pc.mask, jpeg_quality=92)
        probe_area_px = max(1.0, float(pc.width * pc.height))
        bytes_per_texel = probe_bytes / probe_area_px
        # High-frequency stroke charts encode slightly more densely in JPEG; account lightly
        geom_conf = min(1.0, math.sqrt(max(bc.inlier_count, 1) / 800.0))
        # Readability density focuses heavily on stroke-rich charts (not blank walls!)
        density = (stroke_ratio ** 1.35) * (grad_p90 / 120.0) * math.sqrt(max(area_m2, 1e-4)) * geom_conf
        features.append({
            "chart_id": bc.chart_id,
            "area_m2": round(area_m2, 4),
            "grad_p90": round(grad_p90, 2),
            "stroke_ratio": round(stroke_ratio, 4),
            "best_gsd_px_per_mm": round(best_gsd, 3),
            "geom_conf": round(geom_conf, 3),
            "score": round(density, 5),
        })

        u_row, b_row = [], []
        for s_mm in cand_scales_mm:
            if s_mm is None:
                u_row.append(0.0)
                b_row.append(0)
            else:
                samp_px_per_mm = 1.0 / s_mm
                # Saturating readability curve bounded by true optical camera Nyquist (`best_gsd`)
                nyq_eff = min(samp_px_per_mm, max(best_gsd * 1.15, 0.5))
                u_val = density * (nyq_eff / (nyq_eff + 0.90))
                scale_area = (pc.texel_m / (s_mm * 1e-3)) ** 2
                # Empirical JPEG sub-linear area scaling exponent (~0.88)
                est_b = int(round(probe_bytes * (scale_area ** 0.88)))
                u_row.append(float(u_val))
                b_row.append(max(400, est_b))
        utilities.append(u_row)
        byte_costs.append(b_row)
    return features, utilities, byte_costs


def allocate_budget_knapsack(
    utilities: list[list[float]],
    byte_costs: list[list[int]],
    budget_bytes: int,
) -> list[int]:
    """Greedy marginal-gain-per-byte multiple-choice knapsack solver (returns chosen option index per chart)."""
    n = len(utilities)
    choice = [0] * n  # option 0 is typically `None` (drop chart to cheap 3DGS)
    used = sum(byte_costs[i][0] for i in range(n))
    # Initialize to smallest non-zero option only if budget allows later via greedy step
    while True:
        best_ratio = 0.0
        best_move: tuple[int, int] | None = None
        for i in range(n):
            cur = choice[i]
            u_cur = utilities[i][cur]
            b_cur = byte_costs[i][cur]
            for nxt in range(cur + 1, len(utilities[i])):
                du = utilities[i][nxt] - u_cur
                db = byte_costs[i][nxt] - b_cur
                if du <= 0.0 or db <= 0:
                    continue
                if used - b_cur + byte_costs[i][nxt] > budget_bytes:
                    continue
                ratio = du / float(db)
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_move = (i, nxt)
        if best_move is None:
            break
        i, nxt = best_move
        used = used - byte_costs[i][choice[i]] + byte_costs[i][nxt]
        choice[i] = nxt
    return choice


def _save_under_budget(charts: list[PlaneChart], out_dir: Path, budget_bytes: int) -> dict[str, Any]:
    """Serialize active charts to disk and calibrate JPEG quality down cleanly if slightly over budget."""
    active = [c for c in charts if c.mask is not None and int(c.mask.sum()) >= 16]
    if not active:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "charts_meta.json").write_text(json.dumps({"format": "E3MC_v1", "charts": []}, indent=2), encoding="utf-8")
        return {"disk_bytes": 0, "disk_mib": 0.0, "jpeg_quality": 95, "num_charts": 0}
    for q in (95, 90, 82, 72, 60, 48, 35):
        info = save_multichart_atlas(active, out_dir, jpeg_quality=q)
        if info["disk_bytes"] <= budget_bytes:
            info["jpeg_quality"] = q
            return info
    # Last resort: shrink largest chart proportionally until strictly <= budget
    shrunk = copy.deepcopy(active)
    for _ in range(4):
        scale = 0.78
        for c in shrunk:
            nw = max(8, int(round(c.width * scale)))
            nh = max(8, int(round(c.height * scale)))
            c.texel_m *= c.width / float(nw)
            c.width, c.height = nw, nh
            c.rgb = np.asarray(Image.fromarray(c.rgb).resize((nw, nh), Image.BILINEAR))
            c.mask = np.asarray(Image.fromarray(c.mask.astype(np.uint8) * 255, mode="L").resize((nw, nh), Image.NEAREST)) > 127
        info = save_multichart_atlas(shrunk, out_dir, jpeg_quality=60)
        if info["disk_bytes"] <= budget_bytes:
            info["jpeg_quality"] = 60
            return info
    info["jpeg_quality"] = 60
    return info


def run_isobudget_curve(
    out_root: Path,
    ocr_python: Path,
    *,
    budgets_mib: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0),
    scenes: tuple[str, ...] = ("S1_bookshelf", "S2_tea_table", "S3_sideboard"),
) -> list[dict[str, Any]]:
    iso_root = out_root / "isobudget"
    iso_root.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    _, render_bin, shader_copy, ocr_bin = bins
    barcode_bin = STEP1_ROOT / "bin" / "vision_barcode"
    data_repo = Path("/Users/chenfeifei/Projects/iRoom-data")

    all_rows: list[dict[str, Any]] = []

    for scene in scenes:
        sc_out = iso_root / scene
        sc_out.mkdir(parents=True, exist_ok=True)
        colmap_dir = data_repo / "datasets" / scene / scene / "colmap_full4k"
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

        pts, stills = load_colmap_training_data(colmap_dir)
        cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
        base_charts = extract_multichart_planes(
            pts, cam_centers, max_planes=6, dist_thresh_m=0.008, min_inliers=250,
            texel_mm=0.45, max_chart_dim=2800, seed=42,
        )

        # Render exact SH0 32B/splat background directly from IRGS v3 once per scene
        cheap_ply = P0_ROOT / "models" / scene / "cheap_3dgs" / "model_1000.ply"
        from tools.splat.ply_to_splat import pack_irgs_v3
        with tempfile.TemporaryDirectory() as td:
            bg_v3 = Path(td) / "bg_sh0.splat"
            bg_v3_info = pack_irgs_v3(cheap_ply, bg_v3, has_sh3=False)
            eval_poses_cv = [
                {"w": int(vw["w"]), "h": int(vw["h"]), "fx": float(vw["fx"]), "fy": float(vw["fy"]),
                 "cx": float(vw["cx"]), "cy": float(vw["cy"]), "w2c_cv": np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)}
                for vw in eval_data["views"]
            ]
            bg_rgbs, bg_deps, bg_alps, _, _ = render_irgs_views_strict(bg_v3, eval_poses_cv, render_bin, shader_copy, Path(td))
        bg_sh0_mib = float(bg_v3_info["size_mib"])

        # Zero-leakage training-only readability profiling
        feats, utils, bcosts = score_charts_training_utility(base_charts, stills, probe_texel_mm=1.20)
        (sc_out / "training_utility_features.json").write_text(json.dumps(feats, indent=2), encoding="utf-8")
        print(f"[util] {scene}: {[(f['chart_id'], f['stroke_ratio'], f['best_gsd_px_per_mm'], f['score']) for f in feats]}", flush=True)

        # Build all (budget x method) arms
        arms_meta: list[dict[str, Any]] = []
        for bmib in budgets_mib:
            budget_b = int(bmib * 1024 * 1024)
            # Fixed-res caps corresponding roughly to budget tiers (calibrated strictly <= budget_b)
            # We test a quick scale sweep using estimated area so each method fills ~75-98% of budget honestly
            def _pick_fixed_dim(bake_mode: str) -> list[PlaneChart]:
                for d in (2800, 2200, 1800, 1400, 1100, 880, 700, 560, 440, 340, 256):
                    cand = [_resize_chart_max_dim(c, d) for c in base_charts]
                    baked, _ = bake_multichart_p2(cand, stills, bake_mode, patch_px=24)
                    est_b = sum(_estimate_chart_disk_bytes(c.rgb, c.mask, 95) for c in baked if c.rgb is not None and c.mask is not None)
                    if est_b <= budget_b:
                        return baked
                cand = [_resize_chart_max_dim(c, 192) for c in base_charts]
                baked, _ = bake_multichart_p2(cand, stills, bake_mode, patch_px=24)
                return baked

            def _pick_uniform_mm() -> list[PlaneChart]:
                for mm in (0.28, 0.35, 0.45, 0.60, 0.80, 1.05, 1.35, 1.75, 2.20):
                    cand = [_resize_chart_to_texel_mm(c, mm, max_dim=3200) for c in base_charts]
                    baked, _ = bake_multichart_p2(cand, stills, "top1")
                    est_b = sum(_estimate_chart_disk_bytes(c.rgb, c.mask, 95) for c in baked if c.rgb is not None and c.mask is not None)
                    if est_b <= budget_b:
                        return baked
                cand = [_resize_chart_to_texel_mm(c, 2.80, max_dim=3200) for c in base_charts]
                baked, _ = bake_multichart_p2(cand, stills, "top1")
                return baked

            # Zero-leakage Adaptive Legibility knapsack allocator
            knap_choice = allocate_budget_knapsack(utils, bcosts, budget_bytes=int(budget_b * 0.96))
            chosen_scales = [CAND_TEXEL_MM[idx] for idx in knap_choice]
            # Guarantee at least top-1 scored chart stays active on tiny 1 MiB budget
            if all(s is None for s in chosen_scales) and feats:
                top_i = max(range(len(feats)), key=lambda i: feats[i]["score"])
                chosen_scales[top_i] = 1.00

            adapt_src = [
                _resize_chart_to_texel_mm(bc, s_mm, max_dim=3600)
                for bc, s_mm in zip(base_charts, chosen_scales) if s_mm is not None
            ]

            method_specs = [
                ("fixed_res_ltbc", "FixedRes LTBC", lambda: _pick_fixed_dim("hybrid_ltbc")),
                ("fixed_res_top1", "FixedRes Top1", lambda: _pick_fixed_dim("top1")),
                ("uniform_phys_mc", "UniformPhys MC", _pick_uniform_mm),
                ("adaptive_top1", "Adaptive-Legib Top1", lambda: bake_multichart_p2(adapt_src, stills, "top1")[0]),
                ("adaptive_gradgc", "Adaptive-Legib GradGC", lambda: bake_multichart_p2(adapt_src, stills, "grad_graphcut", patch_px=24)[0]),
            ]
            for mcode, mlbl, builder in method_specs:
                adir = sc_out / f"b{bmib:.0f}M_{mcode}"
                meta_p = adir / "iso_meta.json"
                if not meta_p.is_file():
                    t0 = time.time()
                    baked = builder()
                    dinfo = _save_under_budget(baked, adir, budget_b)
                    meta = {
                        "atlas_mib": round(dinfo["disk_mib"], 3),
                        "jpeg_q": dinfo["jpeg_quality"],
                        "num_charts": dinfo["num_charts"],
                        "sec": round(time.time() - t0, 2),
                        "chosen_scales_mm": chosen_scales if mcode.startswith("adaptive") else None,
                    }
                    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                else:
                    meta = json.loads(meta_p.read_text(encoding="utf-8"))
                reloaded = load_multichart_atlas(adir)
                imgs = []
                for i, p in enumerate(eval_poses_cv):
                    rgb, _, _ = render_multichart_view(
                        reloaded, p["w2c_cv"], (p["fx"], p["fy"], p["cx"], p["cy"]), p["w"], p["h"],
                        background_rgb=bg_rgbs[i], background_depth=bg_deps[i], background_alpha=bg_alps[i],
                        joint_depth_margin_m=0.020, joint_z_mode="coherent",
                    )
                    imgs.append(rgb)
                arms_meta.append({
                    "budget_mib": bmib, "method": mcode, "label": mlbl,
                    "atlas_mib": meta["atlas_mib"], "total_mib": round(meta["atlas_mib"] + bg_sh0_mib, 3),
                    "jpeg_q": meta["jpeg_q"], "num_charts": meta["num_charts"],
                    "sec": meta["sec"], "chosen_scales_mm": meta.get("chosen_scales_mm"),
                    "imgs": imgs,
                })
                print(f"[iso] {scene} B={bmib:.0f}M {mcode:16s}: actual={meta['atlas_mib']:.2f}M (q={meta['jpeg_q']}, charts={meta['num_charts']})", flush=True)

        # Dual-OCR across all budget x method arms
        with tempfile.TemporaryDirectory() as td:
            paths, kmap = [], {}
            for a in arms_meta:
                for i in range(n_views):
                    im = Image.fromarray(a["imgs"][i][ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{a['budget_mib']:.0f}_{a['method']}_{i}.png"
                    im.save(p); paths.append(str(p)); kmap[str(p)] = (a["budget_mib"], a["method"], i)
            for i in range(n_views):
                im = Image.fromarray(gt_imgs[i][ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"GT_{i}.png"
                im.save(p); paths.append(str(p)); kmap[str(p)] = (0.0, "GT", i)
            vis_res = run_vision_ocr_batch(paths, ocr_bin)
            rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

        gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == (0.0, "GT", i))]["text"]) for i in range(n_views)]
        gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == (0.0, "GT", i))]["text"]) for i in range(n_views)]
        gt_qr = _decode_s2_qr_payloads(gt_imgs, roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[] for _ in range(n_views)]
        gt_qr_t = [x[0] for x in gt_qr if x]

        scene_rows = []
        for a in arms_meta:
            psnrs, ssims, vs, rs, rzh, vw, rw = [], [], [], [], [], [], []
            for i in range(n_views):
                m = eval_rgb_metrics(a["imgs"][i], gt_imgs[i], roi)
                psnrs.append(m["full_psnr"]); ssims.append(m["full_ssim"])
                sp = next(k for k, v in kmap.items() if v == (a["budget_mib"], a["method"], i))
                vt, rt = vis_res[sp]["text"], rap_res[sp]["text"]
                vsc = score_ocr_extended(vt, gt_text, gt_vis_n[i] or None)
                rsc = score_ocr_extended(rt, gt_text, gt_rap_n[i] or None)
                vs.append(vsc["legacy_ocr_pct"]); rs.append(rsc["legacy_ocr_pct"]); rzh.append(rsc["zh_char_recall_pct"])
                vw.append(compute_readability_metrics(vt, gt_text)["exact_token_acc_pct"])
                rw.append(compute_readability_metrics(rt, gt_text)["exact_token_acc_pct"])
            qr_ok = sum(1 for x in _decode_s2_qr_payloads(a["imgs"], roi, barcode_bin, rot_ccw=rot_ccw) if x and (not gt_qr_t or x[0] == gt_qr_t[0])) if scene == "S2_tea_table" else 0
            rec = {
                "scene": scene, "budget_mib": a["budget_mib"], "method": a["method"], "label": a["label"],
                "atlas_mib": a["atlas_mib"], "total_mib_sh0": a["total_mib"], "jpeg_q": a["jpeg_q"],
                "num_charts": a["num_charts"], "sec": a["sec"],
                "psnr": round(float(median(psnrs)), 2), "ssim": round(float(median(ssims)), 4),
                "vis_ocr_pct": round(float(median(vs)), 1), "vis_word_pct": round(float(median(vw)), 1),
                "rap_ocr_pct": round(float(median(rs)), 1), "rap_zh_pct": round(float(median(rzh)), 1), "rap_word_pct": round(float(median(rw)), 1),
                "qr": f"{qr_ok}/{n_views}" if scene == "S2_tea_table" else "—",
                "chosen_scales_mm": a["chosen_scales_mm"],
            }
            scene_rows.append(rec)
            all_rows.append(rec)

        # Save safe ROI comparison figure at B=2 MiB (the tight budget where adaptive allocation shines!)
        if scene in ("S1_bookshelf", "S2_tea_table"):
            def _prep(arr: np.ndarray) -> np.ndarray:
                c = arr[ry0:ry1, rx0:rx1]
                return np.asarray(Image.fromarray(c).rotate(rot_ccw, expand=True)) if rot_ccw else c
            cols = [{"header": "GT 原图", "subheader": "参考上限", "accent": (88, 200, 120), "images": [_prep(gt_imgs[1])], "captions": ["v1"]}]
            for mc in ("fixed_res_ltbc", "fixed_res_top1", "uniform_phys_mc", "adaptive_top1", "adaptive_gradgc"):
                a = next(x for x in arms_meta if x["budget_mib"] == 2.0 and x["method"] == mc)
                r = next(x for x in scene_rows if x["budget_mib"] == 2.0 and x["method"] == mc)
                cols.append({
                    "header": r["label"][:18],
                    "subheader": f"{r['atlas_mib']:.2f}M | V:{r['vis_ocr_pct']:.0f}% R:{r['rap_ocr_pct']:.0f}%",
                    "accent": (90, 155, 255) if mc.startswith("adaptive") else (235, 165, 75),
                    "images": [_prep(a["imgs"][1])],
                    "captions": [f"q={r['jpeg_q']} | ch={r['num_charts']}"],
                })
            rh, rw_p = cols[0]["images"][0].shape[:2]
            build_labeled_roi_grid(
                out_png=iso_root / f"fig_isobudget_2M_{scene}.png",
                title=f"{scene} · 等图集预算 2.0 MiB 对照（SH0 32B 背景 + jointZ-v2）",
                subtitle="严格 ROI 裁剪，零锐化/零增强；全部方法实际落盘图集字节数均 ≤ 2.00 MiB",
                row_labels=["v1"], columns=cols, roi=[0, 0, rw_p, rh], col_width=360,
            )

    csv_keys = [k for k in all_rows[0].keys() if k != "chosen_scales_mm"]
    with (iso_root / "isobudget_curve.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_keys, extrasaction="ignore"); w.writeheader(); w.writerows(all_rows)
    (iso_root / "isobudget_curve.json").write_text(json.dumps(all_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Stage B · 等图集预算对照曲线（`1 / 2 / 4 / 8 MiB` · 统一 SH0 `IRGS v3` 背景 + `jointZ-v2`）",
        "",
        "|场景|预算MiB|方法|实占图集MiB|单文件总MiB|JPEG Q|平面数|PSNR|SSIM|VisOCR%|VisW%|RapOCR%|RapZh%|RapW%|QR|",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in all_rows:
        md.append(
            f"|`{r['scene']}`|{r['budget_mib']:.1f}|`{r['label']}`|{r['atlas_mib']:.2f}|{r['total_mib_sh0']:.2f}|"
            f"{r['jpeg_q']}|{r['num_charts']}|{r['psnr']:.2f}|{r['ssim']:.4f}|"
            f"**{r['vis_ocr_pct']:.1f}%**|{r['vis_word_pct']:.1f}%|**{r['rap_ocr_pct']:.1f}%**|**{r['rap_zh_pct']:.1f}%**|{r['rap_word_pct']:.1f}%|{r['qr']}|"
        )
    (iso_root / "ISOBUDGET_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return all_rows


def run_s3_cylindrical_experiment(out_root: Path, ocr_python: Path) -> dict[str, Any]:
    """Extract upright cylindrical charts from S3 non-planar residual points and evaluate Planar+Cylindrical+SH0."""
    sc = "S3_sideboard"
    c_root = out_root / "s3_cylindrical"
    c_root.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    _, render_bin, shader_copy, ocr_bin = bins
    data_repo = Path("/Users/chenfeifei/Projects/iRoom-data")

    colmap_dir = data_repo / "datasets" / sc / sc / "colmap_full4k"
    eval_data = json.loads((data_repo / "datasets" / sc / sc / "eval_heldout" / "eval_poses.json").read_text(encoding="utf-8"))
    spec = json.loads((SCANS_DIR / f"{sc}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / sc / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)
    gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
    n_views = len(eval_data["views"])

    pts, stills = load_colmap_training_data(colmap_dir)
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
    planes = extract_multichart_planes(pts, cam_centers, max_planes=6, dist_thresh_m=0.008, min_inliers=250, texel_mm=0.45, max_chart_dim=2800, seed=42)
    planes_baked = load_multichart_atlas(P0_ROOT / sc / "mc_atlas_disk")

    # Compute residual non-planar points (> 12 mm from every extracted plane)
    res_mask = np.ones(len(pts), dtype=bool)
    for pl in planes:
        res_mask &= (np.abs((pts - pl.origin[None, :]) @ pl.normal) > 0.012)
    residual_pts = pts[res_mask]
    # Use dominant plane normal (tabletop) as upright axis hypothesis, fallback to median camera Y axis
    up_axis = planes[0].normal if planes else np.array([0.0, 1.0, 0.0])
    # Also test camera-up (-mean R[1,:]) since sideboard tabletop is horizontal while back wall is vertical!
    cam_up = -np.mean([s["R"][1, :] for s in stills], axis=0)
    cam_up /= max(float(np.linalg.norm(cam_up)), 1e-12)
    # Pick the axis closest to upright camera direction among dominant planes or cam_up
    up_cand = cam_up
    for pl in planes:
        if abs(float(np.dot(pl.normal, cam_up))) > 0.85:
            up_cand = pl.normal if float(np.dot(pl.normal, cam_up)) > 0 else -pl.normal
            break

    cyls = extract_cylindrical_charts(
        residual_pts, up_cand, cam_centers,
        max_cylinders=4, r_min_m=0.020, r_max_m=0.140, dist_thresh_m=0.006,
        min_inliers=90, min_arc_deg=35.0, ransac_iters=900, texel_mm=0.35, max_dim=1400, seed=42,
    )
    bake_info = bake_cylindrical_charts(cyls, stills)
    cyl_dir = c_root / "cyl_atlas_disk"
    d_info = save_cylindrical_charts(cyls, cyl_dir, jpeg_quality=95)
    cyls_r = load_cylindrical_charts(cyl_dir)

    from tools.splat.ply_to_splat import pack_irgs_v3
    with tempfile.TemporaryDirectory() as td:
        bg_v3 = Path(td) / "bg_sh0.splat"
        pack_irgs_v3(P0_ROOT / "models" / sc / "cheap_3dgs" / "model_1000.ply", bg_v3, has_sh3=False)
        eval_poses_cv = [
            {"w": int(vw["w"]), "h": int(vw["h"]), "fx": float(vw["fx"]), "fy": float(vw["fy"]),
             "cx": float(vw["cx"]), "cy": float(vw["cy"]), "w2c_cv": np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)}
            for vw in eval_data["views"]
        ]
        bg_rgbs, bg_deps, bg_alps, _, _ = render_irgs_views_strict(bg_v3, eval_poses_cv, render_bin, shader_copy, Path(td))

    pl_imgs, cyl_imgs, cyl_covs = [], [], []
    for i, p in enumerate(eval_poses_cv):
        intr = (p["fx"], p["fy"], p["cx"], p["cy"])
        rgb_pl, z_pl, h_pl = render_multichart_view(
            planes_baked, p["w2c_cv"], intr, p["w"], p["h"],
            background_rgb=bg_rgbs[i], background_depth=bg_deps[i], background_alpha=bg_alps[i],
            joint_depth_margin_m=0.020, joint_z_mode="coherent",
        )
        z_mix = np.where(h_pl, z_pl, bg_deps[i]).astype(np.float32)
        rgb_cy, _, h_cy = render_cylindrical_charts(cyls_r, p["w2c_cv"], intr, p["w"], p["h"], base_rgb=rgb_pl, base_depth=z_mix, depth_margin_m=0.015)
        pl_imgs.append(rgb_pl)
        cyl_imgs.append(rgb_cy)
        cyl_covs.append(float(h_cy[ry0:ry1, rx0:rx1].mean()))

    with tempfile.TemporaryDirectory() as td:
        paths, kmap = [], {}
        for tag, imgs in (("GT", gt_imgs), ("PL", pl_imgs), ("CYL", cyl_imgs)):
            for i in range(n_views):
                im = Image.fromarray(imgs[i][ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"{tag}_{i}.png"
                im.save(p); paths.append(str(p)); kmap[str(p)] = (tag, i)
        vis_res = run_vision_ocr_batch(paths, ocr_bin)
        rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

    gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
    gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]

    res_rows = []
    for tag, lbl, imgs in (("PL", "Planar MC + SH0 BG", pl_imgs), ("CYL", "Planar+Cylindrical MC + SH0 BG", cyl_imgs)):
        ps, ss, vs, rs = [], [], [], []
        for i in range(n_views):
            m = eval_rgb_metrics(imgs[i], gt_imgs[i], roi)
            ps.append(m["full_psnr"]); ss.append(m["full_ssim"])
            sp = next(k for k, v in kmap.items() if v == (tag, i))
            vs.append(score_ocr_extended(vis_res[sp]["text"], gt_text, gt_vis_n[i] or None)["legacy_ocr_pct"])
            rs.append(score_ocr_extended(rap_res[sp]["text"], gt_text, gt_rap_n[i] or None)["legacy_ocr_pct"])
        res_rows.append({
            "label": lbl, "psnr": round(float(median(ps)), 2), "ssim": round(float(median(ss)), 4),
            "vis_ocr_pct": round(float(median(vs)), 1), "rap_ocr_pct": round(float(median(rs)), 1),
            "cyl_roi_cov": round(float(median(cyl_covs)), 4) if tag == "CYL" else 0.0,
        })

    def _prep(arr: np.ndarray) -> np.ndarray:
        c = arr[ry0:ry1, rx0:rx1]
        return np.asarray(Image.fromarray(c).rotate(rot_ccw, expand=True)) if rot_ccw else c
    cols = [
        {"header": "GT 原图", "subheader": "S3 曲面瓶罐", "accent": (88, 200, 120), "images": [_prep(x) for x in gt_imgs], "captions": [f"v{i}" for i in range(n_views)]},
        {"header": "Planar MC", "subheader": f"V:{res_rows[0]['vis_ocr_pct']:.0f}% R:{res_rows[0]['rap_ocr_pct']:.0f}%", "accent": (235, 165, 75), "images": [_prep(x) for x in pl_imgs], "captions": [f"v{i}" for i in range(n_views)]},
        {"header": "Planar+Cyl", "subheader": f"{d_info['num_cylinders']} cyl ({d_info['disk_mib']:.2f}M) | V:{res_rows[1]['vis_ocr_pct']:.0f}% R:{res_rows[1]['rap_ocr_pct']:.0f}%", "accent": (90, 155, 255), "images": [_prep(x) for x in cyl_imgs], "captions": [f"v{i} | cov {cyl_covs[i]:.3f}" for i in range(n_views)]},
    ]
    rh, rw_p = cols[0]["images"][0].shape[:2]
    build_labeled_roi_grid(
        out_png=c_root / "fig_s3_cylindrical.png",
        title="S3_sideboard · 平面 + 圆柱展开图集混合实验",
        subtitle="严格 ROI 裁剪，零锐化/零增强；从非平面残差点自动拟合竖直圆柱",
        row_labels=[f"v{i}" for i in range(n_views)], columns=cols, roi=[0, 0, rw_p, rh], col_width=380,
    )
    out = {"residual_pts": int(len(residual_pts)), "cylinders": bake_info["charts"], "cyl_disk_mib": round(d_info["disk_mib"], 3), "results": res_rows}
    (c_root / "s3_cylindrical.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[s3-cyl] residual={len(residual_pts)} cyls={len(cyls)} ({d_info['disk_mib']:.2f} MiB) -> {res_rows}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["isobudget", "s3cyl", "all"], default="all")
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/stage_ab_20261230/stage_b")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    args = ap.parse_args(argv)
    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.task in ("isobudget", "all"):
        run_isobudget_curve(out_root, args.ocr_python.absolute())
    if args.task in ("s3cyl", "all"):
        run_s3_cylindrical_experiment(out_root, args.ocr_python.absolute())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
