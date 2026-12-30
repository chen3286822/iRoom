"""P0 Unified-Background & Full-Cost Hybrid Ablation Matrix + Error Decomposition + Barcode/QR eval.

Strictly answers the decisive audit questions across S1_bookshelf, S2_tea_table, S3_sideboard
with 100% unified backgrounds (gn_chroma=0) and frozen E3-MultiChart v2 hyperparameters:
  - Does cheap 0-texture 3DGS + MultiChart match V2 + MultiChart?
  - What is V2's / E1's independent contribution when paired with MultiChart?
  - Does joint Gaussian-depth Z-buffer properly occlude foreground non-planar objects vs chart-only Z?
  - How does MultiChart compare against traditional 2.5D Mesh+Texture and Best-Still Homography?
  - How much of E3's PSNR drop is explained by 1-4 px translation shift vs border/bg/non-shift errors?
  - Exact full-cost accounting: atlas_mib vs bg_mib vs total_est_mib, atlas_sec vs bg_sec vs e2e_sec.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import (
    PlaneChart,
    _binary_dilate_2d,
    _binary_fill_small_holes,
    _bilinear_sample,
    _fit_plane_svd,
    _make_plane_basis,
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
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import (
    _run_rapidocr_batch,
    build_labeled_roi_grid,
    score_ocr_extended,
)
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

# Tight upright QR crop fraction in gt_roi (discovered on S2_tea_table v1: payload conf=1.0).
S2_QR_REL_BOX_PER_VIEW: dict[int, tuple[float, float, float, float]] = {
    0: (0.31, 0.56, 0.54, 0.88),
    1: (0.35, 0.65, 0.50, 0.84),
    2: (0.33, 0.60, 0.53, 0.88),
}


def _psnr_from_diff(diff: np.ndarray) -> float | None:
    if diff.size == 0:
        return None
    mse = float(np.mean(diff.astype(np.float64) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def _erode_mask_2d(mask: np.ndarray, radius: int = 3) -> np.ndarray:
    """Fast binary erosion via dilation of the complement."""
    return ~_binary_dilate_2d(~mask, radius=radius)


def decompose_psnr_errors(
    pred: np.ndarray,
    gt: np.ndarray,
    roi: list[int],
    chart_mask: np.ndarray | None = None,
    max_shift: int = 4,
) -> dict[str, Any]:
    """Decompose PSNR errors into chart/bg, interior/border, and optimal integer shift gain."""
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    p_f = pred.astype(np.float32)
    g_f = gt.astype(np.float32)
    full_psnr = _psnr_from_diff(p_f - g_f)
    p_roi = p_f[ry0:ry1, rx0:rx1]
    g_roi = g_f[ry0:ry1, rx0:rx1]
    roi_psnr = _psnr_from_diff(p_roi - g_roi)

    chart_psnr = bg_psnr = chart_int_psnr = chart_brd_psnr = None
    if chart_mask is not None:
        cm = np.asarray(chart_mask, dtype=bool)
        if np.any(cm):
            chart_psnr = _psnr_from_diff(p_f[cm] - g_f[cm])
            interior = _erode_mask_2d(cm, radius=3)
            border = cm & (~interior)
            if np.any(interior):
                chart_int_psnr = _psnr_from_diff(p_f[interior] - g_f[interior])
            if np.any(border):
                chart_brd_psnr = _psnr_from_diff(p_f[border] - g_f[border])
        if np.any(~cm):
            bg_psnr = _psnr_from_diff(p_f[~cm] - g_f[~cm])

    # Exhaustive integer shift search on common cropped overlap inside ROI
    rh, rw = g_roi.shape[:2]
    m = max(0, int(max_shift))
    base_psnr = _psnr_from_diff(p_roi[m:rh - m, m:rw - m] - g_roi[m:rh - m, m:rw - m]) if m > 0 and rh > 2 * m and rw > 2 * m else roi_psnr
    best_psnr = base_psnr if base_psnr is not None else 0.0
    best_dx = best_dy = 0
    if m > 0 and rh > 2 * m and rw > 2 * m:
        g_core = g_roi[m:rh - m, m:rw - m]
        for dy in range(-m, m + 1):
            for dx in range(-m, m + 1):
                p_crop = p_roi[m + dy:rh - m + dy, m + dx:rw - m + dx]
                sc = _psnr_from_diff(p_crop - g_core)
                if sc is not None and sc > best_psnr:
                    best_psnr = sc
                    best_dx, best_dy = dx, dy
    shift_gain = (best_psnr - base_psnr) if base_psnr is not None else 0.0

    return {
        "full_psnr": full_psnr,
        "roi_psnr": roi_psnr,
        "chart_psnr": chart_psnr,
        "bg_psnr": bg_psnr,
        "chart_interior_psnr": chart_int_psnr,
        "chart_border_psnr": chart_brd_psnr,
        "roi_shift_base_psnr": base_psnr,
        "roi_shift_opt_psnr": best_psnr,
        "roi_shift_gain_db": float(shift_gain),
        "best_dx": int(best_dx),
        "best_dy": int(best_dy),
    }


def _sharpness_proxy(arr: np.ndarray) -> float:
    step = max(1, min(arr.shape[0], arr.shape[1]) // 480)
    g = (0.299 * arr[::step, ::step, 0] + 0.587 * arr[::step, ::step, 1] + 0.114 * arr[::step, ::step, 2]).astype(np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return max(1.0, float(np.var(lap)))


def _fit_dominant_plane(pts: np.ndarray, cam_mean: np.ndarray, dist_thresh_m: float = 0.008, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    charts = extract_multichart_planes(
        pts, cam_mean[None, :],
        max_planes=1, dist_thresh_m=dist_thresh_m, min_inliers=100,
        texel_mm=1.0, max_chart_dim=512, seed=seed,
    )
    if charts:
        c = charts[0]
        return c.origin, c.u_axis, c.v_axis, c.normal
    origin, normal = _fit_plane_svd(pts)
    if float(np.dot(cam_mean - origin, normal)) < 0.0:
        normal = -normal
    u, v = _make_plane_basis(normal)
    return origin, u, v, normal


def warp_source_view_via_plane(
    src_view: dict[str, Any],
    target_w2c: np.ndarray,
    target_intr: tuple[float, float, float, float],
    target_w: int,
    target_h: int,
    origin: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a single training 4K still onto a target view via exact dominant-plane homography."""
    fx, fy, cx, cy = target_intr
    Rt = target_w2c[:3, :3]
    tt = target_w2c[:3, 3]
    cam_t = -Rt.T @ tt

    yy, xx = np.mgrid[0:target_h, 0:target_w]
    dirs_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1)
    dirs_w = dirs_cam @ Rt
    denom = dirs_w @ normal
    num = float(np.dot(origin - cam_t, normal))
    out = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    valid = np.abs(denom) > 1e-6
    z_t = np.zeros((target_h, target_w), dtype=np.float64)
    z_t[valid] = num / denom[valid]
    valid &= (z_t > 0.08) & (z_t < 15.0)
    if not np.any(valid):
        return out, valid

    vy, vx = np.nonzero(valid)
    pts_w = cam_t[None, :] + z_t[vy, vx, None] * dirs_w[vy, vx]
    Rs, ts = src_view["R"], src_view["t"]
    xc = pts_w @ Rs.T + ts[None, :]
    zc = xc[:, 2]
    in_front = zc > 0.08
    if not np.any(in_front):
        return out, np.zeros((target_h, target_w), dtype=bool)
    vy, vx, xc, zc = vy[in_front], vx[in_front], xc[in_front], zc[in_front]
    sfx, sfy, scx, scy = src_view["fx"], src_view["fy"], src_view["cx"], src_view["cy"]
    ux = sfx * (xc[:, 0] / zc) + scx
    vy_s = sfy * (xc[:, 1] / zc) + scy
    sh, sw = src_view["image"].shape[:2]
    in_img = (ux >= 0.0) & (ux <= sw - 1.0) & (vy_s >= 0.0) & (vy_s <= sh - 1.0)
    hit = np.zeros((target_h, target_w), dtype=bool)
    if np.any(in_img):
        vy, vx = vy[in_img], vx[in_img]
        samp = _bilinear_sample(src_view["image"], ux[in_img], vy_s[in_img])
        out[vy, vx] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
        hit[vy, vx] = True
    return out, hit


def run_best_still_reproj(
    *,
    scene: str,
    data_repo: Path,
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage baseline: pick the single best training 4K still per held-out pose (pose+sharpness only)."""
    t0 = time.time()
    colmap_dir = data_repo / "datasets" / scene / scene / "colmap_full4k"
    eval_poses_p = data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json"
    pts, stills = load_colmap_training_data(colmap_dir)
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
    cam_mean = cam_centers.mean(axis=0)
    origin, _, _, normal = _fit_dominant_plane(pts, cam_mean, dist_thresh_m=0.008, seed=seed)

    sharp_list = [_sharpness_proxy(s["image"]) for s in stills]
    sharp_med = float(np.median(sharp_list))
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_data = json.loads(eval_poses_p.read_text(encoding="utf-8"))
    chosen_names: list[str] = []
    chosen_bytes: dict[str, int] = {}
    covs: list[float] = []
    roi = [int(v) for v in eval_data["roi"]]
    rx0, ry0, rx1, ry1 = roi
    roi_covs: list[float] = []

    for vw in eval_data["views"]:
        idx = int(vw["index"])
        w, h = int(vw["w"]), int(vw["h"])
        intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
        w2c = np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)
        Rt, tt = w2c[:3, :3], w2c[:3, 3]
        cam_t = -Rt.T @ tt
        fwd_t = Rt[2, :]
        # Score purely from training pose proximity/orientation + training image sharpness (NO GT pixels!)
        best_j = 0
        best_score = -1e18
        for j, st in enumerate(stills):
            dist_c = float(np.linalg.norm(st["cam_c"] - cam_t))
            fwd_s = st["R"][2, :]
            cos_a = float(np.clip(np.dot(fwd_t, fwd_s), -1.0, 1.0))
            sh_w = float(np.clip(sharp_list[j] / max(sharp_med, 1e-6), 0.3, 3.0))
            sc = cos_a * 2.0 - dist_c * 3.0 + 0.15 * math.log(sh_w)
            if sc > best_score:
                best_score = sc
                best_j = j
        src = stills[best_j]
        chosen_names.append(src["name"])
        src_p = colmap_dir / "images" / src["name"]
        if src_p.is_file():
            chosen_bytes[src["name"]] = int(src_p.stat().st_size)
        rgb, hit = warp_source_view_via_plane(src, w2c, intr, w, h, origin, normal)
        Image.fromarray(rgb).save(out_dir / f"shared_aligned_{idx}.png")
        np.save(out_dir / f"shared_aligned_{idx}_mask.npy", hit)
        covs.append(float(hit.mean()))
        roi_covs.append(float(hit[ry0:ry1, rx0:rx1].mean()))

    total_bytes = sum(chosen_bytes.values())
    stats = {
        "name": "best_still_reproj",
        "label": "Best-Still Homography",
        "scene": scene,
        "MiB": round(total_bytes / (1024 * 1024), 4),
        "unique_stills_used": len(chosen_bytes),
        "chosen_stills": chosen_names,
        "train_sec": round(time.time() - t0, 2),
        "mean_full_coverage": round(float(np.mean(covs)), 4),
        "mean_roi_coverage": round(float(np.mean(roi_covs)), 4),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def _fill_height_field(hgrid: np.ndarray, valid: np.ndarray, iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Fill small holes in a 2.5D height field using local 3x3 valid medians."""
    h = hgrid.copy()
    v = valid.copy()
    gh, gw = h.shape
    for _ in range(iters):
        new_h = h.copy()
        new_v = v.copy()
        ys, xs = np.nonzero(~v)
        for y, x in zip(ys, xs):
            y0, y1 = max(0, y - 1), min(gh, y + 2)
            x0, x1 = max(0, x - 1), min(gw, x + 2)
            patch_v = v[y0:y1, x0:x1]
            if np.sum(patch_v) >= 2:
                new_h[y, x] = float(np.median(h[y0:y1, x0:x1][patch_v]))
                new_v[y, x] = True
        h, v = new_h, new_v
    return h, v


def build_and_eval_mesh_texture(
    *,
    pts: np.ndarray,
    stills: list[dict[str, Any]],
    eval_views: list[dict[str, Any]],
    out_dir: Path,
    grid_res: int = 160,
    texel_mm: float = 0.50,
    max_dim: int = 2400,
    jpeg_quality: int = 95,
    seed: int = 42,
) -> dict[str, Any]:
    """Traditional 2.5D height-field Mesh + sharpest-view UV Texture atlas (strict disk round-trip)."""
    t0 = time.time()
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
    cam_mean = cam_centers.mean(axis=0)
    origin, u_axis, v_axis, normal = _fit_dominant_plane(pts, cam_mean, dist_thresh_m=0.012, seed=seed)

    rel = pts - origin[None, :]
    us = rel @ u_axis
    vs = rel @ v_axis
    hs = rel @ normal
    u_lo, u_hi = float(np.percentile(us, 2.0)), float(np.percentile(us, 98.0))
    v_lo, v_hi = float(np.percentile(vs, 2.0)), float(np.percentile(vs, 98.0))
    span_u = max(u_hi - u_lo, 0.05)
    span_v = max(v_hi - v_lo, 0.05)
    cell_u = span_u / grid_res
    cell_v = span_v / grid_res

    iu = np.clip(((us - u_lo) / cell_u).astype(np.int32), 0, grid_res - 1)
    iv = np.clip(((vs - v_lo) / cell_v).astype(np.int32), 0, grid_res - 1)
    bins: dict[tuple[int, int], list[float]] = {}
    for y, x, hv in zip(iv, iu, hs):
        bins.setdefault((int(y), int(x)), []).append(float(hv))
    hgrid = np.zeros((grid_res, grid_res), dtype=np.float32)
    valid = np.zeros((grid_res, grid_res), dtype=bool)
    for (y, x), vals in bins.items():
        if len(vals) >= 1:
            hgrid[y, x] = float(np.median(vals))
            valid[y, x] = True
    hgrid, valid = _fill_height_field(hgrid, valid, iters=3)
    valid = _binary_fill_small_holes(valid)

    # Bake UV texture at physical resolution from sharpest training 4K view (top_k=1)
    texel_m = max(texel_mm * 1e-3, max(span_u, span_v) / max(1, max_dim))
    tw = max(16, int(math.ceil(span_u / texel_m)))
    th = max(16, int(math.ceil(span_v / texel_m)))
    tu = u_lo + (np.arange(tw, dtype=np.float64) + 0.5) * texel_m
    tv = v_lo + (np.arange(th, dtype=np.float64) + 0.5) * texel_m
    bx = np.clip(((tu - u_lo) / cell_u).astype(np.int32), 0, grid_res - 1)
    by = np.clip(((tv - v_lo) / cell_v).astype(np.int32), 0, grid_res - 1)
    h_hi = hgrid[by[:, None], bx[None, :]].astype(np.float64)
    v_hi_mask = valid[by[:, None], bx[None, :]]

    ys, xs = np.nonzero(v_hi_mask)
    world_pts = (
        origin[None, :]
        + tu[xs][:, None] * u_axis[None, :]
        + tv[ys][:, None] * v_axis[None, :]
        + h_hi[ys, xs][:, None] * normal[None, :]
    )
    sharp_w = [_sharpness_proxy(s["image"]) for s in stills]
    sh_med = float(np.median(sharp_w))
    best_sc = np.zeros(len(xs), dtype=np.float32)
    best_rgb = np.zeros((len(xs), 3), dtype=np.float32)

    for vi, vw in enumerate(stills):
        R, tvec, cam_c = vw["R"], vw["t"], vw["cam_c"]
        fx, fy, cx, cy = vw["fx"], vw["fy"], vw["cx"], vw["cy"]
        img = vw["image"]
        ih, iw = img.shape[:2]
        xc = world_pts @ R.T + tvec[None, :]
        zc = xc[:, 2]
        ok = zc > 0.12
        if not np.any(ok):
            continue
        ux = fx * (xc[:, 0] / np.maximum(zc, 1e-6)) + cx
        vy = fy * (xc[:, 1] / np.maximum(zc, 1e-6)) + cy
        ok &= (ux >= 1.0) & (ux <= iw - 2.0) & (vy >= 1.0) & (vy <= ih - 2.0)
        if not np.any(ok):
            continue
        v2c = cam_c[None, :] - world_pts
        dist = np.linalg.norm(v2c, axis=1)
        cos_th = (v2c @ normal) / np.maximum(dist, 1e-6)
        ok &= (cos_th >= 0.30)
        if not np.any(ok):
            continue
        idx = np.nonzero(ok)[0]
        sw_v = float(np.clip(sharp_w[vi] / max(sh_med, 1e-6), 0.3, 3.0))
        sc = ((cos_th[idx] / np.maximum(dist[idx], 0.1)) ** 2 * sw_v).astype(np.float32)
        better = sc > best_sc[idx]
        if not np.any(better):
            continue
        bi = idx[better]
        best_sc[bi] = sc[better]
        best_rgb[bi] = _bilinear_sample(img, ux[bi], vy[bi])

    tex_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    tex_mask = np.zeros((th, tw), dtype=bool)
    has = best_sc > 0.0
    if np.any(has):
        tex_rgb[ys[has], xs[has]] = np.clip(np.round(best_rgb[has]), 0, 255).astype(np.uint8)
        tex_mask[ys[has], xs[has]] = True

    # Real disk serialization round-trip
    disk_dir = out_dir / "mesh_disk"
    disk_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(disk_dir / "mesh.npz", hgrid=hgrid, valid=valid.astype(np.uint8))
    Image.fromarray(tex_rgb).save(disk_dir / "atlas.jpg", format="JPEG", quality=jpeg_quality, subsampling=0)
    Image.fromarray(tex_mask.astype(np.uint8) * 255, mode="L").save(disk_dir / "mask.png", format="PNG")
    meta = {
        "origin": origin.tolist(), "u_axis": u_axis.tolist(), "v_axis": v_axis.tolist(), "normal": normal.tolist(),
        "u_lo": u_lo, "v_lo": v_lo, "cell_u": cell_u, "cell_v": cell_v, "grid_res": grid_res,
        "texel_m": texel_m, "tw": tw, "th": th,
        "h_min": float(hgrid[valid].min()) if np.any(valid) else 0.0,
        "h_max": float(hgrid[valid].max()) if np.any(valid) else 0.0,
    }
    (disk_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    disk_bytes = sum((disk_dir / fn).stat().st_size for fn in ("mesh.npz", "atlas.jpg", "mask.png", "meta.json"))

    # Reload strictly from disk before rendering held-out views
    del hgrid, valid, tex_rgb, tex_mask
    md = json.loads((disk_dir / "meta.json").read_text(encoding="utf-8"))
    mz = np.load(disk_dir / "mesh.npz")
    hg = mz["hgrid"]
    vg = mz["valid"] > 0
    with Image.open(disk_dir / "atlas.jpg") as im:
        tr = np.asarray(im.convert("RGB"))
    with Image.open(disk_dir / "mask.png") as im:
        tm = np.asarray(im.convert("L")) > 127
    org = np.asarray(md["origin"], dtype=np.float64)
    ua = np.asarray(md["u_axis"], dtype=np.float64)
    va = np.asarray(md["v_axis"], dtype=np.float64)
    na = np.asarray(md["normal"], dtype=np.float64)

    # Render held-out views via vectorized multi-step height-field ray marching (with binary refine)
    out_dir.mkdir(parents=True, exist_ok=True)
    h_lo_m, h_hi_m = float(md["h_min"]) - 0.02, float(md["h_max"]) + 0.02
    covs: list[float] = []
    for vw in eval_views:
        idx = int(vw["index"])
        w, h = int(vw["w"]), int(vw["h"])
        fx, fy, cx, cy = float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"])
        w2c = np.asarray(vw["w2c_cv"], dtype=np.float64)
        Rt, tt = w2c[:3, :3], w2c[:3, 3]
        cam_c = -Rt.T @ tt
        yy, xx = np.mgrid[0:h, 0:w]
        dirs_w = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ Rt

        # Ray-height intersections spanning [h_min, h_max] (front-to-back)
        denom = dirs_w @ na
        valid_d = denom < -1e-5
        t_start = np.full((h, w), np.inf, dtype=np.float64)
        t_end = np.full((h, w), np.inf, dtype=np.float64)
        num_hi = float(np.dot(org + h_hi_m * na - cam_c, na))
        num_lo = float(np.dot(org + h_lo_m * na - cam_c, na))
        t_start[valid_d] = np.maximum(0.08, num_hi / denom[valid_d])
        t_end[valid_d] = np.maximum(0.08, num_lo / denom[valid_d])
        swap = t_start > t_end
        t_start[swap], t_end[swap] = t_end[swap], t_start[swap]

        hit = np.zeros((h, w), dtype=bool)
        hit_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        n_steps = 28
        prev_diff = np.full((h, w), np.nan, dtype=np.float32)
        prev_t = np.zeros((h, w), dtype=np.float32)
        # March from front to back
        for s in range(n_steps + 1):
            frac = s / float(n_steps)
            tc = t_start + frac * (t_end - t_start)
            active = valid_d & (~hit) & np.isfinite(tc) & (tc > 0.08)
            if not np.any(active):
                continue
            ay, ax = np.nonzero(active)
            pw = cam_c[None, :] + tc[ay, ax, None] * dirs_w[ay, ax]
            rp = pw - org[None, :]
            pu = rp @ ua
            pv = rp @ va
            ph = (rp @ na).astype(np.float32)
            gx = np.floor((pu - md["u_lo"]) / md["cell_u"]).astype(np.int32)
            gy = np.floor((pv - md["v_lo"]) / md["cell_v"]).astype(np.int32)
            in_g = (gx >= 0) & (gx < md["grid_res"]) & (gy >= 0) & (gy < md["grid_res"])
            if not np.any(in_g):
                continue
            ay, ax = ay[in_g], ax[in_g]
            pu, pv, ph = pu[in_g], pv[in_g], ph[in_g]
            gx, gy = gx[in_g], gy[in_g]
            ok_v = vg[gy, gx]
            if not np.any(ok_v):
                continue
            ay, ax = ay[ok_v], ax[ok_v]
            pu, pv, ph = pu[ok_v], pv[ok_v], ph[ok_v]
            diff = ph - hg[gy[ok_v], gx[ok_v]]
            crossed = diff <= 0.0
            if np.any(crossed):
                cy, cx_i = ay[crossed], ax[crossed]
                # Linear interpolate crossing t with previous step when available
                pd = prev_diff[cy, cx_i]
                pt = prev_t[cy, cx_i]
                ct = tc[cy, cx_i].astype(np.float32)
                cd = diff[crossed]
                has_prev = np.isfinite(pd) & (pd > 0)
                t_hit = ct.copy()
                if np.any(has_prev):
                    alpha = pd[has_prev] / np.maximum(pd[has_prev] - cd[has_prev], 1e-6)
                    t_hit[has_prev] = pt[has_prev] + alpha * (ct[has_prev] - pt[has_prev])
                p_hit = cam_c[None, :] + t_hit[:, None] * dirs_w[cy, cx_i]
                r_hit = p_hit - org[None, :]
                upx = ((r_hit @ ua) - md["u_lo"]) / md["texel_m"] - 0.5
                vpx = ((r_hit @ va) - md["v_lo"]) / md["texel_m"] - 0.5
                ix_t = np.round(upx).astype(np.int32)
                iy_t = np.round(vpx).astype(np.int32)
                in_t = (ix_t >= 0) & (ix_t < md["tw"]) & (iy_t >= 0) & (iy_t < md["th"])
                if np.any(in_t):
                    cy_t, cx_t = cy[in_t], cx_i[in_t]
                    vis_t = tm[iy_t[in_t], ix_t[in_t]]
                    if np.any(vis_t):
                        cy_v, cx_v = cy_t[vis_t], cx_t[vis_t]
                        samp = _bilinear_sample(tr, upx[in_t][vis_t], vpx[in_t][vis_t])
                        hit_rgb[cy_v, cx_v] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
                        hit[cy_v, cx_v] = True
            prev_diff[ay[~crossed], ax[~crossed]] = diff[~crossed]
            prev_t[ay[~crossed], ax[~crossed]] = tc[ay[~crossed], ax[~crossed]].astype(np.float32)

        Image.fromarray(hit_rgb).save(out_dir / f"shared_aligned_{idx}.png")
        np.save(out_dir / f"shared_aligned_{idx}_mask.npy", hit)
        covs.append(float(hit.mean()))

    stats = {
        "name": "mesh_tex_mvs",
        "label": "Mesh+Texture 2.5D (disk)",
        "MiB": round(disk_bytes / (1024 * 1024), 4),
        "disk_bytes": int(disk_bytes),
        "train_sec": round(time.time() - t0, 2),
        "atlas_size": [int(tw), int(th)],
        "texel_mm": round(float(texel_m * 1000.0), 3),
        "mean_full_coverage": round(float(np.mean(covs)), 4) if covs else 0.0,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _decode_s2_qr_payloads(
    imgs_rgb: list[np.ndarray],
    roi: list[int],
    barcode_bin: Path,
    rot_ccw: int = 270,
) -> list[list[str]]:
    rx0, ry0, rx1, ry1 = roi
    payloads: list[list[str]] = []
    with tempfile.TemporaryDirectory() as td:
        paths: list[str] = []
        for i, arr in enumerate(imgs_rgb):
            im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
            if rot_ccw:
                im = im.rotate(rot_ccw, expand=True)
            cw, ch = im.size
            bx0, by0, bx1, by1 = S2_QR_REL_BOX_PER_VIEW.get(i, (0.33, 0.60, 0.53, 0.88))
            qr_im = im.crop((int(cw * bx0), int(ch * by0), int(cw * bx1), int(ch * by1)))
            p = Path(td) / f"qr_{i}.png"
            qr_im.save(p)
            paths.append(str(p))
        res = json.loads(subprocess.run([str(barcode_bin), *paths], capture_output=True, text=True, check=True).stdout)
        by_p = {r["path"]: [b["payload"] for b in (r.get("barcodes") or [])] for r in res}
        for p in paths:
            payloads.append(by_p.get(p, []))
    return payloads


def format_p0_markdown(scene: str, rows: list[dict[str, Any]], gt_qr: list[list[str]]) -> str:
    fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
    lines = [
        f"# {scene} P0 统一背景与全成本混合消融矩阵",
        "",
        "> 全部场景统一 `gn_chroma=0` 背景与冻结 `E3-MultiChart v2 Top1` 超参；严格区分 **Atlas 增量** 与 **总估算体积/耗时**；`Vision + RapidOCR 1.4.4` 零锐化/零放大。",
        "",
        "|方法|Atlas MiB|BG MiB|总MiB|Atlas s|BG s|总s|PSNR|SSIM|rPSNR|ShiftGain|ChartP|IntP|BrdP|BgP|VisOCR%|VisHit|RapOCR%|RapZh%|RapHit|QR|FullCov|ROICov|OccBg%|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"|`{r['label']}`|{fmt(r['atlas_mib'], 2)}|{fmt(r['bg_mib'], 2)}|{fmt(r['total_est_mib'], 2)}|"
            f"{fmt(r['atlas_sec'], 1)}|{fmt(r['bg_sec'], 1)}|{fmt(r['e2e_sec'], 1)}|"
            f"{fmt(r['psnr'], 2)}|{fmt(r['ssim'], 4)}|{fmt(r['roi_psnr'], 2)}|+{fmt(r['roi_shift_gain_db'], 2)}|"
            f"{fmt(r['chart_psnr'], 2)}|{fmt(r['chart_int_psnr'], 2)}|{fmt(r['chart_brd_psnr'], 2)}|{fmt(r['bg_psnr'], 2)}|"
            f"**{fmt(r['vis_ocr_pct'], 1)}%**|{r['vis_hits']}|**{fmt(r['rap_ocr_pct'], 1)}%**|**{fmt(r['rap_zh_pct'], 1)}%**|{r['rap_hits']}|"
            f"{r['qr_ok']}|{fmt(r['full_cov'], 3)}|{fmt(r['roi_cov'], 3)}|{fmt(r['occ_bg_pct'], 2)}% |"
        )
    if scene == "S2_tea_table":
        lines.append("")
        lines.append(f"> `S2` GT QR 参考解码：{sum(1 for x in gt_qr if x)}/3 视角（示例：`{next((x[0] for x in gt_qr if x), 'none')}`）")
    return "\n".join(lines) + "\n"


def run_p0_scene(
    *,
    scene: str,
    data_repo: Path,
    models_root: Path,
    out_root: Path,
    ocr_python: Path,
) -> list[dict[str, Any]]:
    sc_out = out_root / scene
    sc_out.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    barcode_bin = STEP1_ROOT / "bin" / "vision_barcode"
    if not barcode_bin.is_file():
        subprocess.run(["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/VisionBarcode.swift"), "-o", str(barcode_bin)], check=True)

    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)
    gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]

    # 1. Export unified 3 backgrounds with exact depth & alpha arrays
    bg_specs = {
        "cheap_3dgs": (models_root / scene / "cheap_3dgs", 1000, 0, "0-tex LiDAR surfel 3DGS (1k)"),
        "v2_F": (STEP1_ROOT / scene / "F_v2_highcap_fix_42", 1500, 1, "V2 F (unified gn_chroma=0)"),
        "v2_F_e1": (
            (ROOT / "artifacts/studio/private_runs/mac_v2_e1_20261230/S2_tea_table/F_e1_stills")
            if scene == "S2_tea_table" else (models_root / scene / "v2_F_e1_stills"),
            1500, 1, "V2 F+E1 (gn_chroma=0, stills-only)",
        ),
    }
    bg_data: dict[str, dict[str, Any]] = {}
    for bkey, (mdir, steps, psf, lbl) in bg_specs.items():
        bdir = sc_out / "bg_exports" / bkey
        if not (bdir / "shared_aligned_2_depth.npy").is_file():
            export_single_checkpoint(
                scene=scene, name=bkey, label=lbl, model_dir=mdir, out_dir=bdir,
                psf_eval=psf, bins=bins, steps=steps, note=lbl,
            )
        st = json.loads((bdir / "stats.json").read_text(encoding="utf-8"))
        bg_data[bkey] = {
            "stats": st,
            "rgb": [np.asarray(Image.open(bdir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(3)],
            "depth": [np.load(bdir / f"shared_aligned_{i}_depth.npy") for i in range(3)],
            "alpha": [np.load(bdir / f"shared_aligned_{i}_alpha.npy") for i in range(3)],
        }

    # 2. Extract & bake E3-MultiChart v2 Top1 ONCE with frozen hyperparams (strict disk round-trip)
    mc_atlas_dir = sc_out / "mc_atlas_disk"
    eval_poses_p = data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json"
    eval_data = json.loads(eval_poses_p.read_text(encoding="utf-8"))
    if not (mc_atlas_dir / "charts_meta.json").is_file():
        t_mc = time.time()
        pts, stills = load_colmap_training_data(data_repo / "datasets" / scene / scene / "colmap_full4k")
        cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)
        charts = extract_multichart_planes(
            pts, cam_centers,
            max_planes=6, dist_thresh_m=0.008, min_inliers=250,
            texel_mm=0.45, max_chart_dim=2800, seed=42,
        )
        from tools.experiments.e3_multichart_atlas import bake_multichart_textures
        bake_multichart_textures(charts, stills, top_k=1)
        disk_info = save_multichart_atlas(charts, mc_atlas_dir, jpeg_quality=95)
        mc_meta = {"atlas_mib": disk_info["disk_mib"], "atlas_sec": round(time.time() - t_mc, 2), "num_charts": disk_info["num_charts"]}
        (mc_atlas_dir / "build_stats.json").write_text(json.dumps(mc_meta, indent=2), encoding="utf-8")
        del charts
    else:
        mc_meta = json.loads((mc_atlas_dir / "build_stats.json").read_text(encoding="utf-8"))
    charts_reloaded = load_multichart_atlas(mc_atlas_dir)

    # 3. Traditional 2.5D Mesh+Texture and Best-Still Homography (zero-leakage)
    mesh_dir = sc_out / "arms" / "mesh_tex_mvs"
    if not (mesh_dir / "stats.json").is_file():
        pts, stills = load_colmap_training_data(data_repo / "datasets" / scene / scene / "colmap_full4k")
        ev_list = [
            {"index": int(vw["index"]), "w": int(vw["w"]), "h": int(vw["h"]),
             "fx": float(vw["fx"]), "fy": float(vw["fy"]), "cx": float(vw["cx"]), "cy": float(vw["cy"]),
             "w2c_cv": vw["shared_aligned"]["w2c_cv"]}
            for vw in eval_data["views"]
        ]
        build_and_eval_mesh_texture(pts=pts, stills=stills, eval_views=ev_list, out_dir=mesh_dir)
    mesh_stats = json.loads((mesh_dir / "stats.json").read_text(encoding="utf-8"))

    bs_dir = sc_out / "arms" / "best_still_reproj"
    if not (bs_dir / "stats.json").is_file():
        run_best_still_reproj(scene=scene, data_repo=data_repo, out_dir=bs_dir, seed=42)
    bs_stats = json.loads((bs_dir / "stats.json").read_text(encoding="utf-8"))

    # 4. Assemble all 10 arms
    arms: list[dict[str, Any]] = []

    def add_arm(code: str, label: str, imgs: list[np.ndarray], masks: list[np.ndarray | None],
                atlas_mib: float | None, bg_mib: float | None,
                atlas_sec: float | None, bg_sec: float | None,
                occ_pcts: list[float] | None = None) -> None:
        ad = sc_out / "arms" / code
        ad.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            Image.fromarray(im).save(ad / f"shared_aligned_{i}.png")
        arms.append({
            "code": code, "label": label, "imgs": imgs, "masks": masks,
            "atlas_mib": atlas_mib, "bg_mib": bg_mib,
            "total_est_mib": (atlas_mib or 0.0) + (bg_mib or 0.0),
            "atlas_sec": atlas_sec, "bg_sec": bg_sec,
            "e2e_sec": (atlas_sec or 0.0) + (bg_sec or 0.0),
            "occ_pcts": occ_pcts or [0.0, 0.0, 0.0],
        })

    # Backgrounds alone
    for bkey, lbl in (
        ("cheap_3dgs", "cheap_3dgs (0-tex 1k)"),
        ("v2_F", "v2_F (gn_chroma=0)"),
        ("v2_F_e1", "v2_F+E1 (stills-only)"),
    ):
        st = bg_data[bkey]["stats"]
        add_arm(bkey, lbl, bg_data[bkey]["rgb"], [None, None, None], 0.0, float(st["MiB"]), 0.0, float(st["train_sec"] or 0.0))

    # MultiChart compositing helper
    def render_mc_combo(bg_key: str | None, use_joint_z: bool) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
        out_imgs, out_masks, occ_pcts = [], [], []
        for i, vw in enumerate(eval_data["views"]):
            w, h = int(vw["w"]), int(vw["h"])
            intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
            w2c = np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)
            bg_rgb = bg_data[bg_key]["rgb"][i] if bg_key else None
            bg_z = bg_data[bg_key]["depth"][i] if (bg_key and use_joint_z) else None
            bg_a = bg_data[bg_key]["alpha"][i] if (bg_key and use_joint_z) else None
            rgb, _, hit, occ = render_multichart_view(
                charts_reloaded, w2c, intr, w, h,
                background_rgb=bg_rgb, background_depth=bg_z, background_alpha=bg_a,
                joint_depth_margin_m=0.015, return_occluded_mask=True,
            )
            out_imgs.append(rgb)
            out_masks.append(hit)
            raw_tot = int((hit | occ).sum())
            occ_pcts.append(100.0 * int(occ.sum()) / max(1, raw_tot) if raw_tot > 0 else 0.0)
        return out_imgs, out_masks, occ_pcts

    mc_only_im, mc_only_mk, _ = render_mc_combo(None, False)
    add_arm("mc_only", "MC-only (no bg)", mc_only_im, mc_only_mk, mc_meta["atlas_mib"], 0.0, mc_meta["atlas_sec"], 0.0)

    c_cz_im, c_cz_mk, _ = render_mc_combo("cheap_3dgs", False)
    add_arm("cheap_plus_mc_chartz", "cheap_3dgs+MC (chartZ)", c_cz_im, c_cz_mk,
            mc_meta["atlas_mib"], float(bg_data["cheap_3dgs"]["stats"]["MiB"]),
            mc_meta["atlas_sec"], float(bg_data["cheap_3dgs"]["stats"]["train_sec"] or 0.0))

    c_jz_im, c_jz_mk, c_jz_occ = render_mc_combo("cheap_3dgs", True)
    add_arm("cheap_plus_mc_jointz", "cheap_3dgs+MC (jointZ)", c_jz_im, c_jz_mk,
            mc_meta["atlas_mib"], float(bg_data["cheap_3dgs"]["stats"]["MiB"]),
            mc_meta["atlas_sec"], float(bg_data["cheap_3dgs"]["stats"]["train_sec"] or 0.0), c_jz_occ)

    vf_jz_im, vf_jz_mk, vf_jz_occ = render_mc_combo("v2_F", True)
    add_arm("v2F_plus_mc_jointz", "v2_F+MC (jointZ)", vf_jz_im, vf_jz_mk,
            mc_meta["atlas_mib"], float(bg_data["v2_F"]["stats"]["MiB"]),
            mc_meta["atlas_sec"], float(bg_data["v2_F"]["stats"]["train_sec"] or 0.0), vf_jz_occ)

    ve_jz_im, ve_jz_mk, ve_jz_occ = render_mc_combo("v2_F_e1", True)
    add_arm("v2Fe1_plus_mc_jointz", "v2_F+E1+MC (jointZ)", ve_jz_im, ve_jz_mk,
            mc_meta["atlas_mib"], float(bg_data["v2_F_e1"]["stats"]["MiB"]),
            mc_meta["atlas_sec"], float(bg_data["v2_F_e1"]["stats"]["train_sec"] or 0.0), ve_jz_occ)

    add_arm("mesh_tex_mvs", "Mesh+Texture 2.5D",
            [np.asarray(Image.open(mesh_dir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(3)],
            [np.load(mesh_dir / f"shared_aligned_{i}_mask.npy") for i in range(3)],
            float(mesh_stats["MiB"]), 0.0, float(mesh_stats["train_sec"]), 0.0)

    add_arm("best_still_reproj", "Best-Still Homography",
            [np.asarray(Image.open(bs_dir / f"shared_aligned_{i}.png").convert("RGB")) for i in range(3)],
            [np.load(bs_dir / f"shared_aligned_{i}_mask.npy") for i in range(3)],
            float(bs_stats["MiB"]), 0.0, float(bs_stats["train_sec"]), 0.0)

    # 5. Dual-OCR + QR decode + PSNR error decomposition across GT + all 10 arms
    ocr_bin = bins[3]
    all_eval = [{"code": "GT", "label": "GT 原图", "imgs": gt_imgs, "masks": [None, None, None],
                 "atlas_mib": None, "bg_mib": None, "total_est_mib": None,
                 "atlas_sec": None, "bg_sec": None, "e2e_sec": None, "occ_pcts": [0.0, 0.0, 0.0]}] + arms

    with tempfile.TemporaryDirectory() as td:
        crop_paths, kmap = [], {}
        for a in all_eval:
            for i, arr in enumerate(a["imgs"]):
                im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = Path(td) / f"{a['code']}_{i}.png"
                im.save(p)
                sp = str(p)
                crop_paths.append(sp)
                kmap[sp] = (a["code"], i)
        vis_res = run_vision_ocr_batch(crop_paths, ocr_bin)
        rap_res, _ = _run_rapidocr_batch(crop_paths, ocr_python=ocr_python)

    gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(3)]
    gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(3)]
    gt_qr = _decode_s2_qr_payloads(gt_imgs, roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[], [], []]
    gt_qr_targets = [x[0] for x in gt_qr if x]

    rows: list[dict[str, Any]] = []
    for a in all_eval:
        code = a["code"]
        qr_res = _decode_s2_qr_payloads(a["imgs"], roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[], [], []]
        qr_hits = sum(1 for x in qr_res if x and (not gt_qr_targets or x[0] == gt_qr_targets[0]))
        views_rgb, views_dec, views_vis, views_rap, fcovs, rcovs = [], [], [], [], [], []
        for i in range(3):
            sp = next(k for k, v in kmap.items() if v == (code, i))
            vt = vis_res[sp]["text"]
            rt = rap_res[sp]["text"]
            views_vis.append(score_ocr_extended(vt, gt_text, gt_vis_n[i] or None))
            views_rap.append(score_ocr_extended(rt, gt_text, gt_rap_n[i] or None))
            if code != "GT":
                views_rgb.append(eval_rgb_metrics(a["imgs"][i], gt_imgs[i], roi))
                views_dec.append(decompose_psnr_errors(a["imgs"][i], gt_imgs[i], roi, a["masks"][i], max_shift=4))
            else:
                views_rgb.append({"full_psnr": None, "full_ssim": 1.0, "roi_psnr": None, "roi_ssim": 1.0, "edge_w": 1.25})
                views_dec.append({"roi_shift_gain_db": 0.0, "chart_psnr": None, "chart_interior_psnr": None, "chart_border_psnr": None, "bg_psnr": None})
            mk = a["masks"][i]
            fcovs.append(float(mk.mean()) if mk is not None else 0.0)
            rcovs.append(float(mk[ry0:ry1, rx0:rx1].mean()) if mk is not None else 0.0)

        def _m(lst, key):
            vals = [x[key] for x in lst if isinstance(x.get(key), (int, float))]
            return float(median(vals)) if vals else None

        vh_tot = views_vis[0]["total_target_phrases"]
        row = {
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
            "chart_int_psnr": _m(views_dec, "chart_interior_psnr"),
            "chart_brd_psnr": _m(views_dec, "chart_border_psnr"),
            "bg_psnr": _m(views_dec, "bg_psnr"),
            "vis_ocr_pct": _m(views_vis, "legacy_ocr_pct"),
            "vis_zh_pct": _m(views_vis, "zh_char_recall_pct"),
            "vis_hits": f"{int(median(x['exact_phrases_matched'] for x in views_vis))}/{vh_tot}",
            "rap_ocr_pct": _m(views_rap, "legacy_ocr_pct"),
            "rap_zh_pct": _m(views_rap, "zh_char_recall_pct"),
            "rap_hits": f"{int(median(x['exact_phrases_matched'] for x in views_rap))}/{vh_tot}",
            "qr_ok": f"{qr_hits}/3" if scene == "S2_tea_table" else "—",
            "full_cov": float(median(fcovs)),
            "roi_cov": float(median(rcovs)),
            "occ_bg_pct": float(median(a["occ_pcts"])),
        }
        rows.append(row)

    # Save CSV, JSON, MD & safe ROI-cropped visual comparison sheet
    with (out_root / f"p0_matrix_{scene}.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_root / f"p0_matrix_{scene}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    md = format_p0_markdown(scene, rows, gt_qr)
    (out_root / f"p0_matrix_{scene}.md").write_text(md, encoding="utf-8")

    # Build concise visual grid (GT + 6 decisive arms on view 1 & view 0/2)
    pick_codes = [
        "cheap_plus_mc_chartz", "cheap_plus_mc_jointz",
        "v2F_plus_mc_jointz", "v2Fe1_plus_mc_jointz",
        "mesh_tex_mvs", "best_still_reproj",
    ]
    def _prep(arr: np.ndarray) -> np.ndarray:
        c = arr[ry0:ry1, rx0:rx1]
        return np.asarray(Image.fromarray(c).rotate(rot_ccw, expand=True)) if rot_ccw else c

    by_c = {r["code"]: r for r in rows}
    cols = [{
        "header": "GT 原图", "subheader": f"Vis {by_c['GT']['vis_ocr_pct']:.0f}% / Rap {by_c['GT']['rap_ocr_pct']:.0f}%",
        "accent": (88, 200, 120), "images": [_prep(x) for x in gt_imgs], "captions": ["v0", "v1", "v2"],
    }]
    for pc in pick_codes:
        a = next(x for x in arms if x["code"] == pc)
        r = by_c[pc]
        cols.append({
            "header": r["label"][:22],
            "subheader": f"{r['total_est_mib']:.1f}M | V:{r['vis_ocr_pct']:.0f}% R:{r['rap_ocr_pct']:.0f}%",
            "accent": (90, 155, 255) if "mc" in pc else (235, 165, 75),
            "images": [_prep(x) for x in a["imgs"]],
            "captions": [f"v{i} | occ {a['occ_pcts'][i]:.1f}%" for i in range(3)],
        })
    rh, rw = cols[0]["images"][0].shape[:2]
    build_labeled_roi_grid(
        out_png=out_root / f"fig_p0_matrix_{scene}.png",
        title=f"{scene} · P0 统一背景与全成本混合消融矩阵",
        subtitle="严格 ROI 裁剪，零锐化/零增强；对比 chartZ vs jointZ、cheap_3dgs vs V2、Mesh+Tex vs Best-Still",
        row_labels=["v0", "v1", "v2"],
        columns=cols,
        roi=[0, 0, rw, rh],
        col_width=380,
    )
    print(md, flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", action="append", choices=["S1_bookshelf", "S2_tea_table", "S3_sideboard"])
    ap.add_argument("--data-repo", type=Path, default=Path("/Users/chenfeifei/Projects/iRoom-data"))
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--ocr-python", type=Path, required=True)
    args = ap.parse_args(argv)

    scenes = args.scene or ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]
    all_md = []
    for sc in scenes:
        rows = run_p0_scene(
            scene=sc, data_repo=args.data_repo.resolve(),
            models_root=args.models_root.resolve(),
            out_root=args.out_root.resolve(),
            ocr_python=args.ocr_python.absolute(),
        )
        all_md.append((args.out_root / f"p0_matrix_{sc}.md").read_text(encoding="utf-8"))
    (args.out_root / "P0_HYBRID_MATRIX_REPORT.md").write_text("\n---\n\n".join(all_md), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
