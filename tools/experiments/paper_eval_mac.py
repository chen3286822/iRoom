"""Unified macOS Metal evaluation pipeline for V1 preprint (docs/reconstruction/paper_plan.md).

Supports:
1. Automatic leak-free train/eval split + training-only LiDAR point cloud from any raw `.iroomscan`.
2. Full V1 comparison matrix across 3 seeds (42, 43, 44): Brush 0.3.0 + all 6 internal ablations,
   packing single-file `IRGS v3` (`SH3` / `SH0`) with size, time, and Mac peak RAM logging.
3. Dual evaluation at held-out views:
   - Raw held-out ARKit poses (PSNR, SSIM, optional LPIPS, ROI PSNR, Vision OCR, 10-90% edge width,
     floater %, high-conf depth error, local plane RMS, and S2 ruler physical scale error in mm).
   - Frozen-scene test-time pose alignment (SIFT + RANSAC PnP against frozen rendered RGB + FP32 depth,
     strictly bounded and reporting pose shift in mm/deg without modifying the reconstructed 3D scene).
4. Overleaf-ready `tables.tex` (booktabs, cross-seed median [min, max]), `paper_results.json`, and `compare.html`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import subprocess
import tempfile
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from tools.experiments.depth_priors import (
    depth_discontinuity_mask,
    evaluate_e03_frame,
    load_depth_buffer,
    measure_edge_width_10_90,
    scale_intrinsics,
    sobel_magnitude,
    upsample_nearest_grid,
)
from tools.experiments.irgs_v3 import pack_irgs_v3
from tools.experiments.run_depth_e03 import _colorize_depth_err, _colorize_floaters, _open_scan_zip
from tools.experiments.run_hd_texture import (
    HD_ARMS,
    build_hd_binaries,
    char_accuracy,
    prepare_hd_case,
    train_brush_hd,
    train_metal_hd,
)
from tools.experiments.score_poses import score as score_rgb
from tools.splat.ply_to_splat import convert_ply_to_splat

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PAPER_ARMS = [
    "plain_jba_eq",
    "tex16_stills_raw",
    "tex16_rgbd_jba",
    "e07_no_lidar",
    "e07_compact_sh0",
    "tex16_stills_jba",
]

PAPER_ARM_LABELS = {
    "brush_hd": "Brush 0.3.0 (1280px RGB)",
    "plain_jba_eq": "Plain 3DGS + JBA + 4K",
    "tex16_stills_raw": "Textured Surfels (Raw ARKit + 4K)",
    "tex16_rgbd_jba": "Textured Surfels (JBA, RGB-D only)",
    "e07_no_lidar": "Ours w/o LiDAR Priors",
    "e07_compact_sh0": "Ours Compact (IRGS v3 SH0)",
    "tex16_stills_jba": "Ours (IRGS v3 SH3)",
}

_LPIPS_MODEL = False  # Sentinel: False=uninitialized, None=unavailable


def _get_lpips_model():
    global _LPIPS_MODEL
    if _LPIPS_MODEL is not False:
        return _LPIPS_MODEL
    try:
        import lpips
        import torch

        dev = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
        net = lpips.LPIPS(net="alex").to(dev).eval()
        _LPIPS_MODEL = (net, dev, torch)
    except Exception:
        _LPIPS_MODEL = None
    return _LPIPS_MODEL


def compute_lpips(pred_rgb: np.ndarray, gt_rgb: np.ndarray) -> float | None:
    """Optional AlexNet LPIPS in [0, 1] when torch+lpips are installed; returns None otherwise."""
    bundle = _get_lpips_model()
    if bundle is None:
        return None
    net, dev, torch = bundle
    p = torch.from_numpy(pred_rgb.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    g = torch.from_numpy(gt_rgb.astype(np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(dev)
    with torch.no_grad():
        val = net(p, g).item()
    return float(val)


def _pose_delta(c2w_a: np.ndarray, c2w_b: np.ndarray) -> tuple[float, float]:
    """Return (translation_meters, rotation_degrees) between two 4x4 camera-to-world matrices."""
    t_m = float(np.linalg.norm(c2w_a[:3, 3] - c2w_b[:3, 3]))
    r_rel = c2w_a[:3, :3].T @ c2w_b[:3, :3]
    cos_a = float(np.clip((np.trace(r_rel) - 1.0) * 0.5, -1.0, 1.0))
    deg = float(math.degrees(math.acos(cos_a)))
    return t_m, deg


def _write_ply_xyz_rgb(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    n = len(xyz)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    rec = np.empty(
        n,
        dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")],
    )
    rec["x"], rec["y"], rec["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    rec["r"], rec["g"], rec["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    path.write_bytes(header + rec.tobytes())


def build_leak_free_split(
    scan_path: Path,
    out_dir: Path,
    eval_indices: list[int] | None = None,
    eval_count: int = 3,
    max_train: int = 40,
    min_pos_m: float = 0.03,
    min_rot_deg: float = 3.0,
    seed: int = 42,
    max_points: int = 30000,
) -> tuple[dict, Path]:
    """Create a deterministic, SHA-256-locked, 0-leak train/eval split and training-only LiDAR PLY."""
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    scan_sha = hashlib.sha256(scan_path.read_bytes()).hexdigest()

    with _open_scan_zip(scan_path) as zf:
        cap = json.loads(zf.read("capture.json"))
        rows = cap["frames"]
        n = len(rows)
        if n < 7:
            raise ValueError(f"Scan has too few frames ({n}) for a leak-free split")

        if eval_indices is None:
            mid = n // 2
            half = eval_count // 2
            start = max(2, min(n - eval_count - 2, mid - half))
            eval_list = list(range(start, start + eval_count))
        else:
            eval_list = sorted(set(int(i) for i in eval_indices))
            if not eval_list or eval_list[0] < 0 or eval_list[-1] >= n:
                raise ValueError(f"Invalid eval_indices {eval_list} for {n} frames")

        eval_set = set(eval_list)
        # Guard frames immediately adjacent to any eval frame
        guard_set = set()
        for ei in eval_list:
            for g in (ei - 1, ei + 1):
                if 0 <= g < n and g not in eval_set:
                    guard_set.add(g)

        poses = []
        for r in rows:
            m = np.array(r["pose"], dtype=np.float64).reshape(4, 4).T
            m[3, :] = [0, 0, 0, 1]
            poses.append(m)

        excluded = set(guard_set)
        for i in range(n):
            if i in eval_set or i in excluded:
                continue
            for ei in eval_list:
                dt, dr = _pose_delta(poses[i], poses[ei])
                if dt < min_pos_m and dr < min_rot_deg:
                    excluded.add(i)
                    break

        candidates = [i for i in range(n) if i not in eval_set and i not in excluded]
        if not candidates:
            raise ValueError("No training candidate frames left after leak exclusion")

        if len(candidates) <= max_train:
            train_list = list(candidates)
        else:
            # Uniform coverage across entire trajectory while always retaining safe 4K still frames
            still_cands = [i for i in candidates if "still" in rows[i]]
            picked_set = set(still_cands[: max(0, max_train // 2)])
            need = max(0, max_train - len(picked_set))
            rem = [i for i in candidates if i not in picked_set]
            if need > 0 and rem:
                idx = np.linspace(0, len(rem) - 1, min(need, len(rem)))
                picked_set.update(rem[int(round(x))] for x in idx)
            train_list = sorted(picked_set)

        train_set = set(train_list)
        unused_list = [i for i in candidates if i not in train_set]

        # Strict assertion: zero overlap between train and eval/excluded
        assert not (train_set & eval_set), "Eval leak detected in train split"
        assert not (train_set & excluded), "Excluded guard/near-duplicate frame leaked into train"

        # Build training-only conf==2 LiDAR point cloud (NEVER touches eval or excluded frames!)
        pts_list = []
        cols_list = []
        rng = np.random.default_rng(seed)
        per_frame_cap = max(500, (max_points * 2) // max(1, len(train_list)))
        for ti in train_list:
            r = rows[ti]
            stem = r["photo"]
            z_low, c_low = load_depth_buffer(zf.read(f"depth/{stem}.bin"), r["depthWidth"], r["depthHeight"])
            dw, dh = r["depthWidth"], r["depthHeight"]
            fx, fy, cx, cy = scale_intrinsics(r["intrinsics"], r["width"], r["height"], dw, dh)
            ys, xs = np.where((c_low == 2) & np.isfinite(z_low) & (z_low >= 0.25) & (z_low <= 6.5))
            if len(xs) == 0:
                continue
            if len(xs) > per_frame_cap:
                sel = rng.choice(len(xs), size=per_frame_cap, replace=False)
                ys, xs = ys[sel], xs[sel]
            zs = z_low[ys, xs].astype(np.float64)
            xc = (xs + 0.5 - cx) * zs / fx
            yc = (cy - (ys + 0.5)) * zs / fy
            zc = -zs
            pts_c = np.stack([xc, yc, zc], axis=-1)
            c2w = poses[ti]
            pts_w = (pts_c @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)

            with Image.open(io.BytesIO(zf.read(f"images/{stem}.jpg"))) as im:
                im_rgb = np.asarray(im.convert("RGB"))
            ih, iw = im_rgb.shape[:2]
            u_img = np.clip(np.round((xs + 0.5) * (iw / dw) - 0.5).astype(np.int32), 0, iw - 1)
            v_img = np.clip(np.round((ys + 0.5) * (ih / dh) - 0.5).astype(np.int32), 0, ih - 1)
            cols = im_rgb[v_img, u_img].astype(np.uint8)
            pts_list.append(pts_w)
            cols_list.append(cols)

        if not pts_list:
            raise ValueError("No high-confidence (conf==2) LiDAR points found in training frames")
        all_pts = np.concatenate(pts_list, axis=0)
        all_cols = np.concatenate(cols_list, axis=0)
        if len(all_pts) > max_points:
            sel = rng.choice(len(all_pts), size=max_points, replace=False)
            all_pts = all_pts[sel]
            all_cols = all_cols[sel]

        ply_path = out_dir / "points3d.ply"
        _write_ply_xyz_rgb(ply_path, all_pts, all_cols)
        ply_sha = hashlib.sha256(ply_path.read_bytes()).hexdigest()

    plan = dict(
        scan=str(scan_path.name),
        sha256=scan_sha,
        scan_sha256=scan_sha,
        total_frames=n,
        train=train_list,
        evaluation=eval_list,
        excluded=sorted(excluded),
        unused=unused_list,
        seed=seed,
        points3d_count=int(len(all_pts)),
        cloud_sha256=ply_sha,
        points3d_sha256=ply_sha,
    )
    (out_dir / "split.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))
    return plan, ply_path


def measure_ruler_scale_mm(
    z_map: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    intrinsics: tuple[float, float, float, float],
    true_mm: float,
    patch_radius: int = 2,
) -> dict:
    """Measure physical 3D distance (mm) between two image endpoints using a metric optical-axis depth map."""
    fx, fy, cx, cy = intrinsics
    h, w = z_map.shape[:2]

    def sample_3d(u: float, v: float) -> np.ndarray | None:
        ui, vi = int(round(u)), int(round(v))
        y0, y1 = max(0, vi - patch_radius), min(h, vi + patch_radius + 1)
        x0, x1 = max(0, ui - patch_radius), min(w, ui + patch_radius + 1)
        patch = z_map[y0:y1, x0:x1]
        valid = patch[np.isfinite(patch) & (patch > 0.15) & (patch < 6.5)]
        if len(valid) == 0:
            return None
        z = float(np.median(valid))
        xc = (u + 0.5 - cx) * z / fx
        yc = (cy - (v + 0.5)) * z / fy
        return np.array([xc, yc, -z], dtype=np.float64)

    q1 = sample_3d(p1[0], p1[1])
    q2 = sample_3d(p2[0], p2[1])
    if q1 is None or q2 is None:
        return dict(true_mm=float(true_mm), pred_mm=None, abs_err_mm=None, rel_err_pct=None)
    pred_mm = float(np.linalg.norm(q2 - q1) * 1000.0)
    abs_err = abs(pred_mm - float(true_mm))
    rel_err = (abs_err / max(float(true_mm), 1e-6)) * 100.0
    return dict(
        true_mm=float(true_mm),
        pred_mm=pred_mm,
        abs_err_mm=abs_err,
        rel_err_pct=rel_err,
    )


def align_eval_pose_frozen_scene(
    render_rgb: np.ndarray,
    render_z: np.ndarray,
    render_alpha: np.ndarray,
    gt_rgb: np.ndarray,
    c2w_init: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    max_shift_m: float = 0.15,
    max_shift_deg: float = 10.0,
    min_inliers: int = 12,
) -> tuple[np.ndarray, dict]:
    """Align a held-out camera pose against a 100% frozen 3D render via SIFT + RANSAC PnP.

    Corrects ARKit held-out rigid pose drift without altering any 3D scene parameter.
    Returns `(aligned_c2w, diag)`. Falls back to `c2w_init` if matches are insufficient or out of bounds.
    """
    try:
        import pycolmap
    except Exception:
        return c2w_init, dict(aligned=False, reason="pycolmap_missing", inliers=0, shift_mm=0.0, shift_deg=0.0)

    h, w = render_rgb.shape[:2]
    fx, fy, cx, cy = intrinsics

    # Downscale to 960px wide for fast, robust SIFT matching
    scale = min(1.0, 960.0 / float(w))
    sw, sh = max(64, int(round(w * scale))), max(64, int(round(h * scale)))

    def to_gray(rgb: np.ndarray) -> np.ndarray:
        im = Image.fromarray(rgb)
        if sw != w or sh != h:
            im = im.resize((sw, sh), Image.Resampling.BILINEAR)
        return np.asarray(im.convert("L"), dtype=np.float32) / 255.0

    g_ren = to_gray(render_rgb)
    g_gt = to_gray(gt_rgb)
    fe_opts = pycolmap.FeatureExtractionOptions()
    fe_opts.max_image_size = 2000
    fe_opts.sift.peak_threshold = 0.01
    fe_opts.sift.first_octave = 0
    sift = pycolmap.Sift(options=fe_opts)
    kp_r, desc_r = sift.extract(g_ren)
    kp_g, desc_g = sift.extract(g_gt)
    if desc_r is None or desc_g is None or len(desc_r) < min_inliers or len(desc_g) < min_inliers:
        return c2w_init, dict(aligned=False, reason="few_features", inliers=0, shift_mm=0.0, shift_deg=0.0)

    # Mutual Lowe ratio SIFT matching in FP32
    dr = desc_r / np.maximum(np.linalg.norm(desc_r, axis=1, keepdims=True), 1e-8)
    dg = desc_g / np.maximum(np.linalg.norm(desc_g, axis=1, keepdims=True), 1e-8)
    sim = dr @ dg.T
    idx_rg = np.argpartition(-sim, kth=1, axis=1)[:, :2]
    row_i = np.arange(len(dr))
    s1 = sim[row_i, idx_rg[:, 0]]
    s2 = sim[row_i, idx_rg[:, 1]]
    swap = s2 > s1
    best_j = np.where(swap, idx_rg[:, 1], idx_rg[:, 0])
    top1 = np.where(swap, s2, s1)
    top2 = np.where(swap, s1, s2)
    best_i_for_j = np.argmax(sim, axis=0)
    mutual = best_i_for_j[best_j] == row_i
    ok = mutual & (top1 >= 0.755) & ((1.0 - top1) <= (0.75 * 0.75) * np.maximum(1.0 - top2, 1e-9))

    matched_r = row_i[ok]
    matched_g = best_j[ok]
    if len(matched_r) < min_inliers:
        return c2w_init, dict(aligned=False, reason="few_matches", inliers=0, shift_mm=0.0, shift_deg=0.0)

    pts3d = []
    pts2d = []
    inv_scale = 1.0 / scale
    for ri, gi in zip(matched_r, matched_g):
        ur = float(kp_r[ri, 0]) * inv_scale
        vr = float(kp_r[ri, 1]) * inv_scale
        ug = float(kp_g[gi, 0]) * inv_scale
        vg = float(kp_g[gi, 1]) * inv_scale
        ui, vi = int(round(ur)), int(round(vr))
        if ui < 1 or ui >= w - 1 or vi < 1 or vi >= h - 1:
            continue
        z = float(render_z[vi, ui])
        a = float(render_alpha[vi, ui])
        if a < 0.5 or not math.isfinite(z) or z < 0.2 or z > 6.5:
            continue
        # Back-project in OpenGL camera frame (+X right, +Y up, -Z forward), then to world
        xc = (ur + 0.5 - cx) * z / fx
        yc = (cy - (vr + 0.5)) * z / fy
        zc = -z
        pw = c2w_init[:3, :3] @ np.array([xc, yc, zc], dtype=np.float64) + c2w_init[:3, 3]
        pts3d.append(pw)
        pts2d.append([ug + 0.5, vg + 0.5])

    if len(pts3d) < min_inliers:
        return c2w_init, dict(aligned=False, reason="few_3d_matches", inliers=0, shift_mm=0.0, shift_deg=0.0)

    camera = pycolmap.Camera(model="PINHOLE", width=w, height=h, params=[fx, fy, cx, cy])
    pnp = pycolmap.estimate_and_refine_absolute_pose(
        np.asarray(pts2d, dtype=np.float64),
        np.asarray(pts3d, dtype=np.float64),
        camera,
    )
    if pnp is None or int(pnp.get("num_inliers", 0)) < min_inliers:
        inliers = int(pnp.get("num_inliers", 0)) if isinstance(pnp, dict) else 0
        return c2w_init, dict(aligned=False, reason="pnp_failed", inliers=inliers, shift_mm=0.0, shift_deg=0.0)

    # Convert COLMAP OpenCV cam_from_world (w2c_cv) back to OpenGL c2w (+X right, +Y up, -Z forward)
    cfw = pnp["cam_from_world"]
    w2c_cv = np.eye(4, dtype=np.float64)
    w2c_cv[:3, :3] = cfw.rotation.matrix()
    w2c_cv[:3, 3] = cfw.translation
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    w2c_gl = flip @ w2c_cv
    c2w_aligned = np.linalg.inv(w2c_gl)
    c2w_aligned[3, :] = [0, 0, 0, 1]

    shift_m, shift_deg = _pose_delta(c2w_init, c2w_aligned)
    if shift_m > max_shift_m or shift_deg > max_shift_deg or not np.all(np.isfinite(c2w_aligned)):
        return c2w_init, dict(
            aligned=False,
            reason="out_of_bounds",
            inliers=int(pnp["num_inliers"]),
            shift_mm=shift_m * 1000.0,
            shift_deg=shift_deg,
        )

    return c2w_aligned, dict(
        aligned=True,
        reason="ok",
        inliers=int(pnp["num_inliers"]),
        matches=len(pts3d),
        shift_mm=shift_m * 1000.0,
        shift_deg=shift_deg,
    )


def _render_views_metal(
    splat_path: Path,
    xyz: np.ndarray,
    poses_c2w: list[np.ndarray],
    frames_meta: list[dict],
    eval_depths: list[tuple[np.ndarray, np.ndarray]],
    render_bin: Path,
    shader_path: Path,
    itex_path: Path | None,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Invoke RenderDepthViews.swift on a list of camera poses and return (rgb, z, std, alpha, free_a)."""
    W, H = int(frames_meta[0]["w"]), int(frames_meta[0]["h"])
    for i, (c2w, f) in enumerate(zip(poses_c2w, frames_meta)):
        v = np.linalg.inv(c2w)
        p = [
            [2 * f["fl_x"] / W, 0, 1 - 2 * f["cx"] / W, 0],
            [0, 2 * f["fl_y"] / H, 2 * f["cy"] / H - 1, 0],
            [0, 0, -1.001, -0.02],
            [0, 0, -1, 0],
        ]
        order = np.argsort(xyz @ v[2, :3]).astype("<u4")
        Path(str(splat_path) + str(i)).write_bytes(np.array([v.T, np.transpose(p)], "<f4").tobytes() + order.tobytes())
        gz, gc = eval_depths[i]
        gt_z_hi = upsample_nearest_grid(
            np.where((gc == 2) & np.isfinite(gz) & (gz >= 0.25) & (gz <= 6.5), gz, 0.0).astype("<f4"), H, W
        )
        Path(str(splat_path) + str(i) + ".gtz").write_bytes(gt_z_hi.tobytes())

    cmd = [str(render_bin), str(shader_path), str(splat_path), str(len(poses_c2w)), str(W), str(H)]
    if itex_path is not None and itex_path.exists():
        cmd.append(str(itex_path))
    subprocess.run(cmd, check=True)

    out = []
    for i in range(len(poses_c2w)):
        bgra = np.fromfile(str(splat_path) + str(i) + ".bgra", dtype=np.uint8).reshape(H, W, 4)
        rgb = bgra[:, :, 2::-1].copy()
        geom = np.fromfile(str(splat_path) + str(i) + ".geom", dtype=np.float32).reshape(H, W, 4)
        out.append((rgb, geom[..., 0].copy(), geom[..., 1].copy(), geom[..., 2].copy(), geom[..., 3].copy()))
    return out


def _norm_ocr_alnum(text: str) -> str:
    return "".join(ch.upper() for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def _semi_global_edit_distance(ref: str, pred: str) -> int:
    """Minimum Levenshtein distance between `ref` and any contiguous substring of `pred`."""
    m, n = len(ref), len(pred)
    if m == 0:
        return 0
    if n == 0:
        return m
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        rc = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == pred[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return min(prev)


def score_ocr_text(pred: str, gt_text: str) -> float:
    """Character accuracy in [0, 1]. Supports `|`-separated target phrases for multi-line ROIs."""
    if "|" not in gt_text:
        return char_accuracy(pred, gt_text)
    phrases = [_norm_ocr_alnum(p) for p in gt_text.split("|") if _norm_ocr_alnum(p)]
    if not phrases:
        return 0.0
    p_norm = _norm_ocr_alnum(pred)
    if not p_norm:
        return 0.0
    total_chars = sum(len(x) for x in phrases)
    total_ed = sum(min(len(x), _semi_global_edit_distance(x, p_norm)) for x in phrases)
    return max(0.0, 1.0 - total_ed / max(1, total_chars))


def _default_roi(w: int, h: int) -> list[int]:
    cw = ((w // 3) // 8) * 8
    ch = ((h // 3) // 8) * 8
    x0 = (((w - cw) // 2) // 8) * 8
    y0 = (((h - ch) // 2) // 8) * 8
    return [x0, y0, x0 + cw, y0 + ch]


def evaluate_paper_model(
    scene_spec: dict,
    ply_path: Path,
    ref_hd: Path,
    eval_depth_dir: Path,
    plan: dict,
    out_dir: Path,
    render_bin: Path,
    shader_path: Path,
    ocr_bin: Path,
    arm: str,
    seed: int,
    itex_path: Path | None = None,
    align_poses: bool = True,
) -> dict:
    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = scene_spec.get("roi") or _default_roi(W, H)
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    gt_text = str(scene_spec.get("gt_text") or "")
    rot_ccw = int(scene_spec.get("rotate_ccw") or 0)
    ruler_specs = scene_spec.get("rulers") or ([scene_spec["ruler"]] if scene_spec.get("ruler") else [])

    # Pack single-file model (IRGS v3 for textured arms, IRGS v2 for plain/Brush)
    single_file = out_dir / "model_single.splat"
    if itex_path is not None and itex_path.exists():
        has_sh3 = arm != "e07_compact_sh0"
        v3_info = pack_irgs_v3(ply_path, single_file, itex_path=itex_path, has_sh3=has_sh3)
        single_mib = float(v3_info["size_mib"])
        single_sha = v3_info["sha256"]
        single_fmt = "irgs3_sh3" if has_sh3 else "irgs3_sh0"
    else:
        convert_ply_to_splat(ply_path, single_file, format_mode="irgs2")
        single_mib = float(single_file.stat().st_size / (1024 * 1024))
        single_sha = hashlib.sha256(single_file.read_bytes()).hexdigest()
        single_fmt = "irgs2"

    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td)
        splat2 = tmp / "eval.splat"
        convert_ply_to_splat(ply_path, splat2, format_mode="irgs2")
        xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]

        eval_depths = []
        actuals = []
        raw_poses = []
        for i, f in enumerate(frames):
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            eval_depths.append((ed["z"], ed["conf"]))
            with Image.open(ref_hd / f["file_path"]) as photo:
                actuals.append(np.asarray(photo.convert("RGB")))
            c2w = np.array(f["transform_matrix"], dtype=np.float64)
            c2w[3, :] = [0, 0, 0, 1]
            raw_poses.append(c2w)

        raw_renders = _render_views_metal(splat2, xyz, raw_poses, frames, eval_depths, render_bin, shader_path, itex_path)

        # Frozen-scene test-time pose alignment
        aligned_poses = []
        align_diags = []
        for i, f in enumerate(frames):
            rgb, pred_z, _, pred_a, _ = raw_renders[i]
            if align_poses:
                c2w_al, diag = align_eval_pose_frozen_scene(
                    rgb, pred_z, pred_a, actuals[i], raw_poses[i],
                    (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"])),
                )
            else:
                c2w_al, diag = raw_poses[i], dict(aligned=False, reason="disabled", inliers=0, shift_mm=0.0, shift_deg=0.0)
            aligned_poses.append(c2w_al)
            align_diags.append(diag)

        any_aligned = any(d["aligned"] for d in align_diags)
        if any_aligned:
            aligned_renders = _render_views_metal(
                splat2, xyz, aligned_poses, frames, eval_depths, render_bin, shader_path, itex_path
            )
        else:
            aligned_renders = raw_renders

        # Save upright ROI crops & run batch non-generative Apple Vision OCR
        ocr_paths = []
        for i in range(len(frames)):
            rgb_raw = raw_renders[i][0]
            rgb_al = aligned_renders[i][0]
            actual = actuals[i]

            roi_raw_im = Image.fromarray(rgb_raw[ry0:ry1, rx0:rx1])
            roi_al_im = Image.fromarray(rgb_al[ry0:ry1, rx0:rx1])
            if rot_ccw:
                roi_raw_im = roi_raw_im.rotate(rot_ccw, expand=True)
                roi_al_im = roi_al_im.rotate(rot_ccw, expand=True)
            roi_raw_im.save(out_dir / f"roi{i}.png")
            roi_al_im.save(out_dir / f"roi_aligned{i}.png")

            gt_roi_p = ref_hd / f"gt_roi{i}.png"
            if not gt_roi_p.exists():
                gt_roi_im = Image.fromarray(actual[ry0:ry1, rx0:rx1])
                if rot_ccw:
                    gt_roi_im = gt_roi_im.rotate(rot_ccw, expand=True)
                gt_roi_im.save(gt_roi_p)

            Image.fromarray(rgb_raw).resize((960, 720), Image.Resampling.LANCZOS).save(out_dir / f"view{i}.png")
            gt_prev = ref_hd / f"gt_view{i}.png"
            if not gt_prev.exists():
                Image.fromarray(actual).resize((960, 720), Image.Resampling.LANCZOS).save(gt_prev)

            if gt_text:
                p_raw = tmp / f"ocr_raw_{i}.png"
                p_al = tmp / f"ocr_al_{i}.png"
                roi_raw_im.save(p_raw)
                roi_al_im.save(p_al)
                ocr_paths.extend([str(p_raw), str(p_al)])

        ocr_map = {}
        if gt_text and ocr_paths:
            raw_ocr = subprocess.check_output([str(ocr_bin)] + ocr_paths, text=True)
            for item in json.loads(raw_ocr):
                ocr_map[item["path"]] = " ".join(line["text"] for line in item["lines"])

        views_out = []
        for i, f in enumerate(frames):
            rgb, pred_z, pred_std, pred_a, pred_fa = raw_renders[i]
            rgb_al, pred_z_al, _, _, _ = aligned_renders[i]
            actual = actuals[i]
            gz_low, gc_low = eval_depths[i]
            intr = (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"]))

            m = evaluate_e03_frame(rgb, pred_a, pred_z, pred_fa, actual, gz_low, gc_low, intr, crop=(rx0, ry0, rx1, ry1))
            gt_roi = actual[ry0:ry1, rx0:rx1]
            pr_roi = rgb[ry0:ry1, rx0:rx1]
            gt_mag, _, _ = sobel_magnitude(gt_roi)
            pr_mag, _, _ = sobel_magnitude(pr_roi)
            e_mask = gt_mag >= np.percentile(gt_mag, 90)
            roi_sharp = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
            roi_w = measure_edge_width_10_90(gt_roi, pr_roi)

            # Aligned visual metrics
            al_full = score_rgb(rgb_al, actual)
            al_crop = score_rgb(rgb_al[ry0:ry1, rx0:rx1], gt_roi)
            raw_lpips = compute_lpips(rgb, actual)
            al_lpips = compute_lpips(rgb_al, actual)

            ocr_raw_str = ocr_map.get(str(tmp / f"ocr_raw_{i}.png"), "")
            ocr_al_str = ocr_map.get(str(tmp / f"ocr_al_{i}.png"), "")
            ocr_raw_acc = score_ocr_text(ocr_raw_str, gt_text) * 100.0 if gt_text else None
            ocr_al_acc = score_ocr_text(ocr_al_str, gt_text) * 100.0 if gt_text else None

            # Optional physical ruler scale error (mm) on S2 desk_manual
            ruler_errs = []
            for rspec in ruler_specs:
                if int(rspec.get("frame_index", 0)) == i:
                    rm = measure_ruler_scale_mm(pred_z, tuple(rspec["p1"]), tuple(rspec["p2"]), intr, float(rspec["true_mm"]))
                    gz_hi = upsample_nearest_grid(np.where(np.isfinite(gz_low), gz_low, 0.0), H, W)
                    rm_lidar = measure_ruler_scale_mm(gz_hi, tuple(rspec["p1"]), tuple(rspec["p2"]), intr, float(rspec["true_mm"]))
                    rm["lidar_err_mm"] = rm_lidar["abs_err_mm"]
                    ruler_errs.append(rm)

            m["frame"] = plan["evaluation"][i]
            m["lpips"] = raw_lpips
            m["aligned"] = dict(
                full=al_full,
                crop=al_crop,
                lpips=al_lpips,
                pose_align=align_diags[i],
                ocr_text=ocr_al_str,
                ocr_acc_pct=ocr_al_acc,
            )
            m["roi_sharpness"] = roi_sharp
            m["roi_edge_width"] = roi_w
            m["ocr_text"] = ocr_raw_str
            m["ocr_acc_pct"] = ocr_raw_acc
            m["ruler_measurements"] = ruler_errs
            m["ruler_err_mm"] = float(median([r["abs_err_mm"] for r in ruler_errs if r["abs_err_mm"] is not None])) if any(
                r["abs_err_mm"] is not None for r in ruler_errs
            ) else None
            views_out.append(m)

            _, _, _, safe_low = depth_discontinuity_mask(gz_low, gc_low, min_conf=2, dilate=1)
            safe_hi = upsample_nearest_grid(safe_low, H, W)
            gz_hi = upsample_nearest_grid(np.where(np.isfinite(gz_low), gz_low, 0.0), H, W)
            _colorize_depth_err(pred_z, pred_a, gz_hi, safe_hi).resize((960, 720), Image.Resampling.NEAREST).save(out_dir / f"derr{i}.png")
            _colorize_floaters(rgb, pred_fa, safe_hi).resize((960, 720), Image.Resampling.BILINEAR).save(out_dir / f"floater{i}.png")

    result = dict(
        arm=arm,
        seed=seed,
        eval_resolution=[W, H],
        splats=int(len(xyz)),
        single_format=single_fmt,
        single_file_mib=single_mib,
        single_file_sha256=single_sha,
        irgs2_mib=single_mib,
        views=views_out,
    )
    (out_dir / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return result


def aggregate_paper_case(case_dir: Path, arms: list[str], seeds: list[int]) -> dict:
    extractors = {
        "psnr_db": lambda v: v["full"]["psnr_db"],
        "ssim": lambda v: v["full"]["ssim"],
        "lpips": lambda v: v.get("lpips"),
        "aligned_psnr_db": lambda v: v["aligned"]["full"]["psnr_db"],
        "aligned_ssim": lambda v: v["aligned"]["full"]["ssim"],
        "aligned_lpips": lambda v: v["aligned"].get("lpips"),
        "pose_shift_mm": lambda v: v["aligned"]["pose_align"].get("shift_mm"),
        "roi_psnr_db": lambda v: v["crop"]["psnr_db"],
        "aligned_roi_psnr_db": lambda v: v["aligned"]["crop"]["psnr_db"],
        "roi_sharpness": lambda v: v["roi_sharpness"],
        "roi_edge_width_px": lambda v: v["roi_edge_width"]["pred_width_px"],
        "ocr_acc_pct": lambda v: v["ocr_acc_pct"],
        "aligned_ocr_acc_pct": lambda v: v["aligned"]["ocr_acc_pct"],
        "floater_pct": lambda v: v["floater_pct"],
        "depth_med_mm": lambda v: v["depth_c2_safe"]["med_mm"],
        "plane_gt_rms_mm": lambda v: v["plane"]["plane_to_gt_rms_mm"],
        "ruler_err_mm": lambda v: v.get("ruler_err_mm"),
    }
    summary = {}
    for arm in arms:
        runs, elapsed, splats, mib, rss = [], [], [], [], []
        for seed in seeds:
            folder = case_dir / f"{arm}_{seed}"
            data = json.loads((folder / "scores.json").read_text())
            runs.append(data["views"])
            splats.append(data["splats"])
            mib.append(data["single_file_mib"])
            st = json.loads((folder / "stats.json").read_text())
            elapsed.append(st["elapsed_sec"])
            if "peak_rss_mib" in st:
                rss.append(st["peak_rss_mib"])
        metrics = {}
        for key, fn in extractors.items():
            by_seed, all_vals = [], []
            for run in runs:
                vals = [fn(v) for v in run if fn(v) is not None]
                if vals:
                    by_seed.append(median(vals))
                    all_vals.extend(vals)
            metrics[key] = (
                dict(
                    median=float(median(by_seed)),
                    by_seed=[float(x) for x in by_seed],
                    low=float(min(all_vals)),
                    high=float(max(all_vals)),
                )
                if by_seed
                else dict(median=None, by_seed=[], low=None, high=None)
            )
        summary[arm] = dict(
            label=PAPER_ARM_LABELS.get(arm, arm),
            metrics=metrics,
            runs=runs,
            median_sec=float(median(elapsed)),
            median_splats=int(median(splats)),
            median_irgs2_mib=float(median(mib)),
            median_single_mib=float(median(mib)),
            peak_rss_mib=float(max(rss)) if rss else None,
        )
    return summary


def _fmt_med_range(entry: dict | None, decimals: int = 2, suffix: str = "") -> str:
    if not entry or entry.get("median") is None:
        return "---"
    med = entry["median"]
    lo = entry["low"]
    hi = entry["high"]
    return f"{med:.{decimals}f}{suffix} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def export_latex_tables(cases: list[dict], out_path: Path) -> str:
    """Generate Overleaf-compatible booktabs LaTeX tables matching docs/reconstruction/paper_plan.md."""
    lines = [
        "% Auto-generated by tools/experiments/paper_eval_mac.py (cross-seed median [min, max])",
        "% Requires \\usepackage{booktabs}",
        "",
    ]
    for case in cases:
        cname = case["case"].replace("_", r"\_")
        lines.append(r"\begin{table*}[t]")
        lines.append(r"\centering")
        lines.append(f"\\caption{{Quantitative evaluation on \\texttt{{{cname}}} (3 seeds, median [min, max]).}}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{lcccccccccc}")
        lines.append(r"\toprule")
        lines.append(
            r"Method & PSNR (Raw) $\uparrow$ & PSNR (Aligned) $\uparrow$ & SSIM (Aligned) $\uparrow$ & "
            r"LPIPS (Al.) $\downarrow$ & OCR \% (Vision) $\uparrow$ & Edge W. px $\downarrow$ & "
            r"Floater \% $\downarrow$ & Depth / Plane mm $\downarrow$ & Size MiB & Time s \\"
        )
        lines.append(r"\midrule")
        for arm in case["arms"]:
            s = case["summary"][arm]
            m = s["metrics"]
            label = s["label"].replace("_", r"\_").replace("%", r"\%")
            psnr_raw = _fmt_med_range(m["psnr_db"], 2)
            psnr_al = _fmt_med_range(m["aligned_psnr_db"], 2)
            ssim_al = f"{m['aligned_ssim']['median']:.3f}" if m["aligned_ssim"]["median"] is not None else "---"
            lpips_al = f"{m['aligned_lpips']['median']:.3f}" if m["aligned_lpips"]["median"] is not None else "---"
            ocr = _fmt_med_range(m["aligned_ocr_acc_pct"], 1) if m["aligned_ocr_acc_pct"]["median"] is not None else "---"
            ew = f"{m['roi_edge_width_px']['median']:.2f}" if m["roi_edge_width_px"]["median"] is not None else "---"
            fl = f"{m['floater_pct']['median']:.2f}" if m["floater_pct"]["median"] is not None else "---"
            z_mm = f"{m['depth_med_mm']['median']:.1f}" if m["depth_med_mm"]["median"] is not None else "---"
            p_mm = f"{m['plane_gt_rms_mm']['median']:.1f}" if m["plane_gt_rms_mm"]["median"] is not None else "---"
            size_mib = f"{s['median_single_mib']:.1f}"
            sec = f"{s['median_sec']:.0f}"
            lines.append(
                f"{label} & {psnr_raw} & {psnr_al} & {ssim_al} & {lpips_al} & {ocr} & {ew} & {fl} & "
                f"{z_mm} / {p_mm} & {size_mib} & {sec} \\\\"
            )
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}}")
        lines.append(r"\end{table*}")
        lines.append("")

    tex = "\n".join(lines)
    out_path.write_text(tex, encoding="utf8")
    return tex


def run_paper_scene(
    name: str,
    scan_path: Path,
    out_root: Path,
    scene_spec: dict,
    steps: int,
    seeds: list[int],
    include_brush: bool,
    arms: list[str],
    bins,
    align_poses: bool = True,
) -> dict:
    trainer_bin, render_bin, shader_path, ocr_bin = bins
    case_dir = out_root / name
    case_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    split_path = case_dir / "split.json"
    cloud_path = case_dir / "points3d.ply"
    if split_path.exists() and cloud_path.exists():
        plan = json.loads(split_path.read_text())
    else:
        plan, cloud_path = build_leak_free_split(
            scan_path,
            case_dir,
            eval_indices=scene_spec.get("eval_indices"),
            eval_count=int(scene_spec.get("eval_count", 3)),
            max_train=int(scene_spec.get("max_train", 40)),
        )
    (case_dir / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False))

    ds_dirs, brush_ds, ref_hd, eval_depth_dir, still_audit = prepare_hd_case(scan_path, plan, cloud_path, case_dir)
    all_arms = (["brush_hd"] if include_brush else []) + arms

    for seed in seeds:
        for arm in all_arms:
            run_dir = case_dir / f"{arm}_{seed}"
            if (run_dir / "scores.json").exists():
                print(f"[skip] {name}/{arm}_{seed}", flush=True)
                continue
            print(f"[run ] {name}/{arm}_{seed}...", flush=True)
            if arm == "brush_hd":
                ply, itex = train_brush_hd(brush_ds, run_dir, steps, seed, width=1280), None
            else:
                acfg = HD_ARMS[arm]
                ply, itex = train_metal_hd(trainer_bin, ds_dirs[acfg["ds_key"]], run_dir, acfg, steps, seed)
            res = evaluate_paper_model(
                scene_spec,
                ply,
                ref_hd,
                eval_depth_dir,
                plan,
                run_dir,
                render_bin,
                shader_path,
                ocr_bin,
                arm,
                seed,
                itex_path=itex,
                align_poses=align_poses,
            )
            m0 = res["views"][0]
            print(
                f"       rawPSNR={m0['full']['psnr_db']:.2f}dB alignedPSNR={m0['aligned']['full']['psnr_db']:.2f}dB "
                f"Float={m0['floater_pct']:.2f}% Z={m0['depth_c2_safe']['med_mm']:.1f}mm "
                f"size={res['single_file_mib']:.1f}MiB",
                flush=True,
            )

    summary = aggregate_paper_case(case_dir, all_arms, seeds)
    frames_meta = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    W, H = int(frames_meta[0]["w"]), int(frames_meta[0]["h"])
    payload = dict(
        case=name,
        steps=steps,
        seeds=seeds,
        ids=plan["evaluation"],
        roi_cfg=dict(
            roi=scene_spec.get("roi") or _default_roi(W, H),
            gt_text=scene_spec.get("gt_text") or "",
            rotate_ccw=int(scene_spec.get("rotate_ccw") or 0),
        ),
        still_audit=still_audit,
        arms=all_arms,
        summary=summary,
    )
    (case_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Unused private output directory")
    parser.add_argument(
        "--scene",
        action="append",
        required=True,
        help="Scene spec: name:scan.iroomscan[:scene_spec.json]",
    )
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--arms", default=",".join(DEFAULT_PAPER_ARMS))
    parser.add_argument("--include-brush", action="store_true")
    parser.add_argument("--no-pose-align", action="store_true")
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    bins = build_hd_binaries(out_root / "_bin")

    cases = []
    for raw in args.scene:
        parts = raw.split(":")
        if len(parts) < 2:
            raise SystemExit(f"Invalid --scene format (expected name:scan[:spec.json]): {raw}")
        name = parts[0]
        scan_p = Path(parts[1]).resolve()
        spec = json.loads(Path(parts[2]).read_text(encoding="utf8")) if len(parts) >= 3 and parts[2] else {}
        cases.append(
            run_paper_scene(
                name,
                scan_p,
                out_root,
                spec,
                args.steps,
                seeds,
                args.include_brush,
                arms,
                bins,
                align_poses=not args.no_pose_align,
            )
        )

    (out_root / "paper_results.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    export_latex_tables(cases, out_root / "tables.tex")
    tpl = Path(__file__).with_name("hd_texture.html").read_text(encoding="utf8")
    (out_root / "compare.html").write_text(
        tpl.replace("__DATA__", json.dumps(cases, ensure_ascii=False).replace("<", r"\u003c")), encoding="utf8"
    )
    print(f"Wrote paper evaluation results -> {out_root / 'paper_results.json'}, {out_root / 'tables.tex'}, {out_root / 'compare.html'}")


if __name__ == "__main__":
    main()
