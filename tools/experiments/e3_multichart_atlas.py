"""E3-MultiChart: Iterative RANSAC multi-plane physical-mm/texel UV atlas + Z-buffered compositing.

Addresses the single-plane parallax tearing boundary observed in E3v2/E3v3 on non-coplanar
indoor scenes (e.g. elevated 3 cm pillbox on S2_tea_table, stepped book spines on S1_bookshelf):
  1. Zero-leakage input: reads ONLY training COLMAP reconstruction + training 4K stills
     from `colmap_full4k/` (never inspects `eval_heldout/` during fitting or baking).
  2. Iterative seeded RANSAC extracts up to K distinct planes with tight inlier threshold
     (default 5 mm) so parallel height-stepped surfaces (e.g. table vs +3 cm box top) split
     into separate charts.
  3. Tangent-frame 2D occupancy support masks (grid-binned, hole-filled, lightly dilated)
     prevent planes from extrapolating into empty space or across 3D clutter.
  4. Physical-mm/texel baking from sharp 4K training stills with exact multi-chart
     Z-buffer occlusion testing during BOTH baking and held-out rendering.
  5. Real disk serialization round-trip (JPEG-95 + lossless PNG mask + JSON metadata):
     clears memory and reloads from disk before rendering held-out views.
  6. Seamless fallback compositing over a background Gaussian render where no chart hits.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


@dataclass
class PlaneChart:
    chart_id: int
    origin: np.ndarray        # (3,) world point on plane
    u_axis: np.ndarray        # (3,) unit tangent u
    v_axis: np.ndarray        # (3,) unit tangent v
    normal: np.ndarray        # (3,) unit normal facing cameras
    u_min: float              # meters
    v_min: float              # meters
    texel_m: float            # meters per texel
    width: int
    height: int
    inlier_count: int
    rgb: np.ndarray | None = None    # (H, W, 3) uint8
    mask: np.ndarray | None = None   # (H, W) bool

    def to_meta(self) -> dict[str, Any]:
        return {
            "chart_id": int(self.chart_id),
            "origin": self.origin.tolist(),
            "u_axis": self.u_axis.tolist(),
            "v_axis": self.v_axis.tolist(),
            "normal": self.normal.tolist(),
            "u_min": float(self.u_min),
            "v_min": float(self.v_min),
            "texel_m": float(self.texel_m),
            "width": int(self.width),
            "height": int(self.height),
            "inlier_count": int(self.inlier_count),
        }

    @classmethod
    def from_meta(cls, d: dict[str, Any]) -> "PlaneChart":
        return cls(
            chart_id=int(d["chart_id"]),
            origin=np.asarray(d["origin"], dtype=np.float64),
            u_axis=np.asarray(d["u_axis"], dtype=np.float64),
            v_axis=np.asarray(d["v_axis"], dtype=np.float64),
            normal=np.asarray(d["normal"], dtype=np.float64),
            u_min=float(d["u_min"]),
            v_min=float(d["v_min"]),
            texel_m=float(d["texel_m"]),
            width=int(d["width"]),
            height=int(d["height"]),
            inlier_count=int(d["inlier_count"]),
        )


def _make_plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = normal / max(float(np.linalg.norm(normal)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(n, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return u, v


def _fit_plane_svd(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    n = vt[-1]
    n /= max(float(np.linalg.norm(n)), 1e-12)
    return centroid, n


def _filter_largest_components_2d(
    occ: np.ndarray,
    min_cells: int = 2,
    keep_top_k: int = 3,
) -> np.ndarray:
    """Keep up to `keep_top_k` connected components with at least `min_cells` occupied cells."""
    h, w = occ.shape
    visited = np.zeros_like(occ, dtype=bool)
    comps: list[list[tuple[int, int]]] = []
    for y in range(h):
        for x in range(w):
            if not occ[y, x] or visited[y, x]:
                continue
            q: deque[tuple[int, int]] = deque([(y, x)])
            visited[y, x] = True
            comp: list[tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                comp.append((cy, cx))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and occ[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if len(comp) >= min_cells:
                comps.append(comp)
    if not comps:
        return occ.copy()
    comps.sort(key=len, reverse=True)
    out = np.zeros_like(occ, dtype=bool)
    for comp in comps[:keep_top_k]:
        for cy, cx in comp:
            out[cy, cx] = True
    return out


def _binary_dilate_2d(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    out = mask.copy()
    h, w = mask.shape
    for _ in range(radius):
        cur = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                sy0 = max(0, -dy)
                sy1 = min(h, h - dy)
                sx0 = max(0, -dx)
                sx1 = min(w, w - dx)
                out[sy0 + dy:sy1 + dy, sx0 + dx:sx1 + dx] |= cur[sy0:sy1, sx0:sx1]
    return out


def _binary_fill_small_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background holes not connected to the image border."""
    h, w = mask.shape
    bg = ~mask
    ext = np.zeros_like(bg, dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg[0, x] and not ext[0, x]:
            ext[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not ext[h - 1, x]:
            ext[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not ext[y, 0]:
            ext[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not ext[y, w - 1]:
            ext[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not ext[ny, nx]:
                ext[ny, nx] = True
                q.append((ny, nx))
    return ~ext


def _planes_are_distinct(
    origin: np.ndarray,
    normal: np.ndarray,
    existing: list[PlaneChart],
    min_angle_deg: float = 22.0,
    min_parallel_offset_m: float = 0.018,
    parallel_angle_deg: float = 12.0,
) -> bool:
    """Reject tilted sliver planes that slice diagonally through an existing chart.

    Accept a candidate plane only if it is either clearly non-parallel (>= min_angle_deg)
    OR nearly parallel (<= parallel_angle_deg) with a distinct physical step (>= min_parallel_offset_m).
    """
    cos_min = math.cos(math.radians(min_angle_deg))
    cos_par = math.cos(math.radians(parallel_angle_deg))
    for ch in existing:
        c = abs(float(np.dot(normal, ch.normal)))
        if c <= cos_min:
            continue
        if c >= cos_par:
            step = abs(float(np.dot(origin - ch.origin, ch.normal)))
            if step >= min_parallel_offset_m:
                continue
        return False
    return True


def extract_multichart_planes(
    points: np.ndarray,
    cam_centers: np.ndarray,
    *,
    max_planes: int = 6,
    dist_thresh_m: float = 0.008,
    min_inliers: int = 250,
    ransac_iters: int = 600,
    texel_mm: float = 0.45,
    max_chart_dim: int = 2800,
    support_bin_m: float = 0.025,
    support_dilate: int = 1,
    min_angle_deg: float = 22.0,
    min_parallel_offset_m: float = 0.018,
    keep_top_k_comp: int = 2,
    seed: int = 42,
) -> list[PlaneChart]:
    """Iteratively extract distinct planar charts (including parallel stepped planes)."""
    rng = np.random.default_rng(seed)
    pts = np.asarray(points, dtype=np.float64)
    cam_mean = np.asarray(cam_centers, dtype=np.float64).mean(axis=0)
    remaining_idx = np.arange(len(pts))
    charts: list[PlaneChart] = []

    max_attempts = max_planes * 3
    for _attempt in range(max_attempts):
        if len(charts) >= max_planes or len(remaining_idx) < min_inliers:
            break
        cid = len(charts)
        cur_pts = pts[remaining_idx]
        n_cur = len(cur_pts)
        best_inliers: np.ndarray | None = None
        best_count = 0

        # Vectorized chunked RANSAC sampling
        batch = 120
        for start in range(0, ransac_iters, batch):
            m = min(batch, ransac_iters - start)
            idx3 = np.column_stack([
                rng.integers(0, n_cur, size=m),
                rng.integers(0, n_cur, size=m),
                rng.integers(0, n_cur, size=m),
            ])
            p0 = cur_pts[idx3[:, 0]]
            p1 = cur_pts[idx3[:, 1]]
            p2 = cur_pts[idx3[:, 2]]
            normals = np.cross(p1 - p0, p2 - p0)
            norms = np.linalg.norm(normals, axis=1)
            valid = norms > 1e-6
            if not np.any(valid):
                continue
            normals = normals[valid] / norms[valid, None]
            p0 = p0[valid]
            ds = -np.sum(normals * p0, axis=1)
            # Sample subset for fast screening if cloud is huge
            if n_cur > 12000:
                sub = rng.choice(n_cur, size=12000, replace=False)
                test_pts = cur_pts[sub]
            else:
                test_pts = cur_pts
            dists = np.abs(test_pts @ normals.T + ds[None, :])
            counts = np.sum(dists <= dist_thresh_m, axis=0)
            j = int(np.argmax(counts))
            if int(counts[j]) > best_count:
                # Re-score on full cur_pts for exactness
                full_d = np.abs(cur_pts @ normals[j] + ds[j])
                inl = full_d <= dist_thresh_m
                cnt = int(inl.sum())
                if cnt > best_count:
                    best_count = cnt
                    best_inliers = inl

        if best_inliers is None or best_count < min_inliers:
            break

        # Refine plane via SVD + one re-selection pass
        inlier_pts = cur_pts[best_inliers]
        origin, normal = _fit_plane_svd(inlier_pts)
        d_ref = np.abs((cur_pts - origin) @ normal)
        refined_mask = d_ref <= dist_thresh_m
        if int(refined_mask.sum()) < min_inliers:
            break
        inlier_pts = cur_pts[refined_mask]
        origin, normal = _fit_plane_svd(inlier_pts)
        # Re-orient normal toward average camera center
        if float(np.dot(cam_mean - origin, normal)) < 0.0:
            normal = -normal

        if not _planes_are_distinct(
            origin, normal, charts,
            min_angle_deg=min_angle_deg,
            min_parallel_offset_m=min_parallel_offset_m,
        ):
            # Drop near-coplanar sliver points so search advances to genuinely distinct planes
            remaining_idx = remaining_idx[~refined_mask]
            continue

        u_axis, v_axis = _make_plane_basis(normal)
        rel = inlier_pts - origin
        us = rel @ u_axis
        vs = rel @ v_axis

        # Robust 2D occupancy support mask in physical bins
        u_lo, u_hi = float(np.percentile(us, 2.0)), float(np.percentile(us, 98.0))
        v_lo, v_hi = float(np.percentile(vs, 2.0)), float(np.percentile(vs, 98.0))
        span_u = max(u_hi - u_lo, support_bin_m)
        span_v = max(v_hi - v_lo, support_bin_m)
        bu = max(2, int(math.ceil(span_u / support_bin_m)))
        bv = max(2, int(math.ceil(span_v / support_bin_m)))
        occ = np.zeros((bv, bu), dtype=bool)
        iu = np.clip(((us - u_lo) / support_bin_m).astype(np.int32), 0, bu - 1)
        iv = np.clip(((vs - v_lo) / support_bin_m).astype(np.int32), 0, bv - 1)
        occ[iv, iu] = True
        occ = _filter_largest_components_2d(occ, min_cells=3, keep_top_k=keep_top_k_comp)
        occ = _binary_fill_small_holes(occ)
        if support_dilate > 0:
            occ = _binary_dilate_2d(occ, radius=support_dilate)

        # Tighten bounds to kept occupancy cells
        ys, xs = np.nonzero(occ)
        if len(xs) == 0:
            remaining_idx = remaining_idx[~refined_mask]
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        occ = occ[y0:y1, x0:x1]
        u_min = u_lo + x0 * support_bin_m
        v_min = v_lo + y0 * support_bin_m
        u_max = u_lo + x1 * support_bin_m
        v_max = v_lo + y1 * support_bin_m
        chart_w_m = u_max - u_min
        chart_h_m = v_max - v_min

        # Allocate physical mm/texel resolution (capped at max_chart_dim)
        texel_m = max(texel_mm * 1e-3, max(chart_w_m, chart_h_m) / max(1, max_chart_dim))
        cw = max(8, int(math.ceil(chart_w_m / texel_m)))
        ch = max(8, int(math.ceil(chart_h_m / texel_m)))

        # Resample 2D occupancy support mask onto texel grid (nearest bin)
        tu = (np.arange(cw, dtype=np.float64) + 0.5) * texel_m + u_min
        tv = (np.arange(ch, dtype=np.float64) + 0.5) * texel_m + v_min
        bx = np.clip(((tu - u_min) / support_bin_m).astype(np.int32), 0, occ.shape[1] - 1)
        by = np.clip(((tv - v_min) / support_bin_m).astype(np.int32), 0, occ.shape[0] - 1)
        mask_hi = occ[by[:, None], bx[None, :]].copy()

        charts.append(PlaneChart(
            chart_id=cid,
            origin=origin,
            u_axis=u_axis,
            v_axis=v_axis,
            normal=normal,
            u_min=u_min,
            v_min=v_min,
            texel_m=texel_m,
            width=cw,
            height=ch,
            inlier_count=int(refined_mask.sum()),
            rgb=np.zeros((ch, cw, 3), dtype=np.uint8),
            mask=mask_hi,
        ))
        # Remove plane inliers so subsequent iterations discover parallel/secondary planes
        remaining_idx = remaining_idx[~refined_mask]

    return charts


def _chart_world_points(chart: PlaneChart) -> np.ndarray:
    """Return (H, W, 3) world positions of every texel center."""
    u = chart.u_min + (np.arange(chart.width, dtype=np.float64) + 0.5) * chart.texel_m
    v = chart.v_min + (np.arange(chart.height, dtype=np.float64) + 0.5) * chart.texel_m
    return (
        chart.origin[None, None, :]
        + u[None, :, None] * chart.u_axis[None, None, :]
        + v[:, None, None] * chart.v_axis[None, None, :]
    )


def _bilinear_sample(img: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
    """Bilinear sample (H, W, 3) float/uint8 image at continuous pixel coords (ux, vy)."""
    h, w = img.shape[:2]
    x0 = np.floor(ux).astype(np.int32)
    y0 = np.floor(vy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    wx = (ux - x0)[..., None].astype(np.float32)
    wy = (vy - y0)[..., None].astype(np.float32)
    c00 = img[y0c, x0c].astype(np.float32)
    c10 = img[y0c, x1].astype(np.float32)
    c01 = img[y1, x0c].astype(np.float32)
    c11 = img[y1, x1].astype(np.float32)
    return (1 - wy) * ((1 - wx) * c00 + wx * c10) + wy * ((1 - wx) * c01 + wx * c11)


def _ray_hits_any_closer_chart(
    cam_center: np.ndarray,
    target_pts: np.ndarray,
    target_t: np.ndarray,
    target_chart_id: int,
    charts: list[PlaneChart],
    eps_m: float = 0.008,
) -> np.ndarray:
    """Return bool mask of target points occluded by any closer valid texel on another chart."""
    occluded = np.zeros(len(target_pts), dtype=bool)
    dirs = target_pts - cam_center[None, :]  # t=1 at target_pts
    for ch in charts:
        if ch.chart_id == target_chart_id or ch.mask is None:
            continue
        denom = dirs @ ch.normal
        # Must hit front/back side within [eps, 1 - eps_t]
        num = float(np.dot(ch.origin - cam_center, ch.normal))
        valid_d = np.abs(denom) > 1e-6
        if not np.any(valid_d):
            continue
        t = np.full(len(target_pts), np.inf, dtype=np.float64)
        t[valid_d] = num / denom[valid_d]
        min_t_margin = eps_m / np.maximum(target_t, 1e-6)
        closer = (t > 0.05) & (t < (1.0 - min_t_margin)) & (~occluded)
        if not np.any(closer):
            continue
        hit_idx = np.nonzero(closer)[0]
        hits = cam_center[None, :] + t[hit_idx, None] * dirs[hit_idx]
        rel = hits - ch.origin[None, :]
        ix = np.floor(((rel @ ch.u_axis) - ch.u_min) / ch.texel_m).astype(np.int32)
        iy = np.floor(((rel @ ch.v_axis) - ch.v_min) / ch.texel_m).astype(np.int32)
        inb = (ix >= 0) & (ix < ch.width) & (iy >= 0) & (iy < ch.height)
        if np.any(inb):
            hi_inb = hit_idx[inb]
            occluded[hi_inb[ch.mask[iy[inb], ix[inb]]]] = True
    return occluded


def bake_multichart_textures(
    charts: list[PlaneChart],
    views: list[dict[str, Any]],
    *,
    top_k: int = 4,
    min_cos_theta: float = 0.35,
    occlusion_eps_m: float = 0.008,
) -> dict[str, Any]:
    """Bake Top-K sharpest unoccluded training 4K views onto each plane chart."""
    t0 = time.time()
    n_views = len(views)
    # Precompute sharp-ness proxy per training image (Laplacian variance on 640px downscale)
    sharp_scores: list[float] = []
    for vw in views:
        arr = vw["image"]
        step = max(1, min(arr.shape[0], arr.shape[1]) // 480)
        g = (0.299 * arr[::step, ::step, 0] + 0.587 * arr[::step, ::step, 1] + 0.114 * arr[::step, ::step, 2]).astype(np.float32)
        lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        sharp_scores.append(max(1.0, float(np.var(lap))))
    sharp_med = float(np.median(sharp_scores)) if sharp_scores else 1.0
    sharp_weights = [float(np.clip(s / max(sharp_med, 1e-6), 0.3, 3.0)) for s in sharp_scores]

    stats_charts: list[dict[str, Any]] = []
    for ch in charts:
        assert ch.mask is not None
        ys, xs = np.nonzero(ch.mask)
        if len(xs) == 0:
            continue
        # Only process occupied texels for speed & zero waste
        world_pts = (
            ch.origin[None, :]
            + (ch.u_min + (xs.astype(np.float64) + 0.5) * ch.texel_m)[:, None] * ch.u_axis[None, :]
            + (ch.v_min + (ys.astype(np.float64) + 0.5) * ch.texel_m)[:, None] * ch.v_axis[None, :]
        )
        m = len(xs)
        k_use = min(max(1, top_k), n_views)
        top_w = np.zeros((m, k_use), dtype=np.float32)
        top_rgb = np.zeros((m, k_use, 3), dtype=np.float32)

        for vi, vw in enumerate(views):
            R = vw["R"]          # (3, 3) w2c_cv
            tvec = vw["t"]       # (3,) w2c_cv
            cam_c = vw["cam_c"]  # (3,) world camera center
            fx, fy, cx, cy = vw["fx"], vw["fy"], vw["cx"], vw["cy"]
            img = vw["image"]
            ih, iw = img.shape[:2]

            xc = world_pts @ R.T + tvec[None, :]
            zc = xc[:, 2]
            in_front = zc > 0.12
            if not np.any(in_front):
                continue
            ux = fx * (xc[:, 0] / np.maximum(zc, 1e-6)) + cx
            vy = fy * (xc[:, 1] / np.maximum(zc, 1e-6)) + cy
            in_img = in_front & (ux >= 1.0) & (ux <= iw - 2.0) & (vy >= 1.0) & (vy <= ih - 2.0)
            if not np.any(in_img):
                continue

            vec_to_cam = cam_c[None, :] - world_pts
            dist = np.linalg.norm(vec_to_cam, axis=1)
            cos_th = (vec_to_cam @ ch.normal) / np.maximum(dist, 1e-6)
            valid = in_img & (cos_th >= min_cos_theta)
            if not np.any(valid):
                continue

            vidx = np.nonzero(valid)[0]
            # Multi-chart front-surface occlusion check
            occ = _ray_hits_any_closer_chart(
                cam_c, world_pts[vidx], dist[vidx], ch.chart_id, charts, eps_m=occlusion_eps_m,
            )
            vidx = vidx[~occ]
            if len(vidx) == 0:
                continue

            # Optical GSD weight * sharpness proxy
            gsd_score = (cos_th[vidx] / np.maximum(dist[vidx], 0.1)) ** 2 * sharp_weights[vi]
            gsd_score = gsd_score.astype(np.float32)

            # Fast Top-K slot replacement where candidate score beats current minimum
            cur_min_slot = np.argmin(top_w[vidx], axis=1)
            cur_min_val = top_w[vidx, cur_min_slot]
            better = gsd_score > cur_min_val
            if not np.any(better):
                continue
            b_idx = vidx[better]
            b_slot = cur_min_slot[better]
            b_score = gsd_score[better]
            sampled = _bilinear_sample(img, ux[b_idx], vy[b_idx])
            top_w[b_idx, b_slot] = b_score
            top_rgb[b_idx, b_slot] = sampled

        # Weighted fusion over Top-K positive slots (drop texels never observed cleanly)
        w_sum = top_w.sum(axis=1)
        has_obs = w_sum > 0.0
        rgb_out = np.zeros((ch.height, ch.width, 3), dtype=np.uint8)
        mask_out = np.zeros((ch.height, ch.width), dtype=bool)
        if np.any(has_obs):
            fused = np.sum(top_rgb[has_obs] * top_w[has_obs, :, None], axis=1) / w_sum[has_obs, None]
            # Note: keep median-gated anti-glare when >= 3 obs
            if k_use >= 3:
                n_obs = np.sum(top_w[has_obs] > 0, axis=1)
                idx_m = np.nonzero(n_obs >= 3)[0]
                if len(idx_m) > 0:
                    hi = np.nonzero(has_obs)[0][idx_m]
                    med_col = np.median(top_rgb[hi], axis=1)
                    diff = np.linalg.norm(top_rgb[hi] - med_col[:, None, :], axis=2)
                    in_w = top_w[hi] * (diff <= 38.0).astype(np.float32)
                    ws_in = in_w.sum(axis=1)
                    keep = ws_in > 0
                    if np.any(keep):
                        fused[idx_m[keep]] = (
                            np.sum(top_rgb[hi[keep]] * in_w[keep, :, None], axis=1) / ws_in[keep, None]
                        )
            rgb_out[ys[has_obs], xs[has_obs]] = np.clip(np.round(fused), 0, 255).astype(np.uint8)
            mask_out[ys[has_obs], xs[has_obs]] = True
        ch.rgb = rgb_out
        ch.mask = mask_out
        stats_charts.append({
            "chart_id": ch.chart_id,
            "size": [ch.width, ch.height],
            "texel_mm": round(ch.texel_m * 1000.0, 3),
            "inliers": ch.inlier_count,
            "valid_texels": int(mask_out.sum()),
            "coverage_ratio": round(float(mask_out.sum()) / max(1, ch.width * ch.height), 4),
        })

    return {"bake_sec": round(time.time() - t0, 3), "charts": stats_charts}


def save_multichart_atlas(charts: list[PlaneChart], out_dir: Path, jpeg_quality: int = 95) -> dict[str, Any]:
    """Serialize multi-chart atlas to real disk files (JPEG-95 + lossless PNG mask + JSON metadata)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_charts = []
    total_bytes = 0
    for ch in charts:
        assert ch.rgb is not None and ch.mask is not None
        jpg_p = out_dir / f"chart_{ch.chart_id:02d}.jpg"
        msk_p = out_dir / f"chart_{ch.chart_id:02d}_mask.png"
        Image.fromarray(ch.rgb).save(jpg_p, format="JPEG", quality=jpeg_quality, subsampling=0)
        Image.fromarray((ch.mask.astype(np.uint8) * 255), mode="L").save(msk_p, format="PNG")
        total_bytes += jpg_p.stat().st_size + msk_p.stat().st_size
        mc = ch.to_meta()
        mc["jpg"] = jpg_p.name
        mc["mask"] = msk_p.name
        meta_charts.append(mc)
    meta_p = out_dir / "charts_meta.json"
    meta_p.write_text(json.dumps({"format": "E3MC_v1", "jpeg_quality": jpeg_quality, "charts": meta_charts}, indent=2), encoding="utf-8")
    total_bytes += meta_p.stat().st_size
    return {"disk_bytes": int(total_bytes), "disk_mib": float(total_bytes / (1024 * 1024)), "num_charts": len(charts)}


def load_multichart_atlas(atlas_dir: Path) -> list[PlaneChart]:
    """Reload serialized multi-chart atlas strictly from disk."""
    meta = json.loads((atlas_dir / "charts_meta.json").read_text(encoding="utf-8"))
    charts: list[PlaneChart] = []
    for mc in meta["charts"]:
        ch = PlaneChart.from_meta(mc)
        with Image.open(atlas_dir / mc["jpg"]) as im:
            ch.rgb = np.asarray(im.convert("RGB"))
        with Image.open(atlas_dir / mc["mask"]) as im:
            ch.mask = np.asarray(im.convert("L")) > 127
        charts.append(ch)
    return charts


def _erode_1px_2d(mask: np.ndarray) -> np.ndarray:
    """Fast 8-neighbor 1-pixel binary erosion (border pixels treated as False)."""
    h, w = mask.shape
    if h < 3 or w < 3:
        return np.zeros_like(mask, dtype=bool)
    out = np.zeros_like(mask, dtype=bool)
    core = mask[1:-1, 1:-1].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            core &= mask[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx]
    out[1:-1, 1:-1] = core
    return out


def _median_3x3_depth(depth: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 sliding median filter for float32 depth maps (warning-free on all-NaN pixels)."""
    arr = np.asarray(depth, dtype=np.float32)
    h, w = arr.shape
    pad = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    stack = np.empty((9, h, w), dtype=np.float32)
    k = 0
    for dy in range(3):
        for dx in range(3):
            stack[k] = pad[dy:dy + h, dx:dx + w]
            k += 1
    any_fin = np.any(np.isfinite(stack), axis=0)
    out = np.full((h, w), np.nan, dtype=np.float32)
    if np.any(any_fin):
        with np.errstate(all="ignore"):
            med = np.nanmedian(stack[:, any_fin], axis=0)
        out[any_fin] = med.astype(np.float32)
    return out


def _build_masked_mipmap_pyramid(rgb: np.ndarray, mask: np.ndarray, max_levels: int = 4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build masked 2x box-filtered mipmap pyramid so empty black texels never bleed into edges."""
    levels: list[tuple[np.ndarray, np.ndarray]] = [(rgb.astype(np.float32), mask.astype(np.float32))]
    for _ in range(1, max_levels):
        c, m = levels[-1]
        h, w = c.shape[:2]
        if h < 4 or w < 4:
            break
        hh = (h // 2) * 2
        ww = (w // 2) * 2
        c_crop = c[:hh, :ww]
        m_crop = m[:hh, :ww]
        w_sum = (
            m_crop[0::2, 0::2] + m_crop[0::2, 1::2]
            + m_crop[1::2, 0::2] + m_crop[1::2, 1::2]
        )
        c_sum = (
            c_crop[0::2, 0::2] * m_crop[0::2, 0::2, None]
            + c_crop[0::2, 1::2] * m_crop[0::2, 1::2, None]
            + c_crop[1::2, 0::2] * m_crop[1::2, 0::2, None]
            + c_crop[1::2, 1::2] * m_crop[1::2, 1::2, None]
        )
        nxt_c = np.where(w_sum[..., None] > 1e-6, c_sum / np.maximum(w_sum[..., None], 1e-6), 0.0).astype(np.float32)
        nxt_m = (w_sum > 0.0).astype(np.float32)
        levels.append((nxt_c, nxt_m))
    return levels


def _sample_mipmap_trilinear(
    pyramid: list[tuple[np.ndarray, np.ndarray]],
    u_px: np.ndarray,
    v_px: np.ndarray,
    lod: np.ndarray,
) -> np.ndarray:
    """Trilinear sample from a masked mipmap pyramid at level-0 texel coordinates (u_px, v_px)."""
    n = len(u_px)
    max_lv = len(pyramid) - 1
    out = np.zeros((n, 3), dtype=np.float32)
    if max_lv == 0:
        return _bilinear_sample(pyramid[0][0], u_px, v_px)
    lc = np.clip(lod, 0.0, float(max_lv))
    l0 = np.floor(lc).astype(np.int32)
    l1 = np.minimum(l0 + 1, max_lv)
    frac = (lc - l0).astype(np.float32)[:, None]

    for lv in np.unique(np.concatenate([l0, l1])):
        scale = float(1 << int(lv))
        c_lv = pyramid[int(lv)][0]
        # Shift texel center coordinates accurately between level 0 and level `lv`
        ul = (u_px + 0.5) / scale - 0.5
        vl = (v_px + 0.5) / scale - 0.5
        m0 = (l0 == lv)
        if np.any(m0):
            s0 = _bilinear_sample(c_lv, ul[m0], vl[m0])
            out[m0] += (1.0 - frac[m0]) * s0
        m1 = (l1 == lv)
        if np.any(m1):
            s1 = _bilinear_sample(c_lv, ul[m1], vl[m1])
            out[m1] += frac[m1] * s1
    return out


def render_multichart_view(
    charts: list[PlaneChart],
    w2c_cv: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    width: int,
    height: int,
    background_rgb: np.ndarray | None = None,
    background_depth: np.ndarray | None = None,
    background_alpha: np.ndarray | None = None,
    joint_depth_margin_m: float = 0.015,
    joint_z_mode: str = "raw",
    use_mipmap: bool = False,
    return_occluded_mask: bool = False,
) -> tuple[Any, ...]:
    """Exact ray-plane Z-buffered rendering of multi-chart atlas with optional joint depth compositing.

    Because `dirs_cam = [(x-cx)/fx, (y-cy)/fy, 1.0]` has unit Z component, the ray parameter `z_t`
    equals exact optical-axis camera depth `Z_cam` in meters.
    When `joint_z_mode == "raw"` (default, P0 compatible): opaque (`alpha >= 0.5`) background pixels
    closer than `z_t - joint_depth_margin_m` occlude the chart.
    When `joint_z_mode == "coherent"` (P4 jointZ-v2): requires `alpha >= 0.75`, rejects isolated
    depth spikes (`|bg_z - med3x3| > 0.015`), uses distance-aware margin `max(margin, 0.025 * z_t)`,
    and applies a 1-px binary opening (erode 1 px then dilate 1 px) on the occlusion mask so thin
    noisy depth speckles over flat text do not punch holes in charts while 3D objects stay occluded.
    When `use_mipmap=True`, builds a masked 4-level box pyramid per chart and uses trilinear filtering
    for anti-aliased roaming over high-frequency text.

    Returns (rgb uint8 HxWx3, depth float32 HxW, chart_hit bool HxW[, occluded_by_bg bool HxW]).
    """
    if joint_z_mode not in ("raw", "coherent"):
        raise ValueError(f"Unsupported joint_z_mode: {joint_z_mode}")
    fx, fy, cx, cy = intrinsics
    R = w2c_cv[:3, :3]
    t = w2c_cv[:3, 3]
    cam_c = -R.T @ t  # (3,) world camera center

    yy, xx = np.mgrid[0:height, 0:width]
    dirs_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1)
    dirs_w = dirs_cam @ R  # R^T transposed -> dirs_cam @ R maps cam->world because R is w2c!
    out_rgb = background_rgb.copy() if background_rgb is not None else np.zeros((height, width, 3), dtype=np.uint8)
    best_z = np.full((height, width), np.inf, dtype=np.float32)
    hit_any = np.zeros((height, width), dtype=bool)
    raw_hit_any = np.zeros((height, width), dtype=bool)
    raw_best_z = np.full((height, width), np.inf, dtype=np.float32)

    bg_fg_valid = None
    bg_z = None
    if background_depth is not None:
        bg_z = np.asarray(background_depth, dtype=np.float32)
        bg_fg_valid = np.isfinite(bg_z) & (bg_z > 0.05)
        alpha_thresh = 0.75 if joint_z_mode == "coherent" else 0.5
        if background_alpha is not None:
            bg_fg_valid &= (np.asarray(background_alpha, dtype=np.float32) >= alpha_thresh)
        if joint_z_mode == "coherent":
            bg_z_safe = np.where(np.isfinite(bg_z) & (bg_z > 0.05), bg_z, np.nan)
            med_z = _median_3x3_depth(bg_z_safe)
            bg_fg_valid &= np.isfinite(med_z) & (np.abs(np.where(np.isfinite(bg_z), bg_z, 0.0) - np.where(np.isfinite(med_z), med_z, 0.0)) <= 0.015)

    def _sample_chart(ch: PlaneChart, up_v: np.ndarray, vp_v: np.ndarray, zv: np.ndarray, dirs_hit: np.ndarray) -> np.ndarray:
        assert ch.rgb is not None and ch.mask is not None
        if not use_mipmap:
            return _bilinear_sample(ch.rgb, up_v, vp_v)
        pyr = _build_masked_mipmap_pyramid(ch.rgb, ch.mask, max_levels=4)
        # Approximate texel-per-pixel footprint accounting for oblique viewing cosine
        ray_len = np.linalg.norm(dirs_hit, axis=1)
        cos_ray = np.abs(dirs_hit @ ch.normal) / np.maximum(ray_len, 1e-6)
        f_eff = max(float(fx), float(fy))
        scale_px = zv / np.maximum(f_eff * ch.texel_m * np.maximum(cos_ray, 0.25), 1e-6)
        lod = np.log2(np.maximum(scale_px, 1.0))
        return _sample_mipmap_trilinear(pyr, up_v, vp_v, lod)

    # In coherent mode, first find the closest chart hit per pixel across all charts,
    # then run morphological opening on the global occlusion mask for clean object edges.
    if joint_z_mode == "coherent":
        cand_rgb = out_rgb.copy()
        cand_z = np.full((height, width), np.inf, dtype=np.float32)
        cand_hit = np.zeros((height, width), dtype=bool)
        for ch in charts:
            if ch.rgb is None or ch.mask is None:
                continue
            denom = dirs_w @ ch.normal
            num = float(np.dot(ch.origin - cam_c, ch.normal))
            valid_d = np.abs(denom) > 1e-6
            if not np.any(valid_d):
                continue
            z_t = np.full((height, width), np.inf, dtype=np.float64)
            z_t[valid_d] = num / denom[valid_d]
            cand = (z_t > 0.08) & (z_t < cand_z)
            if not np.any(cand):
                continue
            cy_i, cx_i = np.nonzero(cand)
            hits = cam_c[None, :] + z_t[cy_i, cx_i, None] * dirs_w[cy_i, cx_i]
            rel = hits - ch.origin[None, :]
            u_px = ((rel @ ch.u_axis) - ch.u_min) / ch.texel_m - 0.5
            v_px = ((rel @ ch.v_axis) - ch.v_min) / ch.texel_m - 0.5
            fin = np.isfinite(u_px) & np.isfinite(v_px)
            if not np.any(fin):
                continue
            cy_f, cx_f = cy_i[fin], cx_i[fin]
            u_f, v_f = u_px[fin], v_px[fin]
            ix = np.round(u_f).astype(np.int32)
            iy = np.round(v_f).astype(np.int32)
            inb = (ix >= 0) & (ix < ch.width) & (iy >= 0) & (iy < ch.height)
            if not np.any(inb):
                continue
            cy_b, cx_b = cy_f[inb], cx_f[inb]
            ix_b, iy_b = ix[inb], iy[inb]
            vis = ch.mask[iy_b, ix_b]
            if not np.any(vis):
                continue
            cy_v, cx_v = cy_b[vis], cx_b[vis]
            up_v, vp_v = u_f[inb][vis], v_f[inb][vis]
            zv = z_t[cy_v, cx_v].astype(np.float32)
            samp = _sample_chart(ch, up_v, vp_v, zv, dirs_w[cy_v, cx_v])
            cand_rgb[cy_v, cx_v] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
            cand_z[cy_v, cx_v] = zv
            cand_hit[cy_v, cx_v] = True

        occ_by_bg = np.zeros((height, width), dtype=bool)
        if bg_fg_valid is not None and bg_z is not None and np.any(cand_hit):
            cz_safe = np.where(cand_hit, cand_z, 0.0)
            margin = np.maximum(float(joint_depth_margin_m), 0.025 * cz_safe)
            raw_occ = cand_hit & bg_fg_valid & (np.where(np.isfinite(bg_z), bg_z, np.inf) < (cz_safe - margin))
            if np.any(raw_occ):
                opened = _binary_dilate_2d(_erode_1px_2d(raw_occ), radius=1)
                occ_by_bg = opened & raw_occ
        keep_mask = cand_hit & (~occ_by_bg)
        out_rgb[keep_mask] = cand_rgb[keep_mask]
        best_z[keep_mask] = cand_z[keep_mask]
        hit_any = keep_mask
        if return_occluded_mask:
            return out_rgb, best_z, hit_any, occ_by_bg
        return out_rgb, best_z, hit_any

    for ch in charts:
        if ch.rgb is None or ch.mask is None:
            continue
        denom = dirs_w @ ch.normal  # (H, W)
        num = float(np.dot(ch.origin - cam_c, ch.normal))
        valid_d = np.abs(denom) > 1e-6
        if not np.any(valid_d):
            continue
        z_t = np.full((height, width), np.inf, dtype=np.float64)
        z_t[valid_d] = num / denom[valid_d]
        cand = (z_t > 0.08) & (z_t < raw_best_z)
        if not np.any(cand):
            continue
        cy_i, cx_i = np.nonzero(cand)
        hits = cam_c[None, :] + z_t[cy_i, cx_i, None] * dirs_w[cy_i, cx_i]
        rel = hits - ch.origin[None, :]
        u_px = ((rel @ ch.u_axis) - ch.u_min) / ch.texel_m - 0.5
        v_px = ((rel @ ch.v_axis) - ch.v_min) / ch.texel_m - 0.5
        fin = np.isfinite(u_px) & np.isfinite(v_px)
        if not np.any(fin):
            continue
        cy_f, cx_f = cy_i[fin], cx_i[fin]
        u_f, v_f = u_px[fin], v_px[fin]
        ix = np.round(u_f).astype(np.int32)
        iy = np.round(v_f).astype(np.int32)
        inb = (ix >= 0) & (ix < ch.width) & (iy >= 0) & (iy < ch.height)
        if not np.any(inb):
            continue
        cy_b, cx_b = cy_f[inb], cx_f[inb]
        ix_b, iy_b = ix[inb], iy[inb]
        vis = ch.mask[iy_b, ix_b]
        if not np.any(vis):
            continue
        cy_v, cx_v = cy_b[vis], cx_b[vis]
        up_v, vp_v = u_f[inb][vis], v_f[inb][vis]
        zv = z_t[cy_v, cx_v].astype(np.float32)

        raw_hit_any[cy_v, cx_v] = True
        raw_best_z[cy_v, cx_v] = zv

        keep = np.ones(len(zv), dtype=bool)
        if bg_fg_valid is not None and bg_z is not None:
            occluded = bg_fg_valid[cy_v, cx_v] & (bg_z[cy_v, cx_v] < (zv - float(joint_depth_margin_m)))
            keep = ~occluded
        if not np.any(keep):
            continue
        cy_k, cx_k = cy_v[keep], cx_v[keep]
        samp = _sample_chart(ch, up_v[keep], vp_v[keep], zv[keep], dirs_w[cy_k, cx_k])
        out_rgb[cy_k, cx_k] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
        best_z[cy_k, cx_k] = zv[keep]
        hit_any[cy_k, cx_k] = True

    if return_occluded_mask:
        # Mark pixels where a chart hit existed, yet the closest chart hit was occluded by a closer bg Gaussian
        occ_by_bg = np.zeros((height, width), dtype=bool)
        if bg_fg_valid is not None and bg_z is not None:
            occ_by_bg = raw_hit_any & (~hit_any) & bg_fg_valid & (bg_z < (raw_best_z - float(joint_depth_margin_m)))
        return out_rgb, best_z, hit_any, occ_by_bg
    return out_rgb, best_z, hit_any


def load_colmap_training_data(colmap_dir: Path, max_stills: int | None = None) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Read ONLY training COLMAP sparse points and 4K still cameras/images."""
    import pycolmap

    rec = pycolmap.Reconstruction(str(colmap_dir / "sparse/0"))
    pts = np.asarray([p.xyz for p in rec.points3D.values()], dtype=np.float64)
    stills = []
    for im in sorted(rec.images.values(), key=lambda x: x.name):
        cam = rec.cameras[im.camera_id]
        if cam.width < 3000:
            continue
        if max_stills is not None and len(stills) >= max_stills:
            break
        cfw = im.cam_from_world()
        R = np.asarray(cfw.rotation.matrix(), dtype=np.float64)
        t = np.asarray(cfw.translation, dtype=np.float64)
        cam_c = -R.T @ t
        fx, fy, cx, cy = [float(x) for x in cam.params[:4]]
        img_p = colmap_dir / "images" / im.name
        with Image.open(img_p) as pil_im:
            arr = np.asarray(pil_im.convert("RGB"))
        stills.append({
            "name": im.name,
            "R": R,
            "t": t,
            "cam_c": cam_c,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "image": arr,
        })
    return pts, stills


def run_scene_multichart(
    *,
    scene: str,
    data_repo: Path,
    out_dir: Path,
    bg_dir: Path | None = None,
    max_planes: int = 6,
    dist_thresh_m: float = 0.008,
    min_inliers: int = 250,
    texel_mm: float = 0.45,
    max_chart_dim: int = 2800,
    top_k: int = 4,
    jpeg_quality: int = 95,
    seed: int = 42,
) -> dict[str, Any]:
    t_start = time.time()
    colmap_dir = data_repo / "datasets" / scene / scene / "colmap_full4k"
    eval_poses_p = data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json"
    pts, stills = load_colmap_training_data(colmap_dir)
    cam_centers = np.stack([s["cam_c"] for s in stills], axis=0)

    charts = extract_multichart_planes(
        pts, cam_centers,
        max_planes=max_planes,
        dist_thresh_m=dist_thresh_m,
        min_inliers=min_inliers,
        texel_mm=texel_mm,
        max_chart_dim=max_chart_dim,
        seed=seed,
    )
    bake_stats = bake_multichart_textures(charts, stills, top_k=top_k)

    atlas_dir = out_dir / "atlas_disk"
    disk_stats = save_multichart_atlas(charts, atlas_dir, jpeg_quality=jpeg_quality)
    # Free memory and strictly reload from disk!
    del charts
    charts_reloaded = load_multichart_atlas(atlas_dir)

    # Render held-out views strictly from disk-reloaded atlas
    eval_data = json.loads(eval_poses_p.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cov_list: list[float] = []
    roi = [int(v) for v in eval_data["roi"]]
    rx0, ry0, rx1, ry1 = roi
    roi_cov_list: list[float] = []
    for vw in eval_data["views"]:
        idx = int(vw["index"])
        w, h = int(vw["w"]), int(vw["h"])
        intr = (float(vw["fx"]), float(vw["fy"]), float(vw["cx"]), float(vw["cy"]))
        for pose_tag in ("shared_aligned", "raw_arkit"):
            bg = None
            if bg_dir is not None:
                bgp = bg_dir / f"{pose_tag}_{idx}.png"
                if bgp.is_file():
                    with Image.open(bgp) as im:
                        bg = np.asarray(im.convert("RGB"))
            w2c = np.asarray(vw[pose_tag]["w2c_cv"], dtype=np.float64)
            rgb, _, hit = render_multichart_view(charts_reloaded, w2c, intr, w, h, background_rgb=bg)
            Image.fromarray(rgb).save(out_dir / f"{pose_tag}_{idx}.png")
            if pose_tag == "shared_aligned":
                cov_list.append(float(hit.mean()))
                roi_cov_list.append(float(hit[ry0:ry1, rx0:rx1].mean()))

    stats = {
        "name": "e3_multichart",
        "label": "E3-MultiChart (disk JPG95)",
        "scene": scene,
        "platform": "mac_m3_pro_cpu_atlas",
        "MiB": round(disk_stats["disk_mib"], 4),
        "atlas_disk_bytes": disk_stats["disk_bytes"],
        "num_charts": disk_stats["num_charts"],
        "train_sec": round(time.time() - t_start, 2),
        "bake_sec": bake_stats["bake_sec"],
        "mean_full_coverage": round(float(np.mean(cov_list)), 4) if cov_list else 0.0,
        "mean_roi_coverage": round(float(np.mean(roi_cov_list)), 4) if roi_cov_list else 0.0,
        "bg_composited": bg_dir is not None,
        "bg_dir": str(bg_dir) if bg_dir else None,
        "params": {
            "max_planes": max_planes, "dist_thresh_m": dist_thresh_m,
            "min_inliers": min_inliers, "texel_mm": texel_mm,
            "max_chart_dim": max_chart_dim, "top_k": top_k,
            "jpeg_quality": jpeg_quality, "seed": seed,
        },
        "charts": bake_stats["charts"],
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, choices=["S1_bookshelf", "S2_tea_table", "S3_sideboard"])
    ap.add_argument("--data-repo", type=Path, default=Path("/Users/chenfeifei/Projects/iRoom-data"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bg-dir", type=Path, default=None, help="Optional background render dir with shared_aligned_{0..2}.png")
    ap.add_argument("--max-planes", type=int, default=6)
    ap.add_argument("--dist-thresh-m", type=float, default=0.008)
    ap.add_argument("--min-inliers", type=int, default=250)
    ap.add_argument("--texel-mm", type=float, default=0.45)
    ap.add_argument("--max-chart-dim", type=int, default=2800)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    stats = run_scene_multichart(
        scene=args.scene,
        data_repo=args.data_repo.resolve(),
        out_dir=args.out_dir.resolve(),
        bg_dir=args.bg_dir.resolve() if args.bg_dir else None,
        max_planes=args.max_planes,
        dist_thresh_m=args.dist_thresh_m,
        min_inliers=args.min_inliers,
        texel_mm=args.texel_mm,
        max_chart_dim=args.max_chart_dim,
        top_k=args.top_k,
        jpeg_quality=args.jpeg_quality,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
