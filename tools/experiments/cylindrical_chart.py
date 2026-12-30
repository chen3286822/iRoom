"""Upright Cylindrical Surface Chart extraction, baking, serialization, and ray-cylinder Z-buffer rendering.

Targets curved indoor packaging labels (e.g., S3_sideboard bottles & jars) where planar charts fail.
Pure Python + NumPy + PIL (zero external heavy deps).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import _bilinear_sample, _binary_dilate_2d, _binary_fill_small_holes, _make_plane_basis
from tools.experiments.p0_hybrid_ablation import _sharpness_proxy


@dataclass
class CylinderChart:
    chart_id: int
    center: np.ndarray        # (3,) world point on axis (at h=0)
    axis: np.ndarray          # (3,) unit cylinder axis (up direction)
    u_axis: np.ndarray        # (3,) unit orthogonal axis (theta = 0)
    v_axis: np.ndarray        # (3,) unit orthogonal axis (theta = pi/2)
    radius: float             # meters
    h_min: float              # meters along axis relative to center
    h_max: float              # meters along axis relative to center
    theta_min: float          # radians in [-pi, pi]
    theta_max: float          # radians (may exceed pi if wrapping, <= theta_min + 2*pi)
    texel_m: float            # meters per texel along arc and height
    width: int                # angular texels
    height: int               # vertical texels
    inlier_count: int
    rgb: np.ndarray | None = None
    mask: np.ndarray | None = None

    def to_meta(self) -> dict[str, Any]:
        return {
            "chart_id": int(self.chart_id),
            "center": self.center.tolist(),
            "axis": self.axis.tolist(),
            "u_axis": self.u_axis.tolist(),
            "v_axis": self.v_axis.tolist(),
            "radius": float(self.radius),
            "h_min": float(self.h_min),
            "h_max": float(self.h_max),
            "theta_min": float(self.theta_min),
            "theta_max": float(self.theta_max),
            "texel_m": float(self.texel_m),
            "width": int(self.width),
            "height": int(self.height),
            "inlier_count": int(self.inlier_count),
        }

    @classmethod
    def from_meta(cls, d: dict[str, Any]) -> "CylinderChart":
        return cls(
            chart_id=int(d["chart_id"]),
            center=np.asarray(d["center"], dtype=np.float64),
            axis=np.asarray(d["axis"], dtype=np.float64),
            u_axis=np.asarray(d["u_axis"], dtype=np.float64),
            v_axis=np.asarray(d["v_axis"], dtype=np.float64),
            radius=float(d["radius"]),
            h_min=float(d["h_min"]),
            h_max=float(d["h_max"]),
            theta_min=float(d["theta_min"]),
            theta_max=float(d["theta_max"]),
            texel_m=float(d["texel_m"]),
            width=int(d["width"]),
            height=int(d["height"]),
            inlier_count=int(d["inlier_count"]),
        )


def _fit_circle_2d_3pts(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, float] | None:
    ax, ay = p0
    bx, by = p1
    cx, cy = p2
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-8:
        return None
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    center = np.array([ux, uy], dtype=np.float64)
    r = float(np.linalg.norm(p0 - center))
    if not math.isfinite(r):
        return None
    return center, r


def _fit_circle_2d_kasa(xy: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Fast algebraic least-squares circle fit (Kasa)."""
    if len(xy) < 6:
        return None
    x, y = xy[:, 0], xy[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones(len(xy))])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c0 = sol
    r2 = cx * cx + cy * cy + c0
    if r2 <= 1e-6 or not math.isfinite(r2):
        return None
    return np.array([cx, cy], dtype=np.float64), float(math.sqrt(r2))


def _circular_arc_bounds(thetas: np.ndarray, pad_rad: float = 0.08) -> tuple[float, float]:
    """Find shortest circular arc covering all observed angles."""
    if len(thetas) == 0:
        return -math.pi, math.pi
    ang = np.sort(np.mod(thetas + math.pi, 2.0 * math.pi) - math.pi)
    if len(ang) == 1:
        return float(ang[0] - pad_rad), float(ang[0] + pad_rad)
    gaps = np.diff(ang)
    wrap_gap = (ang[0] + 2.0 * math.pi) - ang[-1]
    all_gaps = np.append(gaps, wrap_gap)
    j = int(np.argmax(all_gaps))
    if j == len(ang) - 1:
        t0, t1 = float(ang[0]), float(ang[-1])
    else:
        t0 = float(ang[j + 1])
        t1 = float(ang[j] + 2.0 * math.pi)
    span = min(2.0 * math.pi, (t1 - t0) + 2.0 * pad_rad)
    mid = 0.5 * (t0 + t1)
    return float(mid - 0.5 * span), float(mid + 0.5 * span)


def extract_cylindrical_charts(
    points: np.ndarray,
    up_axis: np.ndarray,
    cam_centers: np.ndarray,
    *,
    max_cylinders: int = 4,
    r_min_m: float = 0.020,
    r_max_m: float = 0.140,
    dist_thresh_m: float = 0.005,
    min_inliers: int = 120,
    min_arc_deg: float = 40.0,
    max_height_band_m: float = 0.24,
    ransac_iters: int = 700,
    texel_mm: float = 0.40,
    max_dim: int = 1400,
    seed: int = 42,
) -> list[CylinderChart]:
    """Iteratively fit upright height-banded cylinders to non-planar residual points via 2D circle RANSAC."""
    rng = np.random.default_rng(seed)
    axis = np.asarray(up_axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    u_axis, v_axis = _make_plane_basis(axis)
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < min_inliers:
        return []

    cam_mean = np.asarray(cam_centers, dtype=np.float64).mean(axis=0)
    origin0 = pts.mean(axis=0)
    rel = pts - origin0[None, :]
    xy_all = np.column_stack([rel @ u_axis, rel @ v_axis])
    h_all = rel @ axis

    remaining = np.arange(len(pts))
    charts: list[CylinderChart] = []
    min_arc_rad = math.radians(min_arc_deg)

    for _attempt in range(max_cylinders * 4):
        if len(charts) >= max_cylinders or len(remaining) < min_inliers:
            break
        cur_xy = xy_all[remaining]
        cur_h = h_all[remaining]
        n = len(cur_xy)
        best_inl: np.ndarray | None = None
        best_cnt = 0
        best_score = -1.0
        best_h0 = 0.0

        # Height-banded local-neighborhood triplet sampling boosts hit rate on compact bottles!
        for _ in range(ransac_iters):
            i0 = int(rng.integers(0, n))
            p0 = cur_xy[i0]
            h0 = float(cur_h[i0])
            d2 = np.sum((cur_xy - p0[None, :]) ** 2, axis=1)
            dh = np.abs(cur_h - h0)
            near = np.nonzero((d2 > 1e-5) & (d2 <= (2.2 * r_max_m) ** 2) & (dh <= 0.65 * max_height_band_m))[0]
            if len(near) < 2:
                continue
            j1, j2 = rng.choice(near, size=2, replace=False)
            fit = _fit_circle_2d_3pts(p0, cur_xy[j1], cur_xy[j2])
            if fit is None:
                continue
            c2, rad = fit
            if not (r_min_m <= rad <= r_max_m):
                continue
            dist = np.abs(np.linalg.norm(cur_xy - c2[None, :], axis=1) - rad)
            inl = (dist <= dist_thresh_m) & (dh <= max_height_band_m)
            cnt = int(inl.sum())
            if cnt < min_inliers:
                continue
            hs_c = cur_h[inl]
            h_span_c = max(float(hs_c.max() - hs_c.min()), 0.03)
            # Favor compact, dense cylinders over diffuse room clutter
            sc = float(cnt) / math.sqrt(max(rad * h_span_c, 0.004))
            if sc > best_score:
                best_score = sc
                best_cnt = cnt
                best_inl = inl
                best_h0 = h0

        if best_inl is None or best_cnt < min_inliers:
            break

        # Algebraic Kasa refinement + height-banded re-selection
        fit_r = _fit_circle_2d_kasa(cur_xy[best_inl])
        if fit_r is None:
            remaining = remaining[~best_inl]
            continue
        c2, rad = fit_r
        if not (r_min_m <= rad <= r_max_m):
            remaining = remaining[~best_inl]
            continue
        dist = np.abs(np.linalg.norm(cur_xy - c2[None, :], axis=1) - rad)
        inl_ref = (dist <= dist_thresh_m) & (np.abs(cur_h - best_h0) <= max_height_band_m)
        if int(inl_ref.sum()) < min_inliers:
            remaining = remaining[~inl_ref]
            continue

        # Robust height range & angular arc span check
        hs = cur_h[inl_ref]
        h_lo, h_hi = float(np.percentile(hs, 3.0)), float(np.percentile(hs, 97.0))
        if (h_hi - h_lo) < 0.03:
            remaining = remaining[~inl_ref]
            continue
        dv = cur_xy[inl_ref] - c2[None, :]
        thetas = np.arctan2(dv[:, 1], dv[:, 0])
        t_min, t_max = _circular_arc_bounds(thetas, pad_rad=0.05)
        if (t_max - t_min) < min_arc_rad:
            remaining = remaining[~inl_ref]
            continue

        # Keep only points in [h_lo, h_hi] as inliers of this cylinder
        in_band = inl_ref & (cur_h >= h_lo - 0.01) & (cur_h <= h_hi + 0.01)
        center_w = origin0 + c2[0] * u_axis + c2[1] * v_axis
        arc_len = rad * (t_max - t_min)
        h_len = h_hi - h_lo
        texel_m = max(texel_mm * 1e-3, max(arc_len, h_len) / max(1, max_dim))
        cw = max(12, int(math.ceil(arc_len / texel_m)))
        ch = max(12, int(math.ceil(h_len / texel_m)))

        # Build 2D occupancy support mask in (h, theta)
        bin_m = 0.012
        bh = max(3, int(math.ceil(h_len / bin_m)))
        bw = max(3, int(math.ceil(arc_len / bin_m)))
        occ = np.zeros((bh, bw), dtype=bool)
        ih_b = np.clip(((hs - h_lo) / max(h_len, 1e-6) * (bh - 1)).astype(np.int32), 0, bh - 1)
        th_wrap = np.mod(thetas - t_min, 2.0 * math.pi)
        iw_b = np.clip((th_wrap / max(t_max - t_min, 1e-6) * (bw - 1)).astype(np.int32), 0, bw - 1)
        occ[ih_b, iw_b] = True
        occ = _binary_fill_small_holes(_binary_dilate_2d(occ, radius=1))

        ys_g = np.clip((np.arange(ch) / max(1, ch - 1) * (bh - 1)).astype(np.int32), 0, bh - 1)
        xs_g = np.clip((np.arange(cw) / max(1, cw - 1) * (bw - 1)).astype(np.int32), 0, bw - 1)
        mask_hi = occ[ys_g[:, None], xs_g[None, :]].copy()

        # Verify facing camera isn't degenerate
        if float(np.linalg.norm(cam_mean - center_w)) < rad * 0.5:
            remaining = remaining[~in_band]
            continue

        charts.append(CylinderChart(
            chart_id=len(charts),
            center=center_w, axis=axis, u_axis=u_axis, v_axis=v_axis,
            radius=rad, h_min=h_lo, h_max=h_hi,
            theta_min=t_min, theta_max=t_max,
            texel_m=texel_m, width=cw, height=ch,
            inlier_count=int(in_band.sum()),
            rgb=np.zeros((ch, cw, 3), dtype=np.uint8),
            mask=mask_hi,
        ))
        remaining = remaining[~in_band]

    return charts


def bake_cylindrical_charts(
    charts: list[CylinderChart],
    views: list[dict[str, Any]],
    *,
    min_cos_theta: float = 0.28,
) -> dict[str, Any]:
    """Bake sharpest unoccluded training 4K view (Top-1) onto each cylindrical chart."""
    sharp_w = [_sharpness_proxy(v["image"]) for v in views]
    sh_med = float(np.median(sharp_w)) if sharp_w else 1.0
    sw_norm = [float(np.clip(s / max(sh_med, 1e-6), 0.3, 3.0)) for s in sharp_w]
    stats = []

    for ch in charts:
        assert ch.mask is not None
        ys, xs = np.nonzero(ch.mask)
        if len(xs) == 0:
            continue
        thetas = ch.theta_min + (xs.astype(np.float64) + 0.5) / ch.width * (ch.theta_max - ch.theta_min)
        hs = ch.h_min + (ys.astype(np.float64) + 0.5) / ch.height * (ch.h_max - ch.h_min)
        normals = np.cos(thetas)[:, None] * ch.u_axis[None, :] + np.sin(thetas)[:, None] * ch.v_axis[None, :]
        world_pts = ch.center[None, :] + ch.radius * normals + hs[:, None] * ch.axis[None, :]

        best_sc = np.zeros(len(xs), dtype=np.float32)
        best_rgb = np.zeros((len(xs), 3), dtype=np.float32)

        for vi, vw in enumerate(views):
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
            cos_th = np.sum(v2c * normals, axis=1) / np.maximum(dist, 1e-6)
            ok &= (cos_th >= min_cos_theta)
            if not np.any(ok):
                continue
            idx = np.nonzero(ok)[0]
            sc = ((cos_th[idx] / np.maximum(dist[idx], 0.1)) ** 2 * sw_norm[vi]).astype(np.float32)
            better = sc > best_sc[idx]
            if not np.any(better):
                continue
            bi = idx[better]
            best_sc[bi] = sc[better]
            best_rgb[bi] = _bilinear_sample(img, ux[bi], vy[bi])

        rgb_out = np.zeros((ch.height, ch.width, 3), dtype=np.uint8)
        msk_out = np.zeros((ch.height, ch.width), dtype=bool)
        has = best_sc > 0.0
        if np.any(has):
            rgb_out[ys[has], xs[has]] = np.clip(np.round(best_rgb[has]), 0, 255).astype(np.uint8)
            msk_out[ys[has], xs[has]] = True
        ch.rgb = rgb_out
        ch.mask = msk_out
        stats.append({
            "chart_id": ch.chart_id, "radius_mm": round(ch.radius * 1000.0, 1),
            "size": [ch.width, ch.height], "valid_texels": int(msk_out.sum()),
            "arc_deg": round(math.degrees(ch.theta_max - ch.theta_min), 1),
        })
    return {"charts": stats}


def save_cylindrical_charts(charts: list[CylinderChart], out_dir: Path, jpeg_quality: int = 95) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_list = []
    tot = 0
    for ch in charts:
        assert ch.rgb is not None and ch.mask is not None
        jp = out_dir / f"cyl_{ch.chart_id:02d}.jpg"
        mp = out_dir / f"cyl_{ch.chart_id:02d}_mask.png"
        Image.fromarray(ch.rgb).save(jp, format="JPEG", quality=jpeg_quality, subsampling=0)
        Image.fromarray(ch.mask.astype(np.uint8) * 255, mode="L").save(mp, format="PNG")
        tot += jp.stat().st_size + mp.stat().st_size
        mc = ch.to_meta(); mc["jpg"] = jp.name; mc["mask"] = mp.name
        meta_list.append(mc)
    mp_j = out_dir / "cyl_meta.json"
    mp_j.write_text(json.dumps({"format": "E3CYL_v1", "charts": meta_list}, indent=2), encoding="utf-8")
    tot += mp_j.stat().st_size
    return {"disk_bytes": int(tot), "disk_mib": float(tot / (1024.0 * 1024.0)), "num_cylinders": len(charts)}


def load_cylindrical_charts(cyl_dir: Path) -> list[CylinderChart]:
    meta = json.loads((cyl_dir / "cyl_meta.json").read_text(encoding="utf-8"))
    out = []
    for mc in meta["charts"]:
        ch = CylinderChart.from_meta(mc)
        with Image.open(cyl_dir / mc["jpg"]) as im:
            ch.rgb = np.asarray(im.convert("RGB"))
        with Image.open(cyl_dir / mc["mask"]) as im:
            ch.mask = np.asarray(im.convert("L")) > 127
        out.append(ch)
    return out


def render_cylindrical_charts(
    charts: list[CylinderChart],
    w2c_cv: np.ndarray,
    intrinsics: tuple[float, float, float, float],
    width: int,
    height: int,
    *,
    base_rgb: np.ndarray | None = None,
    base_depth: np.ndarray | None = None,
    depth_margin_m: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact quadratic ray-cylinder intersection composited strictly against `base_depth` Z-buffer."""
    fx, fy, cx, cy = intrinsics
    R, t = w2c_cv[:3, :3], w2c_cv[:3, 3]
    cam_c = -R.T @ t
    yy, xx = np.mgrid[0:height, 0:width]
    dirs_w = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ R

    out_rgb = base_rgb.copy() if base_rgb is not None else np.zeros((height, width, 3), dtype=np.uint8)
    best_z = np.asarray(base_depth, dtype=np.float32).copy() if base_depth is not None else np.full((height, width), np.inf, dtype=np.float32)
    hit_any = np.zeros((height, width), dtype=bool)

    for ch in charts:
        if ch.rgb is None or ch.mask is None:
            continue
        oc = cam_c - ch.center
        ou, ov = float(np.dot(oc, ch.u_axis)), float(np.dot(oc, ch.v_axis))
        du = dirs_w @ ch.u_axis
        dv = dirs_w @ ch.v_axis
        a = du * du + dv * dv
        b = 2.0 * (ou * du + ov * dv)
        c = ou * ou + ov * ov - ch.radius * ch.radius
        disc = b * b - 4.0 * a * c
        valid = (a > 1e-8) & (disc >= 0.0)
        if not np.any(valid):
            continue
        sq = np.sqrt(np.maximum(disc, 0.0))
        t0 = np.full((height, width), np.inf, dtype=np.float64)
        t1 = np.full((height, width), np.inf, dtype=np.float64)
        t0[valid] = (-b[valid] - sq[valid]) / (2.0 * a[valid])
        t1[valid] = (-b[valid] + sq[valid]) / (2.0 * a[valid])

        for tc in (t0, t1):
            cand = (tc > 0.08) & (tc < (best_z - (depth_margin_m if base_depth is not None else 0.0)))
            if not np.any(cand):
                continue
            cy_i, cx_i = np.nonzero(cand)
            zv = tc[cy_i, cx_i]
            hits = cam_c[None, :] + zv[:, None] * dirs_w[cy_i, cx_i]
            rel = hits - ch.center[None, :]
            hv = rel @ ch.axis
            in_h = (hv >= ch.h_min) & (hv <= ch.h_max)
            if not np.any(in_h):
                continue
            cy_i, cx_i, zv, rel, hv = cy_i[in_h], cx_i[in_h], zv[in_h], rel[in_h], hv[in_h]
            ang = np.arctan2(rel @ ch.v_axis, rel @ ch.u_axis)
            d_ang = np.mod(ang - ch.theta_min, 2.0 * math.pi)
            span = ch.theta_max - ch.theta_min
            in_a = (d_ang >= 0.0) & (d_ang <= span)
            if not np.any(in_a):
                continue
            cy_i, cx_i, zv, hv, d_ang = cy_i[in_a], cx_i[in_a], zv[in_a], hv[in_a], d_ang[in_a]
            u_px = (d_ang / max(span, 1e-6)) * ch.width - 0.5
            v_px = ((hv - ch.h_min) / max(ch.h_max - ch.h_min, 1e-6)) * ch.height - 0.5
            ix = np.clip(np.round(u_px).astype(np.int32), 0, ch.width - 1)
            iy = np.clip(np.round(v_px).astype(np.int32), 0, ch.height - 1)
            vis = ch.mask[iy, ix]
            if not np.any(vis):
                continue
            cy_v, cx_v = cy_i[vis], cx_i[vis]
            samp = _bilinear_sample(ch.rgb, u_px[vis], v_px[vis])
            out_rgb[cy_v, cx_v] = np.clip(np.round(samp), 0, 255).astype(np.uint8)
            best_z[cy_v, cx_v] = zv[vis].astype(np.float32)
            hit_any[cy_v, cx_v] = True
    return out_rgb, best_z, hit_any
