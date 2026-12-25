"""LiDAR depth filtering, edge masking, surface normals, and E03 geometric metrics."""
import math
import numpy as np


def load_depth_buffer(raw: bytes, dw: int, dh: int):
    expected = 5 * dw * dh
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} depth bytes, got {len(raw)}")
    z = np.frombuffer(raw, "<f4", dw * dh).reshape(dh, dw).copy()
    conf = np.frombuffer(raw, "u1", dw * dh, 4 * dw * dh).reshape(dh, dw).copy()
    return z, conf


def scale_intrinsics(intrinsics, src_w, src_h, dst_w, dst_h):
    """Scale column-major 3x3 intrinsics [fx,0,0, 0,fy,0, cx,cy,1] or (fx,fy,cx,cy)."""
    if len(intrinsics) == 9:
        fx, fy, cx, cy = intrinsics[0], intrinsics[4], intrinsics[6], intrinsics[7]
    else:
        fx, fy, cx, cy = intrinsics
    sx, sy = dst_w / src_w, dst_h / src_h
    return float(fx * sx), float(fy * sy), float(cx * sx), float(cy * sy)


def optical_axis_to_ray_distance(z, fx, fy, cx, cy):
    """Convert optical-axis depth z (>0 along -Z_cam) to Euclidean ray distance ||p_cam||."""
    h, w = z.shape
    u = np.arange(w, dtype=np.float32) + 0.5
    v = np.arange(h, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v)
    dx = (uu - cx) / fx
    dy = (vv - cy) / fy
    factor = np.sqrt(1.0 + dx * dx + dy * dy, dtype=np.float32)
    return z * factor


def _dilate_binary(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    out = mask.copy()
    h, w = mask.shape
    for _ in range(radius):
        p = np.pad(out, 1, mode="edge")
        cur = np.zeros_like(out)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cur |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        out = cur
    return out


def depth_discontinuity_mask(
    z: np.ndarray,
    conf: np.ndarray,
    *,
    min_conf: int = 2,
    z_min: float = 0.25,
    z_max: float = 6.5,
    abs_thresh: float = 0.03,
    rel_thresh: float = 0.03,
    dilate: int = 1,
):
    """Return (valid, raw_edge, dilated_edge, safe) boolean masks on the depth grid.

    A pixel is marked as a depth discontinuity if any valid 3x3 neighbor differs from it
    by more than max(abs_thresh, rel_thresh * z), or if it borders an invalid depth drop.
    """
    finite = np.isfinite(z) & (z >= z_min) & (z <= z_max)
    valid = finite & (conf >= min_conf)
    h, w = z.shape
    z_safe = np.where(finite, z, 0.0)
    zp = np.pad(z_safe, 1, mode="edge")
    fp = np.pad(finite, 1, mode="edge")
    max_diff = np.zeros((h, w), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb_z = zp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            nb_f = fp[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
            diff = np.where(finite & nb_f, np.abs(nb_z - z_safe), 0.0)
            max_diff = np.maximum(max_diff, diff)
    thresh = np.maximum(abs_thresh, rel_thresh * z_safe)
    raw_edge = finite & (max_diff > thresh)
    dilated_edge = _dilate_binary(raw_edge, dilate)
    safe = valid & (~dilated_edge)
    return valid, raw_edge, dilated_edge, safe


def unproject_camera_points(z: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Unproject optical-axis depth z into OpenGL/ARKit camera coordinates (+X right, +Y up, -Z forward)."""
    h, w = z.shape
    u = np.arange(w, dtype=np.float32) + 0.5
    v = np.arange(h, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(u, v)
    x = (uu - cx) / fx * z
    y = (cy - vv) / fy * z
    return np.stack((x, y, -z), axis=-1)


def depth_to_normals(
    z: np.ndarray,
    valid: np.ndarray,
    safe: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    planar_rms_thresh: float = 0.008,
):
    """Estimate camera-space unit normals (facing camera: dot(n, -p_cam) > 0) and a planar mask.

    Uses central differences on 3D camera points for smooth interior pixels where all 3x3
    neighbors are valid and non-edge, and filters planar regions by 3x3 plane-fit residual.
    """
    h, w = z.shape
    pts = unproject_camera_points(np.where(np.isfinite(z), z, 0.0), fx, fy, cx, cy)
    normals = np.zeros((h, w, 3), dtype=np.float32)
    planar = np.zeros((h, w), dtype=bool)
    if h < 3 or w < 3:
        return normals, planar

    # All 3x3 neighbors must be safe (high-conf and away from depth discontinuities).
    sp = safe.astype(np.int32)
    nb_count = (
        sp[0:-2, 0:-2] + sp[0:-2, 1:-1] + sp[0:-2, 2:]
        + sp[1:-1, 0:-2] + sp[1:-1, 1:-1] + sp[1:-1, 2:]
        + sp[2:, 0:-2] + sp[2:, 1:-1] + sp[2:, 2:]
    )
    interior = nb_count == 9

    du = pts[1:-1, 2:] - pts[1:-1, 0:-2]
    dv = pts[2:, 1:-1] - pts[0:-2, 1:-1]
    # du is +X (right), dv is -Y (down in image -> -Y in OpenGL cam).
    # Cross(dv, du) points toward +Z (camera).
    n = np.cross(dv, du)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = interior & (norm[..., 0] > 1e-7)
    n_unit = np.where(norm > 1e-7, n / np.maximum(norm, 1e-7), 0.0)
    # Ensure normal faces camera: dot(n, -p_cam) > 0.
    view_dir = -pts[1:-1, 1:-1]
    flip = (np.sum(n_unit * view_dir, axis=-1, keepdims=True) < 0.0)
    n_unit = np.where(flip, -n_unit, n_unit)

    # Check 3x3 local planarity residual against the plane through center with normal n_unit.
    center = pts[1:-1, 1:-1]
    sq_sum = np.zeros((h - 2, w - 2), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            delta = pts[1 + dy:h - 1 + dy, 1 + dx:w - 1 + dx] - center
            dist = np.sum(delta * n_unit, axis=-1)
            sq_sum += dist * dist
    rms = np.sqrt(sq_sum / 8.0)

    normals[1:-1, 1:-1] = np.where(ok[..., None], n_unit, 0.0)
    planar[1:-1, 1:-1] = ok & (rms <= planar_rms_thresh)
    return normals, planar


def upsample_nearest_grid(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbor pixel-center resampling so depth edges never interpolate."""
    in_h, in_w = arr.shape[:2]
    ys = np.clip(((np.arange(out_h) + 0.5) * in_h / out_h).astype(np.int32), 0, in_h - 1)
    xs = np.clip(((np.arange(out_w) + 0.5) * in_w / out_w).astype(np.int32), 0, in_w - 1)
    return arr[ys[:, None], xs[None, :]]


def sobel_magnitude(rgb_u8: np.ndarray) -> np.ndarray:
    """Compute grayscale Sobel gradient magnitude on sRGB image [H, W, 3] in [0, 1]."""
    gray = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]) / 255.0
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy), gx, gy


def measure_edge_width_10_90(gt_rgb: np.ndarray, pred_rgb: np.ndarray, max_samples: int = 400):
    """Estimate median 10%-90% edge transition width (in pixels) across strong GT RGB edges.

    Samples local maxima along the gradient direction of high-contrast GT edges, extracts
    1D luminance profiles (+/- 6 px) from both GT and rendered images, and computes the
    10%-90% transition width on monotone high-contrast transitions.
    """
    gt_gray = (0.299 * gt_rgb[..., 0] + 0.587 * gt_rgb[..., 1] + 0.114 * gt_rgb[..., 2]) / 255.0
    pr_gray = (0.299 * pred_rgb[..., 0] + 0.587 * pred_rgb[..., 1] + 0.114 * pred_rgb[..., 2]) / 255.0
    mag, gx, gy = sobel_magnitude(gt_rgb)
    h, w = gt_gray.shape
    interior = np.zeros((h, w), dtype=bool)
    interior[8:-8, 8:-8] = True
    thresh = max(0.35, float(np.percentile(mag[interior], 95)))
    # Non-maximum suppression along gradient direction.
    ang_x = gx / np.maximum(mag, 1e-6)
    ang_y = gy / np.maximum(mag, 1e-6)
    ys, xs = np.where(interior & (mag >= thresh))
    if len(ys) == 0:
        return dict(gt_width_px=None, pred_width_px=None, width_ratio=None, count=0)

    # Deterministic subsample sorted by strongest gradient first.
    order = np.argsort(-mag[ys, xs])
    ys, xs = ys[order], xs[order]

    def sample_bilinear(img, fy, fx):
        y0 = np.floor(fy).astype(np.int32)
        x0 = np.floor(fx).astype(np.int32)
        wy = fy - y0
        wx = fx - x0
        return (
            (1 - wy) * (1 - wx) * img[y0, x0]
            + (1 - wy) * wx * img[y0, x0 + 1]
            + wy * (1 - wx) * img[y0 + 1, x0]
            + wy * wx * img[y0 + 1, x0 + 1]
        )

    t = np.linspace(-6.0, 6.0, 49, dtype=np.float32)  # 0.25 px step
    gt_widths, pr_widths = [], []
    # Spatial thinning (stride 6 px) to avoid oversampling the same edge.
    used = np.zeros((h // 6 + 1, w // 6 + 1), dtype=bool)

    def width_10_90(prof):
        lo = float(np.mean(prof[:5]))
        hi = float(np.mean(prof[-5:]))
        span = hi - lo
        if abs(span) < 0.15:
            return None
        if span < 0:
            prof = -prof
            lo, hi = -lo, -hi
            span = hi - lo
        v10 = lo + 0.10 * span
        v50 = lo + 0.50 * span
        v90 = lo + 0.90 * span
        # Locate the 50% crossing nearest to the profile center, then walk outward to 10% and 90%.
        c_mid = len(prof) // 2
        crossings = [k for k in range(len(prof) - 1) if prof[k] <= v50 <= prof[k + 1]]
        if not crossings:
            return None
        c = min(crossings, key=lambda k: abs(k - c_mid))
        i10 = None
        for k in range(c + 1, 0, -1):
            if prof[k - 1] <= v10 <= prof[k]:
                denom = max(1e-6, prof[k] - prof[k - 1])
                i10 = t[k - 1] + (v10 - prof[k - 1]) / denom * (t[k] - t[k - 1])
                break
        i90 = None
        for k in range(c, len(prof) - 1):
            if prof[k] <= v90 <= prof[k + 1]:
                denom = max(1e-6, prof[k + 1] - prof[k])
                i90 = t[k] + (v90 - prof[k]) / denom * (t[k + 1] - t[k])
                break
        if i10 is None or i90 is None or i90 <= i10:
            return None
        return float(i90 - i10)

    for y, x in zip(ys, xs):
        if len(pr_widths) >= max_samples:
            break
        gy_b, gx_b = y // 6, x // 6
        if used[gy_b, gx_b]:
            continue
        nx, ny = float(ang_x[y, x]), float(ang_y[y, x])
        py = y + t * ny
        px = x + t * nx
        gw = width_10_90(sample_bilinear(gt_gray, py, px))
        if gw is None or gw > 4.5:
            continue
        pw = width_10_90(sample_bilinear(pr_gray, py, px))
        if pw is None:
            continue
        used[gy_b, gx_b] = True
        gt_widths.append(gw)
        pr_widths.append(pw)

    if not pr_widths:
        return dict(gt_width_px=None, pred_width_px=None, width_ratio=None, count=0)
    gm = float(np.median(gt_widths))
    pm = float(np.median(pr_widths))
    return dict(gt_width_px=gm, pred_width_px=pm, width_ratio=pm / max(gm, 1e-6), count=len(pr_widths))


def measure_planar_residuals(
    pred_depth: np.ndarray,
    pred_alpha: np.ndarray,
    gt_z: np.ndarray,
    planar_mask: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    *,
    tile: int = 32,
):
    """Measure wall/plane distortion on tiled planar GT patches (RMS to GT plane & self-plane in mm)."""
    h, w = gt_z.shape
    gt_pts = unproject_camera_points(np.where(np.isfinite(gt_z), gt_z, 0.0), fx, fy, cx, cy)
    pr_pts = unproject_camera_points(np.where(np.isfinite(pred_depth), pred_depth, 0.0), fx, fy, cx, cy)
    gt_plane_rms_list = []
    self_plane_rms_list = []
    for y0 in range(0, h - tile + 1, tile):
        for x0 in range(0, w - tile + 1, tile):
            m = planar_mask[y0:y0 + tile, x0:x0 + tile] & (pred_alpha[y0:y0 + tile, x0:x0 + tile] >= 0.5) & (pred_depth[y0:y0 + tile, x0:x0 + tile] > 0.1)
            if int(m.sum()) < (tile * tile) // 3:
                continue
            gp = gt_pts[y0:y0 + tile, x0:x0 + tile][m]
            g_mean = gp.mean(axis=0)
            g_c = gp - g_mean
            _, _, vt = np.linalg.svd(g_c, full_matrices=False)
            normal = vt[-1]
            gt_rms = float(np.sqrt(np.mean((g_c @ normal) ** 2)))
            if gt_rms > 0.008:
                continue
            pp = pr_pts[y0:y0 + tile, x0:x0 + tile][m]
            # Perpendicular RMS of predicted 3D surface to the GT plane (captures shift + tilt + warp).
            to_gt_rms = float(np.sqrt(np.mean(((pp - g_mean) @ normal) ** 2)))
            # Self-plane RMS (captures waviness/double-layer distortion independent of constant offset).
            p_c = pp - pp.mean(axis=0)
            _, _, pvt = np.linalg.svd(p_c, full_matrices=False)
            self_rms = float(np.sqrt(np.mean((p_c @ pvt[-1]) ** 2)))
            gt_plane_rms_list.append(to_gt_rms * 1000.0)
            self_plane_rms_list.append(self_rms * 1000.0)
    if not gt_plane_rms_list:
        return dict(plane_to_gt_rms_mm=None, plane_waviness_rms_mm=None, plane_patches=0)
    return dict(
        plane_to_gt_rms_mm=float(np.median(gt_plane_rms_list)),
        plane_waviness_rms_mm=float(np.median(self_plane_rms_list)),
        plane_patches=len(gt_plane_rms_list),
    )


def evaluate_e03_frame(
    pred_rgb: np.ndarray,
    pred_alpha: np.ndarray,
    pred_depth: np.ndarray,
    pred_front_alpha: np.ndarray,
    gt_rgb: np.ndarray,
    gt_z_low: np.ndarray,
    gt_conf_low: np.ndarray,
    gt_intrinsics_rgb,
    crop=(160, 120, 480, 360),
):
    """Compute complete E03 RGB, floater, wall/plane, depth, and object-edge metrics on one 640x480 view."""
    from tools.experiments.score_poses import score

    h, w = pred_rgb.shape[:2]
    dh, dw = gt_z_low.shape
    fx_d, fy_d, cx_d, cy_d = scale_intrinsics(gt_intrinsics_rgb, w, h, dw, dh)
    fx_r, fy_r, cx_r, cy_r = scale_intrinsics(gt_intrinsics_rgb, w, h, w, h)

    valid_c2_low, raw_edge_low, dil_edge_low, safe_c2_low = depth_discontinuity_mask(gt_z_low, gt_conf_low, min_conf=2, dilate=1)
    valid_c1_low, _, _, safe_c1_low = depth_discontinuity_mask(gt_z_low, gt_conf_low, min_conf=1, dilate=1)
    gt_n_low, planar_low = depth_to_normals(gt_z_low, valid_c2_low, safe_c2_low, fx_d, fy_d, cx_d, cy_d)

    gt_z = upsample_nearest_grid(gt_z_low, h, w)
    gt_conf = upsample_nearest_grid(gt_conf_low, h, w)
    safe_c2 = upsample_nearest_grid(safe_c2_low, h, w)
    safe_c1_only = upsample_nearest_grid(safe_c1_low & (~valid_c2_low), h, w)
    edge_band = upsample_nearest_grid(dil_edge_low & valid_c2_low, h, w)
    planar = upsample_nearest_grid(planar_low, h, w)
    gt_n = upsample_nearest_grid(gt_n_low, h, w)

    # 1. Standard appearance & holes (matching E00/E01)
    x0, y0, x1, y1 = crop
    holes = pred_alpha < 0.10
    full_rgb_score = score(gt_rgb, pred_rgb)
    crop_rgb_score = score(gt_rgb[y0:y1, x0:x1], pred_rgb[y0:y1, x0:x1])

    # 2. Floater metrics on high-confidence non-edge pixels
    if safe_c2.any():
        fa = pred_front_alpha[safe_c2]
        floater_pct = float(100.0 * np.mean(fa > 0.15))
        front_alpha_mean = float(np.mean(fa))
        margin = np.maximum(0.08, 0.06 * gt_z[safe_c2])
        front_err = (pred_alpha[safe_c2] >= 0.5) & (pred_depth[safe_c2] < gt_z[safe_c2] - margin)
        front_depth_err_pct = float(100.0 * np.mean(front_err))
    else:
        floater_pct = front_alpha_mean = front_depth_err_pct = None

    # 3. Depth accuracy grouped by confidence & edge mask
    def depth_stats(mask):
        m = mask & (pred_alpha >= 0.5) & np.isfinite(pred_depth) & (pred_depth > 0.05)
        if not m.any():
            return dict(med_mm=None, mae_mm=None, p95_mm=None, pixels=0)
        err_mm = np.abs(pred_depth[m] - gt_z[m]) * 1000.0
        return dict(
            med_mm=float(np.median(err_mm)),
            mae_mm=float(np.mean(err_mm)),
            p95_mm=float(np.percentile(err_mm, 95)),
            pixels=int(m.sum()),
        )

    depth_c2_safe = depth_stats(safe_c2)
    depth_c1_safe = depth_stats(safe_c1_only)
    depth_edge = depth_stats(edge_band)

    # 4. Wall / planar distortion & surface normal error
    plane_stats = measure_planar_residuals(pred_depth, pred_alpha, gt_z, planar, fx_r, fy_r, cx_r, cy_r)
    pr_valid = (pred_alpha >= 0.5) & np.isfinite(pred_depth) & (pred_depth > 0.05)
    pr_n, _ = depth_to_normals(pred_depth, pr_valid, pr_valid & planar, fx_r, fy_r, cx_r, cy_r, planar_rms_thresh=1.0)
    n_ok = planar & (np.linalg.norm(pr_n, axis=-1) > 0.5) & (np.linalg.norm(gt_n, axis=-1) > 0.5)
    if n_ok.any():
        cos_ang = np.clip(np.sum(pr_n[n_ok] * gt_n[n_ok], axis=-1), -1.0, 1.0)
        ang_deg = np.degrees(np.arccos(cos_ang))
        normal_med_deg = float(np.median(ang_deg))
        normal_mae_deg = float(np.mean(ang_deg))
    else:
        normal_med_deg = normal_mae_deg = None

    # 5. Object edge sharpness & accuracy
    gt_mag, _, _ = sobel_magnitude(gt_rgb)
    pr_mag, _, _ = sobel_magnitude(pred_rgb)
    rgb_edge_mask = gt_mag >= np.percentile(gt_mag, 90)
    combined_edge = rgb_edge_mask | edge_band
    if combined_edge.any():
        diff_e = pred_rgb[combined_edge].astype(np.float32) - gt_rgb[combined_edge].astype(np.float32)
        mse_e = float(np.mean(diff_e * diff_e))
        edge_psnr_db = float(10.0 * math.log10(255.0 * 255.0 / mse_e)) if mse_e > 0 else 99.0
        edge_l1 = float(np.mean(np.abs(diff_e)) / 255.0)
    else:
        edge_psnr_db = edge_l1 = None
    edge_sharpness_ratio = float(np.mean(pr_mag[rgb_edge_mask]) / max(float(np.mean(gt_mag[rgb_edge_mask])), 1e-6))
    edge_width = measure_edge_width_10_90(gt_rgb, pred_rgb)

    return dict(
        full=full_rgb_score,
        crop=crop_rgb_score,
        hole_fraction=float(holes.mean()),
        black_fraction=float((pred_rgb.max(2) < 3).mean()),
        floater_pct=floater_pct,
        front_alpha_mean=front_alpha_mean,
        front_depth_err_pct=front_depth_err_pct,
        depth_c2_safe=depth_c2_safe,
        depth_c1_safe=depth_c1_safe,
        depth_edge=depth_edge,
        plane=plane_stats,
        normal_med_deg=normal_med_deg,
        normal_mae_deg=normal_mae_deg,
        edge_psnr_db=edge_psnr_db,
        edge_l1=edge_l1,
        edge_sharpness_ratio=edge_sharpness_ratio,
        edge_width=edge_width,
    )
