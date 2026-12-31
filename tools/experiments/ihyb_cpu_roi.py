"""CPU reference for a cropped, untextured SH0-background .ihyb view."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .e3_multichart_atlas import render_multichart_view
from .hybrid_container import IHYB_HEADER, load_hybrid_ihyb


SPLAT = np.dtype([
    ("pos", "<f4", 3), ("scale", "<f2", 3), ("alpha", "<f2"),
    ("quat", "<f2", 4), ("color", "u1", 4),
])


def load_sh0(path: Path):
    info, charts = load_hybrid_ihyb(path)
    with path.open("rb") as f:
        offset, size = IHYB_HEADER.unpack(f.read(IHYB_HEADER.size))[3:5]
        f.seek(offset)
        bg = f.read(size)
    magic, version, count, tex, flags = struct.unpack_from("<4s4I", bg)
    if (magic, version, tex, flags) != (b"IRGS", 3, 0, 0) or size != 32 + count * SPLAT.itemsize:
        raise ValueError("Expected untextured IRGS v3 SH0 background")
    return info, charts, bg


def _rotation(q):
    w, x, y, z = (q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-6)).T
    return np.stack([
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ], axis=1).reshape(-1, 3, 3)


def background_roi(bg: bytes, view: dict, roi):
    """RenderV2Views depth moments, in OpenCV coordinates, sorted far to near."""
    splats = np.frombuffer(bg, SPLAT, offset=32)
    pose = np.asarray(view["w2c_cv"], dtype=np.float32)
    xyz = splats["pos"] @ pose[:3, :3].T + pose[:3, 3]
    fx, fy, cx, cy = (view[k] for k in ("fx", "fy", "cx", "cy"))
    width, height = view["w"], view["h"]
    x0, y0, x1, y1 = roi
    z = xyz[:, 2]
    xy = xyz[:, :2] / np.maximum(z[:, None], 0.15)
    centers = xy * np.array([fx, fy], np.float32) + np.array([cx, cy], np.float32)
    valid = (z > 0.15) & (z < 20) & (splats["alpha"] >= 1 / 255)
    valid &= np.all(np.abs(centers - [width / 2, height / 2]) <= [width * .625, height * .625], axis=1)
    order = np.flatnonzero(valid)
    order = order[np.argsort(-z[order])]
    splats, xy, centers, z = splats[order], xy[order], centers[order], z[order]

    # Project the three scaled local axes; use the same 0.3 px² low-pass as Metal.
    axes = pose[:3, :3] @ _rotation(splats["quat"].astype(np.float32))
    axes *= splats["scale"][:, None, :]
    limit = np.array([.65 * width / fx, .65 * height / fy], np.float32)
    projected = axes[:, :2] - np.clip(xy, -limit, limit)[:, :, None] * axes[:, 2:3]
    projected *= np.array([fx, fy], np.float32)[None, :, None] / z[:, None, None]
    cov = projected @ projected.transpose(0, 2, 1) + .3 * np.eye(2, dtype=np.float32)
    lam, vec = np.linalg.eigh(cov)
    lam = np.clip(lam, .05, (220 / 2.6) ** 2)
    inv = (vec / lam[:, None, :]) @ vec.transpose(0, 2, 1)
    radius = 2.6 * np.sqrt(np.sum(vec**2 * lam[:, None, :], axis=2))
    lo = np.maximum(np.floor(centers - radius).astype(int), [x0, y0])
    hi = np.minimum(np.ceil(centers + radius).astype(int), [x1, y1])

    rgb = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    depth = np.zeros(rgb.shape[:2], dtype=np.float32)
    alpha = np.zeros_like(depth)
    xs = np.arange(x0, x1, dtype=np.float32) + .5
    ys = np.arange(y0, y1, dtype=np.float32) + .5
    for i in np.flatnonzero((hi > lo).all(axis=1)):
        u, v = lo[i]
        r, b = hi[i]
        sy, sx = slice(v - y0, b - y0), slice(u - x0, r - x0)
        dx, dy = xs[sx] - centers[i, 0], ys[sy, None] - centers[i, 1]
        d2 = inv[i, 0, 0] * dx**2 + 2 * inv[i, 0, 1] * dx * dy + inv[i, 1, 1] * dy**2
        a = np.minimum(.99, np.exp(-.5 * d2) * splats["alpha"][i])
        a[(d2 > 6.76) | (a < 1 / 255)] = 0
        alpha[sy, sx] += a * (1 - alpha[sy, sx])
        depth[sy, sx] += a * (z[i] - depth[sy, sx])
        patch = rgb[sy, sx]
        patch += a[..., None] * (splats["color"][i, :3] - patch)
        np.rint(patch, out=patch)  # UNorm attachment
    np.divide(depth, alpha, out=depth, where=alpha > 1e-4)
    return rgb.astype(np.uint8), depth, alpha


def padded_roi(view, roi):
    # Median depth, erosion and dilation each require one neighbouring pixel.
    x, y, r, b = roi
    if not (0 <= x < r <= view["w"] and 0 <= y < b <= view["h"]):
        raise ValueError("ROI outside camera bounds")
    return max(0, x - 3), max(0, y - 3), min(view["w"], r + 3), min(view["h"], b + 3)


def composite_roi(charts, view, roi, background):
    x, y, r, b = roi
    left, top, right, bottom = padded_roi(view, roi)
    rgb, _, hit = render_multichart_view(
        charts, np.asarray(view["w2c_cv"], dtype=np.float64),
        (view["fx"], view["fy"], view["cx"] - left, view["cy"] - top),
        right - left, bottom - top, *background,
        joint_depth_margin_m=.020, joint_z_mode="coherent", use_mipmap=False,
    )
    crop = np.s_[y - top:b - top, x - left:r - left]
    return rgb[crop], hit[crop]
