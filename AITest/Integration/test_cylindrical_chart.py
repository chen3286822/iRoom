"""Unit tests for upright cylindrical chart extraction, baking, disk round-trip & rendering."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.cylindrical_chart import (
    bake_cylindrical_charts,
    extract_cylindrical_charts,
    load_cylindrical_charts,
    render_cylindrical_charts,
    save_cylindrical_charts,
)


def _look_at_w2c(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ cam_pos
    return w2c


def _synth_cyl_view(w2c: np.ndarray, intr: tuple[float, float, float, float], w: int, h: int, r: float = 0.05) -> np.ndarray:
    fx, fy, cx, cy = intr
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam_c = -R.T @ t
    yy, xx = np.mgrid[0:h, 0:w]
    dw = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ R
    a = dw[..., 0] ** 2 + dw[..., 2] ** 2
    b = 2.0 * (cam_c[0] * dw[..., 0] + cam_c[2] * dw[..., 2])
    c = cam_c[0] ** 2 + cam_c[2] ** 2 - r * r
    disc = b * b - 4.0 * a * c
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    ok = disc >= 0.0
    t0 = np.full((h, w), np.inf)
    t0[ok] = (-b[ok] - np.sqrt(disc[ok])) / (2.0 * a[ok])
    p = np.zeros((h, w, 3), dtype=np.float64)
    p[ok] = cam_c[None, :] + t0[ok, None] * dw[ok]
    m = ok & (t0 > 0.1) & (p[..., 1] >= -0.08) & (p[..., 1] <= 0.08)
    th = np.arctan2(p[..., 2], p[..., 0])
    stripe = (np.floor((th + np.pi) / 0.25).astype(np.int32) + np.floor((p[..., 1] + 0.1) / 0.025).astype(np.int32)) % 2 == 0
    img[m & stripe] = (235, 235, 235)
    img[m & (~stripe)] = (40, 120, 220)
    return img


class TestCylindricalChart(unittest.TestCase):
    def test_extract_bake_roundtrip_and_render(self) -> None:
        rng = np.random.default_rng(7)
        r_true = 0.050
        thetas = np.linspace(-2.5, -0.6, 32)  # front arc facing camera at z=-0.45
        hs = np.linspace(-0.075, 0.075, 16)
        tt, hh = np.meshgrid(thetas, hs)
        pts = np.column_stack([r_true * np.cos(tt.ravel()), hh.ravel(), r_true * np.sin(tt.ravel())])
        pts += rng.normal(0.0, 0.0004, pts.shape)

        cam_positions = [
            np.array([-0.14, 0.0, -0.42]),
            np.array([0.0, 0.0, -0.45]),
            np.array([0.14, 0.0, -0.42]),
        ]
        intr = (420.0, 420.0, 160.0, 120.0)
        views = []
        for i, cp in enumerate(cam_positions):
            w2c = _look_at_w2c(cp, np.array([0.0, 0.0, 0.0]))
            views.append({
                "name": f"v{i}", "R": w2c[:3, :3], "t": w2c[:3, 3], "cam_c": cp,
                "fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3],
                "image": _synth_cyl_view(w2c, intr, 320, 240, r=r_true),
            })

        cyls = extract_cylindrical_charts(
            pts, np.array([0.0, 1.0, 0.0]), np.stack(cam_positions),
            max_cylinders=2, r_min_m=0.02, r_max_m=0.10, dist_thresh_m=0.004,
            min_inliers=120, min_arc_deg=40.0, texel_mm=1.5, max_dim=256, seed=42,
        )
        self.assertGreaterEqual(len(cyls), 1)
        self.assertLess(abs(cyls[0].radius - r_true), 0.004)

        bake_cylindrical_charts(cyls, views)
        with tempfile.TemporaryDirectory() as td:
            info = save_cylindrical_charts(cyls, Path(td))
            self.assertGreater(info["disk_bytes"], 0)
            reloaded = load_cylindrical_charts(Path(td))
            novel = _look_at_w2c(np.array([0.06, 0.02, -0.43]), np.array([0.0, 0.0, 0.0]))
            gt = _synth_cyl_view(novel, intr, 320, 240, r=r_true)
            pred, _, hit = render_cylindrical_charts(reloaded, novel, intr, 320, 240)
            self.assertGreater(float(hit.mean()), 0.1)
            mae = float(np.mean(np.abs(pred[hit].astype(np.float32) - gt[hit].astype(np.float32))))
            self.assertLess(mae, 20.0)

    def test_height_banded_ransac_ignores_distant_clutter(self) -> None:
        rng = np.random.default_rng(13)
        r_true = 0.035
        thetas = np.linspace(-2.4, -0.7, 28)
        hs = np.linspace(-0.075, 0.075, 12)
        tt, hh = np.meshgrid(thetas, hs)
        bottle = np.column_stack([r_true * np.cos(tt.ravel()), hh.ravel(), r_true * np.sin(tt.ravel())])
        bottle += rng.normal(0.0, 0.0005, bottle.shape)

        # Add distant vertical clutter arc spanning a completely different height band (y in [0.45, 0.95])
        ct = np.linspace(-2.0, 1.0, 40)
        ch = np.linspace(0.45, 0.95, 14)
        ctt, chh = np.meshgrid(ct, ch)
        clutter = np.column_stack([0.08 * np.cos(ctt.ravel()), chh.ravel(), 0.08 * np.sin(ctt.ravel())])

        pts = np.vstack([bottle, clutter])
        cams = np.array([[0.0, 0.0, -0.40], [0.1, 0.0, -0.38]])
        cyls = extract_cylindrical_charts(
            pts, np.array([0.0, 1.0, 0.0]), cams,
            max_cylinders=2, r_min_m=0.020, r_max_m=0.085, dist_thresh_m=0.004,
            min_inliers=80, min_arc_deg=35.0, max_height_band_m=0.24,
            ransac_iters=900, texel_mm=1.0, max_dim=256, seed=42,
        )
        self.assertGreaterEqual(len(cyls), 1)
        # Compact bottle cylinder must be recovered cleanly without merging y>=0.45 clutter!
        hits_bottle = [c for c in cyls if abs(c.radius - r_true) < 0.004 and (c.h_max - c.h_min) < 0.22]
        self.assertGreaterEqual(len(hits_bottle), 1)


if __name__ == "__main__":
    unittest.main()
