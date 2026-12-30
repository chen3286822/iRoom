"""Unit tests for E3-MultiChart RANSAC multi-plane atlas & Z-buffered compositing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.e3_multichart_atlas import (
    bake_multichart_textures,
    extract_multichart_planes,
    load_multichart_atlas,
    render_multichart_view,
    save_multichart_atlas,
)


def _look_at_w2c(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_ref)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    t = -R @ cam_pos
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def _synth_stepped_scene_image(w2c: np.ndarray, intr: tuple[float, float, float, float], w: int, h: int) -> np.ndarray:
    """Render a ground-truth 2-plane stepped scene: table z=0.0, elevated box top z=-0.03 (3 cm closer)."""
    fx, fy, cx, cy = intr
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam_c = -R.T @ t
    yy, xx = np.mgrid[0:h, 0:w]
    dirs_w = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ R
    img = np.full((h, w, 3), 25, dtype=np.uint8)

    # Table plane z=0.0, |x|<=0.25, |y|<=0.20 (blue/white stripes)
    denom = dirs_w[..., 2]
    t0 = (0.0 - cam_c[2]) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    p0 = cam_c[None, None, :] + t0[..., None] * dirs_w
    m0 = (t0 > 0.1) & (np.abs(p0[..., 0]) <= 0.25) & (np.abs(p0[..., 1]) <= 0.20)
    stripe0 = (np.floor((p0[..., 0] + 0.5) / 0.025).astype(np.int32) % 2) == 0
    img[m0 & stripe0] = (210, 220, 240)
    img[m0 & (~stripe0)] = (60, 100, 190)

    # Elevated box top z=-0.03 (3 cm closer to camera at z=-0.6), |x|<=0.08, |y|<=0.06 (red/white checker)
    t1 = (-0.03 - cam_c[2]) / np.where(np.abs(denom) > 1e-6, denom, 1e-6)
    p1 = cam_c[None, None, :] + t1[..., None] * dirs_w
    m1 = (t1 > 0.1) & (t1 < t0) & (np.abs(p1[..., 0]) <= 0.08) & (np.abs(p1[..., 1]) <= 0.06)
    chk = ((np.floor((p1[..., 0] + 0.5) / 0.015).astype(np.int32) + np.floor((p1[..., 1] + 0.5) / 0.015).astype(np.int32)) % 2) == 0
    img[m1 & chk] = (240, 240, 240)
    img[m1 & (~chk)] = (220, 50, 50)
    return img


class TestE3MultiChartAtlas(unittest.TestCase):
    def test_parallel_stepped_planes_baking_roundtrip_and_fallback(self) -> None:
        rng = np.random.default_rng(7)
        # Base plane z=0.0 (1200 pts) + elevated 3 cm box top z=-0.03 (600 pts)
        gx, gy = np.meshgrid(np.linspace(-0.22, 0.22, 40), np.linspace(-0.18, 0.18, 30))
        pts_base = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        bx, by = np.meshgrid(np.linspace(-0.075, 0.075, 25), np.linspace(-0.055, 0.055, 24))
        pts_box = np.column_stack([bx.ravel(), by.ravel(), np.full(bx.size, -0.03)])
        pts = np.vstack([pts_base, pts_box]) + rng.normal(0, 0.0005, (gx.size + bx.size, 3))

        cam_positions = [
            np.array([-0.15, -0.05, -0.55]),
            np.array([0.0, 0.0, -0.55]),
            np.array([0.15, 0.05, -0.55]),
        ]
        intr = (520.0, 520.0, 200.0, 150.0)
        views = []
        for i, cp in enumerate(cam_positions):
            w2c = _look_at_w2c(cp, np.array([0.0, 0.0, 0.0]))
            views.append({
                "name": f"still_{i}.jpg",
                "R": w2c[:3, :3],
                "t": w2c[:3, 3],
                "cam_c": cp,
                "fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3],
                "image": _synth_stepped_scene_image(w2c, intr, 400, 300),
            })

        charts = extract_multichart_planes(
            pts, np.stack(cam_positions),
            max_planes=4, dist_thresh_m=0.005, min_inliers=200,
            texel_mm=2.0, max_chart_dim=512, support_bin_m=0.02, support_dilate=0, seed=42,
        )
        self.assertEqual(len(charts), 2)
        zs = sorted(float(c.origin[2]) for c in charts)
        self.assertAlmostEqual(zs[0], -0.03, delta=0.002)
        self.assertAlmostEqual(zs[1], 0.00, delta=0.002)

        bake_multichart_textures(charts, views, top_k=3, min_cos_theta=0.4, occlusion_eps_m=0.005)
        with tempfile.TemporaryDirectory() as td:
            adir = Path(td) / "atlas"
            meta = save_multichart_atlas(charts, adir, jpeg_quality=95)
            self.assertGreater(meta["disk_bytes"], 0)
            reloaded = load_multichart_atlas(adir)
            self.assertEqual(len(reloaded), 2)

            # Novel oblique viewpoint tests parallax correctness on elevated 3 cm box
            novel_w2c = _look_at_w2c(np.array([0.12, -0.10, -0.52]), np.array([0.0, 0.0, 0.0]))
            gt = _synth_stepped_scene_image(novel_w2c, intr, 400, 300)
            bg = np.full((300, 400, 3), 25, dtype=np.uint8)
            pred, _, hit = render_multichart_view(reloaded, novel_w2c, intr, 400, 300, background_rgb=bg)
            self.assertGreater(float(hit.mean()), 0.2)
            # Outside chart hits must match background cleanly
            self.assertTrue(np.all(pred[~hit] == 25))
            # Interior box & table reconstruction error must be very small (no 3 cm parallax tearing!)
            mae = float(np.mean(np.abs(pred[hit].astype(np.float32) - gt[hit].astype(np.float32))))
            self.assertLess(mae, 18.0)

    def test_joint_gaussian_depth_occlusion(self) -> None:
        from tools.experiments.e3_multichart_atlas import PlaneChart
        ch = PlaneChart(
            chart_id=0,
            origin=np.array([0.0, 0.0, 0.55]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            normal=np.array([0.0, 0.0, -1.0]),
            u_min=-0.30, v_min=-0.30, texel_m=0.01,
            width=60, height=60, inlier_count=500,
            rgb=np.full((60, 60, 3), (255, 0, 0), dtype=np.uint8),
            mask=np.ones((60, 60), dtype=bool),
        )
        w2c = np.eye(4, dtype=np.float64)
        intr = (100.0, 100.0, 50.0, 40.0)
        bg_rgb = np.full((80, 100, 3), (0, 255, 0), dtype=np.uint8)
        bg_depth = np.full((80, 100), 0.70, dtype=np.float32)   # behind chart (0.55 m)
        bg_alpha = np.ones((80, 100), dtype=np.float32)
        # Foreground non-planar object at 0.40 m inside [25:55, 35:65]
        bg_depth[25:55, 35:65] = 0.40
        # Transparent pixel at [25:35, 35:45] must NOT occlude chart
        bg_alpha[25:35, 35:45] = 0.2

        rgb, _, hit, occ = render_multichart_view(
            [ch], w2c, intr, 100, 80,
            background_rgb=bg_rgb, background_depth=bg_depth, background_alpha=bg_alpha,
            joint_depth_margin_m=0.015, return_occluded_mask=True,
        )
        # Opaque foreground pixel keeps green bg & is marked occluded
        self.assertTrue(np.all(rgb[40, 50] == np.array([0, 255, 0], dtype=np.uint8)))
        self.assertFalse(bool(hit[40, 50]))
        self.assertTrue(bool(occ[40, 50]))
        # Transparent foreground pixel lets red chart show through
        self.assertTrue(np.all(rgb[30, 40] == np.array([255, 0, 0], dtype=np.uint8)))
        self.assertTrue(bool(hit[30, 40]))
        # Far background (0.70 m) is overwritten by red chart (0.55 m)
        self.assertTrue(np.all(rgb[40, 20] == np.array([255, 0, 0], dtype=np.uint8)))
        self.assertTrue(bool(hit[40, 20]))

    def test_coherent_joint_depth_rejects_speckles_preserves_object(self) -> None:
        from tools.experiments.e3_multichart_atlas import PlaneChart
        ch = PlaneChart(
            chart_id=0,
            origin=np.array([0.0, 0.0, 0.60]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            normal=np.array([0.0, 0.0, -1.0]),
            u_min=-0.40, v_min=-0.40, texel_m=0.01,
            width=80, height=80, inlier_count=500,
            rgb=np.full((80, 80, 3), (255, 0, 0), dtype=np.uint8),
            mask=np.ones((80, 80), dtype=bool),
        )
        w2c = np.eye(4, dtype=np.float64)
        intr = (100.0, 100.0, 50.0, 40.0)
        bg_rgb = np.full((80, 100, 3), (0, 255, 0), dtype=np.uint8)
        bg_depth = np.full((80, 100), 0.61, dtype=np.float32)  # flat surface just behind chart
        bg_alpha = np.ones((80, 100), dtype=np.float32)
        # Isolated 1-px depth spike speckle on flat text
        bg_depth[35, 30] = 0.45
        # Thin 1-px strip noise (should be opened away by coherent mode)
        bg_depth[38, 25:33] = 0.50
        # Genuine 3D foreground object [25:55, 55:75] at 0.40 m (20 cm closer)
        bg_depth[25:55, 55:75] = 0.40
        # Semi-transparent halo at 0.40 m (alpha=0.6 < 0.75) should NOT occlude
        bg_depth[45:55, 25:35] = 0.40
        bg_alpha[45:55, 25:35] = 0.60

        rgb_raw, _, hit_raw, _ = render_multichart_view(
            [ch], w2c, intr, 100, 80,
            background_rgb=bg_rgb, background_depth=bg_depth, background_alpha=bg_alpha,
            joint_depth_margin_m=0.015, joint_z_mode="raw", return_occluded_mask=True,
        )
        rgb_coh, _, hit_coh, occ_coh = render_multichart_view(
            [ch], w2c, intr, 100, 80,
            background_rgb=bg_rgb, background_depth=bg_depth, background_alpha=bg_alpha,
            joint_depth_margin_m=0.020, joint_z_mode="coherent", return_occluded_mask=True,
        )
        # Raw mode gets punched by the 1-px spike and thin strip
        self.assertFalse(bool(hit_raw[35, 30]))
        self.assertFalse(bool(hit_raw[38, 28]))
        # Coherent mode rejects both speckles AND semi-transparent halo
        self.assertTrue(bool(hit_coh[35, 30]))
        self.assertTrue(bool(hit_coh[38, 28]))
        self.assertTrue(bool(hit_coh[50, 30]))
        self.assertTrue(np.all(rgb_coh[35, 30] == np.array([255, 0, 0], dtype=np.uint8)))
        # Genuine 3D foreground object stays cleanly occluded in coherent mode
        self.assertFalse(bool(hit_coh[40, 65]))
        self.assertTrue(bool(occ_coh[40, 65]))
        self.assertTrue(np.all(rgb_coh[40, 65] == np.array([0, 255, 0], dtype=np.uint8)))
        self.assertGreater(int(occ_coh.sum()), 400)

    def test_mipmap_sampling_reduces_aliasing(self) -> None:
        from tools.experiments.e3_multichart_atlas import PlaneChart
        # High-frequency 2-px vertical stripes viewed at non-integer scale (~4.27 texels/pixel)
        yy, xx = np.mgrid[0:128, 0:128]
        chk = (((xx // 2) & 1) * 255).astype(np.uint8)
        rgb = np.stack([chk, chk, chk], axis=-1)
        ch = PlaneChart(
            chart_id=0, origin=np.array([0.0, 0.0, 1.6]),
            u_axis=np.array([1.0, 0.0, 0.0]), v_axis=np.array([0.0, 1.0, 0.0]),
            normal=np.array([0.0, 0.0, -1.0]),
            u_min=-0.32, v_min=-0.32, texel_m=0.005,
            width=128, height=128, inlier_count=500,
            rgb=rgb, mask=np.ones((128, 128), dtype=bool),
        )
        w2c = np.eye(4, dtype=np.float64)
        intr = (75.0, 75.0, 32.15, 32.0)  # scale_px = 1.6 / (75 * 0.005) = 4.27 -> LOD ~2.09
        r_nomip, _, h0 = render_multichart_view([ch], w2c, intr, 64, 64, use_mipmap=False)
        r_mip, _, h1 = render_multichart_view([ch], w2c, intr, 64, 64, use_mipmap=True)
        self.assertTrue(np.array_equal(h0, h1))
        self.assertGreater(int(h0.sum()), 400)
        # No-mipmap suffers heavy moire aliasing; mipmap smoothly averages toward mid-gray (~127.5)!
        err_nomip = float(np.mean(np.abs(r_nomip[h0].astype(np.float32) - 127.5)))
        err_mip = float(np.mean(np.abs(r_mip[h1].astype(np.float32) - 127.5)))
        self.assertGreater(err_nomip, 50.0)
        self.assertLess(err_mip, 15.0)


if __name__ == "__main__":
    unittest.main()
