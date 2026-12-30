"""Unit tests for P1 competitors and P2 Dinic graph-cut / registration / Poisson engine."""

from __future__ import annotations

import unittest

import numpy as np

from tools.experiments.e3_multichart_atlas import PlaneChart
from tools.experiments.p1_p2_competitors_and_seam import (
    _shift_image_bilinear,
    _solve_chart_mrf_patch_composite,
    dinic_min_cut,
    estimate_uv_shift_ncc,
    poisson_blend_chart,
)


class TestP1P2CompetitorsAndSeam(unittest.TestCase):
    def test_dinic_min_cut_exact(self) -> None:
        # Classic 4-node graph: s=0, a=1, b=2, t=3; min-cut = 4 ({0,1} | {2,3} or {0,2})
        edges = [
            (0, 1, 3.0), (0, 2, 2.0),
            (1, 2, 1.0), (1, 3, 2.0),
            (2, 3, 3.0),
        ]
        # s->a(3), s->b(2), a->b(1), a->t(2), b->t(3): max flow = 5 (a->t 2 + b->t 3)
        flow, in_src = dinic_min_cut(4, 0, 3, edges)
        self.assertAlmostEqual(flow, 5.0, places=6)
        self.assertTrue(in_src[0])
        self.assertFalse(in_src[3])

        # Bottleneck bridge of capacity 1.5
        edges2 = [(0, 1, 10.0), (1, 2, 1.5), (2, 3, 10.0)]
        flow2, in_src2 = dinic_min_cut(4, 0, 3, edges2)
        self.assertAlmostEqual(flow2, 1.5, places=6)
        self.assertEqual(in_src2, [True, True, False, False])

    def test_grad_graphcut_avoids_high_gradient_stroke(self) -> None:
        # Synthetic 48x144 chart (patch_px=24 => 2x6 patches).
        # View 0 strongly favored on cols 0..1; View 1 strongly favored on cols 4..5.
        # Columns 2..3 have tied unary cost; high-contrast vertical stroke sits on boundary x=72 (between col 2 & 3).
        # Gradient-aware graph-cut must NOT place the seam through x=72; it should shift seam to x=48 or x=96!
        h, w = 48, 144
        base = np.full((h, w, 3), 200, dtype=np.uint8)
        # Put a strong high-contrast vertical black/white stroke right across x=70..74
        base[:, 70:74] = 10
        rgb0 = base.copy()
        rgb1 = base.copy()
        # Add slight color offset on view 1 outside stroke to break ties realistically
        rgb1[:, 70:74] = 240  # disagrees sharply across x=72!

        sc0 = np.full((h, w), 1.0, dtype=np.float32)
        sc1 = np.full((h, w), 1.0, dtype=np.float32)
        sc0[:, :48] = 5.0
        sc1[:, :48] = 0.2
        sc0[:, 96:] = 0.2
        sc1[:, 96:] = 5.0

        ch = PlaneChart(
            chart_id=0, origin=np.zeros(3), u_axis=np.array([1.0, 0, 0]),
            v_axis=np.array([0, 1.0, 0]), normal=np.array([0, 0, -1.0]),
            u_min=0.0, v_min=0.0, texel_m=0.001, width=w, height=h, inlier_count=100,
        )
        proj = [
            {"vi": 0, "rgb": rgb0, "mask": np.ones((h, w), dtype=bool), "score": sc0},
            {"vi": 1, "rgb": rgb1, "mask": np.ones((h, w), dtype=bool), "score": sc1},
        ]
        _, _, info = _solve_chart_mrf_patch_composite(
            ch, proj, patch_px=24, mode="grad_graphcut",
            lambda_base=0.5, lambda_col=4.0, lambda_grad=8.0,
        )
        # Verify seam does NOT split the high-gradient stroke at col 72 (both rows agree across col 72)
        self.assertEqual(info["unique_views"], 2)
        self.assertGreater(info["seam_edges"], 0)
        # Check pixel output right at the stroke [:, 70:74] is uniform (not torn)
        rgb_out, _, _ = _solve_chart_mrf_patch_composite(
            ch, proj, patch_px=24, mode="grad_graphcut",
            lambda_base=0.5, lambda_col=4.0, lambda_grad=8.0,
        )
        left_s = float(rgb_out[:, 71].mean())
        right_s = float(rgb_out[:, 72].mean())
        self.assertLess(abs(left_s - right_s), 5.0)

    def test_local_reg_recovers_subpixel_shift(self) -> None:
        rng = np.random.default_rng(123)
        h, w = 96, 128
        # Build crisp grid/text-like texture pattern
        anchor = np.full((h, w, 3), 230, dtype=np.uint8)
        for y in range(16, 80, 14):
            anchor[y:y + 3, 18:110] = 30
        for x in range(20, 110, 18):
            anchor[16:80, x:x + 2] = 45
        anchor = np.clip(anchor.astype(np.int32) + rng.integers(-4, 5, anchor.shape), 0, 255).astype(np.uint8)
        mask = np.ones((h, w), dtype=bool)
        # Create cand shifted opposite so sampling cand(y + dv, x + du) recovers (+2.5, -1.5)
        cand, cmask = _shift_image_bilinear(anchor, mask, -2.5, 1.5)

        du, dv, n0, n1 = estimate_uv_shift_ncc(anchor, mask, cand, cmask, max_shift=6, min_overlap=200, stride=2)
        self.assertAlmostEqual(du, 2.5, delta=0.5)
        self.assertAlmostEqual(dv, -1.5, delta=0.5)
        self.assertGreater(n1, n0 + 0.1)

    def test_poisson_blend_smooths_exposure_step(self) -> None:
        h, w = 64, 96
        comp = np.full((h, w, 3), 120, dtype=np.uint8)
        # Add +40 exposure jump on right half
        comp[:, 48:] = 160
        # Add crisp dark horizontal stripe on left & right (interior gradient to preserve!)
        comp[28:34, 16:40] = 40
        comp[28:34, 56:80] = 80
        lbl = np.zeros((h, w), dtype=np.int32)
        lbl[:, 48:] = 1
        vm = np.ones((h, w), dtype=bool)

        blended = poisson_blend_chart(comp, lbl, vm, n_iters=120, omega=1.6)
        raw_jump = abs(float(comp[12:20, 48].mean()) - float(comp[12:20, 47].mean()))
        bld_jump = abs(float(blended[12:20, 48].mean()) - float(blended[12:20, 47].mean()))
        self.assertLess(bld_jump, raw_jump * 0.25)
        # Interior dark stripe contrast must remain strong
        raw_contrast = abs(float(comp[18, 28].mean()) - float(comp[31, 28].mean()))
        bld_contrast = abs(float(blended[18, 28].mean()) - float(blended[31, 28].mean()))
        self.assertGreater(bld_contrast, raw_contrast * 0.75)


if __name__ == "__main__":
    unittest.main()