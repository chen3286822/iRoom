"""Unit tests for Stage B zero-leakage adaptive budget knapsack allocator."""

from __future__ import annotations

import unittest

import numpy as np

from tools.experiments.e3_multichart_atlas import PlaneChart
from tools.experiments.stage_b_adaptive_budget import (
    CAND_TILE_MM,
    allocate_budget_knapsack,
    build_tile_adaptive_charts,
    score_tiles_training_utility,
)


class TestStageBAdaptiveBudget(unittest.TestCase):
    def test_knapsack_prioritizes_high_utility_chart_under_budget(self) -> None:
        # Chart 0: blank low-utility wall (flat gain, expensive)
        # Chart 1: dense fine text (huge gain per byte)
        # Chart 2: medium text
        utilities = [
            [0.0, 0.2, 0.25, 0.26],
            [0.0, 3.0, 6.0, 8.5],
            [0.0, 1.0, 1.8, 2.2],
        ]
        byte_costs = [
            [0, 500, 1200, 2500],
            [0, 200, 450, 900],
            [0, 200, 450, 900],
        ]
        choice = allocate_budget_knapsack(utilities, byte_costs, budget_bytes=1200)
        total_b = sum(byte_costs[i][choice[i]] for i in range(3))
        self.assertLessEqual(total_b, 1200)
        # Chart 1 must receive max resolution (idx 3), Chart 0 must be dropped (idx 0)!
        self.assertEqual(choice[1], 3)
        self.assertEqual(choice[0], 0)

    def test_tile_adaptive_concentrates_budget_on_text_patch(self) -> None:
        # Build a synthetic front-facing training still (400x400) viewing two 0.5m x 0.5m planes at z=0.45m:
        #   - Plane 0 (left/center): smooth gray background with a small 10cm x 10cm high-contrast checkerboard "text" patch
        #   - Plane 1 (right): completely flat blank wall
        w, h = 400, 400
        fx, fy, cx, cy = 420.0, 420.0, 200.0, 200.0
        img = np.full((h, w, 3), 210, dtype=np.uint8)
        # Draw high-contrast checkerboard patch in the upper-left corner of plane 0's projection
        yy, xx = np.mgrid[110:190, 110:190]
        chk = ((xx // 4) + (yy // 4)) % 2 == 0
        img[110:190, 110:190][chk] = (20, 20, 20)
        img[110:190, 110:190][~chk] = (245, 245, 245)

        R = np.eye(3, dtype=np.float64)
        cam_c = np.array([0.0, 0.0, -0.45], dtype=np.float64)
        t = -R @ cam_c
        stills = [{
            "name": "s0", "R": R, "t": t, "cam_c": cam_c,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "image": img,
        }]

        # Plane 0 covers [-0.20, 0.20] x [-0.20, 0.20] at z=0
        c0 = PlaneChart(
            chart_id=0,
            origin=np.array([0.0, 0.0, 0.0]),
            normal=np.array([0.0, 0.0, -1.0]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            u_min=-0.20, v_min=-0.20, texel_m=0.002, width=200, height=200,
            inlier_count=1200,
            rgb=np.zeros((200, 200, 3), dtype=np.uint8),
            mask=np.ones((200, 200), dtype=bool),
        )
        # Plane 1 (blank wall) at x=+0.45m, also visible inside the image
        c1 = PlaneChart(
            chart_id=1,
            origin=np.array([0.16, 0.0, 0.02]),
            normal=np.array([0.0, 0.0, -1.0]),
            u_axis=np.array([1.0, 0.0, 0.0]),
            v_axis=np.array([0.0, 1.0, 0.0]),
            u_min=-0.10, v_min=-0.10, texel_m=0.002, width=100, height=100,
            inlier_count=1200,
            rgb=np.zeros((100, 100, 3), dtype=np.uint8),
            mask=np.ones((100, 100), dtype=bool),
        )

        tile_recs, utils, bcosts = score_tiles_training_utility(
            [c0, c1], stills, probe_texel_mm=2.0, tile_m=0.10, cand_scales_mm=CAND_TILE_MM,
        )
        self.assertGreater(len(tile_recs), 4)
        # Highest-scoring tile must come from plane 0 (the checkerboard patch)
        best_tile = max(tile_recs, key=lambda r: r["score"])
        self.assertEqual(best_tile["chart_id"], 0)
        self.assertGreater(best_tile["score"], 0.5)

        # Under tight budget, blank plane 1 should be dropped and fine sub-chart should cover the patch
        choice = allocate_budget_knapsack(utils, bcosts, budget_bytes=22_000)
        chosen_scales = [CAND_TILE_MM[idx] for idx in choice]
        sub_charts = build_tile_adaptive_charts([c0, c1], tile_recs, chosen_scales, max_dim=1024)
        self.assertGreaterEqual(len(sub_charts), 1)

        # Verify strictly disjoint UV masks across sub-charts emitted from the same plane
        u_test = np.linspace(-0.20, 0.20, 120)
        v_test = np.linspace(-0.20, 0.20, 120)
        vv, uu = np.meshgrid(v_test, u_test, indexing="ij")
        cov_count = np.zeros_like(uu, dtype=np.int32)
        for sc in sub_charts:
            if abs(float(sc.origin[0])) < 1e-6:  # belongs to plane 0
                assert sc.mask is not None
                ix = np.floor((uu - sc.u_min) / sc.texel_m).astype(np.int32)
                iy = np.floor((vv - sc.v_min) / sc.texel_m).astype(np.int32)
                inb = (ix >= 0) & (ix < sc.width) & (iy >= 0) & (iy < sc.height)
                hit = np.zeros_like(inb)
                hit[inb] = sc.mask[iy[inb], ix[inb]]
                cov_count += hit.astype(np.int32)
        self.assertEqual(int(cov_count.max()), 1, "Sub-charts on the same plane must be strictly disjoint!")
        # Verify blank plane 1 received zero active tiles under tight budget
        p1_active = [s for r, s in zip(tile_recs, chosen_scales) if r["chart_id"] == 1 and s is not None]
        self.assertEqual(len(p1_active), 0)
        # Verify the top-scoring text patch tile got the finest allocated scale
        p0_scales = [s for r, s in zip(tile_recs, chosen_scales) if r["chart_id"] == 0 and s is not None]
        self.assertGreaterEqual(len(p0_scales), 1)
        best_idx = max(range(len(tile_recs)), key=lambda i: tile_recs[i]["score"])
        self.assertIsNotNone(chosen_scales[best_idx])
        self.assertLessEqual(float(chosen_scales[best_idx]), min(float(s) for s in p0_scales) + 1e-6)


if __name__ == "__main__":
    unittest.main()
