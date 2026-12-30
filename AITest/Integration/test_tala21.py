"""CPU invariants for native visibility scoring, encoded candidates and exact allocation."""

import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.e3_multichart_atlas import PlaneChart, save_multichart_atlas
from tools.experiments.hybrid_container import _encode_chart_blobs
from tools.experiments.tala21 import choose, profile_plane, native_detail, tile_fraction, match_single


class TestTala21(unittest.TestCase):
    def test_dp_includes_dominated_and_greedy_trap(self):
        rows = [[(1, 0, "base"), (4, 5, "plus"), (5, 4, "worse")], [(1, 0, "base"), (6, 8, "fine")]]
        self.assertEqual(choose(rows, 7, True)[1], 5)
        self.assertEqual(choose(rows, 7), (7, 8, ["base", "fine"]))
        with self.assertRaises(ValueError):
            choose(rows, 1)

    def test_exact_against_six_plane_enumeration(self):
        rng = np.random.default_rng(7)
        rows = [[(int(rng.integers(2, 30)), float(rng.random()), k) for k in range(4)] for _ in range(6)]
        best = max(sum(o[1] for o in s) for s in itertools.product(*rows) if sum(o[0] for o in s) <= 90)
        self.assertAlmostEqual(choose(rows, 90)[1], best)

    def test_native_strokes_occlusion_and_support(self):
        img = np.zeros((256, 256), np.uint8)
        img[:, ::2] = 255
        self.assertGreater(native_detail(img, np.array([40]), np.array([40]))[0], 0)

        # A fronto-parallel sheet fully occludes the rear one.
        def plane(i, z):
            return PlaneChart(
                i,
                np.array([0.0, 0.0, z]),
                np.eye(3)[0],
                np.eye(3)[1],
                -np.eye(3)[2],
                -0.1,
                -0.1,
                0.001,
                200,
                200,
                1000,
                mask=np.ones((200, 200), bool),
            )

        a, b = plane(0, 1), plane(1, 0.8)
        view = dict(R=np.eye(3), t=np.zeros(3), cam_c=np.zeros(3), fx=900, fy=900, cx=128, cy=128)

        def score(planes, views):
            return sum(t["value"] for t in profile_plane(a, planes, views, [img] * len(views)))

        self.assertGreater(score([a], [view]), 0)
        self.assertEqual(score([a, b], [view]), 0)
        self.assertLess(score([a], [view, dict(view, cx=400)]), score([a], [view]))
        np.testing.assert_allclose(tile_fraction(a.mask, 0.001, [dict(i=0, j=1)]), [0.01])

    def test_no_second_jpeg_generation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            c = PlaneChart(
                0,
                np.zeros(3),
                *np.eye(3),
                0,
                0,
                0.001,
                17,
                13,
                4,
                np.random.default_rng(12).integers(0, 256, (13, 17, 3), dtype=np.uint8),
                np.ones((13, 17), bool),
            )
            save_multichart_atlas([c], root)
            pair = ((root / "chart_00.jpg").read_bytes(), (root / "chart_00_mask.png").read_bytes())
            _, blob = _encode_chart_blobs([c], encoded=[pair])
            self.assertEqual(blob, b"".join(pair))
            with self.assertRaises(ValueError):
                _encode_chart_blobs([c], encoded=[pair[::-1]])

    def test_byte_matched(self):
        rows = [[dict(key="single_1", size=999, u=1), dict(key="single_2", size=1001, u=10)]]
        self.assertEqual(match_single(rows, 1000)[0], 999)

    def test_guard_is_local_and_preserves_closeup_density(self):
        from tools.experiments.tala21 import DIMS, guard_options

        row = [dict(key=f"{mode}_{dim}", size=dim) for dim in DIMS for mode in ["multi", "single"]]
        fixed, options = guard_options([row, row], [[dict(gsd=6.0)], [dict(gsd=2.0)]], 2200)
        self.assertEqual(fixed, 1100)
        self.assertEqual([o["size"] for o in options[0]], [1100, 1100, 1400, 1400])
        self.assertEqual(options[1][0]["size"], 880)
        with self.assertRaises(ValueError):
            guard_options([row], [[dict(gsd=2.0)]], 100)

    def test_joint_solver_mixes_modes_under_real_costs(self):
        from tools.experiments.tala21 import plan

        row = [dict(key="single_440", size=15, u=1.0), dict(key="multi_440", size=20, u=1.1)]
        row2 = [dict(key="single_440", size=13, u=0.1), dict(key="multi_700", size=25, u=2.0)]
        self.assertEqual(plan([row, row2], 40), (40, 3.0, ["single_440", "multi_700"]))
        with self.assertRaises(ValueError):
            match_single([row], 50)
