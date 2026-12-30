"""Unit tests for strict `.ihyb`-only evaluator helpers (IRGS v3 SH0/SH3 xyz reading & switch rate)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.ihyb_strict_eval import (
    _read_irgs_xyz,
    compute_visibility_switch_rate,
)
from tools.splat.ply_to_splat import pack_irgs_v3


class TestIhybStrictEval(unittest.TestCase):
    def test_read_irgs_v3_sh0_and_sh3_xyz(self) -> None:
        from AITest.Integration.test_hybrid_container import _write_synth_ply
        with tempfile.TemporaryDirectory() as td:
            ply = Path(td) / "bg.ply"
            _write_synth_ply(ply, n=10)
            s_sh0 = Path(td) / "bg_sh0.splat"
            s_sh3 = Path(td) / "bg_sh3.splat"
            pack_irgs_v3(ply, s_sh0, has_sh3=False)
            pack_irgs_v3(ply, s_sh3, has_sh3=True)

            xyz0, info0 = _read_irgs_xyz(s_sh0)
            xyz3, info3 = _read_irgs_xyz(s_sh3)
            self.assertFalse(info0["has_sh3"])
            self.assertTrue(info3["has_sh3"])
            self.assertEqual(xyz0.shape, (10, 3))
            np.testing.assert_allclose(xyz0, xyz3, atol=1e-6)
            self.assertAlmostEqual(float(xyz0[3, 0]), 0.15, places=5)

    def test_visibility_switch_rate_zero_when_identical(self) -> None:
        cm = np.zeros((40, 50), dtype=bool)
        cm[10:30, 15:35] = True
        dep = np.full((40, 50), 1.0, dtype=np.float32)
        alp = np.ones((40, 50), dtype=np.float32)
        pose = {"fx": 50.0, "fy": 50.0, "cx": 25.0, "cy": 20.0, "w2c_cv": np.eye(4, dtype=np.float64)}
        self.assertEqual(compute_visibility_switch_rate([cm, cm], [dep, dep], [alp, alp], [pose, pose]), 0.0)
        self.assertGreater(compute_visibility_switch_rate([cm, ~cm], [dep, dep], [alp, alp], [pose, pose]), 0.99)


if __name__ == "__main__":
    unittest.main()
