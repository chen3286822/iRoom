"""Unit tests for --stage2-stills-only parity in CUDA E07 trainer."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.experiments.cuda_e07_backend import TrainConfig, resolve_active_still_prob


class TestWinW4Stage2StillsOnly(unittest.TestCase):
    def test_default_is_zero(self) -> None:
        cfg = TrainConfig()
        self.assertEqual(cfg.stage2_stills_only, 0)

    def test_stage1_and_stage2_probabilities(self) -> None:
        cfg_mixed = TrainConfig(tex_res=16, tex_start=450, tex_freeze_geom=True, still_prob=0.60, stage2_stills_only=0)
        cfg_e1 = TrainConfig(tex_res=16, tex_start=450, tex_freeze_geom=True, still_prob=0.60, stage2_stills_only=1)

        # Warmup (step <= 120)
        self.assertEqual(resolve_active_still_prob(cfg_mixed, 50, True), 0.0)
        self.assertEqual(resolve_active_still_prob(cfg_e1, 50, True), 0.0)

        # Stage-1 frozen-geom cap (120 < step < tex_start)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_mixed, 200, True), 0.15)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_e1, 200, True), 0.15)

        # Stage-2 (step >= tex_start)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_mixed, 450, True), 0.60)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_mixed, 1000, True), 0.60)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_e1, 450, True), 1.0)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_e1, 1000, True), 1.0)

        # Fallback when no stills are available
        self.assertEqual(resolve_active_still_prob(cfg_e1, 450, False), 0.0)
        self.assertEqual(resolve_active_still_prob(cfg_mixed, 450, False), 0.0)

        # No-texture mode ignores stage2_stills_only
        cfg_notex = TrainConfig(tex_res=0, tex_start=450, still_prob=0.60, stage2_stills_only=1)
        self.assertAlmostEqual(resolve_active_still_prob(cfg_notex, 450, True), 0.60)

    def test_cli_exposes_flag(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools/experiments/torch_e07_trainer.py"), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--stage2-stills-only", proc.stdout)


if __name__ == "__main__":
    unittest.main()
