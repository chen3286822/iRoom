"""Unit tests for tools/experiments/eval_competitor_renders_mac.py (no GPU or Vision required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.eval_competitor_renders_mac import (
    build_comparison_grid,
    discover_render_dirs,
    eval_rgb_metrics,
    format_summary_md,
)


class TestEvalCompetitorRendersMac(unittest.TestCase):
    def test_discover_render_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            a = root / "tg_high_7000"
            b = root / "incomplete"
            c = root / "nested" / "a2tg_high"
            a.mkdir(parents=True)
            b.mkdir(parents=True)
            c.mkdir(parents=True)
            img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
            for i in range(3):
                img.save(a / f"shared_aligned_{i}.png")
                img.save(a / f"raw_arkit_{i}.png")
                img.save(c / f"shared_aligned_{i}.png")
            (a / "stats.json").write_text(json.dumps({"MiB": 42.3}), encoding="utf-8")
            img.save(b / "shared_aligned_0.png")

            found = discover_render_dirs(root, n_views=3)
            names = [f["name"] for f in found]
            self.assertEqual(names, ["nested_a2tg_high", "tg_high_7000"])
            by_name = {f["name"]: f for f in found}
            self.assertEqual(len(by_name["tg_high_7000"]["raw_arkit"]), 3)
            self.assertEqual(by_name["tg_high_7000"]["stats"]["MiB"], 42.3)
            self.assertEqual(by_name["nested_a2tg_high"]["raw_arkit"], [])

    def test_eval_metrics_grid_and_summary(self) -> None:
        gt = np.full((64, 64, 3), 30, dtype=np.uint8)
        gt[:, 20:44, :] = 220
        pr = np.clip(gt.astype(np.int32) + 5, 0, 255).astype(np.uint8)
        m = eval_rgb_metrics(pr, gt, [8, 8, 56, 56])
        self.assertIsNotNone(m["full_psnr"])
        self.assertGreater(m["full_ssim"], 0.9)
        self.assertGreater(m["contrast"], 0.9)

        with tempfile.TemporaryDirectory() as td:
            out_png = Path(td) / "grid.png"
            row = {"roi_psnr": m["roi_psnr"], "sharp": m["sharp"], "legacy_ocr_pct": 50.0}
            build_comparison_grid(
                out_png=out_png,
                scene="S1_bookshelf",
                gt_imgs=[gt, gt, gt],
                gt_ocr_pcts=[90.0, 95.0, 96.0],
                columns=[("MockComp (42.3M)", [pr, pr, pr], [row, row, row])],
                roi=[8, 8, 56, 56],
                rot_ccw=0,
            )
            self.assertTrue(out_png.is_file())
            with Image.open(out_png) as im:
                self.assertEqual(im.mode, "RGB")
                self.assertGreater(im.size[0], 96)

        md = format_summary_md(
            "S1_bookshelf",
            {
                "tg_high_7000_shared_aligned": {
                    "mib": 42.3,
                    "median": {**m, "legacy_ocr_pct": 45.2, "cer_vs_gt_photo": 88.1},
                }
            },
        )
        self.assertIn("tg_high_7000_shared_aligned", md)
        self.assertIn("45.2%", md)
        self.assertIn("88.1%", md)


if __name__ == "__main__":
    unittest.main()
