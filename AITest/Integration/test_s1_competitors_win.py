"""Unit tests for tools/experiments/s1_competitors_win.py (no GPU or external repos required)."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.depth_priors import measure_edge_width_10_90 as ref_ew
from tools.experiments.depth_priors import sobel_magnitude as ref_sobel
from tools.experiments.s1_competitors_win import (
    PRESETS,
    build_stage_cmd,
    eval_rgb_metrics,
    package_runs,
)
from tools.experiments.score_poses import score as ref_score


class TestS1CompetitorsWin(unittest.TestCase):
    def test_all_presets_build_valid_stage_cmds(self) -> None:
        self.assertEqual(len(PRESETS), 8)
        for name, p in PRESETS.items():
            repo = Path("/fake/repo")
            data = Path("/fake/S1/colmap_vram8g")
            pre_dir = Path("/fake/work/pre")
            run_dir = Path("/fake/work") / name
            ckpt = pre_dir / "ckpts" / f"ckpt_{p['pre_steps'] - 1}.pt"

            pre_cmd = build_stage_cmd(
                python_exe="python",
                repo_dir=repo,
                preset_name=name,
                stage="pre",
                data_dir=data,
                result_dir=pre_dir,
            )
            self.assertIn("mcmc", pre_cmd)
            self.assertIn("2dgs", pre_cmd)
            self.assertIn("--disable-viewer", pre_cmd)
            self.assertIn(str(p["pre_pts"]), pre_cmd)
            if p["method"] == "tg":
                self.assertTrue(pre_cmd[1].endswith("simple_trainer_textured_gaussians.py"))
                self.assertNotIn("--absgrad", pre_cmd)
            else:
                self.assertEqual(Path(pre_cmd[1]), repo / "examples" / "trainer.py")
                self.assertIn("--absgrad", pre_cmd)
                self.assertEqual(int(pre_cmd[pre_cmd.index("--upscale-start-iter") + 1]), p["pre_steps"])

            model_cmd = build_stage_cmd(
                python_exe="python",
                repo_dir=repo,
                preset_name=name,
                stage="model",
                data_dir=data,
                result_dir=run_dir,
                pretrained_ckpt=ckpt,
            )
            self.assertIn("pretrained", model_cmd)
            self.assertIn(str(ckpt), model_cmd)
            self.assertIn("--textured-rgb", model_cmd)
            self.assertIn("--textured-alpha", model_cmd)
            self.assertIn(str(p["tex_res"]), model_cmd)
            self.assertIn("--strategy.refine-start-iter", model_cmd)
            if p["method"] == "a2tg":
                self.assertIn("--max-tex-res", model_cmd)
                self.assertIn("--upscale-grad2d", model_cmd)
                self.assertIn(str(p["upscale_stop_iter"]), model_cmd)
                fixed = build_stage_cmd(
                    python_exe="python", repo_dir=repo, preset_name=name, stage="model",
                    data_dir=data, result_dir=run_dir, pretrained_ckpt=ckpt, upscale_stop_iter=1002,
                )
                self.assertEqual(fixed[fixed.index("--upscale-stop-iter") + 1], "1002")
                self.assertEqual(fixed[fixed.index("--max-steps") + 1], str(p["steps"]))
            else:
                self.assertNotIn("--max-tex-res", model_cmd)

        with self.assertRaises(ValueError):
            build_stage_cmd(
                python_exe="python",
                repo_dir=Path("/fake/repo"),
                preset_name="tg_compact_1500",
                stage="model",
                data_dir=Path("/fake/data"),
                result_dir=Path("/fake/out"),
                pretrained_ckpt=None,
            )

    def test_metrics_match_reference_implementations(self) -> None:
        rng = np.random.default_rng(42)
        h, w = 128, 128
        gt = np.full((h, w, 3), 40, dtype=np.uint8)
        # Sharp vertical and horizontal bars so 10%-90% edge width has plenty of samples.
        gt[:, 32:64, :] = 220
        gt[32:64, 80:112, :] = 230
        gt[80:112, 20:100, :] = 210
        # Slight blur + mild noise to create non-trivial PSNR/SSIM/EdgeW/FFT.
        pr_f = 0.5 * gt.astype(np.float64) + 0.25 * np.roll(gt, 1, axis=1) + 0.25 * np.roll(gt, -1, axis=1)
        pr = np.clip(pr_f + rng.normal(0.0, 2.0, size=gt.shape), 0, 255).astype(np.uint8)
        roi = [8, 8, 120, 120]

        got = eval_rgb_metrics(pr, gt, roi)
        full_r = ref_score(pr, gt)
        rx0, ry0, rx1, ry1 = roi
        roi_r = ref_score(pr[ry0:ry1, rx0:rx1], gt[ry0:ry1, rx0:rx1])
        gt_mag, _, _ = ref_sobel(gt[ry0:ry1, rx0:rx1])
        pr_mag, _, _ = ref_sobel(pr[ry0:ry1, rx0:rx1])
        mask = gt_mag >= np.percentile(gt_mag, 90)
        sharp_r = float(np.mean(pr_mag[mask]) / max(float(np.mean(gt_mag[mask])), 1e-6))
        ew_r = ref_ew(gt[ry0:ry1, rx0:rx1], pr[ry0:ry1, rx0:rx1])

        self.assertAlmostEqual(got["full_psnr"], full_r["psnr_db"], delta=1e-4)
        self.assertAlmostEqual(got["full_ssim"], full_r["ssim"], delta=1e-3)
        self.assertAlmostEqual(got["roi_psnr"], roi_r["psnr_db"], delta=1e-4)
        self.assertAlmostEqual(got["roi_ssim"], roi_r["ssim"], delta=1e-3)
        self.assertAlmostEqual(got["sharp"], sharp_r, delta=1e-4)
        self.assertIsNotNone(got["edge_w"])
        self.assertAlmostEqual(got["edge_w"], ew_r["pred_width_px"], delta=1e-4)
        self.assertGreater(got["fft_mid"], 0.0)
        self.assertGreater(got["fft_high"], 0.0)

    def test_package_excludes_weights_and_writes_checksums(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td) / "work"
            run = work / "tg_compact_1500"
            (run / "ckpts").mkdir(parents=True)
            (run / "tb").mkdir(parents=True)

            img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
            for i in range(3):
                img.save(run / f"shared_aligned_{i}.png")
                img.save(run / f"raw_arkit_{i}.png")

            (run / "scores.json").write_text(json.dumps({
                "shared_aligned": {
                    "median": {
                        "full_psnr": 21.0, "full_ssim": 0.72,
                        "roi_psnr": 18.7, "roi_ssim": 0.63,
                        "edge_w": 3.7, "sharp": 0.37,
                        "fft_mid": 0.40, "fft_high": 0.085,
                    }
                }
            }), encoding="utf-8")
            (run / "stats.json").write_text(json.dumps({
                "points": 43500, "MiB": 26.39, "peak_MiB": 1551.0, "seconds": 163.4
            }), encoding="utf-8")
            (run / "cfg.yml").write_text("max_steps: 1500\n", encoding="utf-8")
            (run / "train.log").write_text("ok\n", encoding="utf-8")
            # Weights that MUST be excluded.
            (run / "model.pt").write_bytes(b"SECRET_WEIGHT")
            (run / "cloud.ply").write_bytes(b"SECRET_PLY")
            (run / "ckpts" / "ckpt_1499.pt").write_bytes(b"SECRET_CKPT")
            (run / "tb" / "events.out").write_bytes(b"TB")

            out_zip = Path(td) / "S1_renders_3070.zip"
            sums = Path(td) / "SHA256SUMS.txt"
            info = package_runs(work, out_zip, sums)

            self.assertEqual(info["runs"], ["tg_compact_1500"])
            self.assertEqual(info["sha256"], hashlib.sha256(out_zip.read_bytes()).hexdigest())
            self.assertTrue(sums.read_text("utf-8").startswith(info["sha256"]))

            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("SUMMARY.md", names)
                self.assertIn("tg_compact_1500/shared_aligned_0.png", names)
                self.assertIn("tg_compact_1500/raw_arkit_2.png", names)
                self.assertIn("tg_compact_1500/scores.json", names)
                self.assertIn("tg_compact_1500/stats.json", names)
                self.assertIn("tg_compact_1500/cfg.yml", names)
                self.assertIn("tg_compact_1500/train.log", names)
                for forbidden in names:
                    self.assertFalse(forbidden.endswith((".pt", ".ply", ".pth", ".ckpt")), forbidden)
                    self.assertNotIn("ckpts/", forbidden)
                    self.assertNotIn("tb/", forbidden)


if __name__ == "__main__":
    unittest.main()
