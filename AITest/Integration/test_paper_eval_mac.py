"""Integration tests for Mac paper evaluation pipeline, iOS LocalHome sync, and macOS StudioEvent."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from AITest.Integration.studio_sample import sample_zip
from tools.experiments.paper_eval_mac import (
    align_eval_pose_frozen_scene,
    build_leak_free_split,
    export_latex_tables,
    measure_ruler_scale_mm,
    score_ocr_text,
)
from tools.studio.scan import pack

ROOT = Path(__file__).resolve().parents[2]


class PaperEvalMacAndSwiftTests(unittest.TestCase):
    def test_leak_free_split_and_training_only_cloud(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_zip = tmp / "sample.zip"
            filled_zip = tmp / "sample_depth.zip"
            scan_file = tmp / "sample.iroomscan"
            sample_zip(raw_zip, room=True)
            # Populate valid conf==2 depth (1.25 m) so training-only LiDAR unprojection runs
            with zipfile.ZipFile(raw_zip, "r") as zin, zipfile.ZipFile(filled_zip, "w") as zout:
                for item in zin.infolist():
                    if item.filename.startswith("depth/"):
                        blob = struct.pack("<f", 1.25) * 768 + bytes([2]) * 768
                        zout.writestr(item.filename, blob)
                    else:
                        zout.writestr(item, zin.read(item.filename))
            pack(filled_zip, scan_file)

            plan, ply = build_leak_free_split(scan_file, tmp / "split_out", eval_count=3, max_train=12)
            train_set = set(plan["train"])
            eval_set = set(plan["evaluation"])
            excl_set = set(plan["excluded"])

            self.assertEqual(len(eval_set), 3)
            self.assertGreater(len(train_set), 0)
            self.assertFalse(train_set & eval_set)
            self.assertFalse(train_set & excl_set)
            # Immediate neighbors of every eval frame must be excluded (guard frames)
            for ei in eval_set:
                if ei - 1 >= 0 and (ei - 1) not in eval_set:
                    self.assertIn(ei - 1, excl_set)
                if ei + 1 < plan["total_frames"] and (ei + 1) not in eval_set:
                    self.assertIn(ei + 1, excl_set)
            self.assertTrue(ply.is_file())
            self.assertGreater(plan["points3d_count"], 0)
            self.assertEqual(len(plan["scan_sha256"]), 64)
            self.assertEqual(len(plan["points3d_sha256"]), 64)

    def test_measure_ruler_scale_mm(self):
        w, h = 640, 480
        fx, fy, cx, cy = 500.0, 500.0, 320.0, 240.0
        # Front-parallel plane at z = 1.0 m: 50 pixels = 0.100 m = 100.0 mm
        z_map = np.full((h, w), 1.0, dtype=np.float32)
        res = measure_ruler_scale_mm(z_map, (270.0, 240.0), (320.0, 240.0), (fx, fy, cx, cy), true_mm=100.0)
        self.assertAlmostEqual(res["pred_mm"], 100.0, places=3)
        self.assertLess(res["abs_err_mm"], 0.01)

        # Missing depth gracefully returns None
        z_zero = np.zeros((h, w), dtype=np.float32)
        res_empty = measure_ruler_scale_mm(z_zero, (270.0, 240.0), (320.0, 240.0), (fx, fy, cx, cy), true_mm=100.0)
        self.assertIsNone(res_empty["pred_mm"])
        self.assertIsNone(res_empty["abs_err_mm"])

    def test_score_ocr_text_phrase_mode(self):
        gt = "氟比洛芬凝胶贴膏|FlurbiprofenCataplasms"
        self.assertEqual(score_ocr_text("", gt), 0.0)
        # Extra true surrounding text should not penalize target phrases
        noisy = "其他包装小字 氟比洛芬凝胶贴膏 Flurbiprofen Cataplasms 更多说明文字"
        self.assertAlmostEqual(score_ocr_text(noisy, gt), 1.0, places=5)
        # Missing one of two phrases reduces score proportionally
        partial = "氟比洛芬凝胶贴膏"
        self.assertLess(score_ocr_text(partial, gt), 0.4)

    def test_frozen_scene_pose_alignment_recovers_rigid_shift(self):
        # Create a rich multi-frequency textured plane at z = 1.0 m so SIFT finds abundant keypoints
        w, h = 320, 240
        fx, fy, cx, cy = 280.0, 280.0, 160.0, 120.0
        rng = np.random.default_rng(7)
        base = np.zeros((h, w, 3), dtype=np.float32)
        # Draw crisp high-contrast geometric blobs & checkerboard tiles for deterministic SIFT features
        for _ in range(180):
            x = int(rng.integers(12, w - 12))
            y = int(rng.integers(12, h - 12))
            r = int(rng.integers(3, 9))
            col = rng.uniform(30, 245, size=3)
            base[y - r : y + r, x - r : x + r] = col
        gt_rgb = np.clip(base, 0, 255).astype(np.uint8)

        # Simulate a +14px horizontal shift (= -0.05 m = 50 mm camera X translation at z = 1.0 m)
        shift_px = 14
        ren_rgb = np.zeros_like(gt_rgb)
        ren_rgb[:, shift_px:] = gt_rgb[:, :-shift_px]
        ren_z = np.full((h, w), 1.0, dtype=np.float32)
        ren_a = np.ones((h, w), dtype=np.float32)
        c2w_init = np.eye(4, dtype=np.float64)

        c2w_al, diag = align_eval_pose_frozen_scene(
            ren_rgb, ren_z, ren_a, gt_rgb, c2w_init, (fx, fy, cx, cy)
        )
        self.assertTrue(diag["aligned"], f"Expected pose alignment to succeed, got {diag}")
        self.assertGreaterEqual(diag["inliers"], 12)
        expected_mm = (shift_px / fx) * 1000.0  # 50.0 mm
        self.assertAlmostEqual(diag["shift_mm"], expected_mm, delta=5.0)
        self.assertLess(diag["shift_deg"], 1.5)

        # Tight bound rejects large shifts safely
        c2w_rej, diag_rej = align_eval_pose_frozen_scene(
            ren_rgb, ren_z, ren_a, gt_rgb, c2w_init, (fx, fy, cx, cy), max_shift_m=0.01
        )
        self.assertFalse(diag_rej["aligned"])
        self.assertEqual(diag_rej["reason"], "out_of_bounds")
        np.testing.assert_allclose(c2w_rej, c2w_init)

    def test_export_latex_tables(self):
        fake_metrics = {
            k: dict(median=1.0, low=0.8, high=1.2)
            for k in (
                "psnr_db",
                "aligned_psnr_db",
                "aligned_ssim",
                "aligned_lpips",
                "aligned_ocr_acc_pct",
                "roi_edge_width_px",
                "floater_pct",
                "depth_med_mm",
                "plane_gt_rms_mm",
            )
        }
        cases = [
            dict(
                case="S2_desk_manual",
                arms=["tex16_stills_jba"],
                summary=dict(
                    tex16_stills_jba=dict(
                        label="Ours (IRGS v3 SH3)",
                        metrics=fake_metrics,
                        median_single_mib=31.4,
                        median_sec=185.0,
                    )
                ),
            )
        ]
        with tempfile.TemporaryDirectory() as td:
            tex_path = Path(td) / "tables.tex"
            tex = export_latex_tables(cases, tex_path)
            self.assertIn(r"\begin{table*}[t]", tex)
            self.assertIn(r"S2\_desk\_manual", tex)
            self.assertIn("Ours (IRGS v3 SH3)", tex)
            self.assertIn("31.4", tex)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Swift compiler required")
    def test_ios_local_home_and_pairing_store_swift(self):
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "check_local_home"
            subprocess.run(
                [
                    "xcrun",
                    "swiftc",
                    "-parse-as-library",
                    str(ROOT / "iOS/iRoom/Models.swift"),
                    str(ROOT / "iOS/iRoom/LocalHome.swift"),
                    str(ROOT / "AITest/Integration/CheckLocalHome.swift"),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            out = subprocess.check_output([str(binary)], text=True)
            self.assertIn("CheckLocalHome OK", out)

    @unittest.skipUnless(sys.platform == "darwin", "macOS Swift compiler required")
    def test_macos_studio_event_decodes_rooms_and_sync_peer(self):
        harness = """
import Foundation
@main struct CheckEngineEvent {
    static func main() throws {
        let roomsJSON = #"{"stage":"rooms","revision":4,"rooms":[{"id":"r1","name":"厨房","frames":"f1","splat":"s1"}]}"#.data(using: .utf8)!
        let e1 = try JSONDecoder().decode(StudioEvent.self, from: roomsJSON)
        precondition(e1.stage == "rooms" && e1.rooms?.count == 1 && e1.syncedRooms == nil)

        let syncedJSON = #"{"stage":"synced","rooms":3,"revision":7,"uploaded":2,"downloaded":1,"peer_node":"Win3070","peer_role":"studio"}"#.data(using: .utf8)!
        let e2 = try JSONDecoder().decode(StudioEvent.self, from: syncedJSON)
        precondition(e2.stage == "synced" && e2.rooms == nil && e2.syncedRooms == 3 && e2.uploaded == 2 && e2.downloaded == 1 && e2.peer_node == "Win3070")

        let prepJSON = #"{"stage":"prepare","detail":"ba_map","message":"正在执行全局闭环对齐（已对齐 40 / 180 张）","progress":0.55}"#.data(using: .utf8)!
        let e3 = try JSONDecoder().decode(StudioEvent.self, from: prepJSON)
        precondition(e3.stage == "prepare" && e3.detail == "ba_map" && e3.message?.contains("40 / 180") == true && abs((e3.progress ?? 0) - 0.55) < 1e-6)
        print("StudioEvent OK")
    }
}
"""
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "CheckEngineEvent.swift"
            binary = Path(td) / "check_engine_event"
            src.write_text(harness, encoding="utf8")
            subprocess.run(
                [
                    "xcrun",
                    "swiftc",
                    "-parse-as-library",
                    str(ROOT / "tools/studio/mac/Engine.swift"),
                    str(src),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            out = subprocess.check_output([str(binary)], text=True)
            self.assertIn("StudioEvent OK", out)

    @unittest.skipUnless(
        sys.platform == "darwin" and os.environ.get("IROOM_RUN_GPU_TESTS") == "1",
        "macOS Metal GPU required (set IROOM_RUN_GPU_TESTS=1)",
    )
    def test_metal_v2_gradcheck_passes_all_108(self):
        with tempfile.TemporaryDirectory() as td:
            v2_trainer = Path(td) / "v2_trainer"
            subprocess.run(
                [
                    "xcrun",
                    "swiftc",
                    "-O",
                    str(ROOT / "tools/experiments/MetalV2Trainer.swift"),
                    "-o",
                    str(v2_trainer),
                ],
                check=True,
            )
            out = subprocess.check_output(
                [
                    str(v2_trainer),
                    "--mode",
                    "gradcheck",
                    "--shader",
                    str(ROOT / "tools/experiments/MetalV2Shaders.metal"),
                ],
                text=True,
            )
            self.assertNotIn("FAIL", out)
            for tag in (
                "GRADCHECK PASSED (58/58)",
                "TEX GRADCHECK PASSED (12/12)",
                "PSF-EWA GRADCHECK PASSED (15/15)",
                "POSE-SE3 GRADCHECK PASSED (6/6)",
                "PHOTO GRADCHECK PASSED (6/6)",
                "GN HESSIAN CHECK PASSED",
                "P3-ADAPT GRADCHECK PASSED (11/11)",
            ):
                self.assertIn(tag, out)


if __name__ == "__main__":
    unittest.main()
