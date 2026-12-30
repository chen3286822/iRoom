"""Unit tests for tools/experiments/s1_attribution_eval.py (no GPU or OCR model downloads required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.s1_attribution_eval import (
    build_detail_crop_sheet,
    build_interactive_html,
    build_labeled_roi_grid,
    make_metric_card_image,
    parse_cfg_text,
    score_ocr_extended,
    spearman_rho,
)


class TestS1AttributionEval(unittest.TestCase):
    def test_score_ocr_extended_chinese_english_and_cer(self) -> None:
        gt_text = "超级漫画素描技法草图篇|Photoshop|WOWPhotoshop终极CG绘画技法"
        # Exact match + extra real spine chars -> substring 100%, manual CER > 0 (can exceed 100%)
        extra = "超级漫画素描技法草图篇PhotoshopWOWPhotoshop终极CG绘画技法" + ("鬼怪世界漫画达人背景透视" * 4)
        res = score_ocr_extended(extra, gt_text, gt_photo_norm=None)
        self.assertAlmostEqual(res["legacy_ocr_pct"], 100.0, places=5)
        self.assertEqual(res["exact_phrases_matched"], 3)
        self.assertEqual(res["total_target_phrases"], 3)
        self.assertAlmostEqual(res["zh_char_recall_pct"], 100.0, places=5)
        self.assertAlmostEqual(res["en_num_recall_pct"], 100.0, places=5)
        self.assertGreater(res["full_cer_pct"], 100.0)
        self.assertGreater(res["ins"], 0)
        self.assertEqual(res["dele"], 0)

        # Partial English-only match (typical blurry competitor)
        blurry = "Photoshop Photoshop"
        res_b = score_ocr_extended(blurry, gt_text, gt_photo_norm="超级漫画素描技法草图篇PHOTOSHOP")
        self.assertGreater(res_b["en_num_recall_pct"], 50.0)
        self.assertAlmostEqual(res_b["zh_char_recall_pct"], 0.0, places=5)
        self.assertEqual(res_b["exact_phrases_matched"], 1)
        self.assertIsNotNone(res_b["cer_vs_gt_photo"])
        self.assertEqual(res_b["zh_gt_overlap_pct"], 0.0)

    def test_spearman_rho(self) -> None:
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4, 5], [10, 20, 30, 40, 50]), 1.0, places=6)
        self.assertAlmostEqual(spearman_rho([1, 2, 3, 4, 5], [50, 40, 30, 20, 10]), -1.0, places=6)
        r_tie = spearman_rho([1, 2, 2, 4], [10, 20, 20, 40])
        self.assertAlmostEqual(r_tie, 1.0, places=6)
        self.assertIsNone(spearman_rho([1, 2], [3, 4]))

    def test_parse_cfg_text(self) -> None:
        txt = (
            "data_dir: /mnt/d/S1/colmap_full4k\n"
            "test_every: 999999\n"
            "max_steps: 7000\n"
            "texture_resolution: 6\n"
            "upscale_stop_iter: 1002\n"
            "strategy: !!python/object:foo.Strategy\n"
            "  cap_max: 35600\n"
            "  min_aspect_ratio: 6.0\n"
        )
        cfg = parse_cfg_text(txt)
        self.assertEqual(cfg["test_every"], "999999")
        self.assertEqual(cfg["texture_resolution"], "6")
        self.assertEqual(cfg["upscale_stop_iter"], "1002")
        self.assertEqual(cfg["strategy.cap_max"], "35600")
        self.assertEqual(cfg["strategy.min_aspect_ratio"], "6.0")

    def test_eval_rgb_metrics_and_visual_outputs(self) -> None:
        gt = np.full((128, 128, 3), 40, dtype=np.uint8)
        gt[:, 32:64, :] = 220
        pr = np.clip(gt.astype(np.int32) + 2, 0, 255).astype(np.uint8)
        m = eval_rgb_metrics(pr, gt, [8, 8, 120, 120])
        self.assertGreater(m["full_psnr"], 40.0)
        self.assertGreater(m["full_ssim"], 0.99)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            card = make_metric_card_image((200, 180), "iRoom F", "Mac only", ["OCR 75.4%"])
            self.assertEqual(card.size, (200, 180))

            p_grid = build_labeled_roi_grid(
                out_png=d / "grid.png",
                title="Test Grid",
                subtitle="Sub",
                row_labels=["v0", "v1"],
                columns=[
                    {"header": "GT", "images": [gt, gt], "captions": ["c0", "c1"]},
                    {"header": "iRoom", "images": None, "captions": ["m0", "m1"], "card_lines": ["OCR 75.4%"]},
                ],
                roi=[8, 8, 120, 120],
                col_width=160,
            )
            self.assertTrue(p_grid.is_file())
            with Image.open(p_grid) as im:
                self.assertEqual(im.mode, "RGB")

            p_det = build_detail_crop_sheet(
                out_png=d / "det.png",
                title="Detail",
                subtitle="Sub",
                regions=[("R1", [16, 16, 64, 64])],
                methods=[("GT", gt), ("Pred", pr)],
                zoom=2,
            )
            self.assertTrue(p_det.is_file())

            p_html = build_interactive_html(
                out_html=d / "compare.html",
                scene="S1_bookshelf",
                roi=[8, 8, 120, 120],
                methods_payload=[
                    {
                        "code": "GT",
                        "label": "GT",
                        "mib": None,
                        "poses": {
                            "shared_aligned": [
                                {"roi_img": "a.png", "full_img": "b.png", "ocr_text": "hi", "ocr_chars": 2,
                                 "legacy_ocr_pct": 100.0, "full_cer_pct": 0.0, "cer_vs_gt_photo": 0.0,
                                 "zh_char_recall_pct": None, "en_num_recall_pct": 100.0,
                                 "exact_phrases_matched": 1, "total_target_phrases": 1,
                                 "full_psnr": None, "full_ssim": 1.0, "roi_psnr": None, "roi_ssim": 1.0,
                                 "edge_w": None, "sharp": 1.0, "contrast": 1.0, "fft_mid": 1.0, "fft_high": 1.0}
                                for _ in range(3)
                            ]
                        },
                    },
                    {
                        "code": "T3",
                        "label": "T3",
                        "mib": 42.3,
                        "poses": {
                            "shared_aligned": [
                                {"roi_img": "c.png", "full_img": "d.png", "ocr_text": "h", "ocr_chars": 1,
                                 "legacy_ocr_pct": 50.0, "full_cer_pct": 50.0, "cer_vs_gt_photo": 50.0,
                                 "zh_char_recall_pct": None, "en_num_recall_pct": 50.0,
                                 "exact_phrases_matched": 0, "total_target_phrases": 1,
                                 "full_psnr": 21.7, "full_ssim": 0.74, "roi_psnr": 18.8, "roi_ssim": 0.67,
                                 "edge_w": 2.9, "sharp": 0.44, "contrast": 0.91, "fft_mid": 0.57, "fft_high": 0.13}
                                for _ in range(3)
                            ],
                            "raw_arkit": [
                                {"roi_img": "c.png", "full_img": "d.png", "ocr_text": "h", "ocr_chars": 1,
                                 "legacy_ocr_pct": 50.0, "full_cer_pct": 50.0, "cer_vs_gt_photo": 50.0,
                                 "zh_char_recall_pct": None, "en_num_recall_pct": 50.0,
                                 "exact_phrases_matched": 0, "total_target_phrases": 1,
                                 "full_psnr": 14.7, "full_ssim": 0.53, "roi_psnr": 10.3, "roi_ssim": 0.25,
                                 "edge_w": 3.0, "sharp": 0.20, "contrast": 0.90, "fft_mid": 0.40, "fft_high": 0.08}
                                for _ in range(3)
                            ],
                        },
                    },
                ],
                mac_reference_note=[{"name": "iRoom F", "mib": "43.1", "ocr": "75.4%", "cer_gt": "83.8%", "scope": "Mac"}],
            )
            html_txt = p_html.read_text(encoding="utf-8")
            self.assertIn("S1_bookshelf", html_txt)
            self.assertIn("shared_aligned", html_txt)
            self.assertIn("iRoom F", html_txt)


if __name__ == "__main__":
    unittest.main()
