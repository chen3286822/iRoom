"""Unit tests for Mac P0-3 Dual-OCR aggregator, report formatter, and HTML/image outputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from tools.experiments.mac_p0_dual_ocr import (
    _build_dual_ocr_html,
    _collect_curated_methods,
    aggregate_dual_ocr_results,
    format_dual_ocr_markdown,
)


def _synth_scene(seed: int, blur: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (320, 240), (225, 225, 225))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 40, 280, 200], fill=(245, 245, 245), outline=(40, 40, 40), width=3)
    d.text((70, 85), "ABC 123", fill=(10, 10, 10))
    d.line([(60, 140), (260, 140)], fill=(20, 60, 200), width=5)
    arr = np.asarray(im, dtype=np.float32)
    if blur:
        arr = 0.5 * arr + 0.25 * np.roll(arr, 2, axis=1) + 0.25 * np.roll(arr, -2, axis=1)
    arr = np.clip(arr + rng.normal(0, 1.5, arr.shape), 0, 255).astype(np.uint8)
    return arr


class TestMacP0DualOcr(unittest.TestCase):
    def test_aggregate_dual_ocr_and_correlations(self) -> None:
        gt_imgs = [_synth_scene(10 + i, blur=False) for i in range(3)]
        m_sharp = [_synth_scene(20 + i, blur=False) for i in range(3)]
        m_blur = [_synth_scene(30 + i, blur=True) for i in range(3)]
        m_mid = [((a.astype(np.float32) + b.astype(np.float32)) * 0.5).astype(np.uint8) for a, b in zip(m_sharp, m_blur)]
        methods = [
            {"code": "sharp", "label": "Sharp", "group": "mac_v2", "mib": 12.5, "train_sec": 100.0, "note": ""},
            {"code": "mid", "label": "Mid", "group": "win_tg16", "mib": 47.8, "train_sec": 1000.0, "note": ""},
            {"code": "blur", "label": "Blur", "group": "win_tg", "mib": 13.4, "train_sec": 500.0, "note": ""},
        ]
        gt_text = "测试文字|ABC123"
        vis_texts = {
            ("GT", 0): "测试文字 ABC123", ("GT", 1): "测试文字 ABC123", ("GT", 2): "测试文字 ABC123",
            ("sharp", 0): "测试文字 ABC123", ("sharp", 1): "测试文字 ABC123", ("sharp", 2): "测试 ABC123",
            ("mid", 0): "ABC123", ("mid", 1): "测试 ABC123", ("mid", 2): "ABC123",
            ("blur", 0): "ABC", ("blur", 1): "", ("blur", 2): "ABC",
        }
        rap_texts = dict(vis_texts)
        rap_texts[("blur", 0)] = "AB"

        rows, per_view, corrs = aggregate_dual_ocr_results(
            method_order=methods,
            gt_imgs=gt_imgs,
            method_imgs={"sharp": m_sharp, "mid": m_mid, "blur": m_blur},
            vision_texts=vis_texts,
            rapid_texts=rap_texts,
            roi=[20, 20, 300, 220],
            gt_text=gt_text,
        )
        self.assertEqual(len(rows), 4)
        by_code = {r["code"]: r for r in rows}
        self.assertEqual(by_code["GT"]["vis_ocr_pct"], 100.0)
        self.assertEqual(by_code["GT"]["rap_ocr_pct"], 100.0)
        self.assertGreater(by_code["sharp"]["vis_ocr_pct"], by_code["blur"]["vis_ocr_pct"])
        self.assertGreater(by_code["sharp"]["rap_zh_pct"], by_code["blur"]["rap_zh_pct"])
        self.assertGreater(corrs["vision_vs_rapid_ocr_rho"], 0.9)

        md = format_dual_ocr_markdown(
            scene="S2_tea_table",
            rows=rows,
            corrs=corrs,
            parity_checks=[{
                "code": "sharp", "mac_psnr": 21.5, "win_psnr": 21.5,
                "delta_psnr": 0.0, "mac_rap_ocr": 100.0, "win_rap_ocr": 100.0, "delta_ocr_pp": 0.0,
            }],
            rapidocr_ver="1.4.4",
            rotate_ccw=270,
        )
        self.assertIn("rotate_ccw=270°", md)
        self.assertIn("Apple Vision", md)
        self.assertIn("RapidOCR", md)

        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "compare.html"
            _build_dual_ocr_html(
                out_html=out_html,
                scene="S2_tea_table",
                roi=[20, 20, 300, 220],
                rows=rows,
                per_view=per_view,
                rel_img_paths={"GT": ["a.png", "b.png", "c.png"], "sharp": ["x.png", "y.png", "z.png"]},
            )
            txt = out_html.read_text(encoding="utf-8")
            self.assertIn("Apple Vision", txt)
            self.assertIn("RapidOCR", txt)

    def test_collect_curated_methods_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_repo = root / "data"
            mac_dir = root / "mac"
            d_mac = mac_dir / "S2_tea_table" / "iroom_v2_F_s42"
            d_win = data_repo / "win" / "S2_tea_table" / "strings" / "final_30k" / "ckpt_S2_1798534142700799600"
            for d in (d_mac, d_win):
                d.mkdir(parents=True)
                for i in range(3):
                    Image.fromarray(_synth_scene(i)).save(d / f"shared_aligned_{i}.png")
            (d_mac / "stats.json").write_text(json.dumps({"label": "iRoom V2 F", "MiB": 40.3}), encoding="utf-8")

            found = _collect_curated_methods(
                "S2_tea_table", data_repo, mac_dir,
                extra_renders=[("iroom_v2_F_s42", "Dup", d_mac), ("e3_multichart", "E3 MC", d_mac)],
            )
            codes = [x["code"] for x in found]
            self.assertEqual(codes, ["iroom_v2_F_s42", "e3_multichart", "win_strings_30k"])


if __name__ == "__main__":
    unittest.main()
