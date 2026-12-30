"""Unit tests for P3 extended readability metrics, bootstrap CI, and blind human transcription kit."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.p3_eval_protocol import (
    build_blind_human_kit,
    compute_readability_metrics,
    grade_blind_human_sheet,
    paired_bootstrap_ci,
)


class TestP3EvalProtocol(unittest.TestCase):
    def test_compute_readability_metrics(self) -> None:
        gt = "WOW! Photoshop|中文书脊"
        m_exact = compute_readability_metrics("WOW Photoshop 中文书脊", gt)
        self.assertAlmostEqual(m_exact["exact_phrase_acc_pct"], 100.0)
        self.assertAlmostEqual(m_exact["exact_token_acc_pct"], 100.0)
        self.assertAlmostEqual(m_exact["full_cer_pct"], 0.0)
        self.assertEqual(m_exact["extra_chars"], 0)

        m_hall = compute_readability_metrics("WOW Photoshop 中文书脊 额外幻觉文字ABC", gt)
        self.assertGreater(m_hall["extra_chars"], 0)
        self.assertGreater(m_hall["extra_char_ratio_vs_targets_pct"], 0.0)
        self.assertIsNone(m_hall["hallucination_rate_pct"])
        self.assertEqual(m_hall["exact_phrases"], 2)
        m_full = compute_readability_metrics("WOW Photoshop 中文书脊 额外幻觉文字ABC", gt, is_full_transcript=True)
        self.assertGreater(m_full["hallucination_rate_pct"], 0.0)

    def test_paired_bootstrap_ci(self) -> None:
        ci = paired_bootstrap_ci([10.0, 12.0, 11.0, 13.0, 9.0], n_boot=1000, seed=0)
        self.assertAlmostEqual(ci["mean"], 11.0, places=4)
        self.assertLess(ci["lo"], ci["mean"])
        self.assertGreater(ci["hi"], ci["mean"])
        self.assertGreater(ci["lo"], 8.5)

    def test_blind_human_kit_and_grading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kit = Path(td) / "kit"
            items = [
                {"scene": "S1", "method": "A", "view_index": 0, "gt_text": "Hello|World", "crop_rgb": np.zeros((24, 32, 3), dtype=np.uint8)},
                {"scene": "S1", "method": "B", "view_index": 0, "gt_text": "Hello|World", "crop_rgb": np.full((24, 32, 3), 255, dtype=np.uint8)},
            ]
            info = build_blind_human_kit(kit, items, seed=42)
            self.assertEqual(info["num_items"], 2)
            key = json.loads((kit / "answer_key_PRIVATE.json").read_text(encoding="utf-8"))
            filled = Path(td) / "filled.csv"
            with (kit / "blank_transcription_sheet.csv").open("r", encoding="utf-8-sig", newline="") as fin, \
                 filled.open("w", encoding="utf-8-sig", newline="") as fout:
                rows = list(csv.DictReader(fin))
                w = csv.DictWriter(fout, fieldnames=["item_id", "image", "transcribed_text", "readable_1_to_5", "notes"])
                w.writeheader()
                for r in rows:
                    m = key[r["item_id"]]["method"]
                    r["transcribed_text"] = "Hello World" if m == "A" else "Helo"
                    r["readable_1_to_5"] = "5" if m == "A" else "2"
                    w.writerow(r)
            graded = grade_blind_human_sheet(filled, kit / "answer_key_PRIVATE.json")
            self.assertAlmostEqual(graded["A"]["exact_token_acc_pct"], 100.0)
            self.assertAlmostEqual(graded["A"]["rating_med"], 5.0)
            self.assertLess(graded["B"]["exact_token_acc_pct"], 50.0)


if __name__ == "__main__":
    unittest.main()