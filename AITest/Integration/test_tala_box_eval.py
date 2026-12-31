"""Regression checks for intact-line scoring and the CPU SH0 depth reference."""

import io
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from AITest.Integration.test_hybrid_container import _make_chart, _write_synth_ply
from tools.experiments.hybrid_container import pack_hybrid_ihyb
from tools.experiments.ihyb_cpu_roi import (
    SPLAT, background_roi, composite_roi, load_sh0, padded_roi,
)
from tools.experiments.tala_box_eval import (
    group_pairs, metrics, orient, quad_pixels, reference_lines,
)
from tools.experiments.tala_evidence import _checked_scores
from tools.experiments.tala_grid_rate import fit
from tools.experiments.tala_mvs_rate import encode_at_rate
from tools.experiments.tala_view_factor import factor_chart, line_error, pooled_psnr


class TestCPUReference(unittest.TestCase):
    view = dict(w=41, h=31, fx=50, fy=50, cx=20.5, cy=15.5, w2c_cv=np.eye(4))

    def test_grid_rate_preserves_background_and_obeys_both_caps(self):
        with tempfile.TemporaryDirectory() as folder:
            ply = Path(folder) / "source.ply"
            _write_synth_ply(ply)
            chart = _make_chart(0, (1, 2, 3))
            chart.rgb[:] = np.random.default_rng(3).integers(0, 256, chart.rgb.shape, dtype=np.uint8)
            path = Path(folder) / "original.ihyb"
            pack_hybrid_ihyb(ply, [chart], path, jpeg_quality=80)
            target, _, bg = load_sh0(path)
            for key in ("file_bytes", "atlas_bytes"):
                cap = {**target, key: target[key] - 1}
                q, packed, trials = fit([chart], bg, target["bg_count"], cap)
                self.assertLess(q, 80)
                candidate = Path(folder) / f"{key}.ihyb"
                candidate.write_bytes(packed)
                info, group, decoded = load_sh0(candidate)
                self.assertEqual(bg, decoded)
                self.assertLessEqual(len(packed), cap["file_bytes"])
                self.assertLessEqual(trials[q], cap["atlas_bytes"])
                np.testing.assert_array_equal(group[0].mask, chart.mask)
            with self.assertRaises(ValueError):
                fit([chart], bg, target["bg_count"], dict(file_bytes=1, atlas_bytes=1))

    def test_depth_and_blend_order(self):
        points = np.zeros(3, dtype=SPLAT)
        points["pos"][:, 2] = [1, 2, .1]
        points["scale"] = .04
        points["alpha"] = .5
        points["quat"][:, 0] = 1
        points["color"][:, :3] = np.eye(3) * 200
        blob = struct.pack("<4s4I12x", b"IRGS", 3, 3, 0, 0) + points.tobytes()
        rgb, depth, alpha = background_roi(blob, self.view, (20, 15, 21, 16))
        self.assertAlmostEqual(float(depth[0, 0]), 4 / 3, places=6)
        self.assertEqual(alpha[0, 0], .75)
        np.testing.assert_array_equal(rgb[0, 0], [100, 50, 0])

    def test_crop_matches_full_composite_and_rejects_sh3(self):
        with tempfile.TemporaryDirectory() as folder:
            ply = Path(folder) / "source.ply"
            _write_synth_ply(ply)
            charts = [_make_chart(2, (248, 80, 20))]
            path = Path(folder) / "model.ihyb"
            pack_hybrid_ihyb(ply, charts, path, has_sh3=False)
            _, charts, bg = load_sh0(path)

            def render(bounds):
                layers = background_roi(bg, self.view, padded_roi(self.view, bounds))
                return composite_roi(charts, self.view, bounds, layers)

            full = render((0, 0, 41, 31))
            self.assertTrue(full[1].any())
            for x, y, r, b in ((12, 8, 40, 30), (0, 7, 36, 31)):
                for whole, part in zip(full, render((x, y, r, b)), strict=True):
                    np.testing.assert_array_equal(whole[y:b, x:r], part)
            with self.assertRaises(ValueError):
                padded_roi(self.view, (-1, 0, 41, 31))
            other = Path(folder) / "sh3.ihyb"
            pack_hybrid_ihyb(ply, charts, other, has_sh3=True)
            with self.assertRaises(ValueError):
                load_sh0(other)


class TestIntactLines(unittest.TestCase):
    def test_rate_is_actual_jpeg_bytes_and_never_exceeds_cap(self):
        rgb = np.random.default_rng(42).integers(0, 256, (512, 512, 3), dtype=np.uint8)
        images = [Image.fromarray(rgb), Image.fromarray(255 - rgb)]
        side, blobs, trials = encode_at_rate(images, 100000, 65)
        total = sum(map(len, blobs))
        self.assertEqual(total, trials[side])
        self.assertTrue(99000 <= total <= 100000)
        for blob in blobs:
            with Image.open(io.BytesIO(blob)) as im:
                self.assertEqual((im.format, im.size), ("JPEG", (side, side)))
        with self.assertRaises(ValueError):
            encode_at_rate(images, 100, 65)
        with self.assertRaises(ValueError):
            encode_at_rate([images[0], images[1].crop((0, 0, 17, 34))], 100000, 65)

    def test_photo_union_and_empty_view(self):
        gt = np.zeros((3, 3, 3), dtype=np.uint8)
        pred = np.full_like(gt, 255)
        pred[1, 1] = 0
        line = dict(quad=[[0, 1], [1, 0], [2, 1], [1, 2]])
        empty = line_error(gt, {"a": pred}, [])
        v = line_error(gt, {"a": pred}, [line, line])
        self.assertEqual(v, dict(pixels=5, sse={"a": 4 * 3 * 255**2}))
        self.assertAlmostEqual(pooled_psnr([v, empty])["a"], 10 * np.log10(5 / 4))
        with self.assertRaises(ValueError):
            pooled_psnr([empty])

    def test_table_rejects_relabelled_or_inconsistent_rows(self):
        rows = [dict(view=1, line=0, ref="AB", target=False, pred={"a": "B"})]
        scores = {"a": metrics(rows, "a")}
        anchors = [(1, 0, "AB", False)]
        _checked_scores(rows, scores, anchors)
        with self.assertRaises(ValueError):
            _checked_scores(rows, scores, [(1, 0, "BA", False)])
        scores["a"]["edits"] = 0
        with self.assertRaises(ValueError):
            _checked_scores(rows, scores, anchors)

    def test_view_factor_changes_only_requested_texels(self):
        chart = _make_chart(0, (1, 2, 3))
        first = np.zeros_like(chart.mask)
        first[5, 7:9] = True
        other = first.copy()
        other[5, 9] = True
        score = other.astype(np.float32)
        score[5, 7] = 2
        arms = factor_chart(chart, [
            dict(rgb=np.repeat(first[..., None], 3, axis=2).astype(np.uint8) * 10,
                 mask=first, score=first.astype(np.float32)),
            dict(rgb=np.full_like(chart.rgb, 20), mask=other, score=score),
        ])
        for name, expected in (("single", [10, 10, 0]), ("restricted", [20, 10, 0]),
                               ("fill", [10, 10, 20]), ("multi", [20, 10, 20])):
            np.testing.assert_array_equal(arms[name].rgb[5, 7:10, 0], expected)
            np.testing.assert_array_equal(arms[name].mask, other if expected[-1] else first)
        with self.assertRaises(ValueError):
            factor_chart(chart, [])

    def test_reference_filter_and_rotation(self):
        quad = [[0, 1], [1, 0], [2, 1], [1, 2]]
        detections = [(quad, "a-b", .90), (quad, "例", .99), (quad, "重复", .89),
                      (quad, "示例文本", .98)]
        lines = reference_lines(detections, "AB|示例")
        self.assertEqual([(r["ref"], r["target"]) for r in lines], [("AB", True), ("示例文本", False)])
        self.assertEqual(reference_lines(None, ""), [])
        pixels = quad_pixels(quad, (3, 3))
        np.testing.assert_array_equal(pixels, [1, 3, 4, 5, 7])
        with self.assertRaises(ValueError):
            quad_pixels([[0, 1]] * 4, (3, 3))
        a = np.array([[0, 1, 2], [3, 4, 5]])
        np.testing.assert_array_equal(orient(a, {"rotate_ccw": 270}), [[3, 0], [4, 1], [5, 2]])

    def test_disjoint_coverage_and_unclipped_errors(self):
        rows = [
            dict(ref="AB", pred=dict(a="", b="AB"), coverage=dict(a=a, b=b))
            for a, b in ((1, 1), (1, .95), (0, 1), (.94, .94))
        ]
        strict = group_pairs(rows, "a", "b", 1)
        for key in ("both", "left_only", "right_only", "neither"):
            self.assertEqual(strict[key]["b"]["exact"], 1)
        self.assertEqual(strict["all"]["a"]["edits"], 8)
        loose = group_pairs(rows, "a", "b", .95)
        self.assertEqual(loose["both"]["a"]["n"], 2)
        self.assertIsNone(loose["left_only"]["a"]["cer"])
        self.assertGreater(metrics([dict(ref="AB", pred={"a": "AB123"})], "a")["cer"], 1)
