"""Unit tests for tools/experiments/p0_int8_codec.py (pure NumPy, no GPU required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.p0_int8_codec import (
    dequantize_symmetric_int8,
    quantize_symmetric_int8,
    read_iq8,
    serialize_checkpoint_pair,
)


class TestP0Int8Codec(unittest.TestCase):
    def test_tg_roundtrip_and_byte_counts(self) -> None:
        rng = np.random.default_rng(42)
        n_pts = 16
        splats = {
            "means": rng.normal(size=(n_pts, 3)).astype(np.float32),
            "scales": rng.normal(size=(n_pts, 3)).astype(np.float32),
            "quats": rng.normal(size=(n_pts, 4)).astype(np.float32),
            "opacities": rng.normal(size=(n_pts,)).astype(np.float32),
            "sh0": rng.normal(size=(n_pts, 1, 3)).astype(np.float32),
            "shN": rng.normal(size=(n_pts, 15, 3)).astype(np.float32),
            "textures": rng.uniform(-1.0, 2.0, size=(n_pts, 8, 8, 4)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            dummy_ckpt = out / "ckpt.pt"
            dummy_ckpt.write_bytes(b"0" * 1024)
            audit = serialize_checkpoint_pair(
                splats_np=splats,
                extras_np={},
                method="tg",
                tag="unit_tg",
                out_dir=out,
                source_ckpt_path=dummy_ckpt,
            )
            self.assertEqual(audit["total_texels"], n_pts * 64)
            fp32_file = Path(audit["fp32geom_file"])
            irgs2_file = Path(audit["irgs2_file"])
            self.assertTrue(fp32_file.is_file())
            self.assertTrue(irgs2_file.is_file())
            self.assertEqual(fp32_file.stat().st_size, audit["actual_disk_fp32geom_int8_bytes"])
            self.assertEqual(irgs2_file.stat().st_size, audit["actual_disk_irgs2_int8_bytes"])
            self.assertLess(irgs2_file.stat().st_size, fp32_file.stat().st_size)

            meta, arrays = read_iq8(fp32_file)
            self.assertEqual(meta["tex_key"], "textures")
            np.testing.assert_array_equal(arrays["splat::means"], splats["means"])
            deq = dequantize_symmetric_int8(
                arrays["splat_q::textures"], arrays["splat_s::textures"], ch_axis=-1
            )
            self.assertEqual(deq.shape, splats["textures"].shape)
            max_err = float(np.max(np.abs(deq - splats["textures"])))
            self.assertLess(max_err, 0.02)

    def test_a2tg_roundtrip_and_dims_histogram(self) -> None:
        rng = np.random.default_rng(123)
        dims = np.array([[6, 6], [12, 12], [6, 12], [24, 6]], dtype=np.int32)
        areas = dims[:, 0] * dims[:, 1]
        total = int(areas.sum())
        offsets = np.zeros((4,), dtype=np.int32)
        offsets[1:] = np.cumsum(areas[:-1])
        splats = {
            "means": rng.normal(size=(4, 3)).astype(np.float32),
            "scales": rng.normal(size=(4, 3)).astype(np.float32),
            "quats": rng.normal(size=(4, 4)).astype(np.float32),
            "opacities": rng.normal(size=(4,)).astype(np.float32),
            "sh0": rng.normal(size=(4, 1, 3)).astype(np.float32),
            "shN": rng.normal(size=(4, 15, 3)).astype(np.float32),
            "textures_packed": rng.uniform(-0.5, 1.5, size=(4, total)).astype(np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            dummy_ckpt = out / "ckpt.pt"
            dummy_ckpt.write_bytes(b"0" * 512)
            audit = serialize_checkpoint_pair(
                splats_np=splats,
                extras_np={"texture_dims": dims, "texture_offsets": offsets},
                method="a2tg",
                tag="unit_a2tg",
                out_dir=out,
                source_ckpt_path=dummy_ckpt,
            )
            self.assertEqual(audit["total_texels"], total)
            self.assertEqual(audit["texture_dims_sum_check"], total)
            self.assertEqual(audit["max_dim_h"], 24)
            self.assertEqual(audit["max_dim_w"], 12)
            self.assertEqual(len(audit["texture_dims_histogram"]), 4)

            meta, arrays = read_iq8(Path(audit["fp32geom_file"]))
            self.assertEqual(meta["ch_axis"], 0)
            np.testing.assert_array_equal(arrays["extra::texture_dims"], dims)
            np.testing.assert_array_equal(arrays["extra::texture_offsets"], offsets)
            deq = dequantize_symmetric_int8(
                arrays["splat_q::textures_packed"], arrays["splat_s::textures_packed"], ch_axis=0
            )
            self.assertEqual(deq.shape, splats["textures_packed"].shape)
            self.assertLess(float(np.max(np.abs(deq - splats["textures_packed"]))), 0.02)

    def test_quantize_zero_tensor_safe(self) -> None:
        z = np.zeros((3, 4, 4, 4), dtype=np.float32)
        q, s, _ = quantize_symmetric_int8(z, ch_axis=-1)
        deq = dequantize_symmetric_int8(q, s, ch_axis=-1)
        np.testing.assert_array_equal(deq, z)
        self.assertTrue(np.all(np.isfinite(s)))


if __name__ == "__main__":
    unittest.main()
