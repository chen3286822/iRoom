"""Unit tests for unified single-file `.ihyb` v1 hybrid container."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.e3_multichart_atlas import PlaneChart
from tools.experiments.hybrid_container import (
    load_hybrid_ihyb,
    pack_hybrid_ihyb,
    validate_hybrid_ihyb,
)


def _write_synth_ply(path: Path, n: int = 8) -> None:
    """Write a minimal binary little-endian 3DGS PLY with SH3 (45 f_rest floats)."""
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(45)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    hdr = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
    ] + [f"property float {p}" for p in props] + ["end_header"]
    header_bytes = ("\n".join(hdr) + "\n").encode("ascii")
    rows = []
    for i in range(n):
        vals = [0.0] * len(props)
        vals[0] = float(i) * 0.05
        vals[1] = 0.1
        vals[2] = 0.5
        vals[6], vals[7], vals[8] = 0.2, -0.1, 0.3
        vals[54] = 2.0  # logit opacity ~0.88
        vals[55] = vals[56] = vals[57] = -4.0
        vals[58] = 1.0  # qw
        rows.append(struct.pack(f"<{len(props)}f", *vals))
    path.write_bytes(header_bytes + b"".join(rows))


def _make_chart(cid: int, color: tuple[int, int, int]) -> PlaneChart:
    rgb = np.full((32, 48, 3), color, dtype=np.uint8)
    mask = np.zeros((32, 48), dtype=bool)
    mask[4:28, 6:42] = True
    return PlaneChart(
        chart_id=cid,
        origin=np.array([0.0, 0.0, 0.5 + 0.05 * cid]),
        u_axis=np.array([1.0, 0.0, 0.0]),
        v_axis=np.array([0.0, 1.0, 0.0]),
        normal=np.array([0.0, 0.0, -1.0]),
        u_min=-0.24, v_min=-0.16, texel_m=0.01,
        width=48, height=32, inlier_count=100 + cid,
        rgb=rgb, mask=mask,
    )


class TestHybridContainer(unittest.TestCase):
    def test_pack_validate_reload_and_corruption_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ply_p = root / "bg.ply"
            _write_synth_ply(ply_p, n=12)
            c0 = _make_chart(0, (220, 40, 40))
            c1 = _make_chart(1, (30, 120, 210))
            ihyb_p = root / "scene.ihyb"
            out_bg = root / "extracted_bg.splat"

            pack_info = pack_hybrid_ihyb(ply_p, [c0, c1], ihyb_p, has_sh3=False, jpeg_quality=95)
            self.assertEqual(pack_info["num_charts"], 2)
            self.assertEqual(pack_info["bg_count"], 12)
            self.assertEqual(pack_info["file_bytes"], ih_size := ihyb_p.stat().st_size)
            self.assertEqual(ih_size, pack_info["bg_bytes"] + pack_info["atlas_bytes"] + pack_info["overhead_bytes"])
            self.assertGreater(pack_info["load_ms"] if "load_ms" in pack_info else 1.0, 0.0)

            load_info, charts = load_hybrid_ihyb(ihyb_p, extract_bg_splat_path=out_bg)
            self.assertTrue(out_bg.is_file())
            self.assertEqual(load_info["extracted_bg_validation"]["count"], 12)
            self.assertEqual(len(charts), 2)
            self.assertTrue(np.array_equal(charts[0].mask, c0.mask))
            self.assertTrue(np.array_equal(charts[1].mask, c1.mask))
            np.testing.assert_allclose(charts[1].origin, c1.origin)
            mae0 = float(np.mean(np.abs(charts[0].rgb[c0.mask].astype(np.float32) - c0.rgb[c0.mask].astype(np.float32))))
            self.assertLess(mae0, 3.0)

            # Corrupt 1 byte inside payload and ensure SHA-256 verification fails
            raw = bytearray(ihyb_p.read_bytes())
            raw[-5] ^= 0xFF
            ihyb_p.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                validate_hybrid_ihyb(ihyb_p)


if __name__ == "__main__":
    unittest.main()