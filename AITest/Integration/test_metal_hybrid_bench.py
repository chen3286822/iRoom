"""Unit/integration test for native Metal GPU `.ihyb` hybrid renderer parity against CPU reference."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.e3_multichart_atlas import PlaneChart, render_multichart_view
from tools.experiments.hybrid_container import pack_hybrid_ihyb
from tools.experiments.metal_hybrid_bench import build_metal_hybrid_binary, run_metal_hybrid_cli


def _write_tiny_ply(path: Path, n: int = 80) -> None:
    rng = np.random.default_rng(42)
    xyz = rng.uniform([-0.4, -0.4, 0.8], [0.4, 0.4, 1.4], size=(n, 3)).astype(np.float32)
    rest_props = "".join(f"property float f_rest_{k}\n" for k in range(45))
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        f"{rest_props}"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    ).encode("ascii")
    zeros_rest = [0.0] * 45
    rows = []
    for i in range(n):
        rows.append(struct.pack(
            "<59f",
            float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2]),
            0.2, 0.4, 0.6,
            *zeros_rest,
            1.5,
            -4.0, -4.0, -4.0,
            1.0, 0.0, 0.0, 0.0,
        ))
    path.write_bytes(header + b"".join(rows))


class TestMetalHybridBench(unittest.TestCase):
    def test_synthetic_ihyb_gpu_matches_cpu_chart(self) -> None:
        bin_path = build_metal_hybrid_binary()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ply_p = td_p / "tiny.ply"
            _write_tiny_ply(ply_p, n=64)

            # Create a crisp checkerboard plane chart at z = 0.40 m (strictly in front of splats at z in [0.8, 1.4])
            cw, ch = 128, 128
            yy, xx = np.mgrid[0:ch, 0:cw]
            chk = ((xx // 16) + (yy // 16)) % 2 == 0
            rgb = np.zeros((ch, cw, 3), dtype=np.uint8)
            rgb[chk] = (230, 50, 40)
            rgb[~chk] = (30, 200, 220)
            chart = PlaneChart(
                chart_id=0,
                origin=np.array([0.0, 0.0, 0.40], dtype=np.float64),
                normal=np.array([0.0, 0.0, -1.0], dtype=np.float64),
                u_axis=np.array([1.0, 0.0, 0.0], dtype=np.float64),
                v_axis=np.array([0.0, 1.0, 0.0], dtype=np.float64),
                u_min=-0.16, v_min=-0.16, texel_m=0.0025, width=cw, height=ch,
                inlier_count=500, rgb=rgb, mask=np.ones((ch, cw), dtype=bool),
            )
            ihyb_p = td_p / "scene.ihyb"
            pack_hybrid_ihyb(ply_p, [chart], ihyb_p, has_sh3=False, jpeg_quality=95)

            pose = {
                "w": 160, "h": 120,
                "fx": 180.0, "fy": 180.0, "cx": 80.0, "cy": 60.0,
                "w2c_cv": np.eye(4, dtype=np.float64),
            }
            stats, gpu_imgs = run_metal_hybrid_cli(
                bin_path, ihyb_p, [pose], td_p / "out", dump_pngs=True, use_mipmap=False, warmup=1,
            )
            self.assertGreater(stats["fps_wall"], 0.0)
            self.assertEqual(len(gpu_imgs), 1)

            cpu_rgb, _, hit = render_multichart_view(
                [chart], pose["w2c_cv"], (pose["fx"], pose["fy"], pose["cx"], pose["cy"]),
                pose["w"], pose["h"], use_mipmap=False,
            )
            self.assertGreater(float(hit.mean()), 0.25)
            mae = float(np.mean(np.abs(gpu_imgs[0][hit].astype(np.float32) - cpu_rgb[hit].astype(np.float32))))
            self.assertLess(mae, 5.0, f"Metal GPU chart MAE vs CPU too high: {mae:.2f}")


if __name__ == "__main__":
    unittest.main()
