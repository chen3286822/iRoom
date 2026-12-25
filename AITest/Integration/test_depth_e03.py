import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipIf(np is None, "E03 depth experiments need NumPy")
class DepthE03UnitTests(unittest.TestCase):
    def test_optical_axis_vs_ray_distance(self):
        from tools.experiments.depth_priors import optical_axis_to_ray_distance

        z = np.full((64, 64), 2.0, dtype=np.float32)
        ray = optical_axis_to_ray_distance(z, fx=50.0, fy=50.0, cx=32.0, cy=32.0)
        # At principal point (31.5/32.5) ray distance ~= optical-axis depth z
        self.assertAlmostEqual(float(ray[32, 32]), 2.0, places=3)
        # At corner (0.5, 0.5): dx = -31.5/50 = -0.63, dy = -0.63 => sqrt(1 + 2*0.63^2) ~= 1.339
        expected_corner = 2.0 * np.sqrt(1.0 + 2.0 * (31.5 / 50.0) ** 2)
        self.assertAlmostEqual(float(ray[0, 0]), float(expected_corner), places=3)
        self.assertGreater(float(ray[0, 0] - z[0, 0]), 0.6)

    def test_depth_discontinuity_and_confidence_groups(self):
        from tools.experiments.depth_priors import depth_discontinuity_mask

        z = np.full((16, 16), 2.0, dtype=np.float32)
        z[:, :8] = 1.0  # 1.0 m jump across column 7|8
        conf = np.full((16, 16), 2, dtype=np.uint8)
        conf[:4, :] = 1
        conf[14:, :] = 0

        valid2, raw_e, dil_e, safe2 = depth_discontinuity_mask(z, conf, min_conf=2, dilate=1)
        valid1, _, _, _ = depth_discontinuity_mask(z, conf, min_conf=1, dilate=0)

        self.assertFalse(bool(valid2[0, 0]))
        self.assertTrue(bool(valid1[0, 0]))
        self.assertFalse(bool(valid1[15, 0]))
        # Jump columns 7 and 8 are raw edges; dilation excludes columns 6..9
        self.assertTrue(bool(raw_e[8, 7]))
        self.assertTrue(bool(raw_e[8, 8]))
        self.assertFalse(bool(safe2[8, 6]))
        self.assertFalse(bool(safe2[8, 9]))
        # Interior away from jump is safe
        self.assertTrue(bool(safe2[8, 2]))
        self.assertTrue(bool(safe2[8, 13]))

    def test_tilted_plane_normals_and_residual(self):
        from tools.experiments.depth_priors import depth_to_normals, measure_planar_residuals

        h, w = 64, 64
        fx = fy = 60.0
        cx = cy = 32.0
        # Plane: n . p = d where n = normalize(0.3, -0.2, 1.0), p = ((u-cx)/fx, (cy-v)/fy, -1) * z
        n_true = np.array([0.3, -0.2, 1.0], dtype=np.float32)
        n_true /= np.linalg.norm(n_true)
        u = np.arange(w, dtype=np.float32) + 0.5
        v = np.arange(h, dtype=np.float32) + 0.5
        uu, vv = np.meshgrid(u, v)
        rays = np.stack(((uu - cx) / fx, (cy - vv) / fy, -np.ones_like(uu)), axis=-1)
        # Plane through (0, 0, -2.0): dot(n_true, p) = -2.0 * n_true[2]
        denom = np.sum(rays * n_true[None, None, :], axis=-1)
        z = (-2.0 * n_true[2]) / denom
        valid = np.ones((h, w), dtype=bool)
        normals, planar = depth_to_normals(z, valid, valid, fx, fy, cx, cy)

        self.assertTrue(bool(planar[32, 32]))
        dot = float(np.dot(normals[32, 32], n_true))
        self.assertGreater(dot, 0.9999)

        alpha = np.ones((h, w), dtype=np.float32)
        exact = measure_planar_residuals(z, alpha, z, planar, fx, fy, cx, cy, tile=32)
        self.assertLess(exact["plane_to_gt_rms_mm"], 0.1)
        self.assertLess(exact["plane_waviness_rms_mm"], 0.1)

        # Add 25 mm sinusoidal wall distortion
        wavy_z = z + 0.025 * np.sin(uu * 0.4)
        wavy = measure_planar_residuals(wavy_z, alpha, z, planar, fx, fy, cx, cy, tile=32)
        self.assertGreater(wavy["plane_to_gt_rms_mm"], 10.0)
        self.assertGreater(wavy["plane_waviness_rms_mm"], 10.0)

    def test_edge_width_10_90_detects_blur(self):
        from tools.experiments.depth_priors import measure_edge_width_10_90

        gt = np.zeros((64, 64, 3), dtype=np.uint8)
        gt[:, 32:] = 230
        sharp = measure_edge_width_10_90(gt, gt)
        self.assertIsNotNone(sharp["pred_width_px"])
        self.assertLess(sharp["pred_width_px"], 1.5)

        # Box-blur rendered image across the step edge
        blurred = gt.astype(np.float32)
        for _ in range(4):
            p = np.pad(blurred, ((0, 0), (1, 1), (0, 0)), mode="edge")
            blurred = (p[:, :-2] + p[:, 1:-1] + p[:, 2:]) / 3.0
        blur_res = measure_edge_width_10_90(gt, blurred.astype(np.uint8))
        self.assertGreater(blur_res["pred_width_px"], sharp["pred_width_px"] + 1.5)

    @unittest.skipUnless(sys.platform == "darwin" and shutil.which("xcrun"), "Metal tests require macOS with Xcode")
    def test_metal_e03_gradcheck_and_synthetic_floater_suppression(self):
        from tools.splat.ply_to_splat import convert_ply_to_splat

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            trainer = tmp / "e03_trainer"
            subprocess.run(
                ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/MetalE03Trainer.swift"), "-o", str(trainer)],
                check=True,
            )
            shader = ROOT / "tools/experiments/MetalE03Shaders.metal"
            gc = subprocess.run(
                [str(trainer), "--mode", "gradcheck", "--shader", str(shader)],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("GRADCHECK PASSED (58/58)", gc.stdout)

            # Synthetic 32x32 single-view test: wall at z=1.5m + floater at z=0.8m
            ds = tmp / "ds"
            ds.mkdir()
            w, h = 32, 32
            rgb_edge = np.zeros((h, w, 4), dtype="<f4")
            rgb_edge[..., :3] = 0.65
            rgb_edge[..., 3] = 1.0
            (ds / "re_000.bin").write_bytes(rgb_edge.tobytes())
            (ds / "z_000.bin").write_bytes(np.full((h, w), 1.5, dtype="<f4").tobytes())
            (ds / "m_000.bin").write_bytes(np.ones((h, w), dtype=np.uint8).tobytes())
            nrm = np.zeros((h, w, 4), dtype="<f4")
            nrm[..., 2] = 1.0
            nrm[..., 3] = 1.0
            (ds / "n_000.bin").write_bytes(nrm.tobytes())
            views = [dict(
                w=w, h=h, fx=32.0, fy=32.0, cx=16.0, cy=16.0,
                view_col_major=[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                rgb_edge_file="re_000.bin", depth_file="z_000.bin", mask_file="m_000.bin", normal_file="n_000.bin",
            )]
            (ds / "views.json").write_text(json.dumps(views))

            # Initial cloud: 64 wall points at z=-1.5 + 16 same-color floaters at z=-0.8!
            pts = []
            for yy in np.linspace(-0.4, 0.4, 8):
                for xx in np.linspace(-0.4, 0.4, 8):
                    pts.append((xx, yy, -1.5, 166, 166, 166))
            for yy in np.linspace(-0.15, 0.15, 4):
                for xx in np.linspace(-0.15, 0.15, 4):
                    pts.append((xx, yy, -0.8, 166, 166, 166))
            rows = np.empty(len(pts), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
            for i, p in enumerate(pts):
                rows["xyz"][i] = p[:3]
                rows["rgb"][i] = p[3:]
            hdr = (
                f"ply\nformat binary_little_endian 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode()
            (ds / "points3d.ply").write_bytes(hdr + rows.tobytes())

            def run_arm(name, dl, fl, nl):
                ply = tmp / f"{name}.ply"
                subprocess.run([
                    str(trainer), "--mode", "train", "--shader", str(shader),
                    "--dataset", str(ds), "--out", str(ply),
                    "--steps", "80", "--seed", "42", "--sh-degree", "3",
                    "--depth-lambda", str(dl), "--free-lambda", str(fl),
                    "--normal-lambda", str(nl), "--surf-normal-lambda", str(nl),
                    "--refine-stop", "0", "--reset-opac-step", "0",
                ], check=True, capture_output=True)
                return ply

            ply_rgb = run_arm("rgb", 0.0, 0.0, 0.0)
            ply_e03 = run_arm("e03", 0.6, 0.6, 0.2)

            # Verify valid IRGS2 export and check floater suppression (points with z > -1.2)
            def floater_weight(ply_path):
                splat = ply_path.with_suffix(".splat")
                convert_ply_to_splat(ply_path, splat, format_mode="irgs2")
                raw = splat.read_bytes()[32:]
                n = len(raw) // 128
                w_sum = 0.0
                for i in range(n):
                    x, y, z = struct.unpack_from("<fff", raw, i * 128)
                    sa = struct.unpack_from("<e", raw, i * 128 + 18)[0]
                    if z > -1.2:
                        w_sum += float(sa)
                return w_sum

            self.assertLess(floater_weight(ply_e03), floater_weight(ply_rgb) * 0.4)


if __name__ == "__main__":
    unittest.main()
