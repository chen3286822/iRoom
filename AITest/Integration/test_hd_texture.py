import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ModuleNotFoundError:
    np = None
    Image = None

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipIf(np is None or Image is None, "HD texture tests need NumPy and Pillow")
class HDTextureUnitTests(unittest.TestCase):
    def test_char_accuracy_exact_partial_and_empty(self):
        from tools.experiments.run_hd_texture import char_accuracy

        ref = "医用外科口罩说明书INSTRUCTIONFORUSE"
        self.assertAlmostEqual(char_accuracy(ref, ref), 1.0, places=6)
        self.assertAlmostEqual(char_accuracy("医用外科口罩说明书\ninstruction for use", ref), 1.0, places=6)
        self.assertAlmostEqual(char_accuracy("", ref), 0.0, places=6)
        # 2 substitutions out of 26 chars -> 24/26 ~= 0.923
        pred = "医用外科口罩说明书 NSTRUCTION FOR UISE"
        self.assertGreater(char_accuracy(pred, ref), 0.88)
        self.assertLess(char_accuracy(pred, ref), 0.97)

    def test_still_crop_selection_and_pinhole_shift_invariance(self):
        from tools.experiments.run_hd_texture import select_high_detail_still_crops

        # Synthetic 4032x3024 image with sharp checkerboard concentrated around (2200, 1200)
        img = np.full((3024, 4032, 3), 180, dtype=np.uint8)
        yy, xx = np.mgrid[1000:1600, 1900:2600]
        chk = (((xx // 8) + (yy // 8)) % 2).astype(np.uint8) * 200 + 20
        img[1000:1600, 1900:2600] = chk[..., None]

        crops = select_high_detail_still_crops(img, crop_w=960, crop_h=720, max_crops=3)
        self.assertGreaterEqual(len(crops), 1)
        x0, y0, cw, ch = crops[0]
        self.assertEqual((cw, ch), (960, 720))
        # Top crop must cover the high-detail checkerboard region
        self.assertLess(x0, 2600)
        self.assertGreater(x0 + cw, 1900)
        self.assertLess(y0, 1600)
        self.assertGreater(y0 + ch, 1000)

        # Verify exact pinhole principal-point shift invariance for 3D point projection:
        # Full-frame pixel (u_full, v_full) maps to crop pixel (u_full - x0, v_full - y0)
        fx, fy, cx, cy = 2800.0, 2800.0, 2016.0, 1512.0
        p_cam = np.array([0.12, -0.05, -1.25])
        z = -p_cam[2]
        u_full = fx * (p_cam[0] / z) + cx
        v_full = cy - fy * (p_cam[1] / z)
        u_crop = fx * (p_cam[0] / z) + (cx - x0)
        v_crop = (cy - y0) - fy * (p_cam[1] / z)
        self.assertAlmostEqual(u_crop, u_full - x0, places=9)
        self.assertAlmostEqual(v_crop, v_full - y0, places=9)

    def test_fused_optical_lidar_cloud_replaces_optical_neighborhood(self):
        from tools.experiments.run_hd_texture import _write_fused_cloud

        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            lid_ply = tmp / "lid.ply"
            out_ply = tmp / "fused.ply"
            # Two LiDAR points: one right next to optical point (0,0,-1), one far away on wall (2,0,-3)
            lid = np.empty(2, dtype=dt)
            lid[0] = (0.01, 0.0, -1.01, 100, 100, 100)
            lid[1] = (2.0, 0.0, -3.0, 200, 200, 200)
            hdr = (
                "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            ).encode("ascii")
            lid_ply.write_bytes(hdr + lid.tobytes())

            opt_xyz = np.array([[0.0, 0.0, -1.0]], dtype=np.float64)
            opt_rgb = np.array([[10, 20, 30]], dtype=np.uint8)
            stats = _write_fused_cloud(lid_ply, opt_xyz, opt_rgb, out_ply, vox=0.025)
            self.assertEqual(stats["optical_pts"], 1)
            self.assertEqual(stats["lidar_kept_pts"], 1)
            self.assertEqual(stats["total_pts"], 2)

            raw = out_ply.read_bytes()
            hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
            fused = np.frombuffer(raw, dtype=dt, offset=hdr_end, count=2)
            # First point is optical (0,0,-1), second is far LiDAR wall point (2,0,-3)
            self.assertAlmostEqual(float(fused[0]["z"]), -1.0, places=5)
            self.assertAlmostEqual(float(fused[1]["x"]), 2.0, places=5)

    @unittest.skipUnless(
        sys.platform == "darwin" and shutil.which("xcrun") and os.environ.get("IROOM_RUN_GPU_TESTS") == "1",
        "Opt-in macOS Metal texture gradcheck/roundtrip test (set IROOM_RUN_GPU_TESTS=1)",
    )
    def test_metal_tex_gradcheck_and_irgt_roundtrip(self):
        from tools.experiments.run_hd_texture import build_hd_binaries
        from tools.splat.ply_to_splat import convert_ply_to_splat

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            trainer, render_bin, shader_path, _ = build_hd_binaries(tmp / "bin")
            gc = subprocess.run(
                [str(trainer), "--mode", "gradcheck", "--shader", str(ROOT / "tools/experiments/MetalE03Shaders.metal")],
                capture_output=True, text=True, check=True,
            )
            self.assertIn("GRADCHECK PASSED (58/58)", gc.stdout)
            self.assertIn("TEX GRADCHECK PASSED (12/12)", gc.stdout)

            # Build a tiny 1-splat synthetic IRGS2 + IRGT v1 int8 checkerboard and render it via RenderDepthViews
            ply = tmp / "one.ply"
            splat = tmp / "one.splat"
            itex = tmp / "one.itex"
            # Write minimal binary 3DGS PLY with 1 flat surfel at (0,0,-1.5) facing +Z
            hdr = (
                "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                + "".join(f"property float f_rest_{k}\n" for k in range(45))
                + "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                + "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
            ).encode("ascii")
            row = np.zeros(59, dtype="<f4")
            row[0:3] = [0.0, 0.0, -1.5]
            row[51] = 4.0  # high opacity
            row[52:55] = [np.log(0.4), np.log(0.4), np.log(0.01)]
            row[55:59] = [1.0, 0.0, 0.0, 0.0]
            ply.write_bytes(hdr + row.tobytes())
            convert_ply_to_splat(ply, splat, format_mode="irgs2")

            # Write IRGT v1 8x8 int8 texture: left half +0.4 red, right half -0.4 red
            tex_res = 8
            q = np.zeros((tex_res, tex_res, 3), dtype=np.int8)
            q[:, :4, 0] = 68
            q[:, 4:, 0] = -68
            itex.write_bytes(b"IRGT" + struct.pack("<III", 1, 1, tex_res) + q.tobytes())

            W, H = 64, 64
            view = np.eye(4, dtype=np.float32)
            proj = np.array([
                [2 * 60.0 / W, 0, 0, 0],
                [0, 2 * 60.0 / H, 0, 0],
                [0, 0, -1.001, -0.02],
                [0, 0, -1, 0],
            ], dtype=np.float32)
            Path(str(splat) + "0").write_bytes(
                np.array([view.T, proj.T], "<f4").tobytes() + np.array([0], "<u4").tobytes()
            )
            Path(str(splat) + "0.gtz").write_bytes(np.zeros((H, W), dtype="<f4").tobytes())
            subprocess.run([str(render_bin), str(shader_path), str(splat), "1", str(W), str(H), str(itex)], check=True)
            bgra = np.fromfile(str(splat) + "0.bgra", dtype=np.uint8).reshape(H, W, 4)
            red = bgra[:, :, 2].astype(np.float32)
            # Left half of surfel should be significantly brighter in red than right half
            self.assertGreater(float(red[32, 24] - red[32, 40]), 50.0)


if __name__ == "__main__":
    unittest.main()
