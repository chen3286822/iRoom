import os
import shutil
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


@unittest.skipIf(np is None, "E07 tests need NumPy")
class E07PortabilityTests(unittest.TestCase):
    def test_irgs_v3_single_file_pack_validate_and_reject_corrupt(self):
        import struct
        from tools.experiments.irgs_v3 import expected_v3_size, pack_irgs_v3, validate_irgs_v3

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ply = tmp / "mini.ply"
            itex = tmp / "mini.itex"
            hdr = (
                "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                + "".join(f"property float f_rest_{k}\n" for k in range(45))
                + "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                + "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
            ).encode("ascii")
            rows = np.zeros((2, 59), dtype="<f4")
            rows[:, 2] = -1.5
            rows[:, 51] = 2.0
            rows[:, 52:55] = np.log(0.05)
            rows[:, 55] = 1.0
            ply.write_bytes(hdr + rows.tobytes())

            tex_res = 16
            q = np.full((2, tex_res, tex_res, 3), 25, dtype=np.int8)
            itex.write_bytes(b"IRGT" + struct.pack("<III", 1, 2, tex_res) + q.tobytes())

            # SH3 + 16x16
            v3_sh3 = tmp / "sh3.splat"
            info3 = pack_irgs_v3(ply, v3_sh3, itex_path=itex, has_sh3=True)
            self.assertEqual(info3["count"], 2)
            self.assertEqual(info3["tex_res"], 16)
            self.assertTrue(info3["has_sh3"])
            self.assertEqual(info3["size_bytes"], expected_v3_size(2, 16, True))
            self.assertEqual(info3["size_bytes"] % 32, 0)

            # Compact SH0 + 16x16 (strictly smaller)
            v3_sh0 = tmp / "sh0.splat"
            info0 = pack_irgs_v3(ply, v3_sh0, itex_path=itex, has_sh3=False)
            self.assertFalse(info0["has_sh3"])
            self.assertLess(info0["size_bytes"], info3["size_bytes"])
            self.assertEqual(validate_irgs_v3(v3_sh0)["sha256"], info0["sha256"])

            # Truncated / bad-flag files must be rejected
            bad = tmp / "bad.splat"
            bad.write_bytes(v3_sh0.read_bytes()[:-32])
            with self.assertRaises(ValueError):
                validate_irgs_v3(bad)

    @unittest.skipUnless(
        sys.platform == "darwin" and shutil.which("xcrun") and os.environ.get("IROOM_RUN_GPU_TESTS") == "1",
        "Opt-in macOS Metal E07 micro-input parity test (set IROOM_RUN_GPU_TESTS=1)",
    )
    def test_e07_metal_vs_reference_fp32_parity(self):
        res = subprocess.run(
            [sys.executable, str(ROOT / "tools/experiments/e07_parity.py")],
            cwd=str(ROOT), capture_output=True, text=True, check=True,
        )
        self.assertIn("E07 MICRO-INPUT FP32 PARITY PASSED", res.stdout)

    @unittest.skipUnless(
        os.environ.get("IROOM_RUN_GPU_TESTS") == "1" or os.environ.get("IROOM_GPU_TEST") == "1",
        "Opt-in CUDA E07 micro-input parity and gradcheck test (set IROOM_RUN_GPU_TESTS=1)",
    )
    def test_e07_cuda_vs_reference_fp32_parity_and_gradcheck(self):
        try:
            import torch
        except ModuleNotFoundError:
            self.skipTest("PyTorch not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available")

        with tempfile.TemporaryDirectory() as td:
            dump_p = Path(td) / "parity_cuda.json"
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            subprocess.run(
                [sys.executable, str(ROOT / "tools/experiments/torch_e07_trainer.py"),
                 "--mode", "parity", "--device", "cuda", "--out", str(dump_p)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
            )
            res = subprocess.run(
                [sys.executable, str(ROOT / "tools/experiments/e07_parity.py"), "--dump", str(dump_p)],
                cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
            )
            self.assertIn("E07 MICRO-INPUT FP32 PARITY PASSED", res.stdout)

            gres = subprocess.run(
                [sys.executable, str(ROOT / "tools/experiments/torch_e07_trainer.py"),
                 "--mode", "gradcheck", "--device", "cuda"],
                cwd=str(ROOT), env=env, capture_output=True, text=True, check=True,
            )
            self.assertIn("GRADCHECK PASSED", gres.stdout)
            self.assertIn("TEX GRADCHECK PASSED", gres.stdout)


if __name__ == "__main__":
    unittest.main()
