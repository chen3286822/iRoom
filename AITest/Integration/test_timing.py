import tempfile
import unittest
from pathlib import Path

from AITest.Integration.studio_sample import sample_zip

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


@unittest.skipIf(np is None, "Timing diagnostics need NumPy")
class Timing(unittest.TestCase):
    def test_offset_and_no_extrapolation(self):
        from tools.studio.check_timing import timing

        t = np.arange(0, 15, 0.01)
        frames = np.arange(0, 14, 0.2)
        # Vary the speed, and use a different device axis than the camera axis.
        gyro = np.zeros((len(t), 3))
        gyro[:, 0] = 1.1 + 0.6 * np.cos(4*t)
        for shift in (-0.031, 0, 0.023):
            u = frames + shift
            theta = 1.1*u + 0.15*np.sin(4*u)
            rotations = np.repeat(np.eye(3)[None], len(u), axis=0)
            rotations[:, 0, 0] = rotations[:, 1, 1] = np.cos(theta)
            rotations[:, 0, 1] = -np.sin(theta)
            rotations[:, 1, 0] = np.sin(theta)
            result = timing(frames, rotations, t, gyro)
            self.assertEqual(result["pairs"], len(frames)-2)
            for section in ("full", "early", "late"):
                self.assertEqual(result[section]["shift_ms"], round(shift*1000))
            self.assertLess(result["late"]["early_shift_deg"], 0.01)
        valid = (t < 3) | (t > 4)
        sparse = timing(frames, rotations, t[valid], gyro[valid])
        self.assertLess(sparse["pairs"], result["pairs"])
        static = np.repeat(np.eye(3)[None], len(frames), axis=0)
        self.assertEqual(timing(frames, static, t, gyro)["pairs"], 0)
        gyro[:, 0] = 1
        self.assertNotIn("shift_ms", timing(frames, rotations, t, gyro)["full"])

    def test_empty_sensor_record(self):
        from tools.studio.check_timing import analyze

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sample.zip"
            sample_zip(src)
            before = src.read_bytes()
            self.assertEqual(analyze(src)["status"], "insufficient_data")
            self.assertEqual(src.read_bytes(), before)
