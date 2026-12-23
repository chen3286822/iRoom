"""Optional CPU integration test using a translated camera and two textured planes."""
import json
import tempfile
import unittest
from pathlib import Path


class Refinement(unittest.TestCase):
    def test_known_cameras(self):
        try:
            from PIL import Image
            import numpy as np
            from tools.splat.refine import refine
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder) / "raw"
            dst = Path(folder) / "adjusted"
            (src / "images").mkdir(parents=True)
            rng = np.random.default_rng(8)
            texture = rng.integers(0, 256, (120, 250), dtype=np.uint8)
            texture = np.asarray(Image.fromarray(texture).resize((1000, 480)))
            data = dict(w=640, h=480, fl_x=600, fl_y=600, cx=320, cy=240, frames=[])
            for i in range(8):
                pixels = np.vstack([texture[:240, i*24:i*24+640], texture[240:, i*16:i*16+640]])
                name = f"images/{i}.jpg"
                Image.fromarray(pixels).save(src / name, quality=95)
                pose = np.eye(4)
                pose[:3, 3] = [i * .08, 1.5 + .002 * (-1)**i, -1.]
                data["frames"].append(dict(file_path=name, transform_matrix=pose.tolist()))
            raw = json.dumps(data)
            (src / "transforms.json").write_text(raw)
            refine(src, dst)
            self.assertEqual(raw, (src / "transforms.json").read_text())
            report = json.loads((dst / "refinement.json").read_text())
            self.assertLess(report["after_px"], report["before_px"])
            poses = json.loads((dst / "transforms.json").read_text())["frames"]
            for a, b in zip(poses, data["frames"]):
                np.testing.assert_allclose(a["transform_matrix"], b["transform_matrix"], atol=.015)

            # A textureless intermediate image should retain its original pose.
            Image.new("L", (640, 480), 128).save(src / "images/3.jpg")
            with self.assertRaisesRegex(ValueError, "Insufficient triangulated observations"):
                refine(src, dst.parent / "strict")
            anchored = dst.parent / "anchored"
            refine(src, anchored, anchored=True)
            report = json.loads((anchored / "refinement.json").read_text())
            self.assertIn("3.jpg", report["weak_frames"])
            self.assertLess(report["after_px"], report["before_px"])
            result = json.loads((anchored / "transforms.json").read_text())["frames"]
            for i in (0, 3, 7):
                self.assertEqual(result[i], data["frames"][i])
            self.assertEqual(raw, (src / "transforms.json").read_text())
