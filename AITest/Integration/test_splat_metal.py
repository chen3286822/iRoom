"""Render the same one-point PLY as the WebGL test using the iOS Metal source."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from AITest.Integration.test_splat_quality import fixture

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(sys.platform == "darwin", "Requires macOS and Metal")
class Metal(unittest.TestCase):
    def test_pixel(self):
        source = (ROOT / "iOS/iRoom/SplatView.swift").read_text()
        uniforms = source[source.index("struct SplatUniforms"):].split("\n}", 1)[0] + "\n}\n"
        shader = source.split('let src = """', 1)[1].split('"""', 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "shader.metal").write_text(shader)
            harness = (ROOT / "AITest/Integration/SplatMetal.swift").read_text()
            (folder / "main.swift").write_text(uniforms + harness)
            for mode in ("splat", "irgs", "irgs2"):
                (folder / mode).write_bytes(fixture(folder, 3, mode))
            output = subprocess.check_output(
                ["xcrun", "swift", "main.swift", "shader.metal", "splat", "irgs", "irgs2"],
                cwd=folder, text=True)
            pixels = output.splitlines()
            self.assertEqual(len(pixels), 3)
            for version, pixel in enumerate(pixels):
                red, green, blue = map(int, pixel.split())
                self.assertGreater(green, 100)
                if version == 2:
                    self.assertGreater(red - blue, 190)
                else:
                    self.assertEqual(red, blue)
