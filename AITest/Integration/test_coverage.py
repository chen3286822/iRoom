"""Exercise the same spatial evidence accumulator as the iPhone on macOS."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform == "darwin", "Requires Swift and simd on macOS")
class Coverage(unittest.TestCase):
    def test_saved_views_only(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check-coverage"
            subprocess.run(["xcrun", "swiftc", root / "iOS/iRoom/CoverageGrid.swift",
                            root / "AITest/Integration/CheckCoverage.swift", "-o", binary], check=True)
            subprocess.run([binary], check=True)
