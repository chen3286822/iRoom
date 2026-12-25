import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from AITest.Integration.studio_sample import sample_zip
from tools.splat.prepare_from_zip import convert_zip
from tools.studio.scan import pack, unpack


class CaptureIO(unittest.TestCase):
    @unittest.skipUnless(sys.platform == "darwin", "Requires Swift and simd on macOS")
    def test_device_checks_pair_rollback_and_zip(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check-capture"
            subprocess.run(["xcrun", "swiftc", root / "iOS/iRoom/CaptureChecks.swift",
                            root / "iOS/iRoom/ZipArchive.swift",
                            root / "AITest/Integration/CheckCapture.swift", "-o", binary], check=True)
            subprocess.run([binary, tmp], check=True)
            with zipfile.ZipFile(Path(tmp) / "result.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(z.namelist(), ["capture.json", "images/test.jpg", "depth/test.bin"])
                self.assertEqual(z.read("images/test.jpg"), b"\x08")
                self.assertEqual(z.read("depth/test.bin"), b"\x07")

    def test_interrupted_import_preserves_existing_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, scan = root / "source.zip", root / "sample.iroomscan"
            sample_zip(source)
            pack(source, scan)
            target = root / "previous.zip"
            target.write_bytes(b"previous")
            before = set(root.iterdir())

            def interrupt():
                raise InterruptedError()

            with self.assertRaises(InterruptedError):
                unpack(scan, target, interrupt)
            self.assertEqual(target.read_bytes(), b"previous")
            with patch("tools.splat.prepare_from_zip.shutil.copyfileobj", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    convert_zip(source, root / "dataset")
            self.assertEqual(set(root.iterdir()), before)
            convert_zip(source, root / "dataset")
