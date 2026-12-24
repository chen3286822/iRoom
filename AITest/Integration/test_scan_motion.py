import io
import json
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from AITest.Integration.studio_sample import sample_zip
from tools.splat.prepare_from_zip import convert_zip, motion_window
from tools.studio.check_capture import inspect_scan
from tools.studio.scan import pack


class MotionSync(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "capture.zip"
        sample_zip(self.path)
        with zipfile.ZipFile(self.path) as archive:
            self.files = {k: archive.read(k) for k in archive.namelist()}
        self.data = json.loads(self.files["capture.json"])
        self.data["motion"] = {"gyro": 260, "accel": 260}
        for channel, offset in [("gyro", 0), ("accel", 0.006)]:
            self.files[f"imu/{channel}.bin"] = b"".join(
                struct.pack("<dfff", i/100 + offset, 1, -2, 3) for i in range(260))
        for i, row in enumerate(self.data["frames"]):
            row["timestamp"] = 0.104 + i/5
            row["imu"] = {"gyro": [7+i*20, 15+i*20], "accel": [6+i*20, 14+i*20]}
        frame = self.data["frames"][0]
        frame["still"] = dict(timestamp=0.154, exposure=0.01, bias=0, sharpness=100,
                              width=640, height=480, intrinsics=[480, 0, 0, 0, 480, 0, 320, 240, 1],
                              pose=frame["pose"], imu={"gyro": [12, 20], "accel": [11, 19]})
        buf = io.BytesIO()
        Image.new("RGB", (640, 480)).save(buf, "JPEG")
        self.files["stills/frame_0000.jpg"] = buf.getvalue()

    def write(self):
        self.files["capture.json"] = json.dumps(self.data)
        with zipfile.ZipFile(self.path, "w") as archive:
            for name, payload in self.files.items():
                archive.writestr(name, payload)

    def test_roundtrip(self):
        self.write()
        scan = self.path.with_suffix(".iroomscan")
        pack(self.path, scan)
        report = inspect_scan(scan)
        self.assertEqual(report["gyro"]["median_hz"], 100)
        self.assertEqual(report["stills"]["synced"], 1)
        self.assertEqual(report["rgbd"]["synced"], 12)
        manifest = convert_zip(self.path, self.root / "dataset")
        self.assertEqual(len(json.loads(manifest.read_bytes())["frames"]), 12)
        for name in ("imu/gyro.bin", "imu/accel.bin", "stills/frame_0000.jpg"):
            self.assertEqual((manifest.parent / name).read_bytes(), self.files[name])

    def test_malformed(self):
        originals = self.files.copy()
        original_data = json.dumps(self.data)
        for case in ("time", "nan", "length", "missing", "window", "dimensions", "pose", "stamp", "orphan"):
            with self.subTest(case=case):
                self.data = json.loads(original_data)
                self.files = originals.copy()
                still = self.data["frames"][0]["still"]
                key = "imu/gyro.bin"
                if case == "time":
                    self.files[key] = self.files[key][:20] + self.files[key][:-20]
                elif case == "nan":
                    self.files[key] = self.files[key][:-4] + struct.pack("<f", float("nan"))
                elif case == "length":
                    self.files[key] = self.files[key][:-1]
                elif case == "missing":
                    del self.files["stills/frame_0000.jpg"]
                elif case == "window":
                    still["imu"]["gyro"] = [7, 15]
                elif case == "dimensions":
                    still["width"] = 720
                elif case == "pose":
                    still["pose"] = []
                elif case == "stamp":
                    still["timestamp"] = 0
                elif case == "orphan":
                    del self.data["frames"][0]["still"]
                self.write()
                with self.assertRaises(ValueError):
                    convert_zip(self.path, self.root / "dataset")
                self.assertFalse((self.root / "dataset").exists())

    def test_gap_and_boundaries(self):
        self.assertEqual(motion_window([0, .01, .02, .08, .09], .045, .01), [])
        self.assertEqual(motion_window([0, .01, .02], .015, .01), [])
        self.assertEqual(motion_window([], .05, .01), [])
        self.assertEqual(motion_window([0, .02, .04, .06], .03, .01), [0, 4])
        self.assertEqual(motion_window([0, .02, .04, .06], .03, 0), [])
