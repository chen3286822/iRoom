"""Check both platform asset packages against the read-only example."""
import json
import math
from pathlib import Path
import struct
import unittest
import zipfile

from server.example import example_state

ROOT = Path(__file__).resolve().parents[2]


class Interior(unittest.TestCase):
    def test_room_photos_and_details(self):
        for room in example_state()["rooms"]:
            key = room["id"]
            with self.subTest(room=key):
                photo = (ROOT / "web" / (key[2:].lower()+"-cycles.jpg")).read_bytes()
                self.assertEqual(photo[:2], b"\xff\xd8")
                self.assertEqual(photo[-2:], b"\xff\xd9")
                data = (ROOT / "web" / (key+"Details.glb")).read_bytes()
                magic, version, size, length, kind = struct.unpack_from("<4sIII4s", data)
                self.assertEqual((magic, version, size, kind), (b"glTF", 2, len(data), b"JSON"))
                doc = json.loads(data[20:20+length])
                self.assertTrue(doc["meshes"][0]["primitives"])
                if key == "exLiving" or key.endswith("Bed"):
                    self.assertIn("Curtain", {m["name"] for m in doc["materials"]})
                if key.endswith("Bath"):
                    self.assertIn("Silver", {m["name"] for m in doc["materials"]})

    def test_asset_pairs(self):
        assets = {f["sampleAsset"] for room in example_state()["rooms"] for f in room["furniture"]}
        assets.update(item["asset"] for room in example_state()["rooms"] for item in room.get("sampleDecor", []))
        for name in assets:
            with self.subTest(asset=name):
                glb = (ROOT / "web" / (name + ".glb")).read_bytes()
                magic, version, size, length, kind = struct.unpack_from("<4sIII4s", glb)
                self.assertEqual((magic, version, size, kind), (b"glTF", 2, len(glb), b"JSON"))
                doc = json.loads(glb[20:20+length])
                self.assertTrue(doc["meshes"])
                self.assertTrue(doc["materials"])
                for image in doc.get("images", []):
                    self.assertIn("bufferView", image)
                with zipfile.ZipFile(ROOT / "iOS/iRoom/Interior" / (name + ".usdz")) as package:
                    self.assertIsNone(package.testzip())
                    self.assertTrue(package.namelist()[0].endswith(".usdc"))
                    if doc.get("images"):
                        self.assertGreater(len(package.namelist()), 1)

    def test_room_lightmaps(self):
        for room in example_state()["rooms"]:
            for directory, suffix, dimensions in [
                ("web", "Light.png", (384, 256)),
                ("iOS/iRoom/Interior", "Floor.png", (128, 128)),
            ]:
                path = ROOT / directory / (room["id"] + suffix)
                data = path.read_bytes()
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
                self.assertEqual(struct.unpack_from(">II", data, 16), dimensions, path)
            self.assertEqual([s["id"][-1] for s in room["surfaces"] if s["kind"] == "wall"], list("NSWE"))

    def test_camera_clearance(self):
        for room in example_state()["rooms"]:
            p = room["sampleSpawn"]
            for axis in ("x", "z"):
                coords = [point[axis] for point in room["polygon"]]
                self.assertTrue(min(coords)+.25 < p[axis] < max(coords)-.25)
            for f in room["furniture"]:
                dx = p["x"] - f["pose"]["x"]
                dz = p["z"] - f["pose"]["z"]
                angle = f["pose"]["yaw"]
                c, s = math.cos(angle), math.sin(angle)
                self.assertTrue(abs(dx*c-dz*s) >= f["size"]["width"]/2+.38 or
                                abs(dx*s+dz*c) >= f["size"]["depth"]/2+.38, f["id"])
