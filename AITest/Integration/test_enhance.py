"""Tests for Route A enhancement pipeline (materials, asset matching, keyframe cropping, floor AO, Image-to-3D)."""

import io
import json
import struct
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from server import enhance
from server.__main__ import create_server


def _make_jpeg(rgb, size=(640, 480)):
    buf = io.BytesIO()
    Image.new("RGB", size, rgb).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _make_minimal_glb():
    doc = json.dumps({"asset": {"version": "2.0"}}).encode("utf-8")
    pad = (4 - len(doc) % 4) % 4
    doc += b" " * pad
    total = 12 + 8 + len(doc)
    return struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(doc), 0x4E4F534A) + doc


def _sample_l_room():
    return {
        "id": "scanLiving",
        "name": "实扫客厅",
        "group": "scanGrp1",
        "polygon": [
            {"x": 0.0, "z": 0.0},
            {"x": 5.0, "z": 0.0},
            {"x": 5.0, "z": 3.0},
            {"x": 3.0, "z": 3.0},
            {"x": 3.0, "z": 5.0},
            {"x": 0.0, "z": 5.0},
        ],
        "surfaces": [
            {"id": "w1", "kind": "wall", "size": {"width": 5.0, "height": 2.8, "depth": 0.08},
             "pose": {"x": 2.5, "y": 1.4, "z": 0.0, "yaw": 0.0}},
            {"id": "win1", "kind": "window", "size": {"width": 2.0, "height": 1.4, "depth": 0.08},
             "pose": {"x": 2.5, "y": 1.5, "z": 0.0, "yaw": 0.0}},
        ],
        "furniture": [
            {"id": "fSofa", "name": "三人布艺沙发", "category": "sofa",
             "size": {"width": 2.0, "height": 0.85, "depth": 0.9},
             "pose": {"x": 2.5, "y": 0.425, "z": 2.0, "yaw": 0.0},
             "movable": True, "aliases": [], "attributes": ["米白"], "containers": []},
            {"id": "fDesk", "name": "书桌", "category": "table",
             "size": {"width": 1.2, "height": 0.75, "depth": 0.6},
             "pose": {"x": 1.2, "y": 0.375, "z": 3.8, "yaw": 0.0},
             "movable": True, "aliases": [], "attributes": [], "containers": []},
            {"id": "fCoffee", "name": "矮茶几", "category": "table",
             "size": {"width": 1.0, "height": 0.42, "depth": 0.6},
             "pose": {"x": 2.5, "y": 0.21, "z": 1.0, "yaw": 0.0},
             "movable": True, "aliases": [], "attributes": [], "containers": []},
        ],
    }


class StubAI:
    provider = "stub · vision"

    def ask(self, prompt, photo=None):
        return {
            "floor": {"material": "oakFloor", "tint": "#e0c8a8"},
            "wall": {"material": "plasterWall", "tint": "#f5f0e6"},
            "ceiling": {"tint": "#ffffff"},
        }


class StubGenerator3D:
    url = "http://127.0.0.1/generate"
    provider = "127.0.0.1 · trellis-2"

    def generate_glb(self, photo_bytes):
        assert photo_bytes.startswith(b"\xff\xd8\xff")
        return _make_minimal_glb()


class EnhanceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.code = "testEnhanceCode1"
        self.httpd = create_server(("127.0.0.1", 0), Path(self.tmp.name), self.code)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3)
        self.tmp.cleanup()

    def _req(self, method, path, body=None, raw=False, headers=None):
        hdrs = {"Authorization": f"Bearer {self.code}"}
        if headers:
            hdrs.update(headers)
        data = None
        if body is not None:
            if raw:
                data = body
            else:
                data = json.dumps(body).encode()
                hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/{path}", data=data, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                content = resp.read()
                is_json = "application/json" in (resp.headers.get("Content-Type") or "")
                return resp.status, (json.loads(content) if is_json else content)
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read())

    def test_asset_matching(self):
        self.assertEqual(enhance.match_furniture_asset({"category": "sofa", "name": "沙发", "size": {"width": 2, "height": 0.8, "depth": 0.9}})[0], "sofa")
        self.assertEqual(enhance.match_furniture_asset({"category": "table", "name": "茶几", "size": {"width": 1, "height": 0.4, "depth": 0.6}})[0], "coffee")
        self.assertEqual(enhance.match_furniture_asset({"category": "table", "name": "写字台", "size": {"width": 1.2, "height": 0.75, "depth": 0.6}})[0], "desk")
        self.assertEqual(enhance.match_furniture_asset({"category": "chair", "name": "人体工学椅", "size": {"width": 0.6, "height": 1.1, "depth": 0.6}})[0], "office")
        self.assertEqual(enhance.match_furniture_asset({"category": "storage", "name": "大衣柜", "size": {"width": 1.8, "height": 2.2, "depth": 0.6}})[0], "wardrobe")
        self.assertEqual(enhance.match_furniture_asset({"category": "storage", "name": "床头柜", "size": {"width": 0.45, "height": 0.5, "depth": 0.4}})[0], "drawer")
        self.assertEqual(enhance.match_furniture_asset({"category": "sink", "name": "双台盆洗手台", "size": {"width": 1.4, "height": 0.85, "depth": 0.5}})[0], "double")
        self.assertEqual(enhance.match_furniture_asset({"category": "sink", "name": "水槽", "size": {"width": 0.8, "height": 0.85, "depth": 0.5}}, room_name="厨房")[0], "kitchen")
        self.assertIsNone(enhance.match_furniture_asset({"category": "storage", "name": "收纳柜", "size": {"width": 2.4, "height": 0.9, "depth": 0.6}, "pose": {"y": 0.45}}, room_name="厨房", floor_y=0.0)[0])
        self.assertIsNone(enhance.match_furniture_asset({"category": "storage", "name": "收纳柜", "size": {"width": 3.0, "height": 0.7, "depth": 0.5}, "pose": {"y": 1.85}}, room_name="客厅", floor_y=0.0)[0])
        self.assertEqual(enhance.match_furniture_asset({"category": "storage", "name": "餐边柜", "size": {"width": 1.4, "height": 0.85, "depth": 0.45}, "pose": {"y": 0.425}}, room_name="厨房", floor_y=0.0)[0], "buffet")
        for asset_id in enhance.FURNITURE_ASSETS:
            self.assertTrue((Path("web") / f"{asset_id}.glb").is_file(), f"Missing web/{asset_id}.glb")
            self.assertTrue((Path("iOS/iRoom/Interior") / f"{asset_id}.usdz").is_file(), f"Missing {asset_id}.usdz")

    def test_upload_png_and_glb_validation(self):
        code, res = self._req("POST", "media?ext=png", b"not-a-png", raw=True)
        self.assertEqual(code, 400)
        code, res = self._req("POST", "media?ext=glb", b"not-a-glb", raw=True)
        self.assertEqual(code, 400)
        glb = _make_minimal_glb()
        code, res = self._req("POST", "media?ext=glb", glb, raw=True)
        self.assertEqual(code, 200)
        self.assertIn("id", res)
        code, got = self._req("GET", f"media/{res['id']}", raw=True)
        self.assertEqual(code, 200)
        self.assertEqual(got, glb)

    def test_enhance_end_to_end_keyframe_crop_ao_and_gen3d(self):
        # Upload a warm wooden-floor + cream-wall synthetic keyframe looking at fSofa (2.5, 0.425, 2.0) from (2.5, 1.3, 4.8) facing -Z.
        img = Image.new("RGB", (640, 480), (235, 228, 215))
        for y in range(320, 480):
            for x in range(640):
                img.putpixel((x, y), (186, 148, 108))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        # Identity rotation, translated to (2.5, 0.55, 5.2), looking straight down -Z.
        pose = [
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            2.5, 0.55, 5.2, 1,
        ]
        intr = [
            500, 0, 0,
            0, 500, 0,
            320, 240, 1,
        ]
        import zipfile
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("capture.json", json.dumps({"version": 2, "frames": [
                {"photo": "frame_0000", "pose": pose, "intrinsics": intr, "width": 640, "height": 480}
            ]}))
            z.writestr("images/frame_0000.jpg", buf.getvalue())
        _, frames_res = self._req("POST", "media?ext=zip", archive.getvalue(), raw=True)

        room = _sample_l_room()
        room["frames"] = frames_res["id"]

        code, state = self._req("POST", "rooms", {"revision": 0, "rooms": [room]})
        self.assertEqual(code, 200)
        rev = state["revision"]

        # Run offline enhance (consent=False)
        code, enhanced = self._req("POST", "enhance", {"revision": rev, "roomId": "scanLiving", "consent": False})
        self.assertEqual(code, 200)
        r = enhanced["rooms"][0]
        self.assertEqual(r["appearance"]["source"], "auto")
        self.assertEqual(r["appearance"]["floor"]["material"], "oakFloor")
        self.assertIsNotNone(r.get("floorAO"))

        # Check AO PNG served cleanly
        code, ao_bytes = self._req("GET", f"media/{r['floorAO']}", raw=True)
        self.assertEqual(code, 200)
        self.assertTrue(ao_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        with Image.open(io.BytesIO(ao_bytes)) as ao_img:
            self.assertEqual(ao_img.mode, "RGBA")
            self.assertEqual(ao_img.size, (256, 256))

        # Check furniture asset auto-matching & cropped reference photo
        by_id = {f["id"]: f for f in r["furniture"]}
        self.assertEqual(by_id["fSofa"]["asset"], "sofa")
        self.assertEqual(by_id["fDesk"]["asset"], "desk")
        self.assertEqual(by_id["fCoffee"]["asset"], "coffee")
        self.assertIsNotNone(by_id["fSofa"].get("photo"))

        # Manual appearance & asset tweak allowed via /api/room
        r["appearance"]["floor"]["material"] = "stoneFloor"
        r["appearance"]["source"] = "manual"
        by_id["fSofa"]["asset"] = "lounge"
        by_id["fSofa"]["assetYaw"] = 1.57
        code, edited = self._req("POST", "room", {"revision": enhanced["revision"], "room": r})
        self.assertEqual(code, 200)
        self.assertEqual(edited["rooms"][0]["appearance"]["floor"]["material"], "stoneFloor")
        self.assertEqual(edited["rooms"][0]["furniture"][0]["asset"], "lounge")

        # Plug in StubAI + StubGenerator3D to verify consent-gated AI enhance & generate3d
        self.httpd.store.ai = StubAI()
        self.httpd.store.generator3d = StubGenerator3D()
        code, ai_state = self._req("POST", "enhance", {"revision": edited["revision"], "roomId": "scanLiving", "consent": True})
        self.assertEqual(code, 200)
        self.assertEqual(ai_state["rooms"][0]["appearance"]["source"], "ai")
        self.assertEqual(ai_state["rooms"][0]["appearance"]["floor"]["tint"], "#e0c8a8")

        # Missing consent rejected for generate3d
        code, _ = self._req("POST", "generate3d", {
            "revision": ai_state["revision"], "roomId": "scanLiving", "furnitureId": "fSofa", "consent": False
        })
        self.assertEqual(code, 400)

        code, g_state = self._req("POST", "generate3d", {
            "revision": ai_state["revision"], "roomId": "scanLiving", "furnitureId": "fSofa", "consent": True
        })
        self.assertEqual(code, 200)
        glb_id = g_state["rooms"][0]["furniture"][0]["generatedModel"]
        self.assertTrue(glb_id)
        code, glb_bytes = self._req("GET", f"media/{glb_id}", raw=True)
        self.assertEqual(code, 200)
        self.assertTrue(enhance.is_valid_glb(glb_bytes))

    def test_zip_frames_and_client_baked_textures(self):
        import zipfile
        jpg = _make_jpeg((195, 198, 200), size=(256, 192))
        _, tex_res = self._req("POST", "media?ext=jpg", jpg, raw=True)
        tex_id = tex_res["id"]

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("images/frame_0000.jpg", jpg)
            zf.writestr("capture.json", json.dumps({"version": 2, "frames": [{
                "photo": "frame_0000",
                "pose": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 2.5, 0.55, 5.2, 1],
                "intrinsics": [200, 0, 0, 0, 200, 0, 128, 96, 1],
                "width": 256, "height": 192,
            }]}))
        code, zip_res = self._req("POST", "media?ext=zip", buf.getvalue(), raw=True)
        self.assertEqual(code, 200)

        room = _sample_l_room()
        room["frames"] = zip_res["id"]
        room["floorTexture"] = tex_id
        room["surfaces"][0]["texture"] = tex_id
        room["furniture"][0]["frontTexture"] = tex_id
        room["appearance"] = {
            "floor": {"material": "stoneFloor", "tint": "#d5d8da"},
            "wall": {"material": "plasterWall", "tint": "#eaeced"},
            "ceiling": {"material": "plasterWall", "tint": "#fafaf9"},
            "source": "auto",
        }
        code, state = self._req("POST", "rooms", {"revision": 0, "rooms": [room]})
        self.assertEqual(code, 200)
        saved = state["rooms"][0]
        self.assertEqual(saved["frames"], zip_res["id"])
        self.assertEqual(saved["floorTexture"], tex_id)
        self.assertEqual(saved["surfaces"][0]["texture"], tex_id)
        self.assertEqual(saved["furniture"][0]["frontTexture"], tex_id)

    def test_splat_upload_and_attach(self):
        # Reject invalid .ply / .splat
        code, _ = self._req("POST", "media?ext=ply", b"not-a-ply", raw=True)
        self.assertEqual(code, 400)
        code, _ = self._req("POST", "media?ext=splat", b"short", raw=True)
        self.assertEqual(code, 400)

        header = struct.pack("<4sII20x", b"IRGS", 2, 1)
        for size, expected in [(32, 400), (128, 200)]:
            code, _ = self._req("POST", "media?ext=splat", header + bytes(size), raw=True)
            self.assertEqual(code, expected)

        # Upload a valid 2-splat file (64 bytes)
        splat_bytes = b"\x00" * 64
        code, splat_res = self._req("POST", "media?ext=splat", splat_bytes, raw=True)
        self.assertEqual(code, 200)
        splat_id = splat_res["id"]

        room = _sample_l_room()
        code, state = self._req("POST", "rooms", {"revision": 0, "rooms": [room]})
        self.assertEqual(code, 200)

        code, updated = self._req("POST", "splat", {
            "revision": state["revision"], "roomId": "scanLiving", "splat": splat_id
        })
        self.assertEqual(code, 200)
        self.assertEqual(updated["rooms"][0]["splat"], splat_id)
        code, got = self._req("GET", f"media/{splat_id}", raw=True)
        self.assertEqual(code, 200)
        self.assertEqual(got, splat_bytes)


if __name__ == "__main__":
    unittest.main()
