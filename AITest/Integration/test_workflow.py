"""Run from project root: python3 -m unittest AITest.Integration.test_workflow."""
import hashlib
import io
import json
import os
import tempfile
import threading
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from server.__main__ import create_server
from server.store import Store


def box(key, width, height, depth, x, z, **values):
    return dict(id=key, size=dict(width=width, height=height, depth=depth),
                pose=dict(x=x, y=height / 2, z=z, yaw=0), **values)


def sample(key="study", name="书房"):
    desk = box(key + "Desk", 1.3, .75, .7, 3, 2, category="table", name="书桌",
               movable=True, aliases=["写字台"], attributes=["原木"])
    cabinet = box(key + "Cabinet", 1.5, 2, .6, 1.3, .35, category="storage", name="收纳柜",
                  movable=False, containers=[dict(id=key + "Drawer", name="第二层抽屉", items=[
                      dict(id=key + "Passport", name="护照", aliases=["Travel passport"])])])
    chair = box(key + "Seat", .48, .82, .5, 3, 2.9, category="chair", name="椅子", movable=True)
    surfaces = []
    for i, (x, z, width) in enumerate([(3, 0, 6), (3, 4, 6), (0, 2, 4), (6, 2, 4)]):
        wall = box(key + "Wall" + str(i), width, 2.8, 0, x, z, kind="wall")
        if i >= 2:
            wall["pose"]["yaw"] = 1.5707963267948966
        surfaces.append(wall)
    window = box(key + "Window", 2, 1.3, 0, 4, 0, kind="window")
    window["pose"]["y"] = 1.6
    surfaces += [window, box(key + "Door", .9, 2.1, 0, 5, 4, kind="door")]
    return dict(id=key, group=key, name=name, furniture=[desk, cabinet, chair], surfaces=surfaces,
                polygon=[dict(x=x, z=z) for x, z in [(0, 0), (6, 0), (6, 4), (0, 4)]])


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = body["messages"][-1]["content"]
        self.server.calls.append((self.path, content))
        if isinstance(content, list):
            result = {"candidates": [{"name": "台灯", "confidence": .91, "aliases": ["阅读灯"]}]}
        elif "candidate" in content:
            result = {"candidate": 0, "confidence": .94}
        else:
            result = {"index": 1}
        encoded = json.dumps({"choices": [{"message": {"content": json.dumps(result)}}]}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(encoded)


@contextmanager
def running(http):
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{http.server_port}"
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


class Workflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        cls.model.calls = []
        mock = running(cls.model)
        cls.model_url = mock.__enter__()
        cls.addClassCleanup(mock.__exit__, None, None, None)

    def setUp(self):
        self.model.calls.clear()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with patch.dict(os.environ, IROOM_AI_BASE=self.model_url + "/v1",
                        IROOM_AI_KEY="local-fixture", IROOM_AI_MODEL="test"):
            self.http = create_server(("127.0.0.1", 0), Path(temp.name), "testOnly")
        app = running(self.http)
        self.url = app.__enter__() + "/api/"
        self.addCleanup(app.__exit__, None, None, None)

    def call(self, route, data=None, status=200, code="testOnly"):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        req = Request(self.url + route, data=data, headers={"Authorization": "Bearer " + code})
        try:
            response = urlopen(req, timeout=10)
        except HTTPError as e:
            response = e
        with response:
            raw = response.read()
            self.assertEqual(response.status, status, raw[:500])
            return raw if route.startswith("media/") else json.loads(raw)

    def test_resume_verified_media(self):
        data = b"abc12345" * 1024
        key = self.call("media?ext=splat", data)["id"]
        tag = hashlib.sha256(data).hexdigest()

        def fetch(span, validator):
            req = Request(self.url + "media/" + key, headers={
                "Authorization": "Bearer testOnly", "Range": "bytes=" + span,
                "If-Range": '"' + validator + '"'})
            with urlopen(req, timeout=5) as response:
                self.assertEqual(response.headers["X-Content-SHA256"], tag)
                return response.status, response.headers.get("Content-Range"), response.read()

        self.assertEqual(fetch("512-", tag), (206, "bytes 512-8191/8192", data[512:]))
        self.assertEqual(fetch("2-5", tag), (206, "bytes 2-5/8192", data[2:6]))
        self.assertEqual(fetch("-2", tag), (206, "bytes 8190-8191/8192", data[-2:]))
        self.assertEqual(fetch("512-", "stale"), (200, None, data))
        with self.assertRaises(HTTPError) as error:
            fetch("8192-", tag)
        self.assertEqual(error.exception.code, 416)

    def test_scan_media_labels_inventory_and_search(self):
        self.call("state", code="wrong", status=401)
        self.assertEqual(self.call("state")["rooms"], [])
        room = sample()
        with io.BytesIO() as stream:
            with zipfile.ZipFile(stream, "w") as archive:
                archive.writestr("scene.usda", "#usda 1.0\n")
            usdz = stream.getvalue()
        room["raw"] = self.call("media?ext=json", json.dumps(room).encode())["id"]
        room["usdz"] = self.call("media?ext=usdz", usdz)["id"]
        self.assertEqual(self.call("media/" + room["usdz"]), usdz)
        self.call("media?ext=usdz", b"bad", 400)
        result = self.call("rooms", dict(revision=0, rooms=[room]))
        current = result["rooms"][0]
        f = current["furniture"][1]
        f["name"] = "外婆的樟木箱"
        f["aliases"] = ["老箱子"]
        f["model"] = room["usdz"]
        self.call("room", dict(revision=1, room=current))
        self.call("room", dict(revision=1, room=current), 409)
        for query in ("护照放在哪里？", "帮我找一下护照", "Travel passport", "老箱子在哪", "樟木箱", "外婆的樟木箱"):
            hits = self.call("search?q=" + quote(query))["hits"]
            self.assertEqual(hits[0]["furnitureId"], "studyCabinet", query)
            self.assertIn("外婆的樟木箱", hits[0]["path"])
        self.assertEqual(self.call("search?q=" + quote("不存在"))["hits"], [])
        self.assertIn("第二层抽屉 / 护照", self.call("search?q=" + quote("护照"))["hits"][0]["path"])
        self.assertEqual(Store(self.http.store.folder, self.http.store.ai).read()["revision"], 2)
        f["pose"]["x"] = 5
        self.call("room", dict(revision=2, room=current), 400)
        self.assertFalse(self.model.calls)

    def test_specific_query_does_not_match_generic_furniture(self):
        room = sample()
        room["furniture"][0]["name"] = "胡桃木书桌"
        room["furniture"][0]["aliases"].append("工作台")
        self.call("rooms", dict(rooms=[room], revision=0))
        self.call("rooms", dict(rooms=[sample("bedroom", "卧室")], revision=1))

        def ids(query):
            return [h["furnitureId"] for h in self.call("search?q=" + quote(query))["hits"]]

        for query in ("胡桃木书桌在哪", "桃木书桌", "工作台", "胡桃木书卓"):
            self.assertEqual(ids(query), ["studyDesk"], query)
        self.assertEqual(ids("书桌"), ["bedroomDesk", "studyDesk"])
        self.assertEqual(ids("卧室书桌"), ["bedroomDesk"])
        self.assertEqual(set(ids("护照呢")), {"studyCabinet", "bedroomCabinet"})

    def test_consent_and_candidate_confirmation(self):
        from PIL import Image
        stream = io.BytesIO()
        Image.new("RGB", (40, 20), (22, 71, 68)).save(stream, "JPEG")
        photo = self.call("media?ext=jpg", stream.getvalue())["id"]
        room = self.call("rooms", dict(revision=0, rooms=[sample()]))["rooms"][0]
        self.call("recognize", dict(photo=photo, kind="items", consent=False), 400)
        self.assertFalse(self.model.calls)
        for kind in ("furniture", "items"):
            row = self.call("recognize", dict(photo=photo, kind=kind, consent=True))["candidates"][0]
            self.assertEqual(row["name"], "台灯")
        self.assertEqual(len(self.model.calls), 2)
        self.assertEqual(self.model.calls[0][0], "/v1/chat/completions")
        self.assertTrue(self.model.calls[0][1][1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        route = "search?q=" + quote("阅读灯")
        self.assertEqual(self.call(route)["hits"], [])
        row.update(id="newItem", photo=photo, name="床头灯")
        room["furniture"][1]["containers"][0]["items"].append(row)
        self.call("room", dict(room=room, revision=1))
        self.assertIn("第二层抽屉 / 床头灯", self.call(route)["hits"][0]["path"])

    def test_layout_versions_and_stitch(self):
        self.call("rooms", dict(rooms=[sample()], revision=0))
        self.call("rooms", dict(rooms=[sample("second", "卧室")], revision=1))
        result = self.call("suggest", dict(revision=2, roomId="study", goal="书桌靠窗", consent=True))
        self.assertTrue(1 <= len(result["layouts"]) <= 3)
        self.assertEqual(result["rooms"][0]["furniture"][0]["pose"]["z"], 2)
        plan = result["layouts"][0]
        applied = self.call("apply", dict(layoutId=plan["id"], revision=3))
        self.assertEqual(applied["rooms"][0]["furniture"][0]["pose"], plan["poses"]["studyDesk"])
        self.call("apply", dict(layoutId=plan["id"], revision=4), 400)
        self.call("archive", dict(revision=4, layoutId=applied["layouts"][0]["id"]))
        self.call("layout", dict(roomId="study", title="越界", revision=5, poses={
            "studyDesk": dict(x=-20, y=.375, z=2, yaw=0)}), 400)
        data = dict(revision=5, baseId="study", otherId="second")
        self.call("stitch", data, 400)
        merged = self.call("stitch", dict(data, consent=True))
        self.assertEqual(merged["rooms"][1]["group"], "study")
        self.assertNotIn("护照", self.model.calls[-1][1])
        self.assertTrue(self.call("search?q=" + quote("护照"))["hits"])

    def test_split_room_and_archive_layouts(self):
        s = self.call("rooms", dict(revision=0, rooms=[sample("whole")]))
        original_room = s["rooms"][0]
        s = self.call("layout", dict(revision=s["revision"], roomId="whole", title="旧方案",
                                     poses={"wholeDesk": dict(x=3.8, y=0.375, z=2.0, yaw=0)}))
        self.assertFalse(s["layouts"][0]["archived"])
        s = self.call("split", dict(
            revision=s["revision"], roomId="whole",
            a=dict(x=2.5, z=-0.5), b=dict(x=2.5, z=4.5),
            nameA="东区", nameB="西区",
        ))
        self.assertEqual(len(s["rooms"]), 2)
        self.assertEqual(s["rooms"][0]["group"], original_room["group"])
        self.assertEqual(s["rooms"][1]["group"], original_room["group"])
        self.assertEqual({r["name"] for r in s["rooms"]}, {"东区", "西区"})
        self.assertTrue(s["layouts"][0]["archived"])

    def test_conflicting_writes(self):
        def insert(i):
            try:
                req = Request(self.url + "rooms", data=json.dumps(dict(revision=0, rooms=[sample(str(i))])).encode(),
                              headers={"Authorization": "Bearer testOnly"})
                with urlopen(req) as response:
                    return response.status
            except HTTPError as e:
                return e.code
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(sorted(pool.map(insert, range(4))), [200, 409, 409, 409])
        self.assertEqual(len(self.call("state")["rooms"]), 1)

    def test_compose_and_detach(self):
        a = sample("living", "客厅")
        b = sample("hall", "走廊")
        s = self.call("rooms", dict(revision=0, rooms=[a]))
        s = self.call("rooms", dict(revision=s["revision"], rooms=[b]))
        # 重叠摆放应被拒绝。
        self.call("compose", dict(revision=s["revision"], baseId="living", otherId="hall",
                                  offset=dict(x=0.5, z=0, yaw=0)), 400)
        # 自由摆放（不重叠）应合并扫描组并对齐地面高度。
        s = self.call("compose", dict(revision=s["revision"], baseId="living", otherId="hall",
                                      offset=dict(x=6.0, z=0, yaw=0)))
        self.assertEqual(s["rooms"][0]["group"], s["rooms"][1]["group"])
        self.assertAlmostEqual(s["rooms"][1]["polygon"][0]["x"], 6.0, places=5)
        # 移出当前组后重新通过门洞面对面拼合（无需 AI）。
        s = self.call("detach", dict(revision=s["revision"], roomId="hall"))
        self.assertNotEqual(s["rooms"][0]["group"], s["rooms"][1]["group"])
        # 单独一间房不能再移出。
        self.call("detach", dict(revision=s["revision"], roomId="hall"), 400)
        s = self.call("compose", dict(revision=s["revision"], baseId="living", otherId="hall",
                                      basePortalId="livingDoor", otherPortalId="hallDoor"))
        self.assertEqual(s["rooms"][0]["group"], s["rooms"][1]["group"])

    def test_example_home_and_search(self):
        from server.geometry import _Box, _CLEARANCE, _Layout, _overlap, _polygon, _pose, _size
        from server.scene import validate_rooms
        # 空库时真实 state 保持为空，不受示例数据污染。
        self.assertEqual(self.call("state")["rooms"], [])
        self.assertEqual(self.call("search?q=" + quote("护照"))["hits"], [])
        ex = self.call("example")
        self.assertTrue(ex["isExample"])
        names = {r["name"] for r in ex["rooms"]}
        self.assertEqual(names, {"开放式客厅", "厨房", "客厅卫生间", "次卧", "书房", "主卧", "主卫"})
        self.assertEqual(len({r["group"] for r in ex["rooms"]}), 1)
        validate_rooms(ex["rooms"], lambda *_: None, [])
        for i in range(len(ex["rooms"])):
            for j in range(i + 1, len(ex["rooms"])):
                self.assertFalse(_overlap(_polygon(ex["rooms"][i]), _polygon(ex["rooms"][j])))
        for r in ex["rooms"]:
            layout = _Layout(r)
            for d in [s for s in r["surfaces"] if s["kind"] in ("door", "opening")]:
                p, _, yaw = _pose(d["pose"])
                w, _, dep = _size(d, True)
                zone = _Box(p, yaw, w + 0.1, dep + 2 * _CLEARANCE[d["kind"]])
                for f in r["furniture"]:
                    self.assertFalse(layout.original[f["id"]].overlaps(zone))
            for i in range(len(r["furniture"])):
                for j in range(i + 1, len(r["furniture"])):
                    a, b = r["furniture"][i], r["furniture"][j]
                    self.assertFalse(layout.original[a["id"]].overlaps(layout.original[b["id"]]))
        # 示例寻物可查到抽屉、书柜、冰箱与浴室柜内的物品。
        for word in ("护照", "房产证", "遥控器", "吹风机", "洗衣液", "生抽"):
            hits = self.call("search?example=1&q=" + quote(word))["hits"]
            self.assertTrue(hits, f"Missing example search hit for {word}")
        # 真实库仍为空。
        self.assertEqual(self.call("state")["rooms"], [])


if __name__ == "__main__":
    unittest.main()
