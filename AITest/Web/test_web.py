"""macOS, from repo root: python3 -B -m unittest AITest.Web.test_web"""
import io
import json
import os
from pathlib import Path
from http.server import ThreadingHTTPServer
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
from AITest.Integration.test_workflow import Model, running, sample
from server.__main__ import create_server


class Web(unittest.TestCase):
    def test_management(self):
        model = ThreadingHTTPServer(("127.0.0.1", 0), Model)
        model.calls = []
        photo = io.BytesIO()
        Image.new("RGB", (30, 20), (12, 143, 100)).save(photo, "JPEG")
        with running(model) as mock, tempfile.TemporaryDirectory() as folder:
            with patch.dict(os.environ, IROOM_AI_BASE=mock + "/v1", IROOM_AI_MODEL="local", IROOM_AI_KEY="mock"):
                server = create_server(("127.0.0.1", 0), Path(folder), "testOnly")
            with running(server) as host:
                for path in ["/index.html", "/app.js", "/scene.js", "/style.css"]:
                    with urlopen(host + path) as response:
                        self.assertEqual(response.status, 200)
                runner = (["swift", "AITest/Web/run.swift"] if sys.platform == "darwin"
                          else ["node", "AITest/Web/run.cjs"])
                with subprocess.Popen(runner, stdin=subprocess.PIPE, encoding="utf-8",
                                      stdout=subprocess.PIPE, text=True) as test:
                    for line in test.stdout:
                        call = json.loads(line)
                        if call == "seed":
                            server.store.update("rooms", dict(revision=0, rooms=[sample()]))
                            server.store.update("rooms", dict(revision=1, rooms=[sample("bed", "卧室")]))
                            reply = {}
                        elif call == "concurrent":
                            state = server.store.read()
                            server.store.update("room", dict(revision=state["revision"], room=state["rooms"][0]))
                            reply = {}
                        elif call == "aiOff":
                            server.store.ai.provider = None
                            reply = {}
                        else:
                            path, options = call
                            self.assertTrue(path.startswith("/api/"))
                            self.assertNotIn("testOnly", path)
                            body = options.get("body")
                            if path == "/api/media?ext=jpg":
                                self.assertEqual(body["type"], "image/jpeg")
                                data = photo.getvalue()
                            else:
                                data = body.encode() if body else None
                            req = Request(host + path, data, options["headers"])
                            try:
                                response = urlopen(req, timeout=10)
                            except HTTPError as err:
                                response = err
                            with response:
                                if path.startswith("/api/media/"):
                                    self.assertTrue(response.read().startswith(b"\xff\xd8\xff"))
                                    reply = dict(status=response.status)
                                else:
                                    reply = dict(status=response.status, data=json.load(response))
                        test.stdin.write(json.dumps(reply) + "\n")
                        test.stdin.flush()
                    self.assertEqual(test.wait(timeout=10), 0)
                self.assertEqual(len(model.calls), 3)
                self.assertEqual(server.store.read()["rooms"][0]["furniture"][1]["name"], "<我的柜子>")
