import hashlib
import json
import os
import stat
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from AITest.Integration.studio_sample import sample_zip
from AITest.Integration.test_workflow import sample
from tools.splat.prepare_from_zip import convert_zip
from tools.studio.core import (
    Cancelled,
    Job,
    LocalServer,
    Source,
    bundled_brush,
    gpu_slot,
)
from tools.studio.protocol import execute


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "frames.zip"
        sample_zip(self.archive)
        self.dest = self.root / "dataset"

    def test_extract_once(self):
        manifest = convert_zip(self.archive, self.dest)
        self.assertEqual(len(json.loads(manifest.read_text())["frames"]), 12)
        with self.assertRaises(FileExistsError):
            convert_zip(self.archive, self.dest)

    def test_reject_unsafe_members_and_expansion(self):
        link = zipfile.ZipInfo("images/link.jpg")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name in [
            "/absolute.jpg",
            "C:/photo.jpg",
            "../other.jpg",
            "images\\x.jpg",
            "images/CON.jpg",
            "images/FRAME_0001.jpg",
            link,
        ]:
            with self.subTest(name=name):
                sample_zip(self.archive)
                with zipfile.ZipFile(self.archive, "a") as z:
                    z.writestr(name, b"bad")
                if name == "images\\x.jpg":
                    # ZipFile.writestr normalizes backslashes on Windows.
                    self.archive.write_bytes(
                        self.archive.read_bytes().replace(b"images/x.jpg", b"images\\x.jpg")
                    )
                with self.assertRaises(ValueError):
                    convert_zip(self.archive, self.dest)
                self.assertFalse(self.dest.exists())
        sample_zip(self.archive)
        with patch("tools.splat.prepare_from_zip.MAX_EXPANDED", 100):
            with self.assertRaises(ValueError):
                convert_zip(self.archive, self.dest)

    def test_reject_bad_calibration(self):
        with zipfile.ZipFile(self.archive) as z:
            files = {name: z.read(name) for name in z.namelist()}
        for key, value in [
            ("file_path", "../photo.jpg"),
            ("file_path", "images/missing.jpg"),
            ("fl_x", float("nan")),
            ("w", 200),
            ("transform_matrix", [[1]]),
        ]:
            data = json.loads(files["transforms.json"])
            data["frames"][0][key] = value
            with zipfile.ZipFile(self.archive, "w") as z:
                for name, original in files.items():
                    z.writestr(name, json.dumps(data) if name == "transforms.json" else original)
            with self.assertRaises(ValueError):
                convert_zip(self.archive, self.dest)
            self.assertFalse(self.dest.exists())

    def test_cancel_and_storage(self):
        for cancel in (True, False):
            job = Job(Source(archive=self.archive), self.root, self.archive, 100)
            if cancel:
                job.stop.set()
            with patch("tools.studio.core.shutil.disk_usage") as usage:
                usage.return_value.free = 1
                with self.assertRaises(Cancelled if cancel else OSError):
                    job.run()
            self.assertEqual(job.info["stage"], "cancelled" if cancel else "failed")
            self.assertFalse(job.model.exists())

    def test_single_gpu_slot(self):
        with gpu_slot(self.root), self.assertRaises(RuntimeError):
            with gpu_slot(self.root):
                self.fail("Concurrent GPU job")
        with gpu_slot(self.root):
            pass

    @unittest.skipUnless(os.getenv("IROOM_GPU_TEST"), "Opt-in real GPU")
    def test_cancel_active_brush(self):
        def notify(event):
            if event["stage"] == "train":
                timer = threading.Timer(1, job.stop.set)
                timer.start()
                self.addCleanup(timer.cancel)

        job = Job(Source(archive=self.archive), self.root, bundled_brush(), 30000, notify)
        with self.assertRaises(Cancelled):
            job.run()
        self.assertTrue((job.folder / "brush.log").exists())
        self.assertEqual(job.info["stage"], "cancelled")
        self.assertFalse(job.model.exists())

    def household(self):
        server = LocalServer(self.root / "home", port=0)
        self.addCleanup(server.close)
        room = sample()
        room["frames"] = server.client.upload(self.archive, "zip")
        server.http.store.update("rooms", {"revision": 0, "rooms": [room]})
        return server

    def test_protocol(self):
        server = self.household()
        events = []
        execute({"action": "rooms", "address": server.client.base[:-4], "code": server.code}, events.append)
        self.assertEqual(events[0]["rooms"][0]["id"], "study")
        self.assertNotIn(server.code, str(events))

    @unittest.skipUnless(os.getenv("IROOM_GPU_TEST"), "Opt-in real GPU")
    def test_real_brush_and_publication(self):
        server = self.household()
        client = server.client
        source = Source.selected(client, client.state(), "study")
        job = Job(source, self.root, bundled_brush(), 100)
        job.run()
        self.assertEqual(job.info["mode"], "irgs2")
        self.assertNotIn(server.code, (job.folder / "job.json").read_text())
        self.assertIsNone(client.state()["rooms"][0].get("splat"))
        reopened = Job.reopen(job.folder, source)
        reopened.publish()
        media = client.state()["rooms"][0]["splat"]
        self.assertEqual(
            client.download(media, self.root / "received.splat"),
            hashlib.sha256(job.model.read_bytes()).hexdigest(),
        )
        with self.assertRaises(ValueError):
            Job.reopen(job.folder, source)
