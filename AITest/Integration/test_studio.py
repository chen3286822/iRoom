import ctypes as c
import hashlib
import json
import os
import stat
import sys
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
    use_cuda_surfel,
)
from tools.studio.protocol import execute
from tools.studio.scan import pack, unpack


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.archive = self.root / "frames.zip"
        sample_zip(self.archive)
        self.scan = self.root / "example.iroomscan"
        pack(self.archive, self.scan)
        self.dest = self.root / "dataset"

    def test_envelope(self):
        target = self.root / "capture.zip"
        unpack(self.scan, target)
        self.assertEqual(target.read_bytes(), self.archive.read_bytes())
        good = self.scan.read_bytes()
        self.assertEqual(good[:8], b"IRSCAN\x02\n")
        self.assertEqual(good[16:48], hashlib.sha256(good[48:]).digest())
        for bad in [self.archive.read_bytes(), good[:-1], good[:6]+b"\x01"+good[7:], good[:6]+b"X"+good[7:],
                    good[:-1]+bytes([good[-1]^1])]:
            self.scan.write_bytes(bad)
            with self.assertRaises(ValueError):
                unpack(self.scan, target)
            self.assertEqual(target.read_bytes(), self.archive.read_bytes())
        with self.assertRaises(ValueError):
            unpack(self.archive, target)

    def test_usb_transfer(self):
        from tools.studio.usb import files, import_scan

        name = "客厅.iroomscan"
        items = (c.c_char_p * 5)(b"private.zip", b"../bad.iroomscan", name.encode(), b".", None)
        content = self.scan.read_bytes()

        class Phone:
            def afc_read_directory(self, client, directory, out):
                c.cast(out, c.POINTER(c.POINTER(c.c_char_p)))[0] = items
                return 0

            def afc_dictionary_free(self, items):
                pass

            def afc_file_open(self, client, path, mode, handle):
                self.pos = 0
                return 0

            def afc_file_read(self, client, handle, block, length, out):
                chunk = content[self.pos:self.pos+1024]
                c.memmove(block, chunk, len(chunk))
                self.pos += len(chunk)
                out._obj.value = len(chunk)
                return 0

            def afc_file_close(self, client, handle):
                self.closed = True

        phone = Phone()
        imports = self.root / "imports"
        self.assertEqual(files(phone, None), {name: b"/Documents/" + name.encode()})
        with self.assertRaises(ValueError):
            import_scan(phone, None, "../bad.iroomscan", imports)
        result = import_scan(phone, None, name, imports)
        self.assertEqual(result.read_bytes(), content)
        self.assertTrue(phone.closed)
        content = content[:-1]
        with self.assertRaises(ValueError):
            import_scan(phone, None, name, imports)
        with patch.object(phone, "afc_file_read", return_value=-1), self.assertRaises(OSError):
            import_scan(phone, None, name, imports)
        self.assertEqual(list(imports.iterdir()), [result])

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
            ("photo", "../photo.jpg"),
            ("photo", "frame_0012"),
            ("bias", float("nan")),
            ("width", 200),
            ("pose", [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.99999]),
            ("pose", [[1]]), ("depthWidth", 0), ("intrinsics", [0]*9),
        ]:
            data = json.loads(files["capture.json"])
            data["frames"][0][key] = value
            with zipfile.ZipFile(self.archive, "w") as z:
                for name, original in files.items():
                    z.writestr(name, json.dumps(data) if name == "capture.json" else original)
            with self.assertRaises(ValueError):
                convert_zip(self.archive, self.dest)
            self.assertFalse(self.dest.exists())

    def test_rgbd_planes_pose_and_rejection(self):
        import struct
        with zipfile.ZipFile(self.archive) as z:
            files = {name: z.read(name) for name in z.namelist()}

        def write(payload):
            with zipfile.ZipFile(self.archive, "w") as z:
                for name, body in payload.items():
                    z.writestr(name, body)

        depth = "depth/frame_0000.bin"
        files[depth] = struct.pack("<f", 1.25) * 768 + bytes([2]) * 768
        for case in ("version", "missing", "truncated", "confidence", "duplicate time", "extra", "legacy"):
            with self.subTest(case=case):
                bad = files.copy()
                data = json.loads(files["capture.json"])
                if case == "version":
                    data["version"] = 1
                elif case == "missing":
                    del bad[depth]
                elif case == "truncated":
                    bad[depth] = bad[depth][:-1]
                elif case == "confidence":
                    bad[depth] = bad[depth][:-1] + bytes([3])
                elif case == "duplicate time":
                    data["frames"][1]["timestamp"] = data["frames"][0]["timestamp"]
                elif case == "extra":
                    bad["depth/frame_0999.bin"] = bad[depth]
                bad["capture.json"] = json.dumps(data)
                if case == "legacy":
                    bad = {"transforms.json": b"{}", "frames.json": b"{}"}
                write(bad)
                with self.assertRaises(ValueError):
                    convert_zip(self.archive, self.dest)
                self.assertFalse(self.dest.exists())
        data = json.loads(files["capture.json"])
        data["frames"][0]["pose"][15] = 0.9999998211860657
        files["capture.json"] = json.dumps(data).encode()
        write(files)
        converted = json.loads(convert_zip(self.archive, self.dest).read_bytes())
        self.assertEqual((self.dest / depth).read_bytes(), files[depth])
        self.assertEqual((self.dest / "capture.json").read_bytes(), files["capture.json"])
        first = converted["frames"][0]
        self.assertEqual(first["transform_matrix"][3], [0, 0, 0, 1])
        self.assertAlmostEqual(first["transform_matrix"][0][3], -0.33)
        self.assertEqual(first["fl_x"], 240)
        self.assertEqual(first["file_path"], "images/frame_0000.jpg")

    def test_cancel_and_storage(self):
        for cancel in (True, False):
            job = Job(Source(archive=self.scan), self.root, self.archive, 100)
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
            if event["stage"] == "train" and not job.stop.is_set():
                timer = threading.Timer(1, job.stop.set)
                timer.start()
                self.addCleanup(timer.cancel)

        surfel = sys.platform == "darwin" or use_cuda_surfel()
        steps = 3000 if surfel else 30000
        job = Job(Source(archive=self.scan), self.root, bundled_brush(), steps, notify)
        with self.assertRaises(Cancelled):
            job.run()
        expected_log = "metal_trainer.log" if sys.platform == "darwin" else ("cuda_trainer.log" if use_cuda_surfel() else "brush.log")
        self.assertTrue((job.folder / expected_log).exists())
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

    def test_prepare_metal_dataset_reports_substage_progress(self):
        from tools.splat.metal_trainer import prepare_metal_dataset

        convert_zip(self.archive, self.dest)
        progress_events = []
        prepare_metal_dataset(
            self.dest,
            self.root / "metal_ds",
            on_progress=lambda detail, msg, prog=None: progress_events.append((detail, msg, prog)),
        )
        details = [d for d, _, _ in progress_events]
        self.assertIn("cloud", details)
        self.assertIn("views", details)
        progs = [p for _, _, p in progress_events if p is not None]
        self.assertTrue(all(0.0 <= p <= 1.0 for p in progs))
        self.assertEqual(progs, sorted(progs))

    @unittest.skipUnless(os.getenv("IROOM_GPU_TEST"), "Opt-in real GPU")
    def test_real_brush_and_publication(self):
        server = self.household()
        client = server.client
        source = Source.selected(client, client.state(), "study")
        job = Job(source, self.root, bundled_brush(), 100)
        job.run()
        self.assertEqual(job.info["mode"], "irgs3" if (sys.platform == "darwin" or use_cuda_surfel()) else "irgs2")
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

    def test_publish_tolerates_unrelated_room_sync_during_training(self):
        server = self.household()
        client = server.client
        source = Source.selected(client, client.state(), "study")
        job = Job(source, self.root, bundled_brush(), 100)
        # Simulate completed local IRGS v3 model without running GPU training
        import struct
        model_bytes = struct.pack("<4sIIIIIII", b"IRGS", 3, 1, 16, 1, 0, 0, 0) + bytes(128 + 768)
        job.model.write_bytes(model_bytes)
        digest = hashlib.sha256(model_bytes).hexdigest()
        job.event("complete", mode="irgs3", count=1, tex_res=16, sha256=digest)

        # Sync an unrelated second room (bumps home revision while 'study' frames/splat are untouched)
        other = sample("living", "客厅")
        client.sync([other], [], {})
        self.assertGreater(client.state()["revision"], source.baseline[0])

        job.publish()
        self.assertEqual(job.info["stage"], "published")
        updated = next(r for r in client.state()["rooms"] if r["id"] == "study")
        self.assertEqual(updated["splat"], job.info["media"])

    def test_rename_room_protocol_and_server(self):
        server = self.household()
        client = server.client
        st = client.state()
        events = []
        execute(
            {
                "action": "rename",
                "address": client.base[:-4],
                "code": server.code,
                "room": "study",
                "name": "茶几",
                "revision": st["revision"],
            },
            events.append,
        )
        self.assertEqual(events[0]["stage"], "renamed")
        self.assertEqual(events[0]["name"], "茶几")
        new_state = client.state()
        self.assertEqual(new_state["rooms"][0]["name"], "茶几")
        self.assertGreater(new_state["revision"], st["revision"])
        with self.assertRaises(ValueError):
            execute(
                {
                    "action": "rename",
                    "address": client.base[:-4],
                    "code": server.code,
                    "room": "study",
                    "name": "   ",
                    "revision": new_state["revision"],
                },
                events.append,
            )
