"""M6 product integration tests: IRGS v3 server/worker/WebGL + Studio end-to-end Metal pipeline."""

import base64
import hashlib
import os
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError

from AITest.Integration.studio_sample import sample_zip
from AITest.Integration.test_splat_quality import fixture
from AITest.Integration.test_workflow import sample
from tools.splat.ply_to_splat import pack_irgs_v3, validate_irgs_v3
from tools.splat.worker import publish_model, target, validate_model
from tools.studio.core import Cancelled, Job, LocalServer, Source, persistent_pair_code
from tools.studio.protocol import execute
from tools.studio.scan import pack


def make_irgs_v3_sample(folder: Path, tex_res: int = 16, has_sh3: bool = True) -> tuple[Path, dict]:
    fixture(folder, 3, mode="irgs2")
    ply = folder / "test.ply"
    itex = None
    if tex_res > 0:
        itex = folder / "test.itex"
        tex_bytes = bytes([12] * (tex_res * tex_res * 3))
        itex.write_bytes(struct.pack("<4sIII", b"IRGT", 1, 1, tex_res) + tex_bytes)
    out = folder / f"sample_v3_t{tex_res}_{'sh3' if has_sh3 else 'sh0'}.splat"
    info = pack_irgs_v3(ply, out, itex_path=itex, has_sh3=has_sh3)
    return out, info


class M6IntegrationTests(unittest.TestCase):
    def test_server_and_worker_irgs_v3_roundtrip_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = LocalServer(root / "home", port=0)
            self.addCleanup(server.close)
            server.http.store.update("rooms", {"revision": 0, "rooms": [sample()]})
            client = server.client

            for has_sh3, tex_res in [(True, 16), (False, 16), (True, 0)]:
                splat_path, info = make_irgs_v3_sample(root, tex_res=tex_res, has_sh3=has_sh3)
                digest = validate_model(splat_path, info["count"], "irgs3")
                self.assertEqual(digest, info["sha256"])

                baseline = target(client.state(), "study")
                media_id = publish_model(client, "study", baseline, splat_path, digest)
                dl = root / f"dl_{media_id}.splat"
                self.assertEqual(client.download(media_id, dl), digest)
                self.assertEqual(dl.read_bytes(), splat_path.read_bytes())

            # Negative cases: bad flags, bad tex_res, truncated length must be rejected by server
            good_path, _ = make_irgs_v3_sample(root, tex_res=16, has_sh3=True)
            good = bytearray(good_path.read_bytes())

            bad_flags = bytearray(good)
            bad_flags[16:20] = struct.pack("<I", 2)
            bad_tex = bytearray(good)
            bad_tex[12:16] = struct.pack("<I", 12)
            truncated = bytearray(good[:-32])

            for idx, payload in enumerate([bad_flags, bad_tex, truncated]):
                bad_file = root / f"bad_{idx}.splat"
                bad_file.write_bytes(payload)
                with self.assertRaises(HTTPError) as ctx:
                    client.upload(bad_file, "splat")
                self.assertEqual(ctx.exception.code, 400)

    def test_persistent_pair_code_and_publish_local_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            c1 = persistent_pair_code(home)
            self.assertEqual(len(c1), 6)
            self.assertTrue(c1.isdigit())
            self.assertEqual(persistent_pair_code(home), c1)
            c2 = persistent_pair_code(home, reset=True)
            self.assertEqual(len(c2), 6)

            # Simulate an already-completed local-file run (room="", server=None)
            run_dir = root / "runs/20261225-local"
            run_dir.mkdir(parents=True)
            splat_path, info = make_irgs_v3_sample(root, tex_res=16, has_sh3=True)
            (run_dir / "room.splat").write_bytes(splat_path.read_bytes())
            import json
            (run_dir / "job.json").write_text(json.dumps({
                "stage": "complete",
                "room": "",
                "server": None,
                "name": "厨房.iroomscan",
                "mode": "irgs3",
                "count": info["count"],
                "sha256": info["sha256"],
            }), encoding="utf8")

            server = LocalServer(home, port=0, code=c1)
            self.addCleanup(server.close)
            server.http.store.update("rooms", {"revision": 0, "rooms": [sample()]})
            rev = server.client.state()["revision"]
            events = []
            execute({
                "action": "publish-local",
                "address": f"http://127.0.0.1:{server.http.server_port}",
                "code": c1,
                "room": "study",
                "revision": rev,
                "folder": str(run_dir),
                "confirm": True,
                "replace": False,
            }, events.append)
            self.assertEqual(events[-1]["stage"], "published")
            media = server.client.state()["rooms"][0]["splat"]
            self.assertEqual(server.client.download(media, root / "got.splat"), info["sha256"])
            self.assertEqual((run_dir / "room.splat").read_bytes(), splat_path.read_bytes())

    def test_webgl_renders_irgs_v3(self):
        try:
            from playwright.sync_api import sync_playwright
        except ModuleNotFoundError:
            self.skipTest("Optional Playwright")
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            exe = os.getenv("IROOM_BROWSER", pw.chromium.executable_path)
            if not Path(exe).exists():
                self.skipTest("Set IROOM_BROWSER to Chromium")
            browser = pw.chromium.launch(executable_path=exe, args=["--enable-unsafe-swiftshader"])
            page = browser.new_page()
            js = (Path(__file__).resolve().parents[2] / "web/splat.js").read_text(encoding="utf8")
            page.add_script_tag(content=js.replace("export function", "function"))
            for has_sh3 in (True, False):
                splat_path, _ = make_irgs_v3_sample(Path(tmp), tex_res=16, has_sh3=has_sh3)
                payload = base64.b64encode(splat_path.read_bytes()).decode()
                pixel = page.evaluate("""async data => {
                  const canvas = document.createElement('canvas');
                  const r = createSplatRenderer(canvas, async () => 'data:application/octet-stream;base64,' + data);
                  const draw = () => r.render('id', 128, 128, 1, {x:0,y:0,z:0,yaw:0,pitch:0});
                  for (let i=0; i<50 && !draw(); i++) await new Promise(ok => setTimeout(ok,10));
                  const gl = canvas.getContext('webgl2'), p = new Uint8Array(4);
                  gl.readPixels(64,64,1,1,gl.RGBA,gl.UNSIGNED_BYTE,p);
                  r.dispose();
                  return [...p, gl.getError()];
                }""", payload)
                self.assertEqual(pixel[4], 0)
                self.assertGreater(pixel[1], 100)
            browser.close()

    @unittest.skipUnless(
        sys.platform == "darwin" and (os.getenv("IROOM_RUN_GPU_TESTS") or os.getenv("IROOM_GPU_TEST")),
        "Opt-in macOS Metal GPU test",
    )
    def test_m6_studio_offline_train_reopen_publish_irgs3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "frames.zip"
            sample_zip(archive)
            server = LocalServer(root / "home", port=0)
            self.addCleanup(server.close)
            room = sample()
            room["frames"] = server.client.upload(archive, "zip")
            server.http.store.update("rooms", {"revision": 0, "rooms": [room]})
            client = server.client

            events = []
            source = Source.selected(client, client.state(), "study")
            job = Job(source, root / "runs", steps=100, notify=events.append)
            job.run()

            self.assertEqual(job.info["mode"], "irgs3")
            self.assertEqual(job.info["engine"], "metal_surfel")
            self.assertEqual(job.info["tex_res"], 16)
            self.assertGreater(job.info["count"], 0)
            self.assertNotIn(server.code, (job.folder / "job.json").read_text(encoding="utf8"))
            self.assertTrue(any(e.get("stage") == "train" and e.get("iteration") for e in events))

            info = validate_irgs_v3(job.model)
            self.assertEqual(info["sha256"], job.info["sha256"])

            reopened = Job.reopen(job.folder, source)
            reopened.publish()
            media = client.state()["rooms"][0]["splat"]
            self.assertEqual(
                client.download(media, root / "received.splat"),
                hashlib.sha256(job.model.read_bytes()).hexdigest(),
            )
            with self.assertRaises(ValueError):
                Job.reopen(job.folder, source)

    @unittest.skipUnless(
        sys.platform == "darwin" and (os.getenv("IROOM_RUN_GPU_TESTS") or os.getenv("IROOM_GPU_TEST")),
        "Opt-in macOS Metal GPU test",
    )
    def test_m6_studio_cancel_mid_metal_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "frames.zip"
            sample_zip(archive)
            scan = root / "demo.iroomscan"
            pack(archive, scan)

            armed = False

            def notify(event):
                nonlocal armed
                if event.get("stage") == "train" and not armed:
                    armed = True
                    timer = threading.Timer(0.6, job.stop.set)
                    timer.start()
                    self.addCleanup(timer.cancel)

            job = Job(Source(archive=scan), root / "runs", steps=3000, notify=notify)
            with self.assertRaises(Cancelled):
                job.run()
            self.assertTrue((job.folder / "metal_trainer.log").exists())
            self.assertEqual(job.info["stage"], "cancelled")
            self.assertFalse(job.model.exists())


if __name__ == "__main__":
    unittest.main()
