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
from tools.studio.core import Cancelled, Job, LocalServer, Source, persistent_pair_code, use_cuda_surfel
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
        (sys.platform == "darwin" or use_cuda_surfel())
        and (os.getenv("IROOM_RUN_GPU_TESTS") or os.getenv("IROOM_GPU_TEST")),
        "Opt-in Metal/CUDA GPU test",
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

            expected_engine = "metal_surfel" if sys.platform == "darwin" else "cuda_surfel"
            self.assertEqual(job.info["mode"], "irgs3")
            self.assertEqual(job.info["engine"], expected_engine)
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
        (sys.platform == "darwin" or use_cuda_surfel())
        and (os.getenv("IROOM_RUN_GPU_TESTS") or os.getenv("IROOM_GPU_TEST")),
        "Opt-in Metal/CUDA GPU test",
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
            expected_log = "metal_trainer.log" if sys.platform == "darwin" else "cuda_trainer.log"
            self.assertTrue((job.folder / expected_log).exists())
            self.assertEqual(job.info["stage"], "cancelled")
            self.assertFalse(job.model.exists())

    def test_sim3_umeyama_arbitrary_scale_and_outlier_trim(self):
        import numpy as np
        from tools.splat.metal_trainer import _fit_sim3_umeyama

        rng = np.random.default_rng(7)
        src = rng.uniform(-5.0, 5.0, size=(80, 3))
        angle = 0.65
        R_true = np.array([
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ])
        s_true = 0.1689  # Arbitrary COLMAP scale (<0.25 must be supported)
        t_true = np.array([1.25, -0.40, 2.10])
        dst = s_true * (src @ R_true.T) + t_true
        # Inject 45cm ARKit-like drift outliers on 15% of frames
        dst_noisy = dst.copy()
        dst_noisy[-12:] += np.array([0.35, -0.25, 0.15])

        R1, s1, t1 = _fit_sim3_umeyama(src, dst_noisy)
        errs = np.linalg.norm((s1 * (src @ R1.T) + t1) - dst_noisy, axis=1)
        keep = errs <= np.percentile(errs, 75)
        R2, s2, t2 = _fit_sim3_umeyama(src[keep], dst_noisy[keep])
        self.assertAlmostEqual(s2, s_true, places=5)
        self.assertLess(float(np.max(np.abs(R2 - R_true))), 1e-5)
        self.assertLess(float(np.linalg.norm(t2 - t_true)), 1e-5)

    def test_mdns_iroom_service_packet_and_question_matching(self):
        import struct
        from tools.studio.mdns import (
            SERVICE_TYPE,
            TYPE_PTR,
            build_response_packet,
            _encode_name,
            parse_questions,
        )

        pkt = build_response_packet("MyPC", "MyPC.local.", 8765, ["192.168.1.50"], ttl=120)
        _, flags, qd, an, ns, ar = struct.unpack("!HHHHHH", pkt[:12])
        self.assertEqual(flags, 0x8400)
        self.assertEqual(qd, 0)
        self.assertEqual(an, 4)  # PTR + SRV + TXT + A
        self.assertIn(b"_iroom", pkt)
        self.assertIn(b"MyPC", pkt)
        self.assertIn(struct.pack("!H", 8765), pkt)
        self.assertIn(bytes([192, 168, 1, 50]), pkt)

        # Build a standard PTR query for _iroom._tcp.local. and verify parser decodes it
        query = struct.pack("!HHHHHH", 0, 0, 1, 0, 0, 0) + _encode_name(SERVICE_TYPE) + struct.pack("!HH", TYPE_PTR, 1)
        qs = parse_questions(query)
        self.assertEqual(qs, [(SERVICE_TYPE, TYPE_PTR)])


if __name__ == "__main__":
    unittest.main()
