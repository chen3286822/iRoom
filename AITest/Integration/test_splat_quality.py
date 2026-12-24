import base64
import struct
import tempfile
import unittest
from pathlib import Path

from tools.splat.ply_to_splat import convert_ply_to_splat


def fixture(folder, degree, mode="irgs2"):
    names = "x y z scale_0 scale_1 scale_2 opacity rot_0 rot_1 rot_2 rot_3 f_dc_0 f_dc_1 f_dc_2".split()
    n = (degree + 1)**2 - 1
    names.extend(f"f_rest_{i}" for i in range(n*3))
    coeff = [0.] * (n*3)
    if n:
        coeff[1], coeff[n+1], coeff[2*n+1] = -1., 0., 1.
        coeff[n-1] = .125
    header = "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
    header += "".join(f"property float {name}\n" for name in names) + "end_header\n"
    values = [0, 0, -2, -2, -2, -2, 9, 1, 0, 0, 0, 0, 0, 0] + coeff
    ply, out = folder / "test.ply", folder / "test.splat"
    ply.write_bytes(header.encode() + struct.pack(f"<{len(values)}f", *values))
    convert_ply_to_splat(ply, out, format_mode=mode)
    return out.read_bytes()


class Quality(unittest.TestCase):
    def test_coefficients(self):
        with tempfile.TemporaryDirectory() as tmp:
            for degree in [1, 2, 3]:
                data = fixture(Path(tmp), degree)
                self.assertEqual(len(data), 160)
                self.assertEqual(struct.unpack_from("<4sII", data), (b"IRGS", 2, 1))
                sh = struct.unpack_from("<48e", data, 64)
                self.assertEqual(sh[6:9], (-1, 0, 1))
                self.assertEqual(sh[((degree+1)**2-1)*3], .125)
                self.assertFalse(any(sh[(degree+1)**2*3:]))
            with self.assertRaises(ValueError):
                fixture(Path(tmp), 0)
            self.assertEqual(len(fixture(Path(tmp), 0, "irgs")), 64)
            self.assertEqual(len(fixture(Path(tmp), 0, "splat")), 32)

    def test_worker_retains_dataset_and_uploads_v2(self):
        from unittest.mock import Mock, patch
        import zipfile
        from tools.splat.worker import train_and_attach

        import hashlib
        uploaded = []
        def download(media, path):
            if media == "new":
                path.write_bytes(uploaded[0])
                return hashlib.sha256(uploaded[0]).hexdigest()
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("transforms.json", '{"frames": []}')

        def brush(cmd, check):
            output = Path(cmd[cmd.index("--export-path") + 1])
            fixture(output, 3)
            (output / "test.ply").rename(output / "final.ply")

        def upload(path, ext):
            self.assertEqual(ext, "splat")
            self.assertEqual(len(path.read_bytes()), 160)
            uploaded.append(path.read_bytes())
            return "new"

        client = Mock()
        client.download.side_effect = download
        client.upload.side_effect = upload
        room = {"id": "room", "name": "Kitchen", "frames": "capture"}
        client.state.return_value = {"revision": 2, "rooms": [room]}
        with tempfile.TemporaryDirectory() as tmp, patch("tools.splat.worker.subprocess.run", brush):
            train_and_attach(client, Path("brush"), room, 15000, 0, format_mode="irgs2", keep_runs=Path(tmp))
            run = next(Path(tmp).iterdir())
            self.assertTrue((run / "dataset/transforms.json").is_file())
            self.assertTrue((run / "output/final.ply").is_file())
            client.attach_splat.assert_called_once_with("room", "new", 2)

    def test_publish_refuses_stale_or_corrupt_results(self):
        from unittest.mock import Mock
        from tools.splat.worker import upload_ply_and_attach, validate_model
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fixture(folder, 3)
            path = folder / "test.splat"
            digest = validate_model(path, 1, "irgs2")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                validate_model(path, 1, "irgs2")
            room = {"id": "a", "frames": "zip", "splat": "old"}
            state = {"revision": 1, "rooms": [room]}
            changed = dict(state, revision=2)
            for before, after, result in [
                (changed, state, digest),
                (dict(state, rooms=[dict(room, frames="other")]), state, digest),
                (state, changed, digest),
                (state, dict(state, rooms=[dict(room, splat="other")]), digest),
                (state, state, "corrupt"),
            ]:
                client = Mock()
                client.state.side_effect = [before, after]
                client.download.return_value = result
                with self.assertRaises(ValueError):
                    upload_ply_and_attach(client, "a", folder / "test.ply", 0,
                                          "irgs2", (1, "zip", "old"))
                client.attach_splat.assert_not_called()
                if before != state:
                    client.upload.assert_not_called()

    def test_download_checks_size_and_digest_before_replace(self):
        import hashlib
        import io
        from unittest.mock import patch
        from tools.splat.worker import Client
        digest = hashlib.sha256(b"abc").hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "capture.zip"
            dest.write_bytes(b"old")
            for body in [b"ab", b"xyz", b"abc"]:
                response = io.BytesIO(body)
                response.status = 200
                response.headers = {"Content-Length": "3", "X-Content-SHA256": digest}
                with patch("urllib.request.urlopen", return_value=response):
                    client = Client("http://localhost", "test")
                    if body == b"abc":
                        self.assertEqual(client.download("id", dest), digest)
                        self.assertEqual(dest.read_bytes(), body)
                    else:
                        with self.assertRaises(ValueError):
                            client.download("id", dest)
                        self.assertEqual(dest.read_bytes(), b"old")
                    self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_publish_round_trip_with_private_server(self):
        from AITest.Integration.test_workflow import running, sample
        from server.__main__ import create_server
        from tools.splat.worker import Client, target, upload_ply_and_attach

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            expected = fixture(folder, 3)
            server = create_server(("127.0.0.1", 0), folder / "data", "testOnly")
            server.store.update("rooms", dict(revision=0, rooms=[sample()]))
            with running(server) as url:
                client = Client(url, "testOnly")
                baseline = target(client.state(), "study")
                upload_ply_and_attach(client, "study", folder / "test.ply", 0, "irgs2", baseline)
                revision, _, media = target(client.state(), "study")
                self.assertEqual(revision, baseline[0] + 1)
                client.download(media, folder / "received.splat")
                self.assertEqual((folder / "received.splat").read_bytes(), expected)

    def test_webgl(self):
        try:
            from playwright.sync_api import sync_playwright
        except ModuleNotFoundError:
            self.skipTest("Optional Playwright")
        import os
        with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
            exe = os.getenv("IROOM_BROWSER", pw.chromium.executable_path)
            if not Path(exe).exists():
                self.skipTest("Set IROOM_BROWSER to Chromium")
            browser = pw.chromium.launch(executable_path=exe, args=["--enable-unsafe-swiftshader"])
            page = browser.new_page()
            js = (Path(__file__).resolve().parents[2] / "web/splat.js").read_text(encoding="utf8")
            page.add_script_tag(content=js.replace("export function", "function"))
            for mode in ["irgs", "irgs2", "splat"]:
                payload = base64.b64encode(fixture(Path(tmp), 3, mode)).decode()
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
                if mode == "irgs2":
                    self.assertGreater(pixel[0] - pixel[2], 190)
                else:
                    self.assertEqual(pixel[0], pixel[2])
            browser.close()
