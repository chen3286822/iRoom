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

        def download(_, path):
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("transforms.json", '{"frames": []}')

        def brush(cmd, check):
            output = Path(cmd[cmd.index("--export-path") + 1])
            fixture(output, 3)
            (output / "test.ply").rename(output / "final.ply")

        def upload(path, ext):
            self.assertEqual(ext, "splat")
            self.assertEqual(len(path.read_bytes()), 160)
            return "new"

        client = Mock()
        client.download.side_effect = download
        client.upload.side_effect = upload
        client.state.return_value = {"revision": 2}
        room = {"id": "room", "name": "Kitchen", "frames": "capture"}
        with tempfile.TemporaryDirectory() as tmp, patch("tools.splat.worker.subprocess.run", brush):
            train_and_attach(client, Path("brush"), room, 15000, 0, format_mode="irgs2", keep_runs=Path(tmp))
            run = next(Path(tmp).iterdir())
            self.assertTrue((run / "dataset/transforms.json").is_file())
            self.assertTrue((run / "output/final.ply").is_file())
            client.attach_splat.assert_called_once_with("room", "new", 2)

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
