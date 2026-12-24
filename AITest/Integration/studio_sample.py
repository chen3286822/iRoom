import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def sample_zip(dest):
    import io

    frames = []
    rng = random.Random(42)
    points = [
        (
            rng.uniform(-1.45, 1.45),
            rng.uniform(-1, 1),
            rng.uniform(-3.8, -2.6),
            tuple(rng.randrange(45, 255) for _ in range(3)),
        )
        for _ in range(1600)
    ]
    with zipfile.ZipFile(dest, "w") as z:
        for i in range(12):
            t = (i - 5.5) * 0.06
            im = Image.new("RGB", (320, 240), (24, 36, 45))
            draw = ImageDraw.Draw(im)
            for x, y, depth, c in points:
                u = 160 - 240 * (x - t) / depth
                v = 120 + 240 * y / depth
                draw.ellipse((u - 3, v - 3, u + 3, v + 3), fill=c)
            buf = io.BytesIO()
            im.save(buf, "JPEG")
            name = f"images/frame_{i:04}.jpg"
            z.writestr(name, buf.getvalue())
            frames.append(
                {
                    "file_path": name,
                    "transform_matrix": [[1, 0, 0, t], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                }
            )
        import struct

        header = (
            "ply\nformat binary_little_endian 1.0\nelement vertex 1600\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        z.writestr(
            "points3d.ply",
            header.encode() + b"".join(struct.pack("<fffBBB", x, y, d, *c) for x, y, d, c in points),
        )
        z.writestr(
            "transforms.json",
            json.dumps(
                {
                    "ply_file_path": "points3d.ply",
                    "camera_model": "OPENCV",
                    "w": 320,
                    "h": 240,
                    "fl_x": 240,
                    "fl_y": 240,
                    "cx": 160,
                    "cy": 120,
                    "frames": frames,
                }
            ),
        )


if __name__ == "__main__":
    sample_zip(Path(sys.argv[1]))
