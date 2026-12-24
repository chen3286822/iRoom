import json
import random
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw


def living_room(rng):
    """Small synthetic cutaway. No personal capture data is shipped."""
    points = []

    def block(x, y, z, w, h, d, color):
        for axis in range(3):
            axes = [i for i in range(3) if i != axis]
            extent = (w, h, d)
            for side in (0, 1):
                for _ in range(int(920 * extent[axes[0]] * extent[axes[1]])):
                    t = [rng.random() for _ in range(3)]
                    t[axis] = side
                    shade = (0.82, 1, 0.94)[axis] * rng.uniform(0.93, 1.02)
                    points.append(
                        (x + w * t[0], y + h * t[1], z + d * t[2], tuple(int(c * shade) for c in color))
                    )

    wood, cream = (210, 169, 122), (240, 231, 202)
    teal = (57, 162, 148)
    block(-1.8, -1, -5, 3.6, 0.12, 3.1, wood)
    block(-1.8, -0.88, -5, 3.6, 2.5, 0.09, (210, 227, 219))
    block(-1.8, -0.88, -4.91, 0.1, 2.5, 3, (167, 206, 202))
    block(-1.65, -0.48, -4.15, 0.04, 1.64, 1.54, cream)
    for i in (0, 1):
        block(-1.6, -0.42, -4.09 + i * 0.71, 0.04, 1.52, 0.65, (125, 194, 214))
    block(-0.75, 0.45, -4.91, 1.5, 0.9, 0.08, wood)
    block(-0.67, 0.53, -4.82, 1.34, 0.74, 0.03, cream)
    block(-0.57, 0.62, -4.78, 0.53, 0.45, 0.03, (222, 132, 72))
    block(0.07, 0.62, -4.78, 0.5, 0.31, 0.03, teal)
    block(-1.22, -0.88, -4.69, 2.44, 0.43, 0.92, teal)
    block(-1.22, -0.46, -4.69, 2.44, 0.63, 0.22, teal)
    for x in (-1.22, 1.02):
        block(x, -0.46, -4.46, 0.2, 0.33, 0.69, teal)
    for x in (-0.78, 0.5):
        block(x, -0.43, -4.44, 0.34, 0.34, 0.15, (244, 162, 81))
    block(-0.95, -0.88, -3.64, 1.9, 0.04, 1.44, cream)
    for x in (-0.51, 0.46):
        for z in (-3.28, -2.78):
            block(x, -0.84, z, 0.06, 0.42, 0.06, (98, 70, 53))
    block(-0.63, -0.42, -3.38, 1.26, 0.08, 0.76, wood)
    block(-0.38, -0.34, -3.17, 0.32, 0.06, 0.24, teal)
    return sorted(points, key=lambda p: p[2])


def sample_zip(dest, room=False):
    import io

    frames = []
    images = []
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
    if room:
        points = living_room(rng)
    with zipfile.ZipFile(dest, "w") as z:
        for i in range(12):
            t = (i - 5.5) * 0.06
            im = Image.new("RGB", (320, 240), (24, 36, 45))
            draw = ImageDraw.Draw(im)
            for x, y, depth, c in points:
                u = 160 - 240 * (x - t) / depth
                v = 120 + 240 * y / depth
                radius = 2 if room else 3
                draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=c)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=98 if room else 75, subsampling=0 if room else 2)
            images.append(buf.getvalue())
            frames.append(dict(photo=f"frame_{i:04}", timestamp=i/5, exposure=0.01, bias=0,
                               imu={"gyro": [], "accel": []}, sharpness=60, width=320, height=240, depthWidth=32, depthHeight=24,
                               depthSource="sceneDepth", intrinsics=[240, 0, 0, 0, 240, 0, 160, 120, 1],
                               pose=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, t, 0, 0, 1]))
        import struct

        z.writestr("capture.json", json.dumps({"version": 2, "motion": {"gyro": 0, "accel": 0}, "frames": frames}))
        for i, image in enumerate(images):
            z.writestr(f"images/frame_{i:04}.jpg", image)
            # Synthetic smoke test only. No measured depth for these rendered views.
            z.writestr(f"depth/frame_{i:04}.bin", struct.pack("<f", 0) * 768 + bytes(768))
        header = (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        z.writestr(
            "points3d.ply",
            header.encode() + b"".join(struct.pack("<fffBBB", x, y, d, *c) for x, y, d, c in points),
        )


if __name__ == "__main__":
    sample_zip(Path(sys.argv[1]), room="--room" in sys.argv)
