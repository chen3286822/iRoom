"""Compare exported IRGS2 via the iRoom Metal shader at untouched development poses."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.splat.ply_to_splat import convert_ply_to_splat

ROOT = Path(__file__).resolve().parents[2]


def build_renderer(tmp):
    src = (ROOT/"iOS/iRoom/SplatView.swift").read_text()
    uniforms = src[src.index("struct SplatUniforms"):].split("\n}", 1)[0] + "\n}\n"
    (tmp/"shader.metal").write_text(src.split('let src = """', 1)[1].split('"""', 1)[0])
    harness = (ROOT/"AITest/Integration/SplatMetal.swift").read_text().split("for (version,", 1)[0]
    harness = harness.replace("width: 128, height: 128", "width: 640, height: 480")
    (tmp/"main.swift").write_text(uniforms + harness + Path(__file__).with_name("RenderViews.swift").read_text())
    subprocess.run(["xcrun", "swiftc", "main.swift", "-o", "render"], cwd=tmp, check=True)


def score(a, b):
    # Non-overlapping 8x8 blocks, sRGB channels weighted equally, population moments.
    def blocks(x):
        h, w, c = x.shape
        return x.astype(float).reshape(h//8, 8, w//8, 8, c)
    x, y = blocks(a), blocks(b)
    mse = np.mean((x-y)**2)
    m, n = x.mean((1, 3)), y.mean((1, 3))
    cov = (x*y).mean((1, 3))-m*n
    l = (2*m*n+2.55**2)/(m*m+n*n+2.55**2)
    s = (2*cov+7.65**2)/(x.var((1, 3))+y.var((1, 3))+7.65**2)
    return dict(psnr_db=float(10*np.log10(255**2/mse)) if mse else None, ssim=float(np.mean(l*s)))


def evaluate(case, arm, seed, tmp, *, frozen=None):
    plan = json.loads((case/"split.json" if frozen is None else case/f"{arm}.json").read_text())
    source = case/arm
    if hashlib.sha256((source/"points3d.ply").read_bytes()).hexdigest() != plan["cloud_sha256"]:
        raise ValueError("Training cloud changed")
    ref = (frozen or case)/"reference"
    frames = json.loads((ref/"transforms.json").read_text())["frames"]
    dest = case/f"{arm}{seed}"
    model = dest/"model_300.ply"
    splat = tmp/"model.splat"
    convert_ply_to_splat(model, splat, format_mode="irgs2")
    xyz = np.frombuffer(splat.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
    for i, f in enumerate(frames):
        w, h = f["w"], f["h"]
        if (w, h) != (640, 480) or len(frames) != 3:
            raise ValueError("Only the three fixed 640x480 development views are supported")
        v = np.linalg.inv(f["transform_matrix"])
        p = [[2*f["fl_x"]/w, 0, 1-2*f["cx"]/w, 0], [0, 2*f["fl_y"]/h, 2*f["cy"]/h-1, 0],
             [0, 0, -1.001, -.02], [0, 0, -1, 0]]
        order = np.argsort(xyz @ v[2, :3]).astype("<u4")
        Path(str(splat)+str(i)).write_bytes(np.array([v.T, np.transpose(p)], "<f4").tobytes()+order.tobytes())
    subprocess.run([tmp/"render", tmp/"shader.metal", splat], check=True)
    results = []
    for i, f in enumerate(frames):
        pixels = np.fromfile(str(splat)+str(i)+".bgra", dtype=np.uint8).reshape(480, 640, 4)
        rgb = pixels[:, :, 2::-1]
        if not np.any(rgb):
            raise ValueError("Empty Metal render")
        with Image.open(ref/f["file_path"]) as photo:
            actual = np.asarray(photo.convert("RGB"))
        Image.fromarray(rgb).save(dest/f"view{i}.png")
        x, y, right, bottom = plan["crop"]
        alpha = pixels[:, :, 3]
        holes = alpha < 25.5
        Image.fromarray(alpha).save(dest/f"alpha{i}.png")
        results.append(dict(hole_fraction=float(holes.mean()), black_fraction=float((rgb.max(2)<3).mean()),
                            frame=plan["evaluation"][i], full=score(actual, rgb),
                            crop=score(actual[y:bottom, x:right], rgb[y:bottom, x:right])))
    row = dict(arm=arm, seed=seed, splats=len(xyz), bytes=splat.stat().st_size, views=results)
    (dest/"scores.json").write_text(json.dumps(row, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.directory.resolve()) as path:
        tmp = Path(path)
        build_renderer(tmp)
        for split in sorted(args.directory.glob("*/split.json")):
            for seed in json.loads(split.read_text())["seeds"]:
                for arm in ("raw", "ba"):
                    dest = split.parent/f"{arm}{seed}"
                    if (dest/"model_300.ply").exists() and not (dest/"scores.json").exists():
                        evaluate(split.parent, arm, seed, tmp)
                        print(dest.name, split.parent.name, flush=True)
