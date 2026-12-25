"""Private, per-scan E00/E02 development split. No app defaults are modified."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.splat.prepare_from_zip import convert_zip
from tools.studio.scan import unpack


def split(frames):
    if len(frames) < 9:
        raise ValueError("Need three reference views, two guard frames and four training views")
    middle = len(frames) // 2
    evaluation = [middle-1, middle, middle+1]
    poses = np.array([f["transform_matrix"] for f in frames])
    exclude = set(range(middle-2, middle+3))
    for view in poses[evaluation]:
        distance = np.linalg.norm(poses[:, :3, 3]-view[:3, 3], axis=1)
        cosine = ((poses[:, :3, :3]*view[:3, :3]).sum((1, 2))-1)/2
        exclude.update(np.flatnonzero((distance < .03) & (cosine > np.cos(np.radians(3)))).tolist())
    pool = [i for i in range(len(frames)) if i not in exclude]
    train = sorted(sorted(pool, key=lambda i: abs(i-middle))[:32])
    if len(train) < 4:
        raise ValueError("Too few distinct training views")
    return dict(train=train, evaluation=evaluation, excluded=sorted(exclude-set(evaluation)),
                unused=sorted(set(pool)-set(train)))


def cloud(folder, row):
    w, h = row["depthWidth"], row["depthHeight"]
    raw = (folder / "depth" / (row["photo"]+".bin")).read_bytes()
    z = np.frombuffer(raw, "<f4", w*h).reshape(h, w)
    conf = np.frombuffer(raw, "u1", w*h, 4*w*h).reshape(h, w)
    y, x = np.where((conf == 2) & (z >= .25) & (z <= 6.5))
    u, v = (x+.5)*row["width"]/w, (y+.5)*row["height"]/h
    k = row["intrinsics"]
    rays = np.column_stack(((u-k[6])/k[0], (k[7]-v)/k[4], -np.ones(len(x))))
    pose = np.array(row["pose"]).reshape(4, 4).T
    xyz = (rays*z[y, x, None]) @ pose[:3, :3].T + pose[:3, 3]
    with Image.open(folder / "images" / (row["photo"]+".jpg")) as im:
        rgb = np.asarray(im.convert("RGB"))[v.astype(int), u.astype(int)]
    return np.column_stack((xyz, rgb))


def write_cloud(path, points):
    if not len(points):
        raise ValueError("No reliable training depth")
    index = np.random.default_rng(42).choice(len(points), min(30000, len(points)), replace=False)
    rows = np.empty(len(index), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    rows["xyz"], rows["rgb"] = points[index, :3], points[index, 3:]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(rows)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    path.write_bytes(header.encode()+rows.tobytes())


def prepare(source, out):
    out.mkdir(mode=0o700, parents=True)
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        archive = Path(tmp)/"source.zip"
        root = Path(tmp)/"raw"
        unpack(source, archive)
        data = json.loads(convert_zip(archive, root).read_bytes())
        rows = json.loads((root/"capture.json").read_bytes())["frames"]
        frames = data["frames"]
        plan = split(frames)
        plan.update(sha256=digest, role="development", frames=len(frames), crop=[160,120,480,360],
                    seeds=[42,43,44], steps=300, width=640, height=480)
        for group, name, width in [("train", "raw", 960), ("evaluation", "reference", 640)]:
            folder = out/name
            (folder/"images").mkdir(parents=True)
            selected = []
            for i in plan[group]:
                f = frames[i].copy()
                if f["w"]*3 != f["h"]*4:
                    raise ValueError("This experiment fixes a 4:3 sensor aspect ratio")
                with Image.open(root/f["file_path"]) as im:
                    im = im.convert("RGB").resize((width, width*3//4), Image.Resampling.LANCZOS)
                f["file_path"] = str(Path(f["file_path"]).with_suffix(".png"))
                im.save(folder/f["file_path"], compress_level=1)
                for key in ("fl_x", "fl_y", "cx", "cy"):
                    f[key] *= width/f["w"]
                f.update(w=width, h=width*3//4)
                selected.append(f)
            meta = dict(camera_model="OPENCV", k1=0, k2=0, p1=0, p2=0, frames=selected)
            for key in ("w", "h", "fl_x", "fl_y", "cx", "cy"):
                meta[key] = selected[0][key]
            if group == "train":
                ply = folder/"points3d.ply"
                write_cloud(ply, np.concatenate([cloud(root, rows[i]) for i in plan[group]]))
                meta["ply_file_path"] = ply.name
                plan["cloud_sha256"] = hashlib.sha256(ply.read_bytes()).hexdigest()
            (folder/"transforms.json").write_text(json.dumps(meta, indent=2))
        (out/"split.json").write_text(json.dumps(plan, indent=2))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    for number, source in enumerate(args.sources, 1):
        plan = prepare(source, args.directory/f"{number:02}")
        print(number, len(plan["train"]), plan["evaluation"], len(plan["excluded"]), flush=True)
