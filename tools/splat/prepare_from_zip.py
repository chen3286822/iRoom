"""Convert an iRoom `frames.zip` archive into a Nerfstudio / Brush 3DGS dataset.

ARKit camera coordinates already match the OpenGL / Nerfstudio convention
(+X right, +Y up, -Z forward). ARKit stores simd_float4x4 in column-major
order, so we transpose to standard row-major 4x4 for `transforms.json`.

Usage:
    python3 -m tools.splat.prepare_from_zip path/to/frames.zip path/to/output_dir
"""

import json
import math
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image


def col_major_to_row_major_4x4(m):
    if len(m) != 16:
        raise ValueError("Expected 16 floats for 4x4 pose matrix")
    return [
        [m[0], m[4], m[8], m[12]],
        [m[1], m[5], m[9], m[13]],
        [m[2], m[6], m[10], m[14]],
        [m[3], m[7], m[11], m[15]],
    ]


MAX_EXPANDED = 2 * 1024**3
MAX_IMAGE = 48 * 1024**2
IMAGE_NAME = re.compile(r"(?:images/)?[A-Za-z0-9_-]{1,120}\.(?:jpg|jpeg|png)", re.I)


def _members(zf):
    seen, size = set(), 0
    if len(zf.infolist()) > 1004:
        raise ValueError("Too many capture entries")
    for info in zf.infolist():
        name = info.filename
        kind = stat.S_IFMT(info.external_attr >> 16)
        if (info.orig_filename != name or name.casefold() in seen or info.flag_bits & 1
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or kind not in (0, stat.S_IFDIR if info.is_dir() else stat.S_IFREG)):
            raise ValueError("Duplicate or unsupported archive entry")
        seen.add(name.casefold())
        if name == "images/":
            continue
        if name in ("transforms.json", "frames.json"):
            limit = 8 * 1024**2
        elif name == "points3d.ply":
            limit = 256 * 1024**2
        elif IMAGE_NAME.fullmatch(name) and not re.fullmatch(
                r"(?:images/)?(?:con|prn|aux|nul|com\d|lpt\d)\..*", name, re.I):
            limit = MAX_IMAGE
        else:
            raise ValueError("Unexpected capture path")
        size += info.file_size
        if not 0 < info.file_size <= limit or size > MAX_EXPANDED:
            raise ValueError("Invalid capture size")
    return set(zf.namelist())


def _validate(data, folder):
    frames = data.get("frames")
    if not isinstance(frames, list) or not 1 <= len(frames) <= 1000:
        raise ValueError("Invalid frame count")
    if "ply_file_path" in data and (data["ply_file_path"] != "points3d.ply"
                                    or not (folder / "points3d.ply").is_file()):
        raise ValueError("Invalid initial point cloud reference")
    seen = set()
    for frame in frames:
        name = frame["file_path"]
        if not IMAGE_NAME.fullmatch(name) or name in seen or not (folder / name).is_file():
            raise ValueError("Missing, invalid or repeated image reference")
        seen.add(name)
        matrix = frame["transform_matrix"]
        if (not isinstance(matrix, list) or len(matrix) != 4
                or any(not isinstance(row, list) or len(row) != 4 for row in matrix)):
            raise ValueError("Invalid camera matrix")
        w, h, fx, fy, cx, cy = [frame.get(k, data.get(k)) for k in ("w","h","fl_x","fl_y","cx","cy")]
        values = [w, h, fx, fy, cx, cy] + [x for row in matrix for x in row]
        if (any(type(x) not in (int, float) or not math.isfinite(x) for x in values)
                or not (0 < w <= 8192 and 0 < h <= 8192 and w*h <= 32000000 and fx > 0 and fy > 0)):
            raise ValueError("Invalid camera parameters")
        with Image.open(folder / name, formats=["JPEG", "PNG"]) as im:
            if im.size != (w, h):
                raise ValueError("Image size differs from calibration")
            im.load()
    # Never pass external references such as mask paths to Brush.
    keys = {"camera_model", "w", "h", "fl_x", "fl_y", "cx", "cy", "k1", "k2", "k3", "k4", "p1", "p2"}
    safe = {k: v for k, v in data.items() if k in keys | {"ply_file_path"}}
    safe["frames"] = [{k: v for k, v in f.items() if k in keys | {"file_path", "transform_matrix"}}
                      for f in frames]
    return safe


def check_training_input(data):
    frames = data["frames"]
    if "ply_file_path" not in data:
        centers = [tuple(f["transform_matrix"][i][3] for i in range(3)) for f in frames]
        if any(max(axis) == min(axis) for axis in zip(*centers)):
            raise ValueError("无初始点云且相机范围退化，请补充不同高度、深度和横向位置的照片")


def convert_zip(zip_path: Path, out_dir: Path) -> Path:
    if zip_path.stat().st_size > 1024**3:
        raise ValueError("Archive exceeds 1 GiB")
    if out_dir.is_symlink() or out_dir.exists():
        raise FileExistsError("Choose a new dataset directory")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as tmp:
        folder = Path(tmp) / "dataset"
        folder.mkdir()
        path = _extract(zip_path, folder)
        data = _validate(json.loads(path.read_text(encoding="utf-8")), folder)
        path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        folder.rename(out_dir)
    return out_dir / "transforms.json"


def _extract(zip_path, out_dir):
    with zipfile.ZipFile(zip_path) as zf:
        names = _members(zf)
        if "transforms.json" in names:
            for member in names - {"images/"}:
                dest = out_dir / member
                dest.parent.mkdir(exist_ok=True)
                with zf.open(member) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024**2)
            return out_dir / "transforms.json"

        images_dir = out_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        manifest = json.loads(zf.read("frames.json").decode("utf-8"))
        rows = manifest.get("frames") or []
        if not rows:
            raise ValueError("No frames found in frames.json")

        # Use the first frame for shared camera intrinsics.
        first = rows[0]
        intr = first["intrinsics"]
        w = int(round(first["width"]))
        h = int(round(first["height"]))
        fl_x = float(intr[0])
        fl_y = float(intr[4])
        cx = float(intr[6])
        cy = float(intr[7])

        frames = []
        for idx, row in enumerate(rows):
            photo_id = row["photo"]
            src_name = f"{photo_id}.jpg"
            if src_name not in names:
                raise ValueError("Missing legacy frame")
            dst_name = f"frame_{idx:04d}.jpg"
            (images_dir / dst_name).write_bytes(zf.read(src_name))
            frames.append({
                "file_path": f"images/{dst_name}",
                "transform_matrix": col_major_to_row_major_4x4(row["pose"]),
                "fl_x": float(row["intrinsics"][0]),
                "fl_y": float(row["intrinsics"][4]),
                "cx": float(row["intrinsics"][6]),
                "cy": float(row["intrinsics"][7]),
                "w": int(round(row["width"])),
                "h": int(round(row["height"])),
            })

    if not frames:
        raise ValueError("No image files extracted from archive")

    # Note: Brush / Nerfstudio expects ARKit Z-up/Y-up transforms; keep ARKit world
    # directly so the resulting .ply aligns 1:1 with RoomPlan coordinates!
    transforms = {
        "camera_model": "OPENCV",
        "fl_x": fl_x,
        "fl_y": fl_y,
        "cx": cx,
        "cy": cy,
        "w": w,
        "h": h,
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": frames,
    }
    out_json = out_dir / "transforms.json"
    out_json.write_text(json.dumps(transforms, indent=2), encoding="utf-8")
    return out_json


def main():
    if len(sys.argv) != 3:
        print("Usage: python3 -m tools.splat.prepare_from_zip <frames.zip> <output_dir>", file=sys.stderr)
        sys.exit(2)
    zip_path = Path(sys.argv[1]).expanduser().resolve()
    out_dir = Path(sys.argv[2]).expanduser().resolve()
    out_json = convert_zip(zip_path, out_dir)
    data = json.loads(out_json.read_text(encoding="utf-8"))
    print(f"Converted {len(data['frames'])} frames -> {out_json}")
    data.update(data["frames"][0])
    print(f"Resolution: {data['w']}x{data['h']}, fl=({data['fl_x']:.1f}, {data['fl_y']:.1f}), c=({data['cx']:.1f}, {data['cy']:.1f})")


if __name__ == "__main__":
    main()
