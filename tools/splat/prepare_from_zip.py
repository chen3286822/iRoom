"""Convert an iRoom RGB-D v2 archive into a Nerfstudio / Brush 3DGS dataset.

ARKit camera coordinates already match the OpenGL / Nerfstudio convention
(+X right, +Y up, -Z forward). ARKit stores simd_float4x4 in column-major
order, so we transpose to standard row-major 4x4 for `transforms.json`.

Usage:
    python3 -m tools.splat.prepare_from_zip path/to/frames.zip path/to/output_dir
"""

import bisect
import json
import struct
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


def _members(zf):
    infos = zf.infolist()
    if not infos or infos[0].filename != "capture.json" or len(infos) > 1804:
        raise ValueError("需要新版 RGB-D 扫描包，请重新采集")
    seen, size = set(), 0
    for info in infos:
        name = info.filename
        if (info.orig_filename != name or name in seen or info.flag_bits & 1
                or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)):
            raise ValueError("Duplicate or unsupported archive entry")
        seen.add(name)
        if name == "capture.json":
            limit = 8 * 1024**2
        elif name == "points3d.ply":
            limit = 256 * 1024**2
        elif name in ("imu/gyro.bin", "imu/accel.bin"):
            limit = 300_000 * 20
        elif re.fullmatch(r"(?:images|stills)/frame_[0-9]{4}\.jpg", name):
            limit = MAX_IMAGE
        elif re.fullmatch(r"depth/frame_[0-9]{4}\.bin", name):
            limit = 5 * 1024**2
        else:
            raise ValueError("Unexpected capture path")
        size += info.file_size
        if not 0 < info.file_size <= limit or size > MAX_EXPANDED:
            raise ValueError("Invalid capture size")
    return seen


def _motion(data, folder, names, expected):
    counts = data.get("motion")
    if not isinstance(counts, dict) or set(counts) != {"gyro", "accel"}:
        raise ValueError("Missing motion channel counts")
    channels = {}
    for key, count in counts.items():
        if type(count) is not int or not 0 <= count <= 300_000:
            raise ValueError("Invalid sample count")
        times = channels[key] = []
        if not count:
            continue
        path = f"imu/{key}.bin"
        if path not in names or (folder / path).stat().st_size != count * 20:
            raise ValueError("Missing or truncated IMU samples")
        expected.add(path)
        for item in struct.iter_unpack("<dfff", (folder / path).read_bytes()):
            if (not all(map(math.isfinite, item)) or item[0] < 0
                    or (times and item[0] <= times[-1])):
                raise ValueError("Invalid IMU data or time order")
            times.append(item[0])
    return channels


def motion_window(times, timestamp, exposure):
    radius = exposure + 0.02
    first = bisect.bisect_right(times, timestamp - radius) - 1
    last = bisect.bisect_left(times, timestamp + radius)
    if exposure <= 0 or first < 0 or last >= len(times):
        return []
    if any(times[i+1] - times[i] > 0.04 for i in range(first, last)):
        return []
    return [first, last + 1]


def _camera(row, path, previous, channels):
    w, h = row.get("width"), row.get("height")
    if (any(type(x) is not int or not 0 < x <= 8192 for x in (w, h))
            or w*h > 32_000_000):
        raise ValueError("Invalid image dimensions")
    pose, intr = row.get("pose"), row.get("intrinsics")
    if not isinstance(pose, list) or len(pose) != 16 or not isinstance(intr, list) or len(intr) != 9:
        raise ValueError("Invalid camera matrix")
    sensor = [row.get(k) for k in ("timestamp", "exposure", "bias", "sharpness")]
    if (any(type(x) not in (int, float) or not math.isfinite(x) for x in pose + intr + sensor)
            or sensor[0] <= previous or sensor[0] < 0 or sensor[1] < 0 or sensor[3] < 0
            or intr[0] <= 0 or intr[4] <= 0 or not 0 <= intr[6] < w or not 0 <= intr[7] < h
            or intr[8] != 1 or pose[3:15:4] != [0, 0, 0]
            # ARKit Float32 transforms can differ by a few ULPs at 1.
            or abs(pose[15] - 1) > 1e-6):
        raise ValueError("Invalid camera parameters or timestamp")
    windows = row.get("imu")
    if (not isinstance(windows, dict) or set(windows) != set(channels)
            or any(not isinstance(idx, list) or any(type(v) is not int for v in idx)
                   or idx != motion_window(channels[key], sensor[0], sensor[1])
                   for key, idx in windows.items())):
        raise ValueError("Image and IMU time windows differ")
    with Image.open(path, formats=["JPEG"]) as im:
        if im.size != (w, h):
            raise ValueError("Image size differs from calibration")
        im.load()
    return sensor[0]


def _dataset(data, folder, names):
    if not isinstance(data, dict) or data.get("version") != 2:
        raise ValueError("Unsupported RGB-D version")
    rows = data.get("frames")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 600:
        raise ValueError("Invalid frame count")
    expected = {"capture.json"}
    channels = _motion(data, folder, names, expected)
    last_still = -1
    frames = []
    result = {"camera_model": "OPENCV", "frames": frames, "k1": 0, "k2": 0, "p1": 0, "p2": 0}
    if "points3d.ply" in names:
        expected.add("points3d.ply")
        result["ply_file_path"] = "points3d.ply"
    previous = -1
    for index, row in enumerate(rows):
        stem = f"frame_{index:04d}"
        if not isinstance(row, dict) or row.get("photo") != stem:
            raise ValueError("Invalid frame order")
        photo, depth = f"images/{stem}.jpg", f"depth/{stem}.bin"
        expected.update((photo, depth))
        if photo not in names or depth not in names:
            raise ValueError("Missing RGB-D pair")
        w, h, dw, dh = (row.get(k) for k in ("width", "height", "depthWidth", "depthHeight"))
        if (any(type(x) is not int or not 0 < x <= 8192 for x in (w, h, dw, dh))
                or w*h > 32_000_000 or dw > w or dh > h or abs(dw*h-dh*w) > max(dw, dh)
                or row.get("depthSource") not in ("sceneDepth", "smoothedSceneDepth")):
            raise ValueError("Invalid RGB-D dimensions or source")
        previous = _camera(row, folder / photo, previous, channels)
        intr, pose = row["intrinsics"], row["pose"]
        if "still" in row:
            still = row["still"]
            path = f"stills/{stem}.jpg"
            if not isinstance(still, dict) or path not in names:
                raise ValueError("Missing still image or calibration")
            expected.add(path)
            last_still = _camera(still, folder / path, last_still, channels)
            if last_still < previous or still["width"]*still["height"] <= w*h or still["exposure"] <= 0:
                raise ValueError("Invalid high-resolution capture")
        raw = (folder / depth).read_bytes()
        if len(raw) != 5*dw*dh or max(raw[4*dw*dh:]) > 2:
            raise ValueError("Invalid depth buffer or confidence")
        calibration = dict(w=w, h=h, fl_x=intr[0], fl_y=intr[4], cx=intr[6], cy=intr[7])
        if not frames:
            result.update(calibration)
        frames.append(dict(calibration, file_path=photo, transform_matrix=col_major_to_row_major_4x4(pose[:15] + [1])))
    if expected != names:
        raise ValueError("Unreferenced capture files")
    return result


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
        with zipfile.ZipFile(zip_path) as zf:
            names = _members(zf)
            for member in names:
                dest = folder / member
                dest.parent.mkdir(exist_ok=True)
                with zf.open(member) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024**2)
        data = _dataset(json.loads((folder / "capture.json").read_bytes()), folder, names)
        (folder / "transforms.json").write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        folder.rename(out_dir)
    return out_dir / "transforms.json"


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
