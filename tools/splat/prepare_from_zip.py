"""Convert an iRoom `frames.zip` archive into a Nerfstudio / Brush 3DGS dataset.

ARKit camera coordinates already match the OpenGL / Nerfstudio convention
(+X right, +Y up, -Z forward). ARKit stores simd_float4x4 in column-major
order, so we transpose to standard row-major 4x4 for `transforms.json`.

Usage:
    python3 -m tools.splat.prepare_from_zip path/to/frames.zip path/to/output_dir
"""

import json
import sys
import zipfile
from pathlib import Path


def col_major_to_row_major_4x4(m):
    if len(m) != 16:
        raise ValueError("Expected 16 floats for 4x4 pose matrix")
    return [
        [m[0], m[4], m[8], m[12]],
        [m[1], m[5], m[9], m[13]],
        [m[2], m[6], m[10], m[14]],
        [m[3], m[7], m[11], m[15]],
    ]


def convert_zip(zip_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        # Phase 2 archives already contain ready-to-train transforms.json, points3d.ply & images/
        if "transforms.json" in names:
            for member in zf.namelist():
                if member.endswith("/") or ".." in member.split("/"):
                    continue
                target = out_dir / member
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member))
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
            if src_name not in zf.namelist():
                continue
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
    print(f"Resolution: {data['w']}x{data['h']}, fl=({data['fl_x']:.1f}, {data['fl_y']:.1f}), c=({data['cx']:.1f}, {data['cy']:.1f})")


if __name__ == "__main__":
    main()
