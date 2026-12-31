"""W3b: Triangulate S1 training images without depth samples, using frozen benchmark cameras.

Also writes `optical_audit.json` documenting:
  1. Code audit confirming TG16 and A2TG read `parser.points` / `parser.points_rgb` when `init_type=="sfm"`.
  2. Track-length audit of the S1 and S2 exports (the exporter omits all point tracks).
  3. Pure-optical COLMAP CPU SIFT triangulation statistics (frozen poses/intrinsics from training images only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import struct
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MODEL_MAP = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
}


def read_cameras_bin(path: Path) -> dict[int, dict[str, Any]]:
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    off = 8
    cams: dict[int, dict[str, Any]] = {}
    for _ in range(n):
        cid, mid, w, h = struct.unpack_from("<iiQQ", data, off)
        off += 24
        mname, npars = MODEL_MAP[mid]
        params = list(struct.unpack_from(f"<{npars}d", data, off))
        off += 8 * npars
        cams[int(cid)] = {
            "id": int(cid),
            "model_id": int(mid),
            "model": mname,
            "width": int(w),
            "height": int(h),
            "params": params,
        }
    return cams


def read_images_bin(path: Path) -> dict[str, dict[str, Any]]:
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    off = 8
    imgs: dict[str, dict[str, Any]] = {}
    for _ in range(n):
        iid = struct.unpack_from("<i", data, off)[0]
        off += 4
        qvec = list(struct.unpack_from("<4d", data, off))
        off += 32
        tvec = list(struct.unpack_from("<3d", data, off))
        off += 24
        cid = struct.unpack_from("<i", data, off)[0]
        off += 4
        end = data.index(b"\x00", off)
        name = data[off:end].decode("utf-8")
        off = end + 1
        n2d = struct.unpack_from("<Q", data, off)[0]
        off += 8 + int(n2d) * 24
        imgs[name] = {
            "id": int(iid),
            "camera_id": int(cid),
            "qvec": qvec,
            "tvec": tvec,
            "name": name,
            "n2d": int(n2d),
        }
    return imgs


def audit_points3d_bin(path: Path) -> dict[str, Any]:
    data = path.read_bytes()
    n = struct.unpack_from("<Q", data, 0)[0]
    off = 8
    xyz = []
    errors = []
    track_lens = []
    for _ in range(n):
        off += 8  # point3D_id
        xyz.append(struct.unpack_from("<3d", data, off))
        off += 24
        off += 3  # rgb
        errors.append(struct.unpack_from("<d", data, off)[0])
        off += 8
        tl = struct.unpack_from("<Q", data, off)[0]
        off += 8 + int(tl) * 8
        track_lens.append(int(tl))
    tl_arr = np.asarray(track_lens, dtype=np.int64) if track_lens else np.zeros((0,), dtype=np.int64)
    xyz_arr = np.asarray(xyz, dtype=np.float64) if xyz else np.zeros((0, 3), dtype=np.float64)
    err_arr = np.asarray(errors, dtype=np.float64) if errors else np.zeros((0,), dtype=np.float64)
    return {
        "total_points": int(n),
        "track_len_gt_0": int(np.sum(tl_arr > 0)),
        "track_len_eq_0": int(np.sum(tl_arr == 0)),
        "track_len_ge_2": int(np.sum(tl_arr >= 2)),
        "track_len_median": float(np.median(tl_arr)) if n else 0.0,
        "track_len_mean": round(float(np.mean(tl_arr)), 3) if n else 0.0,
        "track_len_max": int(np.max(tl_arr)) if n else 0,
        "reproj_error_median": round(float(np.median(err_arr)), 4) if n else 0.0,
        "reproj_error_mean": round(float(np.mean(err_arr)), 4) if n else 0.0,
        "xyz_min": [round(float(v), 4) for v in xyz_arr.min(axis=0)] if n else [],
        "xyz_max": [round(float(v), 4) for v in xyz_arr.max(axis=0)] if n else [],
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_cmd(cmd: list[str], log_lines: list[str]) -> None:
    print("[CMD]", " ".join(cmd), flush=True)
    log_lines.append("CMD: " + " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = (p.stdout or "").splitlines()
    for line in tail[-25:]:
        print("  ", line, flush=True)
    log_lines.append(f"EXIT={p.returncode} (lines={len(tail)})")
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n" + "\n".join(tail[-40:]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s1-colmap", required=True, type=Path)
    ap.add_argument("--s2-colmap", required=True, type=Path)
    ap.add_argument("--work-dir", required=True, type=Path)
    ap.add_argument("--audit-out", required=True, type=Path)
    ap.add_argument("--max-image-size", type=int, default=2048)
    ap.add_argument("--max-num-features", type=int, default=8192)
    args = ap.parse_args()

    t0 = time.time()
    work = args.work_dir.resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    img_dir = work / "images"
    img_dir.symlink_to((args.s1_colmap / "images").resolve())

    s1_sp = args.s1_colmap / "sparse" / "0"
    s2_sp = args.s2_colmap / "sparse" / "0"
    cams = read_cameras_bin(s1_sp / "cameras.bin")
    imgs = read_images_bin(s1_sp / "images.bin")

    # Verify ZERO held-out images & JPEG dims match cameras.bin
    disk_imgs = sorted(p.name for p in img_dir.iterdir() if p.is_file() or p.is_symlink())
    for nm in disk_imgs:
        if not (nm.startswith("train_rgbd_") or nm.startswith("train_still_")):
            raise RuntimeError(f"Unexpected non-train image in colmap_full4k/images: {nm}")
        with Image.open(img_dir / nm) as im:
            w, h = im.size
        c = cams[imgs[nm]["camera_id"]]
        if (w, h) != (c["width"], c["height"]):
            raise RuntimeError(f"Dim mismatch for {nm}: disk={(w, h)} vs cam={(c['width'], c['height'])}")
    if set(disk_imgs) != set(imgs.keys()):
        raise RuntimeError(f"Image set mismatch: disk={len(disk_imgs)} vs images.bin={len(imgs)}")

    s1_fused_audit = audit_points3d_bin(s1_sp / "points3D.bin")
    s2_fused_audit = audit_points3d_bin(s2_sp / "points3D.bin")

    db_path = work / "database.db"
    prior_dir = work / "prior_model"
    sparse_dir = work / "sparse" / "0"
    prior_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    run_cmd(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(img_dir),
            "--ImageReader.camera_model",
            "PINHOLE",
            "--ImageReader.single_camera_per_image",
            "1",
            "--SiftExtraction.use_gpu",
            "0",
            "--SiftExtraction.max_image_size",
            str(args.max_image_size),
            "--SiftExtraction.max_num_features",
            str(args.max_num_features),
        ],
        log_lines,
    )

    # Align database.db cameras with exact frozen intrinsics from colmap_full4k/sparse/0/cameras.bin
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    rows = cur.execute("SELECT image_id, name, camera_id FROM images ORDER BY image_id").fetchall()
    if len(rows) != len(imgs):
        raise RuntimeError(f"DB image count {len(rows)} != images.bin count {len(imgs)}")

    cam_lines = ["# Camera list with one line of data per camera:\n", "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"]
    img_lines = [
        "# Image list with two lines of data per image:\n",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n",
    ]
    for db_iid, db_name, db_cid in rows:
        im_meta = imgs[db_name]
        c_meta = cams[im_meta["camera_id"]]
        if c_meta["model_id"] != 1:
            raise RuntimeError(f"Expected PINHOLE (1), got {c_meta['model_id']} for {db_name}")
        fx, fy, cx, cy = c_meta["params"]
        params_blob = struct.pack("<4d", fx, fy, cx, cy)
        cur.execute(
            "UPDATE cameras SET model=?, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?",
            (1, c_meta["width"], c_meta["height"], params_blob, db_cid),
        )
        cam_lines.append(f"{db_cid} PINHOLE {c_meta['width']} {c_meta['height']} {fx:.10f} {fy:.10f} {cx:.10f} {cy:.10f}\n")
        qw, qx, qy, qz = im_meta["qvec"]
        tx, ty, tz = im_meta["tvec"]
        img_lines.append(f"{db_iid} {qw:.12f} {qx:.12f} {qy:.12f} {qz:.12f} {tx:.12f} {ty:.12f} {tz:.12f} {db_cid} {db_name}\n")
        img_lines.append("\n")  # zero pre-existing 2D->3D links
    conn.commit()
    conn.close()

    (prior_dir / "cameras.txt").write_text("".join(cam_lines), encoding="utf-8")
    (prior_dir / "images.txt").write_text("".join(img_lines), encoding="utf-8")
    (prior_dir / "points3D.txt").write_text("# Empty prior points3D (pure optical triangulation)\n", encoding="utf-8")

    run_cmd(
        [
            "colmap",
            "exhaustive_matcher",
            "--database_path",
            str(db_path),
            "--SiftMatching.use_gpu",
            "0",
        ],
        log_lines,
    )

    run_cmd(
        [
            "colmap",
            "point_triangulator",
            "--database_path",
            str(db_path),
            "--image_path",
            str(img_dir),
            "--input_path",
            str(prior_dir),
            "--output_path",
            str(sparse_dir),
            "--clear_points",
            "1",
            "--Mapper.tri_min_angle",
            "1.5",
            "--Mapper.filter_max_reproj_error",
            "4.0",
            "--Mapper.ba_refine_focal_length",
            "0",
            "--Mapper.ba_refine_principal_point",
            "0",
            "--Mapper.ba_refine_extra_params",
            "0",
        ],
        log_lines,
    )

    opt_cams = read_cameras_bin(sparse_dir / "cameras.bin")
    opt_imgs = read_images_bin(sparse_dir / "images.bin")
    opt_pts_audit = audit_points3d_bin(sparse_dir / "points3D.bin")
    if opt_pts_audit["track_len_eq_0"] != 0:
        raise RuntimeError(f"Expected 0 track_len==0 points in optical model, got {opt_pts_audit['track_len_eq_0']}")

    elapsed = time.time() - t0
    audit = {
        "task": "W3b_optical_colmap_and_code_audit",
        "code_audit": {
            "tg16_repo": "bchao1/textured-gaussians @ b7ed080",
            "tg16_ref": "/opt/textured-gaussians/examples/simple_trainer_textured_gaussians.py:236-238",
            "tg16_note": "When init_type=='sfm', Stage-1 loads parser.points and parser.points_rgb directly from colmap_full4k/sparse/0/points3D.bin; Stage-2 init_type=='pretrained' loads Stage-1 ckpt.",
            "a2tg_repo": "A2TG @ 90108a6",
            "a2tg_ref": "/opt/A2TG/examples/trainer.py:254-256",
            "a2tg_note": "When init_type=='sfm', Stage-1 loads parser.points and parser.points_rgb directly from colmap_full4k/sparse/0/points3D.bin; Stage-2 init_type=='pretrained' loads Stage-1 ckpt.",
            "conclusion": (
                "The benchmark exporter writes zero-length tracks for every input PLY point; "
                "track length does not establish sensor provenance. W3b replaces the S1 "
                "initial point cloud with SIFT triangulation at the frozen training cameras. "
                "TG also computes its normalization axes from the selected point cloud."
            ),
        },
        "colmap_full4k_fused_points": {
            "S1_bookshelf": s1_fused_audit,
            "S2_tea_table": s2_fused_audit,
        },
        "S1_optical_colmap": {
            "work_dir": str(work),
            "images_count": len(opt_imgs),
            "cameras_count": len(opt_cams),
            "stills_count": sum(1 for nm in opt_imgs if nm.startswith("train_still_")),
            "rgbd_count": sum(1 for nm in opt_imgs if nm.startswith("train_rgbd_")),
            "heldout_used": False,
            "lidar_used": False,
            "sift_max_image_size": args.max_image_size,
            "sift_max_num_features": args.max_num_features,
            "seconds": round(elapsed, 2),
            "points3D_audit": opt_pts_audit,
            "points3D_bin_sha256": _sha256_file(sparse_dir / "points3D.bin"),
            "points3D_bin_bytes": (sparse_dir / "points3D.bin").stat().st_size,
            "log_summary": log_lines,
        },
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[W3b Optical COLMAP OK] {elapsed:.1f}s | imgs={len(opt_imgs)} | "
        f"optical_pts={opt_pts_audit['total_points']:,} (track>=2: {opt_pts_audit['track_len_ge_2']:,}, "
        f"med_track={opt_pts_audit['track_len_median']}, med_err={opt_pts_audit['reproj_error_median']} px)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
