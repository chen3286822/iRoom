"""M5-selected clean-room Apple Silicon Metal textured surfel training pipeline (IRGS v3 SH3).

Single automatic product flow for macOS Studio:
  1. Reads validated RGB-D v2 dataset unpacked by `prepare_from_zip.convert_zip`.
  2. Automatically selects bounded training views (preserving frames with 4K stills).
  3. When 4K stills + pycolmap are available with sufficient SIFT overlap, runs training-only
     Joint PyCOLMAP BA + optical-LiDAR point cloud fusion + high-detail 4K still crops.
     Otherwise gracefully falls back to LiDAR depth/normal + RGB-D textured surfels.
  4. Runs native Metal differentiable surfel trainer (`MetalE03Trainer`) with live progress
     and cancellation support, then outputs `(final.ply, final.itex)` for atomic `IRGS v3` packing.
"""

import hashlib
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINER_SRC = REPO_ROOT / "tools/experiments/MetalE03Trainer.swift"
SHADER_SRC = REPO_ROOT / "tools/experiments/MetalE03Shaders.metal"


def _default_cache_dir() -> Path:
    return Path.home() / "Library/Application Support/iRoomStudio/cache/metal-trainer"


def ensure_metal_trainer_binary(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Locate bundled or compile-and-cache the native macOS Metal textured surfel trainer."""
    if sys.platform != "darwin":
        raise RuntimeError("Metal 训练内核仅支持 macOS Apple Silicon")

    # 1. Bundled inside PyInstaller StudioCore (.app)
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled_dir = Path(meipass) / "metal-trainer"
        b_bin = bundled_dir / "iroom_metal_trainer"
        b_shd = bundled_dir / "MetalE03Shaders.metal"
        if b_bin.is_file() and b_shd.is_file():
            return b_bin, b_shd

    # 2. Prebuilt inside repo cache
    repo_cache = REPO_ROOT / "artifacts/studio/cache/metal-trainer"
    if (repo_cache / "iroom_metal_trainer").is_file() and (repo_cache / "MetalE03Shaders.metal").is_file():
        src_hash = hashlib.sha256(TRAINER_SRC.read_bytes()).hexdigest()[:12] if TRAINER_SRC.is_file() else ""
        stamp = repo_cache / "source.sha256"
        if not src_hash or (stamp.is_file() and stamp.read_text().strip() == src_hash):
            return repo_cache / "iroom_metal_trainer", repo_cache / "MetalE03Shaders.metal"

    # 3. Compile on demand from repo clean-room Swift source and cache by source hash
    if not TRAINER_SRC.is_file() or not SHADER_SRC.is_file():
        raise FileNotFoundError(f"找不到 Metal 训练器源码 · {TRAINER_SRC}")
    cdir = (cache_dir or _default_cache_dir()).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    src_hash = hashlib.sha256(TRAINER_SRC.read_bytes()).hexdigest()[:12]
    out_bin = cdir / f"iroom_metal_trainer_{src_hash}"
    out_shd = cdir / "MetalE03Shaders.metal"
    if not out_shd.is_file() or out_shd.read_bytes() != SHADER_SRC.read_bytes():
        shutil.copy2(SHADER_SRC, out_shd)
    if not out_bin.is_file():
        tmp_bin = cdir / f".tmp_{os.getpid()}_{src_hash}"
        try:
            subprocess.run(
                ["xcrun", "swiftc", "-O", str(TRAINER_SRC), "-o", str(tmp_bin)],
                check=True,
                stdin=subprocess.DEVNULL,
            )
            tmp_bin.replace(out_bin)
        finally:
            tmp_bin.unlink(missing_ok=True)
    return out_bin, out_shd


def _load_depth_buffer(raw: bytes, dw: int, dh: int) -> tuple[np.ndarray, np.ndarray]:
    n = dw * dh
    z = np.frombuffer(raw, dtype="<f4", count=n).reshape(dh, dw).copy()
    conf = np.frombuffer(raw, dtype=np.uint8, count=n, offset=n * 4).reshape(dh, dw).copy()
    return z, conf


def _scale_intrinsics(intr: list[float], sw: int, sh: int, dw: int, dh: int) -> tuple[float, float, float, float]:
    sx, sy = dw / float(sw), dh / float(sh)
    return float(intr[0]) * sx, float(intr[4]) * sy, float(intr[6]) * sx, float(intr[7]) * sy


def _upsample_nearest(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    in_h, in_w = arr.shape[:2]
    if in_h == out_h and in_w == out_w:
        return np.ascontiguousarray(arr)
    ys = np.clip((np.arange(out_h) * in_h) // out_h, 0, in_h - 1)
    xs = np.clip((np.arange(out_w) * in_w) // out_w, 0, in_w - 1)
    return np.ascontiguousarray(arr[ys[:, None], xs[None, :]])


def _depth_discontinuity_mask(z: np.ndarray, conf: np.ndarray, min_conf: int = 2, rel_thresh: float = 0.05) -> np.ndarray:
    valid = np.isfinite(z) & (z > 0.15) & (z < 8.0) & (conf >= min_conf)
    if not valid.any():
        return valid
    zp = np.pad(np.where(valid, z, np.nan), 1, mode="edge")
    vp = np.pad(valid, 1, mode="edge")
    max_diff = np.zeros_like(z, dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nz = zp[1 + dy : 1 + dy + z.shape[0], 1 + dx : 1 + dx + z.shape[1]]
            nv = vp[1 + dy : 1 + dy + z.shape[0], 1 + dx : 1 + dx + z.shape[1]]
            both = valid & nv
            diff = np.where(both, np.abs(nz - z), 0.0)
            max_diff = np.maximum(max_diff, diff)
    edge = max_diff > (rel_thresh * np.maximum(z, 0.25))
    # Dilate edge by 1 pixel
    ep = np.pad(edge, 1, mode="constant", constant_values=False)
    dilated = np.zeros_like(edge)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            dilated |= ep[1 + dy : 1 + dy + z.shape[0], 1 + dx : 1 + dx + z.shape[1]]
    return valid & (~dilated)


def _depth_to_normals(z: np.ndarray, safe_mask: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    dh, dw = z.shape
    xs, ys = np.meshgrid(np.arange(dw, dtype=np.float32), np.arange(dh, dtype=np.float32))
    # OpenGL camera coords (+X right, +Y up, -Z forward)
    px = (xs - cx) / max(1e-3, fx) * z
    py = (cy - ys) / max(1e-3, fy) * z
    pz = -z
    pts = np.stack([px, py, pz], axis=-1)

    dx = np.zeros_like(pts)
    dy = np.zeros_like(pts)
    dx[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    dy[1:-1, :] = pts[2:, :] - pts[:-2, :]
    n = np.cross(dx, dy)
    nlen = np.linalg.norm(n, axis=-1, keepdims=True)
    good = safe_mask & (nlen[..., 0] > 1e-6)
    n = np.where(nlen > 1e-6, n / np.maximum(nlen, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Orient normal toward camera (-pts)
    dot = np.sum(n * (-pts), axis=-1, keepdims=True)
    n = np.where(dot < 0.0, -n, n)
    return n.astype(np.float32), good.astype(np.float32)


def _image_edge_weight(rgb: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad = np.sqrt(gx * gx + gy * gy)
    return np.exp(-np.clip(grad * 6.0, 0.0, 12.0)).astype(np.float32)


def _select_high_detail_still_crops(still_rgb: np.ndarray, crop_w: int = 960, crop_h: int = 720, max_crops: int = 4) -> list[tuple[int, int, int, int]]:
    """Select native 1:1 4K pixel sub-windows by Sobel gradient energy (matches E06)."""
    h, w = still_rgb.shape[:2]
    cw, ch = min(crop_w, w), min(crop_h, h)
    if w <= cw and h <= ch:
        return [(0, 0, cw, ch)]
    sw, sh = max(4, w // 4), max(4, h // 4)
    small = np.asarray(Image.fromarray(still_rgb).resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    gray = 0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    mag2 = gx * gx + gy * gy
    scw, sch = max(1, cw // 4), max(1, ch // 4)
    sx, sy = max(1, scw // 2), max(1, sch // 2)
    candidates = []
    for y0 in range(0, max(1, mag2.shape[0] - sch + 1), sy):
        for x0 in range(0, max(1, mag2.shape[1] - scw + 1), sx):
            energy = float(np.mean(mag2[y0 : y0 + sch, x0 : x0 + scw]))
            candidates.append((energy, min(w - cw, x0 * 4), min(h - ch, y0 * 4)))
    candidates.sort(key=lambda t: -t[0])
    chosen = []
    for _, x0, y0 in candidates:
        if len(chosen) >= max_crops:
            break
        overlap = False
        for cx0, cy0, _, _ in chosen:
            ix = max(0, min(x0 + cw, cx0 + cw) - max(x0, cx0))
            iy = max(0, min(y0 + ch, cy0 + ch) - max(y0, cy0))
            if (ix * iy) / float(cw * ch) > 0.25:
                overlap = True
                break
        if not overlap:
            chosen.append((x0, y0, cw, ch))
    return chosen or [(0, 0, cw, ch)]


def _write_ply(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray) -> None:
    n = int(len(xyz))
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(n, dtype=dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["r"], arr["g"], arr["b"] = rgb_u8[:, 0], rgb_u8[:, 1], rgb_u8[:, 2]
    path.write_bytes(hdr + arr.tobytes())


def _read_ply_xyz_rgb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("rb") as f:
        props = []
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex "):
                n = int(line.split()[-1])
            elif line.startswith("property "):
                p = line.split()
                props.append((p[1], p[2]))
            elif line == "end_header":
                break
        fmap = {"float": "<f4", "double": "<f8", "uchar": "u1", "uint": "<u4", "int": "<i4", "short": "<i2", "ushort": "<u2"}
        dt = np.dtype([(name, fmap[t]) for t, name in props])
        arr = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
    if "red" in arr.dtype.names:
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], axis=-1).astype(np.uint8)
    else:
        rgb = np.full((n, 3), 180, dtype=np.uint8)
    return xyz, rgb


def _backproject_cloud(dataset_dir: Path, rows: list[dict], indices: list[int], out_ply: Path, base_ply: Path | None = None, vox: float = 0.020, max_pts: int = 55000, pose_map: dict | None = None) -> int:
    pts_all, cols_all = [], []
    if base_ply is not None and base_ply.is_file() and not pose_map:
        b_xyz, b_rgb = _read_ply_xyz_rgb(base_ply)
        if len(b_xyz) > 0:
            pts_all.append(b_xyz)
            cols_all.append(b_rgb)
    per_frame_cap = max(800, (max_pts * 2) // max(1, len(indices)))
    for idx in indices:
        row = rows[idx]
        stem = row["photo"]
        z, conf = _load_depth_buffer((dataset_dir / f"depth/{stem}.bin").read_bytes(), row["depthWidth"], row["depthHeight"])
        safe = _depth_discontinuity_mask(z, conf, min_conf=2)
        if safe.sum() < 200:
            safe = np.isfinite(z) & (z > 0.15) & (z < 8.0) & (conf >= 1)
        if not safe.any():
            continue
        dw, dh = row["depthWidth"], row["depthHeight"]
        fx, fy, cx, cy = _scale_intrinsics(row["intrinsics"], row["width"], row["height"], dw, dh)
        with Image.open(dataset_dir / f"images/{stem}.jpg") as im:
            rgb = np.asarray(im.convert("RGB").resize((dw, dh), Image.Resampling.BILINEAR), dtype=np.uint8)
        ys, xs = np.nonzero(safe)
        step = max(1, len(ys) // per_frame_cap)
        ys, xs = ys[::step], xs[::step]
        zv = z[ys, xs]
        pc = np.stack([(xs - cx) / fx * zv, (cy - ys) / fy * zv, -zv], axis=-1)
        if pose_map and f"vid_{idx:04d}.jpg" in pose_map:
            c2w = pose_map[f"vid_{idx:04d}.jpg"]
        else:
            c2w = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
        pw = (pc @ c2w[:3, :3].T + c2w[:3, 3]).astype(np.float32)
        pts_all.append(pw)
        cols_all.append(rgb[ys, xs])
    if not pts_all:
        raise ValueError("无法从深度帧生成初始点云")
    xyz = np.concatenate(pts_all, axis=0)
    rgb = np.concatenate(cols_all, axis=0)
    keys = np.floor(xyz / vox).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) > max_pts:
        pick = np.linspace(0, len(xyz) - 1, max_pts, dtype=np.int64)
        xyz, rgb = xyz[pick], rgb[pick]
    _write_ply(out_ply, xyz, rgb)
    return int(len(xyz))


def _fuse_optical_lidar_cloud(lid_ply: Path, opt_xyz: np.ndarray, opt_rgb: np.ndarray, out_ply: Path, vox: float = 0.025) -> dict:
    """Fuse dense sub-pixel optical 3D points with LiDAR background outside ±2-voxel (±5 cm) optical neighborhoods."""
    lid_xyz, lid_rgb = _read_ply_xyz_rgb(lid_ply)
    if len(opt_xyz) == 0:
        shutil.copy2(lid_ply, out_ply)
        return {"optical_pts": 0, "lidar_kept_pts": int(len(lid_xyz)), "total_pts": int(len(lid_xyz))}
    opt_xyz = np.asarray(opt_xyz, dtype=np.float32)
    opt_rgb = np.asarray(opt_rgb, dtype=np.uint8)
    opt_v = np.floor(opt_xyz / vox).astype(np.int64)
    occ = set()
    for dx in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            for dz in (-2, -1, 0, 1, 2):
                shifted = opt_v + np.array([dx, dy, dz], dtype=np.int64)
                for row in shifted:
                    occ.add((int(row[0]), int(row[1]), int(row[2])))
    lkeys = np.floor(lid_xyz / vox).astype(np.int64)
    keep_lid = np.array([(int(k[0]), int(k[1]), int(k[2])) not in occ for k in lkeys], dtype=bool)
    xyz = np.concatenate([opt_xyz, lid_xyz[keep_lid]], axis=0)
    rgb = np.concatenate([opt_rgb, lid_rgb[keep_lid]], axis=0)
    _write_ply(out_ply, xyz, rgb)
    return {"optical_pts": int(len(opt_xyz)), "lidar_kept_pts": int(keep_lid.sum()), "total_pts": int(len(xyz))}


def _fit_sim3_umeyama(src_arr: np.ndarray, dst_arr: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    mu_s, mu_d = src_arr.mean(0), dst_arr.mean(0)
    xs, xd = src_arr - mu_s, dst_arr - mu_d
    var_s = float(np.sum(xs * xs) / len(src_arr))
    if var_s < 1e-12:
        raise ValueError("degenerate_baseline")
    U, S, Vt = np.linalg.svd((xs.T @ xd) / len(src_arr))
    D = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:
        D[2, 2] = -1.0
    R_sim = Vt.T @ D @ U.T
    s_sim = float(np.trace(np.diag(S) @ D) / var_s)
    t_sim = mu_d - s_sim * (R_sim @ mu_s)
    return R_sim, s_sim, t_sim


def _match_sift_gpu_or_cpu(db_path: Path, td: Path, pycolmap, orig_poses_gl: dict | None = None, is_large_room: bool = False, on_progress=None) -> bool:
    """Exact FP32 CUDA SIFT bidirectional ratio+crosscheck matcher + COLMAP RANSAC verify_matches.

    Drops 240-image large-room BA matching on Windows RTX 3070 from ~540s (CPU) to ~20s while
    matching COLMAP's exact L2 distance (0.7), two-way Lowe ratio (0.8), and mutual cross-check.
    For large rooms with ARKit poses, skips opposite-facing pairs (dot(fwd_i, fwd_j) <= -0.1) to
    prevent repetitive-tile false matches and speed up RANSAC verification.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            pycolmap.match_exhaustive(str(db_path))
            return False
    except Exception:
        pycolmap.match_exhaustive(str(db_path))
        return False

    try:
        device = torch.device("cuda:0")
        img_ids: list[int] = []
        img_names: list[str] = []
        descs: list = []
        with pycolmap.Database.open(str(db_path)) as db:
            imgs = sorted(db.read_all_images(), key=lambda im: im.image_id)
            for im in imgs:
                d_u8 = db.read_descriptors(im.image_id)
                if d_u8 is None or len(d_u8) < 2:
                    continue
                # COLMAP stores L2-normalized SIFT descriptors scaled by 512 as uint8.
                d_t = torch.from_numpy(np.asarray(d_u8, dtype=np.float32)).to(device, non_blocking=True)
                d_t = torch.nn.functional.normalize(d_t, p=2, dim=1)
                img_ids.append(int(im.image_id))
                img_names.append(im.name)
                descs.append(d_t)

        n = len(img_ids)
        if n < 2:
            pycolmap.match_exhaustive(str(db_path))
            return False

        # Precompute ARKit camera centers and forward (-Z) directions for pose-guided filtering
        centers = None
        fwds = None
        if is_large_room and orig_poses_gl:
            c_list, f_list = [], []
            ok_poses = True
            for name in img_names:
                c2w = orig_poses_gl.get(name)
                if c2w is None:
                    ok_poses = False
                    break
                c_list.append(c2w[:3, 3])
                fwd = -c2w[:3, 2]
                fn = float(np.linalg.norm(fwd))
                f_list.append(fwd / max(1e-8, fn))
            if ok_poses:
                centers = np.asarray(c_list, dtype=np.float64)
                fwds = np.asarray(f_list, dtype=np.float64)

        max_len = max(int(d.shape[0]) for d in descs)
        arange_buf = torch.arange(max_len, device=device)
        matched_pairs: list[tuple[int, int, str, str, np.ndarray]] = []
        # COLMAP SiftMatchingOptions defaults: max_distance=0.7, max_ratio=0.8, cross_check=True
        # On unit vectors, ||a-b||^2 = 2 - 2*(a.b), so d1 <= 0.7 <=> dot >= 0.755
        # and d1 <= 0.8 * d2 <=> (1 - dot1) <= 0.64 * (1 - dot2).
        min_cos = 1.0 - 0.5 * (0.7 * 0.7)
        ratio_sq = 0.8 * 0.8
        with torch.no_grad():
            for i in range(n):
                if on_progress and (i == 0 or (i + 1) % max(1, n // 10) == 0 or i + 1 == n):
                    on_progress("ba_match", f"正在匹配多视角特征（{i + 1} / {n}）", 0.30 + 0.16 * (i + 1) / max(1, n))
                di = descs[i]
                ni = int(di.shape[0])
                ai = arange_buf[:ni]
                for j in range(i + 1, n):
                    if centers is not None:
                        # Always allow nearby/co-facing cameras & loop closures (generous 4.5m & 95 deg Cone)
                        if float(np.dot(fwds[i], fwds[j])) < -0.10 or float(np.linalg.norm(centers[i] - centers[j])) > 4.5:
                            continue
                    dj = descs[j]
                    sim = di @ dj.T  # Exact FP32 GEMM (Ni, Nj)
                    v12, idx12 = torch.topk(sim, k=2, dim=1)
                    v21, idx21 = torch.topk(sim, k=2, dim=0)

                    best_j = idx12[:, 0]
                    mutual = idx21[0, best_j] == ai
                    # Exact two-way Lowe ratio + max L2 distance check matching COLMAP SiftMatcher
                    c12_1 = v12[:, 0]
                    c12_2 = v12[:, 1]
                    ok12 = (c12_1 >= min_cos) & ((1.0 - c12_1) <= ratio_sq * torch.clamp(1.0 - c12_2, min=1e-9))

                    c21_1 = v21[0, best_j]
                    c21_2 = v21[1, best_j]
                    ok21 = (c21_1 >= min_cos) & ((1.0 - c21_1) <= ratio_sq * torch.clamp(1.0 - c21_2, min=1e-9))

                    keep = mutual & ok12 & ok21
                    cnt = int(keep.sum().item())
                    if cnt >= 15:
                        qi = ai[keep]
                        qj = best_j[keep]
                        m_np = torch.stack([qi, qj], dim=1).to(torch.int32).cpu().numpy().astype(np.uint32)
                        matched_pairs.append((img_ids[i], img_ids[j], img_names[i], img_names[j], m_np))

        del descs, arange_buf
        torch.cuda.empty_cache()

        pairs_path = td / "gpu_pairs.txt"
        with pycolmap.Database.open(str(db_path)) as db:
            for id1, id2, _, _, m_np in matched_pairs:
                db.write_matches(id1, id2, m_np)
        pairs_path.write_text(
            "".join(f"{n1} {n2}\n" for _, _, n1, n2, _ in matched_pairs),
            encoding="utf8",
        )
        if matched_pairs:
            if on_progress:
                on_progress("ba_match", "正在几何校验特征匹配", 0.48)
            pycolmap.verify_matches(str(db_path), str(pairs_path))
        return True
    except Exception:
        pycolmap.match_exhaustive(str(db_path))
        return False


def _try_joint_ba(
    dataset_dir: Path,
    rows: list[dict],
    ba_vid_indices: list[int],
    still_indices: list[int],
    is_large_room: bool = False,
    check_cancel=None,
    on_progress=None,
) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Global Loop-Closure PyCOLMAP BA over dense video keyframes + 4K stills.

    Eliminates multi-minute ARKit loop-closure drift (e.g. 295 px -> ~1 px) and aligns
    4K stills into one metric-aligned coordinate frame. Never mixes raw ARKit poses with BA.
    """
    if len(ba_vid_indices) < 6:
        return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"enabled": False, "reason": "too_few_frames"}
    if not is_large_room and not still_indices:
        return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"enabled": False, "reason": "no_stills"}
    try:
        import pycolmap
    except Exception:
        return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"enabled": False, "reason": "no_pycolmap"}

    def _emit(detail: str, message: str, progress: float | None = None):
        if on_progress:
            on_progress(detail, message, progress)

    C_FLIP = np.diag([1.0, -1.0, -1.0])
    try:
        from tools.splat.refine import _ascii_tempdir
        n_ba = len(ba_vid_indices) + len(still_indices)
        with _ascii_tempdir(prefix="iroom-jba-") as td_str:
            td = Path(td_str)
            im_dir = td / "images"
            im_dir.mkdir()
            db_path = td / "db.sqlite"
            rec_dir = td / "sparse"
            rec_dir.mkdir()

            orig_poses_gl = {}
            cam_specs = {}

            _emit("ba_extract", f"正在提取图像特征（共 {n_ba} 张）", 0.10)
            for idx in ba_vid_indices:
                row = rows[idx]
                stem = row["photo"]
                fname = f"vid_{idx:04d}.jpg"
                shutil.copy2(dataset_dir / f"images/{stem}.jpg", im_dir / fname)
                c2w = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
                c2w[3, :] = [0, 0, 0, 1]
                orig_poses_gl[fname] = c2w
                ks = row["intrinsics"]
                cam_specs[fname] = (int(row["width"]), int(row["height"]), float(ks[0]), float(ks[4]), float(ks[6]), float(ks[7]))

            for idx in still_indices:
                row = rows[idx]
                stem = row["photo"]
                st = row["still"]
                fname = f"still_{idx:04d}.jpg"
                shutil.copy2(dataset_dir / f"stills/{stem}.jpg", im_dir / fname)
                c2w = np.array(st["pose"], dtype=np.float64).reshape(4, 4).T
                c2w[3, :] = [0, 0, 0, 1]
                orig_poses_gl[fname] = c2w
                ks = st["intrinsics"]
                cam_specs[fname] = (int(st["width"]), int(st["height"]), float(ks[0]), float(ks[4]), float(ks[6]), float(ks[7]))

            if check_cancel:
                check_cancel()
            fe_opts = pycolmap.FeatureExtractionOptions()
            fe_opts.max_image_size = 1600 if is_large_room else 2400
            fe_opts.sift.max_num_features = 3072 if is_large_room else 4096
            pycolmap.extract_features(
                str(db_path), str(im_dir),
                camera_mode=pycolmap.CameraMode.PER_IMAGE,
                camera_model="PINHOLE",
                extraction_options=fe_opts,
            )
            if check_cancel:
                check_cancel()
            with pycolmap.Database.open(str(db_path)) as db:
                for img in db.read_all_images():
                    if img.name not in cam_specs:
                        continue
                    w, h, fx, fy, cx, cy = cam_specs[img.name]
                    cam = db.read_camera(img.camera_id)
                    cam.model = pycolmap.CameraModelId.PINHOLE
                    cam.width, cam.height = w, h
                    cam.params = np.array([fx, fy, cx, cy], dtype=np.float64)
                    db.update_camera(cam)

            _emit("ba_match", f"正在匹配多视角特征（{n_ba} 张）", 0.30)
            _match_sift_gpu_or_cpu(
                db_path, td, pycolmap, orig_poses_gl=orig_poses_gl, is_large_room=is_large_room, on_progress=on_progress
            )
            if check_cancel:
                check_cancel()
            pipe_opts = pycolmap.IncrementalPipelineOptions()
            pipe_opts.ba_refine_focal_length = False
            pipe_opts.ba_refine_principal_point = False
            pipe_opts.ba_refine_extra_params = False
            if is_large_room:
                pipe_opts.mapper.init_min_num_inliers = 50
                pipe_opts.mapper.abs_pose_min_num_inliers = 20

            _emit("ba_map", f"正在执行全局闭环对齐（0 / {n_ba} 张）", 0.50)
            reg_seen = [0]
            stride = max(2, n_ba // 40)

            def _on_next_image():
                reg_seen[0] += 1
                cur = min(reg_seen[0], n_ba)
                if cur == 1 or cur % stride == 0 or cur == n_ba:
                    try:
                        _emit("ba_map", f"正在执行全局闭环对齐（已对齐 {cur} / {n_ba} 张）", 0.50 + 0.22 * (cur / max(1, n_ba)))
                    except Exception:
                        pass

            recs = pycolmap.incremental_mapping(
                str(db_path),
                str(im_dir),
                str(rec_dir),
                options=pipe_opts,
                next_image_callback=_on_next_image,
            )
            if check_cancel:
                check_cancel()
            if not recs:
                return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"enabled": False, "reason": "mapping_empty"}
            rec = max(recs.values(), key=lambda r: r.num_reg_images())
            _emit("ba_align", f"正在校准米制尺度（已对齐 {rec.num_reg_images()} 张）", 0.74)

            # Collect registered video cameras & verify healthy full-room coverage + low optical reprojection error
            src_c, dst_c = [], []
            for img in rec.images.values():
                if not img.has_pose or not img.name.startswith("vid_") or img.name not in orig_poses_gl:
                    continue
                src_c.append(np.asarray(img.projection_center(), dtype=np.float64))
                dst_c.append(orig_poses_gl[img.name][:3, 3])
            min_reg = max(6, int(round(len(ba_vid_indices) * (0.65 if is_large_room else 0.80))))
            mean_reproj = float(rec.compute_mean_reprojection_error())
            if len(src_c) < min_reg or mean_reproj > 2.2:
                return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {
                    "enabled": False, "reason": f"insufficient_ba_reg_{len(src_c)}_of_{len(ba_vid_indices)}_reproj_{mean_reproj:.2f}"
                }

            # Robust trimmed Sim3 alignment back to ARKit/RoomPlan metric frame (keeps <1.2px internal BA accuracy!)
            src_arr, dst_arr = np.asarray(src_c), np.asarray(dst_c)
            R_sim, s_sim, t_sim = _fit_sim3_umeyama(src_arr, dst_arr)
            aligned_c = (s_sim * (src_arr @ R_sim.T)) + t_sim
            errs = np.linalg.norm(aligned_c - dst_arr, axis=1)
            keep = errs <= np.percentile(errs, 75)
            if keep.sum() >= 6:
                R_sim, s_sim, t_sim = _fit_sim3_umeyama(src_arr[keep], dst_arr[keep])
                aligned_c = (s_sim * (src_arr @ R_sim.T)) + t_sim
                errs = np.linalg.norm(aligned_c - dst_arr, axis=1)
            med_mm = float(np.median(errs) * 1000.0)
            if not (np.isfinite(s_sim) and 1e-4 < s_sim < 1e4) or med_mm >= 150.0:
                return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {
                    "enabled": False, "reason": f"bad_sim3_scale_{s_sim:.4f}_med_{med_mm:.1f}mm"
                }

            # Calibrate metric scale directly against high-confidence LiDAR depth so optical
            # triangulation and LiDAR depth supervision have zero systematic scale bias.
            depth_ratios = []
            for img in rec.images.values():
                if not img.has_pose or not img.name.startswith("vid_"):
                    continue
                idx = int(img.name[4:8])
                row = rows[idx]
                depth_path = dataset_dir / f"depth/{row['photo']}.bin"
                if not depth_path.is_file():
                    continue
                z_d, c_d = _load_depth_buffer(depth_path.read_bytes(), row["depthWidth"], row["depthHeight"])
                dw, dh = row["depthWidth"], row["depthHeight"]
                M_cv = img.cam_from_world().matrix()
                for p2d in img.points2D:
                    if not p2d.has_point3D():
                        continue
                    p3 = rec.points3D[p2d.point3D_id]
                    if p3.error > 1.5:
                        continue
                    zc = float(M_cv[2, :3] @ p3.xyz + M_cv[2, 3])
                    if zc <= 0.1:
                        continue
                    u = int(round(p2d.xy[0] * dw / row["width"]))
                    v = int(round(p2d.xy[1] * dh / row["height"]))
                    if 0 <= u < dw and 0 <= v < dh and c_d[v, u] == 2 and 0.3 < z_d[v, u] < 5.0:
                        depth_ratios.append(float(z_d[v, u]) / zc)
            if len(depth_ratios) >= 100:
                s_lid = float(np.median(depth_ratios))
                if 0.85 * s_sim < s_lid < 1.15 * s_sim:
                    src_ref = src_arr[keep] if keep.sum() >= 6 else src_arr
                    dst_ref = dst_arr[keep] if keep.sum() >= 6 else dst_arr
                    s_sim = s_lid
                    t_sim = dst_ref.mean(0) - s_sim * (R_sim @ src_ref.mean(0))

            ba_poses = {}
            for img in rec.images.values():
                if not img.has_pose:
                    continue
                M_cv = img.cam_from_world().matrix()
                R_cv, t_cv = M_cv[:, :3], M_cv[:, 3]
                c_col = -R_cv.T @ t_cv
                M = np.eye(4, dtype=np.float64)
                M[:3, :3] = R_sim @ R_cv.T @ C_FLIP
                M[:3, 3] = s_sim * (R_sim @ c_col) + t_sim
                ba_poses[img.name] = M

            opt_xyz, opt_rgb = [], []
            for p3 in rec.points3D.values():
                if p3.track.length() < 3 or p3.error >= 1.5:
                    continue
                pw = s_sim * (R_sim @ np.asarray(p3.xyz, dtype=np.float64)) + t_sim
                opt_xyz.append(pw)
                opt_rgb.append(np.asarray(p3.color, dtype=np.uint8))
            ox = np.asarray(opt_xyz, dtype=np.float32) if opt_xyz else np.zeros((0, 3), dtype=np.float32)
            oc = np.asarray(opt_rgb, dtype=np.uint8) if opt_rgb else np.zeros((0, 3), dtype=np.uint8)
            return ba_poses, ox, oc, {
                "enabled": True,
                "registered": int(rec.num_reg_images()),
                "registered_vid": int(len(src_c)),
                "total": int(len(orig_poses_gl)),
                "mean_reproj_px": round(mean_reproj, 3),
                "arkit_drift_removed_med_mm": round(med_mm, 1),
                "optical_points": int(len(ox)),
            }
    except Exception as exc:
        if type(exc).__name__ == "Cancelled":
            raise
        return {}, np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), {"enabled": False, "reason": str(exc)}


def _select_training_indices(rows: list[dict], max_frames: int = 96) -> list[int]:
    """Uniformly cover the entire capture trajectory (never front-loaded)."""
    n = len(rows)
    if n <= max_frames:
        return list(range(n))
    return sorted({int(i) for i in np.linspace(0, n - 1, max_frames)})


def prepare_metal_dataset(dataset_dir: Path, metal_ds: Path, max_frames: int = 100, check_cancel=None, on_progress=None) -> dict:
    """Convert unpacked RGB-D v2 `dataset_dir` into MetalE03Trainer binary dataset."""
    def _emit(detail: str, message: str, progress: float | None = None):
        if on_progress:
            on_progress(detail, message, progress)

    metal_ds.mkdir(parents=True, exist_ok=True)
    cap = json.loads((dataset_dir / "capture.json").read_text(encoding="utf8"))
    rows = cap["frames"]
    is_large_room = len(rows) > 56

    # Dense sequential backbone for loop-closure BA (up to 200 video frames + 40 uniform 4K stills)
    ba_vid_indices = _select_training_indices(rows, max_frames=200 if is_large_room else 48)
    all_stills = [i for i, r in enumerate(rows) if "still" in r and (dataset_dir / f"stills/{r['photo']}.jpg").is_file()]
    if len(all_stills) > 40:
        still_ba_indices = [all_stills[int(j)] for j in np.linspace(0, len(all_stills) - 1, 40)]
    else:
        still_ba_indices = all_stills
    if check_cancel:
        check_cancel()

    # Run Loop-Closure Global BA (eliminates multi-minute ARKit drift & aligns 4K stills)
    ba_poses, opt_xyz, opt_rgb, ba_info = _try_joint_ba(
        dataset_dir,
        rows,
        ba_vid_indices,
        still_ba_indices,
        is_large_room=is_large_room,
        check_cancel=check_cancel,
        on_progress=on_progress,
    )
    if check_cancel:
        check_cancel()

    # Choose training video frames: if BA succeeded, use ONLY BA-registered frames (ZERO drift mixing!);
    # otherwise fall back cleanly to uniform ARKit frames.
    if ba_info.get("enabled"):
        reg_vid = [i for i in ba_vid_indices if f"vid_{i:04d}.jpg" in ba_poses]
        cap_vid = max_frames if is_large_room else 48
        if len(reg_vid) > cap_vid:
            train_indices = [reg_vid[int(j)] for j in np.linspace(0, len(reg_vid) - 1, cap_vid)]
        else:
            train_indices = reg_vid
        still_indices = [i for i in still_ba_indices if f"still_{i:04d}.jpg" in ba_poses]
    else:
        train_indices = _select_training_indices(rows, max_frames=max_frames if is_large_room else 48)
        still_indices = []

    # Build hole-free initial LiDAR cloud using loop-closed BA poses when BA succeeded!
    _emit("cloud", "正在融合深度与光学点云", 0.78)
    raw_ply = dataset_dir / "points3d.ply"
    if is_large_room or ba_info.get("enabled") or not raw_ply.is_file():
        lid_ply = metal_ds / "lidar_init.ply"
        _backproject_cloud(
            dataset_dir, rows, train_indices, lid_ply,
            base_ply=raw_ply if (raw_ply.is_file() and not ba_info.get("enabled")) else None,
            vox=0.020 if is_large_room else 0.015,
            max_pts=55000 if is_large_room else 40000,
            pose_map=ba_poses if ba_info.get("enabled") else None,
        )
    else:
        lid_ply = raw_ply

    fusion = _fuse_optical_lidar_cloud(lid_ply, opt_xyz, opt_rgb, metal_ds / "points3d.ply")

    # Target RGB-D resolution: 1280x960 for large rooms (100 frames in ~4.5 GiB RAM);
    # native 1920x1440 for focused <=56-frame scans. 4K stills always use native 1:1 pixels!
    target_long = 1280 if is_large_room else 1920

    views = []
    n_train = max(1, len(train_indices))
    view_stride = max(1, n_train // 12)
    _emit("views", f"正在准备训练视图（0 / {len(train_indices)}）", 0.82)
    for k, idx in enumerate(train_indices):
        if check_cancel:
            check_cancel()
        if k == 0 or (k + 1) % view_stride == 0 or k + 1 == len(train_indices):
            _emit("views", f"正在准备训练视图（{k + 1} / {len(train_indices)}）", 0.82 + 0.11 * (k + 1) / n_train)
        row = rows[idx]
        stem = row["photo"]
        z_low, c_low = _load_depth_buffer((dataset_dir / f"depth/{stem}.bin").read_bytes(), row["depthWidth"], row["depthHeight"])
        dw, dh = row["depthWidth"], row["depthHeight"]
        fx_d, fy_d, cx_d, cy_d = _scale_intrinsics(row["intrinsics"], row["width"], row["height"], dw, dh)
        safe_c2 = _depth_discontinuity_mask(z_low, c_low, min_conf=2)
        n_low, planar_low = _depth_to_normals(z_low, safe_c2, fx_d, fy_d, cx_d, cy_d)

        c2w_raw = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
        c2w_raw[3, :] = [0, 0, 0, 1]
        c2w = ba_poses[f"vid_{idx:04d}.jpg"] if ba_info.get("enabled") else c2w_raw
        w2c = [float(x) for x in np.linalg.inv(c2w).astype(np.float32).T.ravel()]

        with Image.open(dataset_dir / f"images/{stem}.jpg") as im:
            rgb_im = im.convert("RGB")
            ow, oh = rgb_im.size
            if max(ow, oh) > target_long:
                scale = target_long / float(max(ow, oh))
                rw = max(16, (int(round(ow * scale)) // 16) * 16)
                rh = max(16, (int(round(oh * scale)) // 16) * 16)
                rgb_im = rgb_im.resize((rw, rh), Image.Resampling.LANCZOS)
            else:
                rw, rh = ow, oh
            rgb_f32 = np.asarray(rgb_im, dtype=np.float32) / 255.0

        edge_w = _image_edge_weight(rgb_f32)
        rgb_edge = np.concatenate([rgb_f32, edge_w[..., None]], axis=-1).astype("<f4")
        z_hi = _upsample_nearest(np.where(np.isfinite(z_low), z_low, 0.0).astype("<f4"), rh, rw)
        m_hi = _upsample_nearest(safe_c2, rh, rw).astype(np.uint8)
        n_hi = _upsample_nearest(n_low, rh, rw)
        pl_hi = _upsample_nearest(planar_low, rh, rw).astype(np.float32)
        norm_plan = np.concatenate([n_hi, pl_hi[..., None]], axis=-1).astype("<f4")

        re_name, z_name, m_name, n_name = f"re_{k:03d}.bin", f"z_{k:03d}.bin", f"m_{k:03d}.bin", f"n_{k:03d}.bin"
        (metal_ds / re_name).write_bytes(rgb_edge.tobytes())
        (metal_ds / z_name).write_bytes(z_hi.tobytes())
        (metal_ds / m_name).write_bytes(m_hi.tobytes())
        (metal_ds / n_name).write_bytes(norm_plan.tobytes())

        fx_r, fy_r, cx_r, cy_r = _scale_intrinsics(row["intrinsics"], row["width"], row["height"], rw, rh)
        views.append(dict(
            w=rw, h=rh, fx=fx_r, fy=fy_r, cx=cx_r, cy=cy_r,
            rgb_edge_file=re_name, depth_file=z_name, mask_file=m_name, normal_file=n_name,
            is_still=False, view_col_major=w2c,
        ))

    # Add native 1:1 4K still crops for every BA-registered still!
    still_crops_added = 0
    zero_written = {}
    crops_per_still = 3 if is_large_room else 4
    if ba_info.get("enabled"):
        n_stills = max(1, len(still_indices))
        for si, idx in enumerate(still_indices):
            if check_cancel:
                check_cancel()
            sfname = f"still_{idx:04d}.jpg"
            if sfname not in ba_poses:
                continue
            _emit("stills", f"正在切分 4K 高清静帧（{si + 1} / {len(still_indices)}）", 0.93 + 0.06 * (si + 1) / n_stills)
            row = rows[idx]
            stem = row["photo"]
            st = row["still"]
            c2w = ba_poses[sfname]
            w2c = [float(x) for x in np.linalg.inv(c2w).astype(np.float32).T.ravel()]
            with Image.open(dataset_dir / f"stills/{stem}.jpg") as sim:
                st_rgb = np.asarray(sim.convert("RGB"))
            crops = _select_high_detail_still_crops(st_rgb, crop_w=960, crop_h=720, max_crops=crops_per_still)
            ks_s = st["intrinsics"]
            for ci, (x0, y0, cw, ch) in enumerate(crops):
                zkey = (cw, ch)
                if zkey not in zero_written:
                    zz, zm, zn = f"zero_z_{cw}x{ch}.bin", f"zero_m_{cw}x{ch}.bin", f"zero_n_{cw}x{ch}.bin"
                    (metal_ds / zz).write_bytes(np.zeros((ch, cw), dtype="<f4").tobytes())
                    (metal_ds / zm).write_bytes(np.zeros((ch, cw), dtype=np.uint8).tobytes())
                    (metal_ds / zn).write_bytes(np.zeros((ch, cw, 4), dtype="<f4").tobytes())
                    zero_written[zkey] = (zz, zm, zn)
                zz, zm, zn = zero_written[zkey]
                crop_rgb = st_rgb[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32) / 255.0
                edge_w = _image_edge_weight(crop_rgb)
                re_name = f"still_{idx:04d}_c{ci}.bin"
                (metal_ds / re_name).write_bytes(np.concatenate([crop_rgb, edge_w[..., None]], axis=-1).astype("<f4").tobytes())
                views.append(dict(
                    w=cw, h=ch, fx=float(ks_s[0]), fy=float(ks_s[4]),
                    cx=float(ks_s[6] - x0), cy=float(ks_s[7] - y0),
                    rgb_edge_file=re_name, depth_file=zz, mask_file=zm, normal_file=zn,
                    is_still=True, view_col_major=w2c,
                ))
                still_crops_added += 1

    (metal_ds / "views.json").write_text(json.dumps(views, indent=2), encoding="utf8")
    return {
        "frames": len(train_indices),
        "raw_frames": len(rows),
        "is_large_room": is_large_room,
        "init_pts": int(fusion["total_pts"]),
        "still_crops": still_crops_added,
        "joint_ba": ba_info,
        "fusion": fusion,
    }


def run_metal_training(
    dataset_dir: Path,
    work_dir: Path,
    steps: int = 1500,
    seed: int = 42,
    check_cancel=None,
    on_prepare=None,
    on_train_start=None,
    on_progress=None,
    stop_event: threading.Event | None = None,
    cache_dir: Path | None = None,
) -> tuple[Path, Path, dict]:
    """Run full M5-selected Apple Silicon Metal textured surfel training."""
    trainer_bin, shader_path = ensure_metal_trainer_binary(cache_dir=cache_dir)
    if check_cancel:
        check_cancel()

    metal_ds = work_dir / "metal_ds"
    prep_info = prepare_metal_dataset(dataset_dir, metal_ds, check_cancel=check_cancel, on_progress=on_prepare)
    if check_cancel:
        check_cancel()

    exports = work_dir / "exports"
    exports.mkdir(parents=True, exist_ok=True)
    # Automatically ensure full-room scans get enough passes per view (never under-train 96-frame rooms at 1500 steps)
    is_large = bool(prep_info.get("is_large_room", False))
    n_vid = int(prep_info.get("frames", 1))
    effective_steps = max(steps, min(5000, n_vid * 48)) if (is_large and steps >= 500) else steps
    ply_out = exports / f"model_{effective_steps}.ply"
    tex_out = exports / f"model_{effective_steps}.itex"
    stats_out = exports / "stats.json"

    # Proven schedule: adaptive max_splats so densification is never starved by initial LiDAR cloud size
    has_stills = prep_info["still_crops"] > 0
    init_pts = int(prep_info.get("init_pts", 20000))
    max_splats = min(135000, max(95000, init_pts + 45000)) if is_large else max(50000, init_pts + 15000)

    if effective_steps >= 600:
        if is_large:
            # Give full 360-degree loop-closed rooms balanced Stage-1 geometry (~50%) + Stage-2 4K texture (~50%)
            tex_start = int(round(effective_steps * 0.50))
            refine_stop = int(round(effective_steps * 0.44))
            depth_decay = int(round(effective_steps * 0.22))
            lr_tex = "0.020" if has_stills else "0.015"
        else:
            tex_start = int(round(effective_steps * 0.30))
            refine_stop = int(round(effective_steps * 0.27))
            depth_decay = int(round(effective_steps * 0.10))
            lr_tex = "0.022"
    else:
        tex_start = max(20, effective_steps // 2)
        refine_stop = max(10, int(round(effective_steps * 0.40)))
        depth_decay = max(10, int(round(effective_steps * 0.20)))
        lr_tex = "0.022"

    cmd = [
        str(trainer_bin),
        "--mode", "train",
        "--shader", str(shader_path),
        "--dataset", str(metal_ds),
        "--out", str(ply_out),
        "--out-tex", str(tex_out),
        "--stats", str(stats_out),
        "--steps", str(effective_steps),
        "--seed", str(seed),
        "--sh-degree", "3",
        "--max-splats", str(max_splats),
        "--init-scale", "0.006" if is_large else "0.0045",
        "--surfel-init",
        "--surfel-flat-ratio", "0.10" if is_large else "0.08",
        "--split-scale-thresh", "0.009" if is_large else "0.0065",
        "--max-per-refine", "6000" if is_large else "5000",
        "--depth-lambda", "0.14" if is_large else "0.12",
        "--free-lambda", "0.55" if is_large else "0.60",
        "--tight-lambda", "0.0",
        "--normal-lambda", "0.14" if is_large else "0.15",
        "--surf-normal-lambda", "0.025",
        "--normal-edge-min", "0.0",
        "--scale-flat-lambda", "0.14" if is_large else "0.15",
        "--scale-max-lambda", "0.25",
        "--scale-max-thresh", "0.075" if is_large else "0.065",
        "--use-edge-weight", "1",
        "--depth-decay-start", str(depth_decay),
        "--refine-stop", str(refine_stop),
        "--reset-opac-step", "0",
        "--still-prob", ("0.48" if is_large else "0.60") if has_stills else "0.0",
        "--tex-res", "16",
        "--tex-start", str(tex_start),
        "--lr-tex", lr_tex,
        "--tex-freeze-geom",
    ]

    log_path = work_dir / "metal_trainer.log"
    with (
        log_path.open("wb") as log,
        log_path.open("rb") as reader,
        subprocess.Popen(
            cmd,
            cwd=work_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        ) as proc,
    ):
        if on_train_start:
            on_train_start(effective_steps)
        try:
            while proc.poll() is None:
                if stop_event is not None:
                    stop_event.wait(0.3)
                else:
                    threading.Event().wait(0.3)
                if check_cancel:
                    check_cancel()
                chunk = reader.read()
                if chunk and on_progress:
                    matches = re.findall(rb"step\s+(\d+)\s+\|\s+splats=\s*(\d+)", chunk)
                    if matches:
                        step_i, splat_n = map(int, matches[-1])
                        on_progress(step_i, splat_n)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if check_cancel:
        check_cancel()
    if proc.returncode or not ply_out.is_file() or not tex_out.is_file():
        raise RuntimeError(f"Metal 重建未生成最终模型（退出码 {proc.returncode}），请查看任务目录的 metal_trainer.log")

    stats = json.loads(stats_out.read_text(encoding="utf8")) if stats_out.is_file() else {}
    stats["prepare"] = prep_info
    return ply_out, tex_out, stats
