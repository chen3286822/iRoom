"""Controlled E06-pre HD texture, fine local densification, and 4032x3024 still ablation on E03 geometry."""
import argparse
import hashlib
import io
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from tools.experiments.depth_priors import (
    depth_discontinuity_mask,
    depth_to_normals,
    evaluate_e03_frame,
    load_depth_buffer,
    measure_edge_width_10_90,
    scale_intrinsics,
    sobel_magnitude,
    upsample_nearest_grid,
)
from tools.experiments.run_depth_e03 import (
    _colorize_depth,
    _colorize_depth_err,
    _colorize_floaters,
    _image_edge_weight,
    _open_scan_zip,
)
from tools.experiments.score_poses import score
from tools.splat.ply_to_splat import convert_ply_to_splat
from tools.studio.core import bundled_brush

ROOT = Path(__file__).resolve().parents[2]

# Fixed detail/text ROI in native 1920x1440 landscape image coordinates [x0, y0, x1, y1]
# (multiples of 8 for exact 8x8 block SSIM; evaluated identically across all arms).
# Note: 03 and 05 were captured in portrait (rotate 270 deg CCW = 90 deg CW makes text upright).
SCENE_ROIS = {
    "03": dict(roi=[720, 200, 1280, 760], gt_text="医用外科口罩说明书INSTRUCTIONFORUSE", rotate_ccw=270),
    "04": dict(roi=[440, 640, 1080, 1120], gt_text="", rotate_ccw=0),
    "05": dict(roi=[760, 440, 1320, 1000], gt_text="医用外科口罩说明书INSTRUCTIONFORUSE", rotate_ccw=270),
}

HD_ARMS = {
    "plain_jba_eq": dict(
        label="等体积普通高斯 (Joint-BA + 4K 静态, 无纹理)",
        ds_key="jba_stills_1920",
        steps_scale=1.0,
        max_splats=200000,
        init_scale=0.0045,
        surfel_init=True,
        surfel_flat_ratio=0.08,
        split_scale_thresh=0.0050,
        max_per_refine=18000,
        depth_lambda=0.12,
        free_lambda=0.60,
        tight_lambda=0.0,
        normal_lambda=0.15,
        surf_normal_lambda=0.025,
        normal_edge_min=0.0,
        scale_flat_lambda=0.15,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=150,
        refine_stop=950,
        reset_opac_step=0,
        still_prob=0.60,
        tex_res=0,
        tex_start=0,
        lr_tex=0.0,
        tex_freeze_geom=False,
    ),
    "tex16_stills_raw": dict(
        label="E06 16×16 纹理面片 (原始 ARKit + 4K 静态)",
        ds_key="stills_raw_1920",
        steps_scale=1.0,
        max_splats=50000,
        init_scale=0.0045,
        surfel_init=True,
        surfel_flat_ratio=0.08,
        split_scale_thresh=0.0065,
        max_per_refine=5000,
        depth_lambda=0.12,
        free_lambda=0.60,
        tight_lambda=0.0,
        normal_lambda=0.15,
        surf_normal_lambda=0.025,
        normal_edge_min=0.0,
        scale_flat_lambda=0.15,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=150,
        refine_stop=400,
        reset_opac_step=0,
        still_prob=0.60,
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    ),
    "tex16_rgbd_jba": dict(
        label="E06 16×16 纹理面片 (Joint-BA, 仅 1920 RGB-D)",
        ds_key="jba_rgbd_1920",
        steps_scale=1.0,
        max_splats=50000,
        init_scale=0.0045,
        surfel_init=True,
        surfel_flat_ratio=0.08,
        split_scale_thresh=0.0065,
        max_per_refine=5000,
        depth_lambda=0.12,
        free_lambda=0.60,
        tight_lambda=0.0,
        normal_lambda=0.15,
        surf_normal_lambda=0.025,
        normal_edge_min=0.0,
        scale_flat_lambda=0.15,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=150,
        refine_stop=400,
        reset_opac_step=0,
        still_prob=0.0,
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    ),
    "tex16_stills_jba": dict(
        label="E06 16×16 纹理面片 (Joint-BA + 光电融合 + 4K 静态)",
        ds_key="jba_stills_1920",
        steps_scale=1.0,
        max_splats=50000,
        init_scale=0.0045,
        surfel_init=True,
        surfel_flat_ratio=0.08,
        split_scale_thresh=0.0065,
        max_per_refine=5000,
        depth_lambda=0.12,
        free_lambda=0.60,
        tight_lambda=0.0,
        normal_lambda=0.15,
        surf_normal_lambda=0.025,
        normal_edge_min=0.0,
        scale_flat_lambda=0.15,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=150,
        refine_stop=400,
        reset_opac_step=0,
        still_prob=0.60,
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    ),
    "e07_no_lidar": dict(
        label="E07 留一: 去除 E03 LiDAR 深度/去漂浮/法向约束",
        ds_key="jba_stills_1920",
        steps_scale=1.0,
        max_splats=50000,
        init_scale=0.0045,
        surfel_init=False,
        surfel_flat_ratio=1.0,
        split_scale_thresh=0.0065,
        max_per_refine=5000,
        depth_lambda=0.0,
        free_lambda=0.0,
        tight_lambda=0.0,
        normal_lambda=0.0,
        surf_normal_lambda=0.0,
        normal_edge_min=0.0,
        scale_flat_lambda=0.0,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=0,
        refine_stop=400,
        reset_opac_step=0,
        still_prob=0.60,
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    ),
    "e07_compact_sh0": dict(
        label="E07 留一: 去除 SH1..3 (紧凑 IRGS v3 SH0 + 16×16)",
        ds_key="jba_stills_1920",
        steps_scale=1.0,
        sh_degree=0,
        max_splats=50000,
        init_scale=0.0045,
        surfel_init=True,
        surfel_flat_ratio=0.08,
        split_scale_thresh=0.0065,
        max_per_refine=5000,
        depth_lambda=0.12,
        free_lambda=0.60,
        tight_lambda=0.0,
        normal_lambda=0.15,
        surf_normal_lambda=0.025,
        normal_edge_min=0.0,
        scale_flat_lambda=0.15,
        scale_max_lambda=0.25,
        scale_max_thresh=0.065,
        depth_decay_start=150,
        refine_stop=400,
        reset_opac_step=0,
        still_prob=0.60,
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    ),
}


def build_hd_binaries(bin_dir: Path):
    bin_dir.mkdir(parents=True, exist_ok=True)
    trainer_bin = bin_dir / "e03_trainer"
    if not trainer_bin.exists():
        subprocess.run(
            ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/MetalE03Trainer.swift"), "-o", str(trainer_bin)],
            check=True,
        )
    render_bin = bin_dir / "render_depth"
    shader_copy = bin_dir / "shader.metal"
    if not render_bin.exists():
        src = (ROOT / "iOS/iRoom/SplatView.swift").read_text()
        uniforms = src[src.index("struct SplatUniforms"):].split("\n}", 1)[0] + "\n}\n"
        shader_copy.write_text(src.split('let src = """', 1)[1].split('"""', 1)[0])
        harness = (ROOT / "AITest/Integration/SplatMetal.swift").read_text().split("for (version,", 1)[0]
        harness = harness.replace("width: 128, height: 128", "width: 640, height: 480")
        (bin_dir / "render_main.swift").write_text(
            uniforms + harness + (ROOT / "tools/experiments/RenderDepthViews.swift").read_text()
        )
        subprocess.run(["xcrun", "swiftc", "-O", "render_main.swift", "-o", str(render_bin)], cwd=bin_dir, check=True)
    ocr_bin = bin_dir / "vision_ocr"
    if not ocr_bin.exists():
        subprocess.run(
            ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/VisionOCR.swift"), "-o", str(ocr_bin)],
            check=True,
        )
    return trainer_bin, render_bin, shader_copy, ocr_bin


def _normalize_ocr_text(text: str) -> str:
    return "".join(ch.upper() for ch in text if not ch.isspace())


def char_accuracy(pred: str, ref: str) -> float:
    """Levenshtein-based character accuracy in [0, 1] without any generative correction."""
    a, b = _normalize_ocr_text(pred), _normalize_ocr_text(ref)
    if not b:
        return 0.0
    if not a:
        return 0.0
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if ca == cb else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    dist = dp[-1]
    return float(max(0.0, 1.0 - dist / len(b)))


def align_still_pose_pnp(row: dict, rgb_bytes: bytes, depth_bytes: bytes, still_bytes: bytes, sift):
    """Rigidly align a training still pose to its linked training RGB-D frame via SIFT + reliable LiDAR PnP.

    Strictly uses only the linked training frame (zero evaluation data). Falls back to raw pose if
    inliers < 12 or reprojection error does not improve.
    """
    import pycolmap
    from tools.studio.check_stills import compare, features, matches, reliable_depth

    src, a = features(sift, rgb_bytes)
    dst, b = features(sift, still_bytes)
    i, j = matches(a, b)
    good, depth = reliable_depth(row, depth_bytes, src[i])
    raw_stats = compare(row, src[i[good]], dst[j[good]], depth)
    raw_px = raw_stats.get("pose_px")
    st = row["still"]
    raw_c2w = np.array(st["pose"], dtype=np.float64).reshape(4, 4).T
    diag = dict(matches=int(len(good)), raw_px=raw_px, pnp_px=raw_px, inliers=0, dt_mm=0.0, used_pnp=False)
    if len(good) < 12 or raw_px is None:
        return raw_c2w, diag

    pose = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
    k = row["intrinsics"]
    xy = src[i[good]]
    pts_cam = np.column_stack(((xy[:, 0] - k[6]) / k[0], (k[7] - xy[:, 1]) / k[4], -np.ones(len(xy)))) * depth[:, None]
    pts_world = pts_cam @ pose[:3, :3].T + pose[:3, 3]

    ks = st["intrinsics"]
    cam = pycolmap.Camera(
        model="PINHOLE", width=st["width"], height=st["height"], params=[ks[0], ks[4], ks[6], ks[7]]
    )
    pnp_opts = pycolmap.AbsolutePoseEstimationOptions()
    pnp_opts.ransac.max_error = 6.0
    ans = pycolmap.estimate_and_refine_absolute_pose(dst[j[good]], pts_world, cam, pnp_opts)
    if ans is None or ans["num_inliers"] < 12:
        return raw_c2w, diag

    c_from_w_cv = ans["cam_from_world"].matrix()
    flip = np.diag([1.0, -1.0, -1.0])
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = flip @ c_from_w_cv[:, :3]
    w2c[:3, 3] = flip @ c_from_w_cv[:, 3]
    c2w = np.linalg.inv(w2c)
    al_row = dict(row, still=dict(st, pose=c2w.T.ravel().tolist()))
    al_stats = compare(al_row, src[i[good]], dst[j[good]], depth)
    pnp_px = al_stats.get("pose_px")
    if pnp_px is None or pnp_px >= raw_px:
        return raw_c2w, diag

    dt_mm = float(np.linalg.norm(c2w[:3, 3] - raw_c2w[:3, 3]) * 1000.0)
    diag.update(pnp_px=pnp_px, inliers=int(ans["num_inliers"]), dt_mm=dt_mm, used_pnp=True)
    return c2w, diag


def select_high_detail_still_crops(still_rgb: np.ndarray, crop_w: int = 960, crop_h: int = 720, max_crops: int = 4):
    """Select native 1:1 4K pixel sub-windows strictly from the training still's own Sobel energy."""
    H, W = still_rgb.shape[:2]
    # Downsample 4x purely to score gradient energy fast without touching crop pixels
    small = np.asarray(Image.fromarray(still_rgb).resize((W // 4, H // 4), Image.Resampling.BILINEAR))
    mag, _, _ = sobel_magnitude(small)
    cw, ch = crop_w // 4, crop_h // 4
    sx, sy = cw // 2, ch // 2
    candidates = []
    for y0 in range(0, mag.shape[0] - ch + 1, sy):
        for x0 in range(0, mag.shape[1] - cw + 1, sx):
            energy = float(np.mean(mag[y0:y0 + ch, x0:x0 + cw] ** 2))
            candidates.append((energy, x0 * 4, y0 * 4))
    candidates.sort(key=lambda t: -t[0])

    chosen = []
    for energy, x0, y0 in candidates:
        if len(chosen) >= max_crops:
            break
        # Non-maximum suppression: IoU / overlap < 0.25 with already chosen crops
        overlap = False
        for _, cx0, cy0 in chosen:
            ix = max(0, min(x0 + crop_w, cx0 + crop_w) - max(x0, cx0))
            iy = max(0, min(y0 + crop_h, cy0 + crop_h) - max(y0, cy0))
            if (ix * iy) / float(crop_w * crop_h) > 0.25:
                overlap = True
                break
        if not overlap:
            chosen.append((energy, x0, y0))
    return [(x0, y0, crop_w, crop_h) for _, x0, y0 in chosen]


def _write_fused_cloud(lid_ply: Path, opt_xyz: np.ndarray, opt_rgb: np.ndarray, out_ply: Path, vox: float = 0.025):
    """Fuse sub-pixel optical triangulated 3D points with LiDAR background points outside optical neighborhoods."""
    raw = lid_ply.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr = raw[:hdr_end].decode("ascii")
    n_lid = [int(l.split()[2]) for l in hdr.splitlines() if l.startswith("element vertex")][0]
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    lid = np.frombuffer(raw, dtype=dt, offset=hdr_end, count=n_lid)
    lid_xyz = np.stack([lid["x"], lid["y"], lid["z"]], axis=-1).astype(np.float64)
    lid_rgb = np.stack([lid["r"], lid["g"], lid["b"]], axis=-1).astype(np.uint8)

    if len(opt_xyz) > 0:
        opt_v = np.floor(opt_xyz / vox).astype(np.int64)
        occ = set()
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dz in (-2, -1, 0, 1, 2):
                    shifted = opt_v + np.array([dx, dy, dz], dtype=np.int64)
                    for row in shifted:
                        occ.add((int(row[0]), int(row[1]), int(row[2])))
        lid_v = np.floor(lid_xyz / vox).astype(np.int64)
        keep_lid = np.array([(int(r[0]), int(r[1]), int(r[2])) not in occ for r in lid_v], dtype=bool)
        all_xyz = np.concatenate([opt_xyz, lid_xyz[keep_lid]], axis=0).astype(np.float32)
        all_rgb = np.concatenate([opt_rgb, lid_rgb[keep_lid]], axis=0).astype(np.uint8)
        kept_lid = int(keep_lid.sum())
    else:
        all_xyz = lid_xyz.astype(np.float32)
        all_rgb = lid_rgb.astype(np.uint8)
        kept_lid = len(lid_xyz)

    out_arr = np.empty(len(all_xyz), dtype=dt)
    out_arr["x"], out_arr["y"], out_arr["z"] = all_xyz[:, 0], all_xyz[:, 1], all_xyz[:, 2]
    out_arr["r"], out_arr["g"], out_arr["b"] = all_rgb[:, 0], all_rgb[:, 1], all_rgb[:, 2]
    hdr_out = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(all_xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    ).encode("ascii")
    out_ply.write_bytes(hdr_out + out_arr.tobytes())
    return dict(optical_pts=int(len(opt_xyz)), lidar_kept_pts=kept_lid, total_pts=int(len(all_xyz)))


def run_joint_training_ba(zf, rows: list[dict], plan: dict, safe_still_indices: list[int]):
    """Run strictly training-only PyCOLMAP incremental BA over training RGB-D frames + safe training stills."""
    import pycolmap

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        img_dir = td / "images"
        img_dir.mkdir()
        db_path = td / "db.sqlite"

        train_meta = {}
        for ti in plan["train"]:
            if ti in plan["evaluation"] or ti in plan["excluded"]:
                raise ValueError("Split leakage detected in joint BA")
            row = rows[ti]
            stem = row["photo"]
            fname = f"vid_{ti:04d}.jpg"
            (img_dir / fname).write_bytes(zf.read(f"images/{stem}.jpg"))
            c2w = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
            c2w[3, :] = [0, 0, 0, 1]
            train_meta[fname] = ("vid", ti, row["width"], row["height"], row["intrinsics"], c2w)

        for ti in safe_still_indices:
            if ti in plan["evaluation"] or ti in plan["excluded"]:
                raise ValueError("Still leakage detected in joint BA")
            row = rows[ti]
            st = row["still"]
            stem = row["photo"]
            sfname = f"still_{ti:04d}.jpg"
            (img_dir / sfname).write_bytes(zf.read(f"stills/{stem}.jpg"))
            st_c2w = np.array(st["pose"], dtype=np.float64).reshape(4, 4).T
            st_c2w[3, :] = [0, 0, 0, 1]
            train_meta[sfname] = ("still", ti, st["width"], st["height"], st["intrinsics"], st_c2w)

        ext_opts = pycolmap.FeatureExtractionOptions()
        ext_opts.max_image_size = 2400
        ext_opts.sift.max_num_features = 4096
        pycolmap.extract_features(
            str(db_path), str(img_dir),
            camera_mode=pycolmap.CameraMode.PER_IMAGE,
            camera_model="PINHOLE",
            extraction_options=ext_opts,
        )
        with pycolmap.Database.open(str(db_path)) as db:
            for img in db.read_all_images():
                _, _, ow, oh, ks, _ = train_meta[img.name]
                cam = db.read_camera(img.camera_id)
                cam.model = pycolmap.CameraModelId.PINHOLE
                cam.width, cam.height = int(ow), int(oh)
                cam.params = np.array([float(ks[0]), float(ks[4]), float(ks[6]), float(ks[7])], dtype=np.float64)
                db.update_camera(cam)

        pycolmap.match_exhaustive(str(db_path))
        map_opts = pycolmap.IncrementalPipelineOptions()
        map_opts.ba_refine_focal_length = False
        map_opts.ba_refine_principal_point = False
        map_opts.ba_refine_extra_params = False
        recs = pycolmap.incremental_mapping(str(db_path), str(img_dir), str(td / "sparse"), options=map_opts)
        if not recs:
            return {}, np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8), dict(ok=False, registered=0, total=len(train_meta))

        rec = max(recs.values(), key=lambda r: r.num_reg_images())
        col_c, ark_c = [], []
        for img in rec.images.values():
            if img.has_pose and train_meta[img.name][0] == "vid":
                col_c.append(img.projection_center())
                ark_c.append(train_meta[img.name][5][:3, 3])
        if len(col_c) < 3:
            return {}, np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8), dict(ok=False, registered=len(col_c), total=len(train_meta))

        col_c, ark_c = np.array(col_c), np.array(ark_c)
        mu_c, mu_a = col_c.mean(0), ark_c.mean(0)
        xc, xa = col_c - mu_c, ark_c - mu_a
        U, S, Vt = np.linalg.svd((xc.T @ xa) / len(col_c))
        D = np.eye(3)
        if np.linalg.det(Vt.T @ U.T) < 0:
            D[2, 2] = -1.0
        R_sim = Vt.T @ D @ U.T
        s_sim = float(np.trace(np.diag(S) @ D) / max(float(np.sum(xc * xc) / len(col_c)), 1e-12))
        t_sim = mu_a - s_sim * (R_sim @ mu_c)
        aligned_c = (s_sim * (col_c @ R_sim.T)) + t_sim
        err_mm = np.linalg.norm(aligned_c - ark_c, axis=1) * 1000.0

        flip = np.diag([1.0, -1.0, -1.0])
        ba_poses = {}
        still_reproj = {}
        for img in rec.images.values():
            if not img.has_pose:
                continue
            M = img.cam_from_world().matrix()
            R_cv, t_cv = M[:, :3], M[:, 3]
            c_col = -R_cv.T @ t_cv
            c_ark = s_sim * (R_sim @ c_col) + t_sim
            c2w_gl = np.eye(4, dtype=np.float64)
            c2w_gl[:3, :3] = R_sim @ R_cv.T @ flip
            c2w_gl[:3, 3] = c_ark
            ba_poses[img.name] = c2w_gl
            if img.name.startswith("still_"):
                errs = []
                for p2d in img.points2D:
                    if p2d.has_point3D():
                        proj = img.project_point(rec.points3D[p2d.point3D_id].xyz)
                        if proj is not None:
                            errs.append(float(np.hypot(proj[0] - p2d.xy[0], proj[1] - p2d.xy[1])))
                if errs:
                    still_reproj[img.name] = dict(pts=len(errs), med_px=float(np.median(errs)), p90_px=float(np.percentile(errs, 90)))

        opt_xyz, opt_rgb = [], []
        for p in rec.points3D.values():
            if p.error < 1.5 and p.track.length() >= 3:
                opt_xyz.append(s_sim * (R_sim @ p.xyz) + t_sim)
                opt_rgb.append(p.color)
        opt_xyz_arr = np.array(opt_xyz, dtype=np.float64) if opt_xyz else np.zeros((0, 3), dtype=np.float64)
        opt_rgb_arr = np.array(opt_rgb, dtype=np.uint8) if opt_rgb else np.zeros((0, 3), dtype=np.uint8)
        audit = dict(
            ok=True,
            registered=int(rec.num_reg_images()),
            total=len(train_meta),
            mean_reproj_px=float(rec.compute_mean_reprojection_error()),
            sim3_scale=s_sim,
            arkit_center_med_mm=float(np.median(err_mm)),
            arkit_center_max_mm=float(np.max(err_mm)),
            still_reproj=still_reproj,
        )
        return ba_poses, opt_xyz_arr, opt_rgb_arr, audit


def prepare_hd_case(scan_path: Path, plan: dict, cloud_src: Path, out_case: Path):
    """Build native 1920x1440 held-out eval reference + training binary datasets (raw 1920+stills, Joint-BA RGB-D, Joint-BA+4K stills)."""
    with scan_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != plan["sha256"]:
        raise ValueError(f"Scan SHA-256 mismatch for {scan_path}")
    if hashlib.sha256(cloud_src.read_bytes()).hexdigest() != plan["cloud_sha256"]:
        raise ValueError("Training point cloud hash mismatch")

    ds_dirs = {k: out_case / f"ds_{k}" for k in ("stills_raw_1920", "jba_rgbd_1920", "jba_stills_1920")}
    ref_hd = out_case / "reference_1920"
    eval_depth_dir = out_case / "eval_depths"
    brush_ds = out_case / "brush_1280"
    if all((d / "views.json").exists() for d in ds_dirs.values()) and (out_case / "still_audit.json").exists():
        return ds_dirs, brush_ds, ref_hd, eval_depth_dir, json.loads((out_case / "still_audit.json").read_text())

    for d in ds_dirs.values():
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy(cloud_src, ds_dirs["stills_raw_1920"] / "points3d.ply")

    (ref_hd / "images").mkdir(mode=0o700, parents=True, exist_ok=True)
    eval_depth_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (brush_ds / "images").mkdir(mode=0o700, parents=True, exist_ok=True)
    shutil.copy(cloud_src, brush_ds / "points3d.ply")

    import pycolmap
    options = pycolmap.FeatureExtractionOptions()
    options.sift.first_octave = 0
    options.sift.max_num_features = 2000
    options.sift.max_num_orientations = 1
    sift = pycolmap.Sift(options, pycolmap.Device.cpu)

    views_meta = {k: [] for k in ds_dirs}
    brush_frames = []
    ref_frames = []
    still_audit = []

    with _open_scan_zip(scan_path) as zf:
        cap = json.loads(zf.read("capture.json"))
        rows = cap["frames"]
        eval_poses = [np.array(rows[i]["pose"], dtype=np.float64).reshape(4, 4).T for i in plan["evaluation"]]

        # Identify safe training stills first (strictly plan["train"] & away from eval poses)
        safe_still_indices = []
        for train_idx in plan["train"]:
            if train_idx in plan["evaluation"] or train_idx in plan["excluded"]:
                raise ValueError("Split leakage detected")
            row = rows[train_idx]
            if "still" in row:
                st = row["still"]
                st_c2w_raw = np.array(st["pose"], dtype=np.float64).reshape(4, 4).T
                st_c2w_raw[3, :] = [0, 0, 0, 1]
                too_close = any(
                    np.linalg.norm(st_c2w_raw[:3, 3] - ep[:3, 3]) < 0.03
                    and np.degrees(np.arccos(np.clip(((st_c2w_raw[:3, :3] * ep[:3, :3]).sum() - 1) / 2, -1, 1))) < 3.0
                    for ep in eval_poses
                )
                if not too_close:
                    safe_still_indices.append(train_idx)

        # Run strictly training-only Joint PyCOLMAP BA + optical-LiDAR point cloud fusion!
        ba_poses, opt_xyz, opt_rgb, jba_audit = run_joint_training_ba(zf, rows, plan, safe_still_indices)
        fuse_stats = _write_fused_cloud(cloud_src, opt_xyz, opt_rgb, ds_dirs["jba_rgbd_1920"] / "points3d.ply")
        shutil.copy(ds_dirs["jba_rgbd_1920"] / "points3d.ply", ds_dirs["jba_stills_1920"] / "points3d.ply")
        jba_audit["fusion"] = fuse_stats
        (out_case / "joint_ba_audit.json").write_text(json.dumps(jba_audit, indent=2))
        print(
            f"[jba ] reg={jba_audit.get('registered')}/{jba_audit.get('total')} "
            f"reproj={jba_audit.get('mean_reproj_px', 0):.3f}px "
            f"fused={fuse_stats['optical_pts']}opt+{fuse_stats['lidar_kept_pts']}lid={fuse_stats['total_pts']}",
            flush=True,
        )

        # 1. Held-out native 1920x1440 evaluation frames & depths (NEVER used in training!)
        for k, eval_idx in enumerate(plan["evaluation"]):
            row = rows[eval_idx]
            stem = row["photo"]
            im_bytes = zf.read(f"images/{stem}.jpg")
            with Image.open(io.BytesIO(im_bytes)) as im:
                im_rgb = im.convert("RGB")
                ew, eh = im_rgb.size
                im_rgb.save(ref_hd / "images" / f"{stem}.png", compress_level=1)
            c2w = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
            c2w[3, :] = [0, 0, 0, 1]
            intr = row["intrinsics"]
            ref_frames.append(dict(
                w=ew, h=eh, fl_x=intr[0], fl_y=intr[4], cx=intr[6], cy=intr[7],
                file_path=f"images/{stem}.png", transform_matrix=c2w.tolist(),
            ))
            z_low, c_low = load_depth_buffer(
                zf.read(f"depth/{stem}.bin"), row["depthWidth"], row["depthHeight"]
            )
            np.savez(eval_depth_dir / f"eval_{k}.npz", z=z_low, conf=c_low, frame=eval_idx)
        (ref_hd / "transforms.json").write_text(json.dumps(dict(frames=ref_frames), indent=2))

        # 2. Training RGB-D frames (native 1920x1440 for Metal; 1280x960 for Brush)
        for k, train_idx in enumerate(plan["train"]):
            row = rows[train_idx]
            stem = row["photo"]
            im_bytes = zf.read(f"images/{stem}.jpg")
            d_bytes = zf.read(f"depth/{stem}.bin")
            z_low, c_low = load_depth_buffer(d_bytes, row["depthWidth"], row["depthHeight"])
            dw, dh = row["depthWidth"], row["depthHeight"]
            fx_d, fy_d, cx_d, cy_d = scale_intrinsics(row["intrinsics"], row["width"], row["height"], dw, dh)
            valid_c2, _, _, safe_c2 = depth_discontinuity_mask(z_low, c_low, min_conf=2, dilate=1)
            n_low, planar_low = depth_to_normals(z_low, valid_c2, safe_c2, fx_d, fy_d, cx_d, cy_d)

            c2w_raw = np.array(row["pose"], dtype=np.float64).reshape(4, 4).T
            c2w_raw[3, :] = [0, 0, 0, 1]
            c2w_jba = ba_poses.get(f"vid_{train_idx:04d}.jpg", c2w_raw)
            w2c_raw = [float(x) for x in np.linalg.inv(c2w_raw).astype(np.float32).T.ravel()]
            w2c_jba = [float(x) for x in np.linalg.inv(c2w_jba).astype(np.float32).T.ravel()]

            with Image.open(io.BytesIO(im_bytes)) as im_full:
                im_full_rgb = im_full.convert("RGB")
                rw, rh = im_full_rgb.size
                rgb_f32 = np.asarray(im_full_rgb, dtype=np.float32) / 255.0
                edge_w = _image_edge_weight(rgb_f32)
                rgb_edge = np.concatenate([rgb_f32, edge_w[..., None]], axis=-1).astype("<f4")
                z_hi = upsample_nearest_grid(np.where(np.isfinite(z_low), z_low, 0.0).astype("<f4"), rh, rw)
                m_hi = upsample_nearest_grid(safe_c2, rh, rw).astype(np.uint8)
                n_hi = upsample_nearest_grid(n_low, rh, rw)
                pl_hi = upsample_nearest_grid(planar_low, rh, rw).astype(np.float32)
                norm_plan = np.concatenate([n_hi, pl_hi[..., None]], axis=-1).astype("<f4")
                ks = row["intrinsics"]
                fx_r, fy_r, cx_r, cy_r = float(ks[0]), float(ks[4]), float(ks[6]), float(ks[7])

                re_name, z_name, m_name, n_name = f"re1920_{k:03d}.bin", f"z1920_{k:03d}.bin", f"m1920_{k:03d}.bin", f"n1920_{k:03d}.bin"
                base_ds = ds_dirs["jba_rgbd_1920"]
                (base_ds / re_name).write_bytes(rgb_edge.tobytes())
                (base_ds / z_name).write_bytes(z_hi.tobytes())
                (base_ds / m_name).write_bytes(m_hi.tobytes())
                (base_ds / n_name).write_bytes(norm_plan.tobytes())
                for tkey in ("stills_raw_1920", "jba_stills_1920"):
                    for fn in (re_name, z_name, m_name, n_name):
                        dst_p = ds_dirs[tkey] / fn
                        if not dst_p.exists():
                            os.symlink(base_ds / fn, dst_p)

                base_meta = dict(
                    w=rw, h=rh, fx=fx_r, fy=fy_r, cx=cx_r, cy=cy_r,
                    rgb_edge_file=re_name, depth_file=z_name, mask_file=m_name, normal_file=n_name, is_still=False,
                )
                views_meta["stills_raw_1920"].append(dict(base_meta, view_col_major=w2c_raw))
                views_meta["jba_rgbd_1920"].append(dict(base_meta, view_col_major=w2c_jba))
                views_meta["jba_stills_1920"].append(dict(base_meta, view_col_major=w2c_jba))

                # 1280x960 RGB for Brush baseline
                im_b = im_full_rgb.resize((1280, 960), Image.Resampling.LANCZOS)
                im_b.save(brush_ds / "images" / f"{stem}.png", compress_level=1)
                fx_b, fy_b, cx_b, cy_b = scale_intrinsics(row["intrinsics"], rw, rh, 1280, 960)
                brush_frames.append(dict(
                    w=1280, h=960, fl_x=fx_b, fl_y=fy_b, cx=cx_b, cy=cy_b,
                    file_path=f"images/{stem}.png", transform_matrix=c2w_raw.tolist(),
                ))

            # 3. Safe 4032x3024 high-res training stills
            if train_idx in safe_still_indices:
                st = row["still"]
                st_c2w_raw = np.array(st["pose"], dtype=np.float64).reshape(4, 4).T
                st_c2w_raw[3, :] = [0, 0, 0, 1]
                st_bytes = zf.read(f"stills/{stem}.jpg")
                sfname = f"still_{train_idx:04d}.jpg"
                if sfname in ba_poses:
                    st_c2w_jba = ba_poses[sfname]
                    diag = dict(used_jba=True, **jba_audit["still_reproj"].get(sfname, {}))
                else:
                    st_c2w_jba, diag = align_still_pose_pnp(row, im_bytes, d_bytes, st_bytes, sift)
                    st_c2w_jba[3, :] = [0, 0, 0, 1]
                    diag["used_jba"] = False
                still_audit.append(dict(frame=train_idx, width=st["width"], height=st["height"], **diag))

                with Image.open(io.BytesIO(st_bytes)) as sim:
                    st_rgb = np.asarray(sim.convert("RGB"))
                crops = select_high_detail_still_crops(st_rgb, crop_w=960, crop_h=720, max_crops=4)
                ks_s = st["intrinsics"]
                zero_z = np.zeros((720, 960), dtype="<f4").tobytes()
                zero_m = np.zeros((720, 960), dtype=np.uint8).tobytes()
                zero_n = np.zeros((720, 960, 4), dtype="<f4").tobytes()
                for tkey in ("stills_raw_1920", "jba_stills_1920"):
                    if not (ds_dirs[tkey] / "zero_z.bin").exists():
                        (ds_dirs[tkey] / "zero_z.bin").write_bytes(zero_z)
                        (ds_dirs[tkey] / "zero_m.bin").write_bytes(zero_m)
                        (ds_dirs[tkey] / "zero_n.bin").write_bytes(zero_n)

                w2c_s_raw = [float(x) for x in np.linalg.inv(st_c2w_raw).astype(np.float32).T.ravel()]
                w2c_s_jba = [float(x) for x in np.linalg.inv(st_c2w_jba).astype(np.float32).T.ravel()]

                for ci, (x0, y0, cw, ch) in enumerate(crops):
                    crop_rgb = st_rgb[y0:y0 + ch, x0:x0 + cw].astype(np.float32) / 255.0
                    edge_w = _image_edge_weight(crop_rgb)
                    re_blob = np.concatenate([crop_rgb, edge_w[..., None]], axis=-1).astype("<f4").tobytes()
                    re_name = f"still_{train_idx:04d}_c{ci}.bin"
                    (ds_dirs["stills_raw_1920"] / re_name).write_bytes(re_blob)
                    dst_jba = ds_dirs["jba_stills_1920"] / re_name
                    if not dst_jba.exists():
                        os.symlink(ds_dirs["stills_raw_1920"] / re_name, dst_jba)
                    base_smeta = dict(
                        w=cw, h=ch,
                        fx=float(ks_s[0]), fy=float(ks_s[4]),
                        cx=float(ks_s[6] - x0), cy=float(ks_s[7] - y0),
                        rgb_edge_file=re_name, depth_file="zero_z.bin",
                        mask_file="zero_m.bin", normal_file="zero_n.bin",
                        is_still=True,
                    )
                    views_meta["stills_raw_1920"].append(dict(base_smeta, view_col_major=w2c_s_raw))
                    views_meta["jba_stills_1920"].append(dict(base_smeta, view_col_major=w2c_s_jba))

    for k, d in ds_dirs.items():
        (d / "views.json").write_text(json.dumps(views_meta[k], indent=2))
    b_meta = dict(camera_model="OPENCV", k1=0, k2=0, p1=0, p2=0, ply_file_path="points3d.ply", frames=brush_frames)
    for key in ("w", "h", "fl_x", "fl_y", "cx", "cy"):
        b_meta[key] = brush_frames[0][key]
    (brush_ds / "transforms.json").write_text(json.dumps(b_meta, indent=2))
    (out_case / "still_audit.json").write_text(json.dumps(still_audit, indent=2))
    return ds_dirs, brush_ds, ref_hd, eval_depth_dir, still_audit


def evaluate_hd_model(
    case_name: str,
    ply_path: Path,
    ref_hd: Path,
    eval_depth_dir: Path,
    plan: dict,
    out_dir: Path,
    render_bin: Path,
    shader_path: Path,
    ocr_bin: Path,
    arm: str,
    seed: int,
    itex_path: Path | None = None,
):
    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    roi_cfg = SCENE_ROIS[case_name]
    rx0, ry0, rx1, ry1 = roi_cfg["roi"]
    gt_text = roi_cfg["gt_text"]
    rot_ccw = roi_cfg["rotate_ccw"]

    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td)
        splat = tmp / "model.splat"
        convert_ply_to_splat(ply_path, splat, format_mode="irgs2")
        xyz = np.frombuffer(splat.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
        eval_depths = []
        W, H = frames[0]["w"], frames[0]["h"]  # native 1920x1440
        for i, f in enumerate(frames):
            v = np.linalg.inv(f["transform_matrix"])
            p = [
                [2 * f["fl_x"] / W, 0, 1 - 2 * f["cx"] / W, 0],
                [0, 2 * f["fl_y"] / H, 2 * f["cy"] / H - 1, 0],
                [0, 0, -1.001, -0.02],
                [0, 0, -1, 0],
            ]
            order = np.argsort(xyz @ v[2, :3]).astype("<u4")
            Path(str(splat) + str(i)).write_bytes(np.array([v.T, np.transpose(p)], "<f4").tobytes() + order.tobytes())
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            gz, gc = ed["z"], ed["conf"]
            eval_depths.append((gz, gc))
            gt_z_hi = upsample_nearest_grid(
                np.where((gc == 2) & np.isfinite(gz) & (gz >= 0.25) & (gz <= 6.5), gz, 0.0).astype("<f4"), H, W
            )
            Path(str(splat) + str(i) + ".gtz").write_bytes(gt_z_hi.tobytes())

        render_cmd = [str(render_bin), str(shader_path), str(splat), str(len(frames)), str(W), str(H)]
        if itex_path is not None and itex_path.exists():
            render_cmd.append(str(itex_path))
        subprocess.run(render_cmd, check=True)

        # Save upright full 1920x1440 images for batch Vision OCR (if scene has ground-truth text)
        ocr_paths = []
        rendered_views = []
        for i, f in enumerate(frames):
            bgra = np.fromfile(str(splat) + str(i) + ".bgra", dtype=np.uint8).reshape(H, W, 4)
            rgb = bgra[:, :, 2::-1]
            geom = np.fromfile(str(splat) + str(i) + ".geom", dtype=np.float32).reshape(H, W, 4)
            pred_z, pred_std, pred_a, pred_fa = geom[..., 0], geom[..., 1], geom[..., 2], geom[..., 3]
            with Image.open(ref_hd / f["file_path"]) as photo:
                actual = np.asarray(photo.convert("RGB"))
            rendered_views.append((rgb, pred_z, pred_std, pred_a, pred_fa, actual))

            # Save 1:1 native-pixel ROI crop (upright-rotated for direct visual inspection!)
            roi_im = Image.fromarray(rgb[ry0:ry1, rx0:rx1])
            if rot_ccw:
                roi_im = roi_im.rotate(rot_ccw, expand=True)
            roi_im.save(out_dir / f"roi{i}.png")

            # Also save GT ROI crop once in reference_1920/
            gt_roi_p = ref_hd / f"gt_roi{i}.png"
            if not gt_roi_p.exists():
                gt_roi_im = Image.fromarray(actual[ry0:ry1, rx0:rx1])
                if rot_ccw:
                    gt_roi_im = gt_roi_im.rotate(rot_ccw, expand=True)
                gt_roi_im.save(gt_roi_p)

            # Save downsampled 960x720 preview for compare.html full-view toggle
            Image.fromarray(rgb).resize((960, 720), Image.Resampling.LANCZOS).save(out_dir / f"view{i}.png")
            gt_prev = ref_hd / f"gt_view{i}.png"
            if not gt_prev.exists():
                Image.fromarray(actual).resize((960, 720), Image.Resampling.LANCZOS).save(gt_prev)

            if gt_text:
                op = tmp / f"ocr_{i}.png"
                roi_im.save(op)
                ocr_paths.append(str(op))

        ocr_map = {}
        if gt_text and ocr_paths:
            raw_ocr = subprocess.check_output([str(ocr_bin)] + ocr_paths, text=True)
            for item in json.loads(raw_ocr):
                ocr_map[item["path"]] = " ".join(l["text"] for l in item["lines"])

        views_out = []
        for i, f in enumerate(frames):
            rgb, pred_z, pred_std, pred_a, pred_fa, actual = rendered_views[i]
            gz_low, gc_low = eval_depths[i]
            # Compute native 1920x1440 full + E03 geometry metrics
            m = evaluate_e03_frame(
                rgb, pred_a, pred_z, pred_fa, actual, gz_low, gc_low,
                (f["fl_x"], f["fl_y"], f["cx"], f["cy"]), crop=(rx0, ry0, rx1, ry1),
            )
            # ROI-specific edge sharpness & 10-90% width in native 1920x1440 pixels!
            gt_roi = actual[ry0:ry1, rx0:rx1]
            pr_roi = rgb[ry0:ry1, rx0:rx1]
            gt_mag, _, _ = sobel_magnitude(gt_roi)
            pr_mag, _, _ = sobel_magnitude(pr_roi)
            e_mask = gt_mag >= np.percentile(gt_mag, 90)
            roi_sharp = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
            roi_w = measure_edge_width_10_90(gt_roi, pr_roi)

            ocr_str = ocr_map.get(str(tmp / f"ocr_{i}.png"), "")
            ocr_acc = char_accuracy(ocr_str, gt_text) * 100.0 if gt_text else None

            m["frame"] = plan["evaluation"][i]
            m["roi_sharpness"] = roi_sharp
            m["roi_edge_width"] = roi_w
            m["ocr_text"] = ocr_str
            m["ocr_acc_pct"] = ocr_acc
            views_out.append(m)

            # Save floater & depth error diagnostics (960x720 for crisp HTML view)
            _, _, _, safe_low = depth_discontinuity_mask(gz_low, gc_low, min_conf=2, dilate=1)
            safe_hi = upsample_nearest_grid(safe_low, H, W)
            gz_hi = upsample_nearest_grid(np.where(np.isfinite(gz_low), gz_low, 0.0), H, W)
            _colorize_depth_err(pred_z, pred_a, gz_hi, safe_hi).resize((960, 720), Image.Resampling.NEAREST).save(out_dir / f"derr{i}.png")
            _colorize_floaters(rgb, pred_fa, safe_hi).resize((960, 720), Image.Resampling.BILINEAR).save(out_dir / f"floater{i}.png")

        tex_bytes = int(itex_path.stat().st_size) if (itex_path is not None and itex_path.exists()) else 0
        # For textured surfels, mobile payload can store IRGS1 (32B) + IRGT (192B) or IRGS2 (128B) + IRGT;
        # report exact on-disk total (IRGS2 + IRGT) and also compact SH0+IRGT equivalent.
        total_mib = float((splat.stat().st_size + tex_bytes) / (1024 * 1024))
        result = dict(
            arm=arm,
            seed=seed,
            eval_resolution=[W, H],
            splats=int(len(xyz)),
            irgs2_mib=total_mib,
            tex_mib=float(tex_bytes / (1024 * 1024)),
            views=views_out,
        )
        (out_dir / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        return result


def train_brush_hd(brush_ds: Path, out_dir: Path, steps: int, seed: int, width: int = 1280):
    brush = bundled_brush().resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cmd = [
        str(brush), str(brush_ds),
        "--total-steps", str(steps), "--sh-degree", "3", "--seed", str(seed),
        "--max-resolution", str(width), "--export-every", str(steps),
        "--export-path", str(out_dir), "--export-name", f"model_{steps}.ply",
    ]
    t0 = time.monotonic()
    with (out_dir / "log").open("wb") as log:
        subprocess.run(
            cmd, cwd=out_dir, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            check=True, env=dict(os.environ, RUST_LOG="brush_cli=info,brush_process=info,wgpu_hal=info"),
        )
    elapsed = time.monotonic() - t0
    (out_dir / "stats.json").write_text(json.dumps(dict(elapsed_sec=elapsed, steps=steps, seed=seed), indent=2))
    return out_dir / f"model_{steps}.ply"


def train_metal_hd(trainer_bin: Path, ds_dir: Path, out_dir: Path, acfg: dict, base_steps: int, seed: int):
    steps = int(round(base_steps * acfg["steps_scale"]))
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ply_out = out_dir / f"model_{steps}.ply"
    tex_out = (out_dir / f"model_{steps}.itex") if acfg.get("tex_res", 0) > 0 else None
    stats_out = out_dir / "stats.json"
    cmd = [
        str(trainer_bin),
        "--mode", "train",
        "--shader", str(ROOT / "tools/experiments/MetalE03Shaders.metal"),
        "--dataset", str(ds_dir),
        "--out", str(ply_out),
        "--stats", str(stats_out),
        "--steps", str(steps),
        "--seed", str(seed),
        "--sh-degree", str(acfg.get("sh_degree", 3)),
        "--max-splats", str(acfg["max_splats"]),
        "--init-scale", str(acfg.get("init_scale", 0.015)),
        "--depth-lambda", str(acfg["depth_lambda"]),
        "--free-lambda", str(acfg["free_lambda"]),
        "--tight-lambda", str(acfg.get("tight_lambda", 0.0)),
        "--normal-lambda", str(acfg["normal_lambda"]),
        "--surf-normal-lambda", str(acfg["surf_normal_lambda"]),
        "--normal-edge-min", str(acfg["normal_edge_min"]),
        "--scale-flat-lambda", str(acfg["scale_flat_lambda"]),
        "--scale-max-lambda", str(acfg["scale_max_lambda"]),
        "--scale-max-thresh", str(acfg.get("scale_max_thresh", 0.06)),
        "--use-edge-weight", "1",
        "--split-scale-thresh", str(acfg["split_scale_thresh"]),
        "--max-per-refine", str(acfg["max_per_refine"]),
        "--still-prob", str(acfg["still_prob"]),
        "--tex-res", str(acfg.get("tex_res", 0)),
        "--tex-start", str(acfg.get("tex_start", 450)),
        "--lr-tex", str(acfg.get("lr_tex", 0.022)),
        "--depth-decay-start", str(acfg.get("depth_decay_start", 0)),
        "--refine-stop", str(acfg.get("refine_stop", int(steps * 0.72))),
        "--reset-opac-step", str(acfg.get("reset_opac_step", 0)),
    ]
    if acfg.get("surfel_init", False):
        cmd.extend(["--surfel-init", "--surfel-flat-ratio", str(acfg.get("surfel_flat_ratio", 0.08))])
    if acfg.get("tex_freeze_geom", False):
        cmd.append("--tex-freeze-geom")
    if tex_out is not None:
        cmd.extend(["--out-tex", str(tex_out)])
    with (out_dir / "log").open("wb") as log:
        subprocess.run(cmd, cwd=out_dir, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    return ply_out, tex_out


def aggregate_hd_case(case_dir: Path, arms: list[str], seeds: list[int]):
    extractors = {
        "psnr_db": lambda v: v["full"]["psnr_db"],
        "ssim": lambda v: v["full"]["ssim"],
        "roi_psnr_db": lambda v: v["crop"]["psnr_db"],
        "roi_ssim": lambda v: v["crop"]["ssim"],
        "roi_sharpness": lambda v: v["roi_sharpness"],
        "roi_edge_width_px": lambda v: v["roi_edge_width"]["pred_width_px"],
        "edge_width_px": lambda v: v["edge_width"]["pred_width_px"],
        "ocr_acc_pct": lambda v: v["ocr_acc_pct"],
        "floater_pct": lambda v: v["floater_pct"],
        "depth_med_mm": lambda v: v["depth_c2_safe"]["med_mm"],
        "plane_gt_rms_mm": lambda v: v["plane"]["plane_to_gt_rms_mm"],
        "plane_wave_rms_mm": lambda v: v["plane"]["plane_waviness_rms_mm"],
        "normal_med_deg": lambda v: v["normal_med_deg"],
    }
    summary = {}
    for arm in arms:
        runs, elapsed, splats, mib, rss = [], [], [], [], []
        for seed in seeds:
            folder = case_dir / f"{arm}_{seed}"
            data = json.loads((folder / "scores.json").read_text())
            runs.append(data["views"])
            splats.append(data["splats"])
            mib.append(data["irgs2_mib"])
            st = json.loads((folder / "stats.json").read_text())
            elapsed.append(st["elapsed_sec"])
            if "peak_rss_mib" in st:
                rss.append(st["peak_rss_mib"])
        metrics = {}
        for key, fn in extractors.items():
            by_seed, all_vals = [], []
            for run in runs:
                vals = [fn(v) for v in run if fn(v) is not None]
                if vals:
                    by_seed.append(median(vals))
                    all_vals.extend(vals)
            metrics[key] = (
                dict(median=float(median(by_seed)), by_seed=[float(x) for x in by_seed],
                     low=float(min(all_vals)), high=float(max(all_vals)))
                if by_seed else dict(median=None, by_seed=[], low=None, high=None)
            )
        summary[arm] = dict(
            label="Brush 0.3.0 (1280×960 RGB)" if arm == "brush_hd" else HD_ARMS[arm]["label"],
            metrics=metrics,
            runs=runs,
            median_sec=float(median(elapsed)),
            median_splats=int(median(splats)),
            median_irgs2_mib=float(median(mib)),
            peak_rss_mib=float(max(rss)) if rss else None,
        )
    if "e03_640" in summary:
        for arm in arms:
            if arm == "e03_640":
                continue
            deltas = {}
            for key in extractors:
                a_s = summary["e03_640"]["metrics"][key]["by_seed"]
                b_s = summary[arm]["metrics"][key]["by_seed"]
                if len(a_s) == len(b_s) and a_s:
                    d = [b - a for a, b in zip(a_s, b_s)]
                    deltas[key] = dict(median=float(median(d)), low=float(min(d)), high=float(max(d)))
            summary[arm]["delta_vs_e03_640"] = deltas
    return summary


def run_hd_case(
    name: str, scan_path: Path, plan_path: Path, cloud_src: Path,
    out_root: Path, steps: int, seeds: list[int], include_brush: bool, arms: list[str], bins,
):
    trainer_bin, render_bin, shader_path, ocr_bin = bins
    plan = json.loads(plan_path.read_text())
    case_dir = out_root / name
    case_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (case_dir / "plan.json").write_text(json.dumps(plan, indent=2))

    ds_dirs, brush_ds, ref_hd, eval_depth_dir, still_audit = prepare_hd_case(scan_path, plan, cloud_src, case_dir)
    all_arms = (["brush_hd"] if include_brush else []) + arms

    for seed in seeds:
        for arm in all_arms:
            run_dir = case_dir / f"{arm}_{seed}"
            if (run_dir / "scores.json").exists():
                print(f"[skip] {name}/{arm}_{seed}", flush=True)
                continue
            print(f"[run ] {name}/{arm}_{seed}...", flush=True)
            if arm == "brush_hd":
                ply, itex = train_brush_hd(brush_ds, run_dir, steps, seed, width=1280), None
            else:
                acfg = HD_ARMS[arm]
                ply, itex = train_metal_hd(trainer_bin, ds_dirs[acfg["ds_key"]], run_dir, acfg, steps, seed)
            res = evaluate_hd_model(
                name, ply, ref_hd, eval_depth_dir, plan, run_dir, render_bin, shader_path, ocr_bin, arm, seed, itex_path=itex
            )
            m1 = res["views"][1]
            ocr_list = [v["ocr_acc_pct"] for v in res["views"] if v["ocr_acc_pct"] is not None]
            ocr_s = (
                f" OCR={[round(x,1) for x in ocr_list]} v1='{m1['ocr_text'][:50]}'"
                if ocr_list else ""
            )
            rw = m1["roi_edge_width"]["pred_width_px"]
            rw_s = f"{rw:.2f}px" if rw is not None else "n/a"
            print(
                f"       1920P={m1['full']['psnr_db']:.2f}dB ROI={m1['crop']['psnr_db']:.2f}dB "
                f"ROIShrp={m1['roi_sharpness']:.2f} ROIW={rw_s} Float={m1['floater_pct']:.2f}% "
                f"Z={m1['depth_c2_safe']['med_mm']:.1f}mm Pln={m1['plane']['plane_to_gt_rms_mm']:.1f}mm "
                f"splats={res['splats']} ({res['irgs2_mib']:.1f}MiB){ocr_s}",
                flush=True,
            )

    summary = aggregate_hd_case(case_dir, all_arms, seeds)
    payload = dict(
        case=name,
        steps=steps,
        seeds=seeds,
        ids=plan["evaluation"],
        roi_cfg=SCENE_ROIS[name],
        still_audit=still_audit,
        arms=all_arms,
        summary=summary,
    )
    (case_dir / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", action="append", required=True, help="name:scan.iroomscan:plan.json:points3d.ply")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--arms", default="plain_jba_eq,tex16_stills_raw,tex16_rgbd_jba,tex16_stills_jba")
    parser.add_argument("--include-brush", action="store_true")
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    bins = build_hd_binaries(out_root / "_bin")

    cases = []
    for spec in args.case:
        name, scan_p, plan_p, cloud_p = spec.split(":", 3)
        cases.append(
            run_hd_case(
                name, Path(scan_p).resolve(), Path(plan_p).resolve(), Path(cloud_p).resolve(),
                out_root, args.steps, seeds, args.include_brush, arms, bins,
            )
        )
    (out_root / "results.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    tpl = Path(__file__).with_name("hd_texture.html").read_text(encoding="utf8")
    (out_root / "compare.html").write_text(
        tpl.replace("__DATA__", json.dumps(cases, ensure_ascii=False).replace("<", r"\u003c")), encoding="utf8"
    )
    print(f"Wrote HD texture report to {out_root / 'compare.html'}")


if __name__ == "__main__":
    main()
