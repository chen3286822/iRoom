"""Refine a copy of iRoom camera poses using known-pose COLMAP triangulation and BA."""
import argparse
import ctypes
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pycolmap as pc

FLIP = np.diag([1., -1., -1., 1.])


def _ascii_tempdir(prefix: str = "iroom-colmap-"):
    """PyCOLMAP on Windows passes UTF-8 strings to ANSI Win32 APIs; ensure an ASCII temp root."""
    if sys.platform != "win32" or tempfile.gettempdir().isascii():
        return tempfile.TemporaryDirectory(prefix=prefix)
    # Try Windows 8.3 short path first
    tmp = tempfile.gettempdir()
    buf = ctypes.create_unicode_buffer(1024)
    if ctypes.windll.kernel32.GetShortPathNameW(tmp, buf, 1024) and buf.value.isascii():
        return tempfile.TemporaryDirectory(prefix=prefix, dir=buf.value)
    candidates = [
        Path(__file__).resolve().parents[2] / "artifacts" / "studio" / ".colmap_tmp",
        Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / ".iroom_tmp",
        Path(os.environ.get("ProgramData", r"C:\ProgramData")) / ".iroom_tmp",
    ]
    for base in candidates:
        if not str(base).isascii():
            continue
        try:
            base.mkdir(parents=True, exist_ok=True)
            return tempfile.TemporaryDirectory(prefix=prefix, dir=str(base))
        except OSError:
            continue
    return tempfile.TemporaryDirectory(prefix=prefix)


def align(poses, reference):
    # Average camera rotations to avoid an ambiguous roll on straight capture paths.
    u, _, vt = np.linalg.svd((reference[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1)).sum(0))
    rot = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    src = poses[:, :3, 3] @ rot.T
    dst = reference[:, :3, 3]
    centered = src - src.mean(0)
    if np.linalg.norm(centered) < 1e-5:
        raise ValueError("No camera translation")
    scale = (centered * (dst - dst.mean(0))).sum() / (centered ** 2).sum()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid similarity scale")
    result = poses.copy()
    result[:, :3, :3] = rot @ poses[:, :3, :3]
    result[:, :3, 3] = centered * scale + dst.mean(0)
    return result


def solve(data, images, work, anchored=False):
    frames = data["frames"]
    names = [Path(f["file_path"]).name for f in frames]
    if len(set(names)) != len(names) or len(names) < 4:
        raise ValueError("Need at least four uniquely named images")
    reference = np.array([f["transform_matrix"] for f in frames], dtype=float)
    images = Path(images)
    if sys.platform == "win32" and not str(images).isascii():
        staged = work / "images"
        staged.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(images / name, staged / name)
        images = staged
    database = str(work / "features.db")
    pc.extract_features(database, str(images), image_names=names, camera_mode=pc.CameraMode.PER_IMAGE,
                        camera_model="PINHOLE", device=pc.Device.cpu)
    db = pc.Database.open(database)
    cameras, records, ids = [], [], []
    try:
        by_name = {im.name: im for im in db.read_all_images()}
        for name, pose, frame in zip(names, reference, frames):
            image = by_name[name]
            ids.append(image.image_id)
            cam = db.read_camera(image.camera_id)
            meta = {**data, **frame}
            if (cam.width, cam.height) != (meta["w"], meta["h"]):
                raise ValueError(f"Image dimensions differ from calibration: {name}")
            cam.params = np.array([meta[k] for k in ("fl_x", "fl_y", "cx", "cy")])
            cam.has_prior_focal_length = True
            db.update_camera(cam)
            params = ' '.join(map(str, cam.params))
            cameras.append(f"{cam.camera_id} PINHOLE {cam.width} {cam.height} {params}")
            world_to_cam = np.linalg.inv(pose @ FLIP)
            q = np.roll(pc.Rotation3d(world_to_cam[:3, :3]).quat, 1)
            fields = [image.image_id, *q, *world_to_cam[:3, 3], cam.camera_id, name]
            records.append(" ".join(map(str, fields)) + "\n\n")
    finally:
        db.close()
    (work / "cameras.txt").write_text("\n".join(cameras) + "\n")
    (work / "images.txt").write_text("".join(records))
    (work / "points3D.txt").touch()
    output = work / "triangulated"
    output.mkdir()
    initial = pc.Reconstruction(str(work))
    if anchored:
        pairing = pc.SequentialPairingOptions(overlap=22, quadratic_overlap=False)
        pc.match_sequential(database, pairing_options=pairing, device=pc.Device.cpu)
    else:
        pc.match_sequential(database, device=pc.Device.cpu)
    model = pc.triangulate_points(initial, database, str(images), str(output))
    observations = [model.images[i].num_points3D for i in ids]
    weak = [name for name, n in zip(names, observations) if n < 12]
    if weak and not anchored:
        raise ValueError(f"Insufficient triangulated observations in {len(weak)} frames: {weak[:10]}")
    model.update_point_3d_errors()
    before = model.compute_mean_reprojection_error()
    opts = pc.BundleAdjustmentOptions()
    opts.refine_focal_length = opts.refine_extra_params = opts.refine_principal_point = False
    opts.loss_function_type = pc.LossFunctionType.SOFT_L1
    if anchored:
        # Keep the ARKit reference frame, even across low-texture stretches.
        fixed = [j for j, n in enumerate(observations) if n < 30 or j % 12 == 0 or j == len(ids) - 1]
        if len(ids) - len(fixed) < 2:
            raise ValueError("Too few well-observed frames for anchored refinement")
        config = pc.BundleAdjustmentConfig()
        for i in ids:
            config.add_image(i)
        for j in fixed:
            config.set_constant_rig_from_world_pose(model.images[ids[j]].frame_id)
        summary = pc.create_default_bundle_adjuster(opts, config, model).solve()
        if not summary.IsSolutionUsable():
            raise ValueError(f"Anchored adjustment failed: {summary.BriefReport()}")
    else:
        pc.bundle_adjustment(model, opts)
    model.update_point_3d_errors()
    after = model.compute_mean_reprojection_error()
    poses = np.array([np.vstack([model.images[i].cam_from_world().inverse().matrix(), [0, 0, 0, 1]])
                      @ FLIP for i in ids])
    if anchored:
        aligned = poses
        aligned[fixed] = reference[fixed]
    else:
        aligned = align(poses, reference)
    shift = np.linalg.norm(aligned[:, :3, 3] - reference[:, :3, 3], axis=1)
    cos = ((aligned[:, :3, :3] * reference[:, :3, :3]).sum((1, 2)) - 1) / 2
    angle = np.degrees(np.arccos(cos.clip(-1, 1)))
    report = dict(frames=len(ids), before_px=before, after_px=after,
                  max_shift_m=float(shift.max()), max_rotation_deg=float(angle.max()))
    if anchored:
        report.update(fixed_frames=[names[j] for j in fixed], weak_frames=weak,
                      termination=summary.termination_type.name)
    print(json.dumps(report))
    if not (after <= before and after <= 3 and shift.max() <= .15 and angle.max() <= 6):
        raise ValueError("Pose refinement failed quality checks; original dataset unchanged")
    for frame, pose in zip(frames, aligned):
        frame["transform_matrix"] = pose.tolist()
    return report


def refine(source, destination, *, anchored=False):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new directory outside the original dataset")
    data = json.loads((source / "transforms.json").read_text(encoding="utf8"))
    with _ascii_tempdir("iroom-refine-") as tmp:
        report = solve(data, source / "images", Path(tmp), anchored=anchored)
    shutil.copytree(source, destination)
    (destination / "transforms.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    (destination / "refinement.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--anchored", action="store_true", help="Keep sparse and periodic ARKit poses fixed")
    args = parser.parse_args()
    refine(args.source, args.destination, anchored=args.anchored)
