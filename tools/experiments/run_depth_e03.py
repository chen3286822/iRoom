"""Controlled E03 LiDAR depth & normal ablation runner on frozen Mac development splits."""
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
    scale_intrinsics,
    upsample_nearest_grid,
)
from tools.splat.ply_to_splat import convert_ply_to_splat
from tools.studio.core import bundled_brush

ROOT = Path(__file__).resolve().parents[2]

E03_ARMS = {
    "rgb": dict(
        label="RGB 基准 (Metal)",
        mask_mode="safe_c2",
        depth_lambda=0.0,
        free_lambda=0.0,
        normal_lambda=0.0,
        surf_normal_lambda=0.0,
        scale_flat_lambda=0.0,
        scale_max_lambda=0.0,
        use_edge_weight=0,
    ),
    "depth_naive": dict(
        label="朴素深度 (conf>=1 无断边屏蔽)",
        mask_mode="valid_c1",
        depth_lambda=0.45,
        free_lambda=0.0,
        normal_lambda=0.0,
        surf_normal_lambda=0.0,
        scale_flat_lambda=0.0,
        scale_max_lambda=0.0,
        use_edge_weight=0,
    ),
    "depth_edge": dict(
        label="断边屏蔽深度 + 自由空间去漂浮",
        mask_mode="safe_c2",
        depth_lambda=0.50,
        free_lambda=0.40,
        normal_lambda=0.0,
        surf_normal_lambda=0.0,
        scale_flat_lambda=0.0,
        scale_max_lambda=0.0,
        use_edge_weight=1,
    ),
    "depth_normal": dict(
        label="断边深度 + 法线 + 扁平尺度约束",
        mask_mode="safe_c2",
        depth_lambda=0.50,
        free_lambda=0.40,
        normal_lambda=0.10,
        surf_normal_lambda=0.025,
        scale_flat_lambda=0.25,
        scale_max_lambda=2.0,
        use_edge_weight=1,
    ),
}


def build_binaries(bin_dir: Path):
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
    return trainer_bin, render_bin, shader_copy


def _open_scan_zip(scan_path: Path):
    raw = scan_path.read_bytes()
    if raw[:8] != b"IRSCAN\x02\n":
        raise ValueError("Expected v2 .iroomscan")
    zlen = struct.unpack_from("<Q", raw, 8)[0]
    return zipfile.ZipFile(io.BytesIO(raw[48:48 + zlen]))


def _image_edge_weight(rgb_f32: np.ndarray) -> np.ndarray:
    """DN-Splatter EdgeAwareLogL1 per-pixel weight: 0.5*(exp(-|dx I|) + exp(-|dy I|))."""
    gx = np.zeros(rgb_f32.shape[:2], dtype=np.float32)
    gy = np.zeros(rgb_f32.shape[:2], dtype=np.float32)
    gx[:, :-1] = np.mean(np.abs(rgb_f32[:, 1:, :] - rgb_f32[:, :-1, :]), axis=-1)
    gy[:-1, :] = np.mean(np.abs(rgb_f32[1:, :, :] - rgb_f32[:-1, :, :]), axis=-1)
    gx[:, -1] = gx[:, -2]
    gy[-1, :] = gy[-2, :]
    return 0.5 * (np.exp(-gx) + np.exp(-gy)).astype(np.float32)


def prepare_e03_datasets(scan_path: Path, plan: dict, source_train_dir: Path, out_case: Path):
    """Materialize binary Metal training buffers for each depth mask mode + held-out eval GT depths.

    Strictly verifies source SHA-256 and training cloud SHA-256; held-out evaluation frames
    are NEVER written into training view directories.
    """
    with scan_path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != plan["sha256"]:
        raise ValueError(f"Scan SHA-256 mismatch for {scan_path}")

    cloud_src = source_train_dir / "points3d.ply"
    if hashlib.sha256(cloud_src.read_bytes()).hexdigest() != plan["cloud_sha256"]:
        raise ValueError("Training point cloud hash mismatch")

    train_tf = json.loads((source_train_dir / "transforms.json").read_text())
    train_frames = train_tf["frames"]
    if len(train_frames) != len(plan["train"]):
        raise ValueError("Train frame count mismatch")

    w, h = int(plan["width"]), int(plan["height"])
    if (w, h) != (640, 480):
        raise ValueError("E03 pilot fixes 640x480 evaluation/training resolution")

    # Prepare two binary dataset folders differing ONLY in depth mask (valid_c1 vs safe_c2)
    ds_dirs = {mode: out_case / f"ds_{mode}" for mode in ("valid_c1", "safe_c2")}
    for d in ds_dirs.values():
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copy(cloud_src, d / "points3d.ply")

    eval_depth_dir = out_case / "eval_depths"
    eval_depth_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

    views_meta = {mode: [] for mode in ds_dirs}

    with _open_scan_zip(scan_path) as zf:
        cap = json.loads(zf.read("capture.json"))
        rows = cap["frames"]

        # 1. Held-out evaluation GT depths (read-only for scoring only!)
        for k, eval_idx in enumerate(plan["evaluation"]):
            row = rows[eval_idx]
            z_low, c_low = load_depth_buffer(
                zf.read(f"depth/{row['photo']}.bin"), row["depthWidth"], row["depthHeight"]
            )
            np.savez(eval_depth_dir / f"eval_{k}.npz", z=z_low, conf=c_low, frame=eval_idx)

        # 2. Training RGB + LiDAR depth + edge masks + planar normals
        for k, (train_idx, tf_frame) in enumerate(zip(plan["train"], train_frames)):
            if train_idx in plan["evaluation"] or train_idx in plan["excluded"]:
                raise ValueError("Split leakage detected")
            row = rows[train_idx]
            # Load training RGB from frozen source_train_dir (identical images!) and resize to 640x480
            with Image.open(source_train_dir / tf_frame["file_path"]) as im:
                rgb_u8 = np.asarray(im.convert("RGB").resize((w, h), Image.Resampling.LANCZOS))
            rgb_f32 = rgb_u8.astype(np.float32) / 255.0
            edge_w = _image_edge_weight(rgb_f32)
            rgb_edge = np.concatenate([rgb_f32, edge_w[..., None]], axis=-1).astype("<f4")

            z_low, c_low = load_depth_buffer(
                zf.read(f"depth/{row['photo']}.bin"), row["depthWidth"], row["depthHeight"]
            )
            dw, dh = row["depthWidth"], row["depthHeight"]
            fx_d, fy_d, cx_d, cy_d = scale_intrinsics(row["intrinsics"], row["width"], row["height"], dw, dh)
            fx_r, fy_r, cx_r, cy_r = scale_intrinsics(
                (tf_frame["fl_x"], tf_frame["fl_y"], tf_frame["cx"], tf_frame["cy"]),
                tf_frame["w"], tf_frame["h"], w, h,
            )

            valid_c2, _, _, safe_c2 = depth_discontinuity_mask(z_low, c_low, min_conf=2, dilate=1)
            valid_c1, _, _, _ = depth_discontinuity_mask(z_low, c_low, min_conf=1, dilate=0)
            n_low, planar_low = depth_to_normals(z_low, valid_c2, safe_c2, fx_d, fy_d, cx_d, cy_d)

            z_hi = upsample_nearest_grid(np.where(np.isfinite(z_low), z_low, 0.0).astype("<f4"), h, w)
            n_hi = upsample_nearest_grid(n_low, h, w)
            planar_hi = upsample_nearest_grid(planar_low, h, w).astype(np.float32)
            norm_plan = np.concatenate([n_hi, planar_hi[..., None]], axis=-1).astype("<f4")

            masks_hi = {
                "valid_c1": upsample_nearest_grid(valid_c1, h, w).astype(np.uint8),
                "safe_c2": upsample_nearest_grid(safe_c2, h, w).astype(np.uint8),
            }

            c2w = np.array(tf_frame["transform_matrix"], dtype=np.float64)
            w2c = np.linalg.inv(c2w).astype(np.float32)
            # Column-major 16 floats for simd_float4x4
            view_col_major = [float(x) for x in w2c.T.ravel()]

            for mode, d in ds_dirs.items():
                re_name = f"re_{k:03d}.bin"
                z_name = f"z_{k:03d}.bin"
                m_name = f"m_{k:03d}.bin"
                n_name = f"n_{k:03d}.bin"
                (d / re_name).write_bytes(rgb_edge.tobytes())
                (d / z_name).write_bytes(z_hi.tobytes())
                (d / m_name).write_bytes(masks_hi[mode].tobytes())
                (d / n_name).write_bytes(norm_plan.tobytes())
                views_meta[mode].append(
                    dict(
                        w=w, h=h, fx=fx_r, fy=fy_r, cx=cx_r, cy=cy_r,
                        view_col_major=view_col_major,
                        rgb_edge_file=re_name, depth_file=z_name, mask_file=m_name, normal_file=n_name,
                    )
                )

    for mode, d in ds_dirs.items():
        (d / "views.json").write_text(json.dumps(views_meta[mode], indent=2))
    return ds_dirs


def _colorize_depth(z: np.ndarray, z_min: float, z_max: float) -> Image.Image:
    t = np.clip((z - z_min) / max(1e-3, z_max - z_min), 0.0, 1.0)
    # Clean perceptual cyan-blue-yellow-red ramp
    r = np.clip(1.5 - np.abs(4.0 * t - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * t - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * t - 1.0), 0.0, 1.0)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    rgb[z <= 0.05] = 24
    return Image.fromarray(rgb)


def _colorize_depth_err(pred_z: np.ndarray, pred_a: np.ndarray, gt_z: np.ndarray, safe_mask: np.ndarray) -> Image.Image:
    err_mm = np.abs(pred_z - gt_z) * 1000.0
    t = np.clip(err_mm / 80.0, 0.0, 1.0)  # 0 mm -> green, 40 mm -> yellow, >=80 mm -> red
    r = np.clip(2.0 * t, 0.0, 1.0)
    g = np.clip(2.0 * (1.0 - t), 0.0, 1.0)
    b = np.full_like(t, 0.12)
    rgb = (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)
    invalid = (~safe_mask) | (pred_a < 0.5)
    rgb[invalid] = 40
    return Image.fromarray(rgb)


def _colorize_floaters(rgb_u8: np.ndarray, front_alpha: np.ndarray, safe_mask: np.ndarray) -> Image.Image:
    base = (rgb_u8.astype(np.float32) * 0.45)
    fa = np.where(safe_mask, np.clip(front_alpha, 0.0, 1.0), 0.0)
    # Highlight free-space floaters in bright magenta (#ff248c)
    magenta = np.array([255.0, 36.0, 140.0], dtype=np.float32)
    blend = base * (1.0 - fa[..., None]) + magenta * fa[..., None]
    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))


def evaluate_model_e03(
    ply_path: Path,
    ref_dir: Path,
    eval_depth_dir: Path,
    plan: dict,
    out_dir: Path,
    render_bin: Path,
    shader_path: Path,
    arm: str,
    seed: int,
):
    frames = json.loads((ref_dir / "transforms.json").read_text())["frames"]
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        tmp = Path(td)
        splat = tmp / "model.splat"
        convert_ply_to_splat(ply_path, splat, format_mode="irgs2")
        xyz = np.frombuffer(splat.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
        eval_depths = []
        for i, f in enumerate(frames):
            w, h = f["w"], f["h"]
            v = np.linalg.inv(f["transform_matrix"])
            p = [
                [2 * f["fl_x"] / w, 0, 1 - 2 * f["cx"] / w, 0],
                [0, 2 * f["fl_y"] / h, 2 * f["cy"] / h - 1, 0],
                [0, 0, -1.001, -0.02],
                [0, 0, -1, 0],
            ]
            order = np.argsort(xyz @ v[2, :3]).astype("<u4")
            Path(str(splat) + str(i)).write_bytes(np.array([v.T, np.transpose(p)], "<f4").tobytes() + order.tobytes())
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            gz, gc = ed["z"], ed["conf"]
            eval_depths.append((gz, gc))
            gt_z_hi = upsample_nearest_grid(
                np.where((gc == 2) & np.isfinite(gz) & (gz >= 0.25) & (gz <= 6.5), gz, 0.0).astype("<f4"), h, w
            )
            Path(str(splat) + str(i) + ".gtz").write_bytes(gt_z_hi.tobytes())

        subprocess.run([str(render_bin), str(shader_path), str(splat), str(len(frames))], check=True)

        views_out = []
        for i, f in enumerate(frames):
            w, h = f["w"], f["h"]
            bgra = np.fromfile(str(splat) + str(i) + ".bgra", dtype=np.uint8).reshape(h, w, 4)
            rgb = bgra[:, :, 2::-1]
            geom = np.fromfile(str(splat) + str(i) + ".geom", dtype=np.float32).reshape(h, w, 4)
            pred_z, pred_std, pred_a, pred_fa = geom[..., 0], geom[..., 1], geom[..., 2], geom[..., 3]
            with Image.open(ref_dir / f["file_path"]) as photo:
                actual = np.asarray(photo.convert("RGB"))
            gz_low, gc_low = eval_depths[i]
            m = evaluate_e03_frame(
                rgb, pred_a, pred_z, pred_fa, actual, gz_low, gc_low,
                (f["fl_x"], f["fl_y"], f["cx"], f["cy"]), crop=tuple(plan["crop"]),
            )
            m["frame"] = plan["evaluation"][i]
            m["depth_std_med_mm"] = float(np.median(pred_std[pred_a >= 0.5]) * 1000.0) if np.any(pred_a >= 0.5) else None
            views_out.append(m)

            # Save visual artifacts
            Image.fromarray(rgb).save(out_dir / f"view{i}.png")
            _, _, _, safe_low = depth_discontinuity_mask(gz_low, gc_low, min_conf=2, dilate=1)
            safe_hi = upsample_nearest_grid(safe_low, h, w)
            gz_hi = upsample_nearest_grid(np.where(np.isfinite(gz_low), gz_low, 0.0), h, w)
            valid_gt = gz_hi[safe_hi]
            z_lo = float(np.percentile(valid_gt, 2)) if len(valid_gt) else 0.3
            z_hi_v = float(np.percentile(valid_gt, 98)) if len(valid_gt) else 3.0
            _colorize_depth(pred_z, z_lo, z_hi_v).save(out_dir / f"depth{i}.png")
            _colorize_depth_err(pred_z, pred_a, gz_hi, safe_hi).save(out_dir / f"derr{i}.png")
            _colorize_floaters(rgb, pred_fa, safe_hi).save(out_dir / f"floater{i}.png")
            gt_depth_vis = out_dir.parent / "reference" / f"gt_depth{i}.png"
            if not gt_depth_vis.exists():
                _colorize_depth(np.where(safe_hi, gz_hi, 0.0), z_lo, z_hi_v).save(gt_depth_vis)

        result = dict(
            arm=arm,
            seed=seed,
            splats=int(len(xyz)),
            irgs2_bytes=int(splat.stat().st_size),
            views=views_out,
        )
        (out_dir / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
        return result


def train_brush_matched(source_train_dir: Path, out_dir: Path, steps: int, seed: int, width: int):
    brush = bundled_brush().resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    cmd = [
        str(brush), str(source_train_dir),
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


def train_metal_e03(trainer_bin: Path, ds_dir: Path, out_dir: Path, arm_cfg: dict, steps: int, seed: int):
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    ply_out = out_dir / f"model_{steps}.ply"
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
        "--sh-degree", "3",
        "--depth-lambda", str(arm_cfg["depth_lambda"]),
        "--free-lambda", str(arm_cfg["free_lambda"]),
        "--normal-lambda", str(arm_cfg["normal_lambda"]),
        "--surf-normal-lambda", str(arm_cfg["surf_normal_lambda"]),
        "--scale-flat-lambda", str(arm_cfg["scale_flat_lambda"]),
        "--scale-max-lambda", str(arm_cfg["scale_max_lambda"]),
        "--use-edge-weight", str(arm_cfg["use_edge_weight"]),
        "--refine-stop", str(int(steps * 0.72)),
        "--reset-opac-step", str(int(steps * 0.35) if steps >= 900 else 0),
    ]
    with (out_dir / "log").open("wb") as log:
        subprocess.run(cmd, cwd=out_dir, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)
    return ply_out


def aggregate_case(case_dir: Path, arms: list[str], seeds: list[int], eval_ids: list[int]):
    extractors = {
        "psnr_db": lambda v: v["full"]["psnr_db"],
        "ssim": lambda v: v["full"]["ssim"],
        "crop_psnr_db": lambda v: v["crop"]["psnr_db"],
        "holes_pct": lambda v: v["hole_fraction"] * 100.0,
        "floater_pct": lambda v: v["floater_pct"],
        "front_alpha": lambda v: v["front_alpha_mean"],
        "depth_med_mm": lambda v: v["depth_c2_safe"]["med_mm"],
        "depth_p95_mm": lambda v: v["depth_c2_safe"]["p95_mm"],
        "depth_c1_med_mm": lambda v: v["depth_c1_safe"]["med_mm"],
        "depth_edge_med_mm": lambda v: v["depth_edge"]["med_mm"],
        "depth_std_mm": lambda v: v["depth_std_med_mm"],
        "plane_gt_rms_mm": lambda v: v["plane"]["plane_to_gt_rms_mm"],
        "plane_wave_rms_mm": lambda v: v["plane"]["plane_waviness_rms_mm"],
        "normal_med_deg": lambda v: v["normal_med_deg"],
        "edge_psnr_db": lambda v: v["edge_psnr_db"],
        "edge_sharpness": lambda v: v["edge_sharpness_ratio"],
        "edge_width_px": lambda v: v["edge_width"]["pred_width_px"],
    }
    summary = {}
    for arm in arms:
        runs = []
        elapsed = []
        splats = []
        rss = []
        for seed in seeds:
            folder = case_dir / f"{arm}_{seed}"
            data = json.loads((folder / "scores.json").read_text())
            runs.append(data["views"])
            splats.append(data["splats"])
            st = json.loads((folder / "stats.json").read_text())
            elapsed.append(st["elapsed_sec"])
            if "peak_rss_mib" in st:
                rss.append(st["peak_rss_mib"])
        metrics = {}
        for key, fn in extractors.items():
            by_seed = []
            all_vals = []
            for run in runs:
                vals = [fn(v) for v in run if fn(v) is not None]
                if vals:
                    by_seed.append(median(vals))
                    all_vals.extend(vals)
            if by_seed:
                metrics[key] = dict(
                    median=float(median(by_seed)),
                    by_seed=[float(x) for x in by_seed],
                    low=float(min(all_vals)),
                    high=float(max(all_vals)),
                )
            else:
                metrics[key] = dict(median=None, by_seed=[], low=None, high=None)
        summary[arm] = dict(
            label="Brush 0.3.0 (RGB)" if arm == "brush" else E03_ARMS[arm]["label"],
            metrics=metrics,
            runs=runs,
            median_sec=float(median(elapsed)),
            median_splats=int(median(splats)),
            peak_rss_mib=float(max(rss)) if rss else None,
        )
    # Compute paired deltas vs internal RGB baseline
    if "rgb" in summary:
        for arm in arms:
            if arm == "rgb":
                continue
            deltas = {}
            for key in extractors:
                a_s = summary["rgb"]["metrics"][key]["by_seed"]
                b_s = summary[arm]["metrics"][key]["by_seed"]
                if len(a_s) == len(b_s) and a_s:
                    d = [b - a for a, b in zip(a_s, b_s)]
                    deltas[key] = dict(median=float(median(d)), low=float(min(d)), high=float(max(d)))
            summary[arm]["delta_vs_rgb"] = deltas
    return summary


def run_case(
    name: str,
    scan_path: Path,
    plan_path: Path,
    source_train_dir: Path,
    ref_dir: Path,
    out_root: Path,
    steps: int,
    seeds: list[int],
    include_brush: bool,
    arms_to_run: list[str],
    bins,
):
    trainer_bin, render_bin, shader_path = bins
    plan = json.loads(plan_path.read_text())
    case_dir = out_root / name
    case_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not (case_dir / "reference").exists():
        shutil.copytree(ref_dir, case_dir / "reference")
    (case_dir / "plan.json").write_text(json.dumps(plan, indent=2))

    ds_dirs = prepare_e03_datasets(scan_path, plan, source_train_dir, case_dir)
    eval_depth_dir = case_dir / "eval_depths"

    all_arms = (["brush"] if include_brush else []) + arms_to_run
    for seed in seeds:
        for arm in all_arms:
            run_dir = case_dir / f"{arm}_{seed}"
            if (run_dir / "scores.json").exists():
                print(f"[skip] {name}/{arm}_{seed}", flush=True)
                continue
            print(f"[run ] {name}/{arm}_{seed} ({steps} steps)...", flush=True)
            if arm == "brush":
                ply = train_brush_matched(source_train_dir, run_dir, steps, seed, plan["width"])
            else:
                acfg = E03_ARMS[arm]
                ply = train_metal_e03(trainer_bin, ds_dirs[acfg["mask_mode"]], run_dir, acfg, steps, seed)
            res = evaluate_model_e03(
                ply, case_dir / "reference", eval_depth_dir, plan, run_dir, render_bin, shader_path, arm, seed
            )
            m0 = res["views"][1]
            print(
                f"       PSNR={m0['full']['psnr_db']:.2f}dB Z_med={m0['depth_c2_safe']['med_mm']:.1f}mm "
                f"Float={m0['floater_pct']:.2f}% Plane={m0['plane']['plane_to_gt_rms_mm']:.1f}mm "
                f"N={m0['normal_med_deg']:.1f}deg EdgePSNR={m0['edge_psnr_db']:.2f}dB "
                f"Sharp={m0['edge_sharpness_ratio']:.2f} W10-90={m0['edge_width']['pred_width_px']:.2f}px",
                flush=True,
            )

    summary = aggregate_case(case_dir, all_arms, seeds, plan["evaluation"])
    ref_frames = json.loads((case_dir / "reference/transforms.json").read_text())["frames"]
    case_payload = dict(
        case=name,
        steps=steps,
        seeds=seeds,
        ids=plan["evaluation"],
        images=[f["file_path"] for f in ref_frames],
        arms=all_arms,
        summary=summary,
    )
    (case_dir / "summary.json").write_text(json.dumps(case_payload, indent=2))
    return case_payload


def write_report(out_root: Path, cases: list[dict]):
    (out_root / "results.json").write_text(json.dumps(cases, indent=2))
    tpl = Path(__file__).with_name("depth_e03.html").read_text(encoding="utf8")
    (out_root / "compare.html").write_text(
        tpl.replace("__DATA__", json.dumps(cases).replace("<", r"\u003c")), encoding="utf8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Unused private output directory")
    parser.add_argument("--case", action="append", required=True,
                        help="name:scan.iroomscan:plan.json:train_dir:ref_dir")
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--arms", default="rgb,depth_naive,depth_edge,depth_normal")
    parser.add_argument("--include-brush", action="store_true")
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    bins = build_binaries(out_root / "_bin")

    cases = []
    for spec in args.case:
        name, scan_p, plan_p, train_p, ref_p = spec.split(":", 4)
        payload = run_case(
            name, Path(scan_p).resolve(), Path(plan_p).resolve(),
            Path(train_p).resolve(), Path(ref_p).resolve(),
            out_root, args.steps, seeds, args.include_brush, arms, bins,
        )
        cases.append(payload)
    write_report(out_root, cases)
    print(f"Wrote E03 report to {out_root / 'compare.html'}")


if __name__ == "__main__":
    main()
