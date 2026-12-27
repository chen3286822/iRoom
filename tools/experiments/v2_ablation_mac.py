"""Layered academic ablation harness for Pillars 1, 2, and 3 (MetalV2Trainer + RenderV2Views).

Strictly reuses the SHA-256-locked, 0-leak splits and datasets prepared by paper_eval_mac.py
so every comparison against V1 baseline arms is 100% apples-to-apples on identical train/eval data.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image

from tools.experiments.depth_priors import (
    evaluate_e03_frame,
    measure_edge_width_10_90,
    sobel_magnitude,
    upsample_nearest_grid,
)
from tools.experiments.paper_eval_mac import (
    _default_roi,
    align_eval_pose_frozen_scene,
    measure_ruler_scale_mm,
    score_ocr_text,
)
from tools.experiments.run_depth_e03 import _open_scan_zip
from tools.experiments.score_poses import score as score_rgb
from tools.splat.ply_to_splat import convert_ply_to_splat

ROOT = Path(__file__).resolve().parents[2]

# Layered ablation arms building strictly on V1 tex16_stills_jba
V2_ARMS = {
    "p1_psf": dict(
        label="V1 + Pillar 1 (Projective EWA PSF)",
        tex_res=16,
        psf_filter=1,
        pose_opt=0,
        photo_affine=0,
        gn_tex=0,
        adaptive_rd=0,
        rd_budget_mib=0.0,
        steps=1500,
    ),
    "p0_bilin_gn": dict(
        label="V1 Bilinear + Pillar 2C (Diagonal Gauss-Newton Texels, no EWA)",
        tex_res=16,
        psf_filter=0,
        pose_opt=0,
        photo_affine=0,
        gn_tex=1,
        adaptive_rd=0,
        rd_budget_mib=0.0,
        steps=1500,
    ),
    "p1_p2_gn": dict(
        label="V1 + Pillar 1 + Pillar 2C (Diagonal Gauss-Newton Texels)",
        tex_res=16,
        psf_filter=1,
        pose_opt=0,
        photo_affine=0,
        gn_tex=1,
        adaptive_rd=0,
        rd_budget_mib=0.0,
        steps=1500,
    ),
    "p1_p2_full": dict(
        label="V1 + Pillar 1 + Pillar 2 (se(3) Pose + Photometry + GN)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=0,
        rd_budget_mib=0.0,
        steps=1500,
    ),
    "p1_p2_p3_iso": dict(
        label="Full V2: Pillar 1 + 2 + 3 (Adaptive RD {0..32} + NyqSplit, Iso-Byte)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        steps=1500,
    ),
    "p1_p2_p3_nosplit": dict(
        label="V2 Pillar 1 + 2 + 3 (Adaptive RD {0..32}, No NyqSplit, Iso-Byte)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=0,
        steps=1500,
    ),
    "p1_p2_p3_compact": dict(
        label="Full V2 Compact: Pillar 1 + 2 + 3 (Adaptive RD + NyqSplit, 18 MiB Tex)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=18.0,
        rd_nyq_split=1,
        steps=1500,
    ),
    "p1_p2_p3_hf_full4k": dict(
        label="Full V2 (Pillar 1+2+3 HF-RD + NyqSplit + 100% Full-4K, Iso-Byte)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        full4k=True,
        steps=1500,
    ),
    "p1_p2_p3_hf_full4k_compact": dict(
        label="Full V2 Compact (Pillar 1+2+3 HF-RD + NyqSplit + 100% Full-4K, 20 MiB Tex)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=20.0,
        rd_nyq_split=1,
        full4k=True,
        steps=1500,
    ),
    "v2_final_iso": dict(
        label="Full V2 Final (Pillar 1+2+3 + MAP-GN + OpacBin + BA-Gated Full-4K, Iso-Byte)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.015,
        tight_lambda=0.15,
        full4k=True,
        ba_gated=True,
        steps=1500,
    ),
    "v2_star_iso": dict(
        label="Full V2* (Pillar 1+2+3 + Crisp GN + OpacBin + BA-Gated Full-4K, Iso-Byte)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        gn_eta_start=0.85,
        gn_eta_end=0.35,
        gn_gamma=0.78,
        gn_lm=2.5,
        gn_tv=0.015,
        gn_l2=0.010,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.015,
        tight_lambda=0.15,
        full4k=True,
        ba_gated=True,
        steps=1500,
    ),
    "v2_star_compact": dict(
        label="Full V2* Compact (Pillar 1+2+3 + Crisp GN + OpacBin + BA-Gated Full-4K, 20 MiB Tex)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        gn_eta_start=0.85,
        gn_eta_end=0.35,
        gn_gamma=0.78,
        gn_lm=2.5,
        gn_tv=0.015,
        gn_l2=0.010,
        adaptive_rd=1,
        rd_budget_mib=20.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.015,
        tight_lambda=0.15,
        full4k=True,
        ba_gated=True,
        steps=1500,
    ),
    "v2_best_iso": dict(
        label="Ours V2 (Pillar 1+2+3 HF-RD + NyqSplit + BA-Gated Full-4K, Iso-Byte, 1500s)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        gn_eta_start=0.85,
        gn_eta_end=0.35,
        gn_gamma=0.78,
        gn_lm=2.5,
        gn_tv=0.015,
        gn_l2=0.010,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.0,
        tight_lambda=0.0,
        full4k=True,
        ba_gated=True,
        steps=1500,
    ),
    "v2_best_compact": dict(
        label="Ours V2 Compact (Pillar 1+2+3 HF-RD + NyqSplit + BA-Gated Full-4K, 20 MiB Tex)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        gn_eta_start=0.85,
        gn_eta_end=0.35,
        gn_gamma=0.78,
        gn_lm=2.5,
        gn_tv=0.015,
        gn_l2=0.010,
        adaptive_rd=1,
        rd_budget_mib=20.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.0,
        tight_lambda=0.0,
        full4k=True,
        ba_gated=True,
        steps=1500,
    ),
    "v2_best_2500": dict(
        label="Ours V2 Converged (2500 steps, Pillar 1+2+3 HF-RD + NyqSplit + BA-Gated Full-4K)",
        tex_res=16,
        psf_filter=1,
        pose_opt=1,
        photo_affine=1,
        gn_tex=1,
        gn_eta_start=0.85,
        gn_eta_end=0.30,
        gn_gamma=0.80,
        gn_lm=2.5,
        gn_tv=0.015,
        gn_l2=0.010,
        adaptive_rd=1,
        rd_budget_mib=0.0,
        rd_nyq_split=1,
        opac_bin_lambda=0.0,
        tight_lambda=0.0,
        full4k=True,
        ba_gated=True,
        steps=2500,
    ),
}


def prepare_full4k_ds(scan_path: Path, v1_case_dir: Path, out_ds_dir: Path, ba_gated: bool = False) -> Path:
    """Build 100%-coverage Full-4K training dataset reusing exact V1 Joint-BA poses & 0-leak split."""
    if (out_ds_dir / "views.json").exists():
        return out_ds_dir
    out_ds_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    v1_ds = v1_case_dir / "ds_jba_stills_1920"
    raw_ds = v1_case_dir / "ds_stills_raw_1920"
    plan = json.loads((v1_case_dir / "split.json").read_text())
    still_audit = json.loads((v1_case_dir / "still_audit.json").read_text()) if (v1_case_dir / "still_audit.json").exists() else []
    jba_still_frames = {int(x["frame"]) for x in still_audit if x.get("used_jba")}
    train_set = set(plan["train"])
    eval_set = set(plan["evaluation"])
    excl_set = set(plan["excluded"])

    # Identify BA-registered RGB-D frames (their pose differs from raw ARKit pose)
    raw_rgbd_poses: dict[str, list[float]] = {}
    if ba_gated and (raw_ds / "views.json").exists():
        for rv in json.loads((raw_ds / "views.json").read_text()):
            if not rv.get("is_still"):
                raw_rgbd_poses[rv["rgb_edge_file"]] = rv["view_col_major"]

    # Symlink points3d.ply and all RGB-D binaries from V1 dataset
    for p in v1_ds.iterdir():
        if p.name == "views.json" or p.name.startswith("still_"):
            continue
        dst = out_ds_dir / p.name
        if not dst.exists():
            os.symlink(p.resolve(), dst)

    v1_views = json.loads((v1_ds / "views.json").read_text())
    out_views = []
    still_poses: dict[int, list[float]] = {}
    dropped_rgbd = 0
    for v in v1_views:
        if not v.get("is_still"):
            if ba_gated and v["rgb_edge_file"] in raw_rgbd_poses:
                rp = raw_rgbd_poses[v["rgb_edge_file"]]
                if np.allclose(v["view_col_major"], rp, atol=1e-6):
                    dropped_rgbd += 1
                    continue
            out_views.append(v)
        else:
            m = re.match(r"still_(\d+)_c\d+\.bin", v["rgb_edge_file"])
            if m:
                ti = int(m.group(1))
                if ba_gated and jba_still_frames and ti not in jba_still_frames:
                    continue
                if ti not in still_poses:
                    still_poses[ti] = v["view_col_major"]

    if ba_gated and (dropped_rgbd > 0 or len(still_poses) < len(still_audit)):
        print(f"  [BA-gate] kept {len(out_views)} BA-reg RGB-D (dropped {dropped_rgbd} unreg) + {len(still_poses)}/{len(still_audit)} BA-reg 4K stills", flush=True)

    with _open_scan_zip(scan_path) as zf:
        cap = json.loads(zf.read("capture.json"))
        rows = cap["frames"]
        for ti in sorted(still_poses.keys()):
            if ti not in train_set or ti in eval_set or ti in excl_set:
                raise ValueError(f"Leakage detected for still frame {ti}")
            row = rows[ti]
            st = row["still"]
            stem = row["photo"]
            with Image.open(io.BytesIO(zf.read(f"stills/{stem}.jpg"))) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            fh, fw = rgb.shape[:2]
            fname = f"full4k_{ti:04d}.rgb8"
            (out_ds_dir / fname).write_bytes(rgb.tobytes())
            ks = st["intrinsics"]
            out_views.append(dict(
                w=fw, h=fh,
                fx=float(ks[0]), fy=float(ks[4]), cx=float(ks[6]), cy=float(ks[7]),
                view_col_major=still_poses[ti],
                rgb_edge_file="", depth_file="", mask_file="", normal_file="",
                is_still=True, still_rgb8_file=fname, crop_w=960, crop_h=720,
            ))

    (out_ds_dir / "views.json").write_text(json.dumps(out_views, indent=2))
    return out_ds_dir


def build_v2_binaries(bin_dir: Path) -> tuple[Path, Path, Path, Path]:
    bin_dir = bin_dir.resolve()
    bin_dir.mkdir(parents=True, exist_ok=True)
    trainer_bin = bin_dir / "v2_trainer"
    render_bin = bin_dir / "render_v2"
    shader_copy = bin_dir / "shader.metal"
    ocr_bin = bin_dir / "vision_ocr"

    trainer_src = ROOT / "tools/experiments/MetalV2Trainer.swift"
    if not trainer_bin.exists() or trainer_src.stat().st_mtime > trainer_bin.stat().st_mtime:
        subprocess.run(["xcrun", "swiftc", "-O", str(trainer_src), "-o", str(trainer_bin)], check=True)

    render_src = ROOT / "tools/experiments/RenderV2Views.swift"
    if not render_bin.exists() or not shader_copy.exists() or render_src.stat().st_mtime > render_bin.stat().st_mtime:
        src = (ROOT / "iOS/iRoom/SplatView.swift").read_text()
        uniforms = src[src.index("struct SplatUniforms") :].split("\n}", 1)[0] + "\n}\n"
        shader_copy.write_text(src.split('let src = """', 1)[1].split('"""', 1)[0])
        harness = (ROOT / "AITest/Integration/SplatMetal.swift").read_text().split("for (version,", 1)[0]
        harness = harness.replace("width: 128, height: 128", "width: 640, height: 480")
        (bin_dir / "render_v2_main.swift").write_text(uniforms + harness + render_src.read_text())
        subprocess.run(["xcrun", "swiftc", "-O", "render_v2_main.swift", "-o", str(render_bin)], cwd=bin_dir, check=True)

    if not ocr_bin.exists():
        subprocess.run(["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/VisionOCR.swift"), "-o", str(ocr_bin)], check=True)

    return trainer_bin, render_bin, shader_copy, ocr_bin


def _render_views_v2(
    splat_path: Path,
    xyz: np.ndarray,
    poses_c2w: list[np.ndarray],
    frames_meta: list[dict],
    eval_depths: list[tuple[np.ndarray, np.ndarray]],
    render_bin: Path,
    shader_path: Path,
    itex_path: Path | None,
    psf_flag: int,
):
    W, H = int(frames_meta[0]["w"]), int(frames_meta[0]["h"])
    for i, (c2w, f) in enumerate(zip(poses_c2w, frames_meta)):
        v = np.linalg.inv(c2w)
        p = [
            [2 * f["fl_x"] / W, 0, 1 - 2 * f["cx"] / W, 0],
            [0, 2 * f["fl_y"] / H, 2 * f["cy"] / H - 1, 0],
            [0, 0, -1.001, -0.02],
            [0, 0, -1, 0],
        ]
        order = np.argsort(xyz @ v[2, :3]).astype("<u4")
        Path(str(splat_path) + str(i)).write_bytes(np.array([v.T, np.transpose(p)], "<f4").tobytes() + order.tobytes())
        gz, gc = eval_depths[i]
        gt_z_hi = upsample_nearest_grid(
            np.where((gc == 2) & np.isfinite(gz) & (gz >= 0.25) & (gz <= 6.5), gz, 0.0).astype("<f4"), H, W
        )
        Path(str(splat_path) + str(i) + ".gtz").write_bytes(gt_z_hi.tobytes())

    cmd = [
        str(render_bin),
        str(shader_path),
        str(splat_path),
        str(len(poses_c2w)),
        str(W),
        str(H),
        str(itex_path) if (itex_path is not None and itex_path.exists()) else "",
        str(int(psf_flag)),
    ]
    subprocess.run(cmd, check=True)

    out = []
    for i in range(len(poses_c2w)):
        bgra = np.fromfile(str(splat_path) + str(i) + ".bgra", dtype=np.uint8).reshape(H, W, 4)
        rgb = bgra[:, :, 2::-1].copy()
        geom = np.fromfile(str(splat_path) + str(i) + ".geom", dtype=np.float32).reshape(H, W, 4)
        out.append((rgb, geom[..., 0].copy(), geom[..., 1].copy(), geom[..., 2].copy(), geom[..., 3].copy()))
    return out


def train_and_eval_v2_arm(
    scene_name: str,
    scan_path: Path,
    v1_case_dir: Path,
    scene_spec: dict,
    arm_name: str,
    arm_cfg: dict,
    seed: int,
    out_arm_dir: Path,
    bins: tuple[Path, Path, Path, Path],
    steps_override: int | None = None,
    diag_out: Path | None = None,
) -> dict:
    trainer_bin, render_bin, shader_copy, ocr_bin = bins
    out_arm_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_arm_dir / "scores.json"
    if scores_path.exists():
        return json.loads(scores_path.read_text())

    if arm_cfg.get("full4k"):
        ds_name = "ds_jba_full4k_gated" if arm_cfg.get("ba_gated") else "ds_jba_full4k"
        ds_dir = prepare_full4k_ds(scan_path, v1_case_dir, out_arm_dir.parent / ds_name, ba_gated=bool(arm_cfg.get("ba_gated")))
    else:
        ds_dir = v1_case_dir / "ds_jba_stills_1920"
    ref_hd = v1_case_dir / "reference_1920"
    eval_depth_dir = v1_case_dir / "eval_depths"
    plan = json.loads((v1_case_dir / "split.json").read_text())

    steps = int(steps_override or arm_cfg["steps"])
    ply_path = out_arm_dir / f"model_{steps}.ply"
    itex_path = out_arm_dir / f"model_{steps}.itex"
    stats_path = out_arm_dir / "stats.json"

    if not ply_path.exists() or not itex_path.exists():
        cmd = [
            str(trainer_bin),
            "--mode", "train",
            "--shader", str(ROOT / "tools/experiments/MetalV2Shaders.metal"),
            "--dataset", str(ds_dir),
            "--out", str(ply_path),
            "--out-tex", str(itex_path),
            "--stats", str(stats_path),
            "--steps", str(steps),
            "--seed", str(seed),
            "--sh-degree", "3",
            "--max-splats", "50000",
            "--init-scale", "0.0045",
            "--surfel-init",
            "--surfel-flat-ratio", "0.08",
            "--split-scale-thresh", "0.0065",
            "--max-per-refine", "5000",
            "--depth-lambda", "0.12",
            "--free-lambda", "0.60",
            "--tight-lambda", str(arm_cfg.get("tight_lambda", 0.0)),
            "--normal-lambda", "0.15",
            "--surf-normal-lambda", "0.025",
            "--normal-edge-min", "0.0",
            "--scale-flat-lambda", "0.15",
            "--scale-max-lambda", "0.25",
            "--scale-max-thresh", "0.065",
            "--depth-decay-start", "150",
            "--refine-stop", "400",
            "--reset-opac-step", "0",
            "--still-prob", "0.60",
            "--tex-res", str(arm_cfg["tex_res"]),
            "--tex-start", "450",
            "--lr-tex", "0.022",
            "--tex-freeze-geom",
            "--psf-filter", str(arm_cfg["psf_filter"]),
            "--pose-opt", str(arm_cfg["pose_opt"]),
            "--photo-affine", str(arm_cfg["photo_affine"]),
            "--gn-tex", str(arm_cfg["gn_tex"]),
            "--adaptive-rd", str(arm_cfg["adaptive_rd"]),
            "--rd-budget-mib", str(arm_cfg["rd_budget_mib"]),
            "--rd-nyq-split", str(arm_cfg.get("rd_nyq_split", 0)),
            "--opac-bin-lambda", str(arm_cfg.get("opac_bin_lambda", 0.0)),
        ]
        for k_cfg, cli_flag in [
            ("gn_eta_start", "--gn-eta-start"),
            ("gn_eta_end", "--gn-eta-end"),
            ("gn_gamma", "--gn-gamma"),
            ("gn_lm", "--gn-lm"),
            ("gn_tv", "--gn-tv"),
            ("gn_l2", "--gn-l2"),
        ]:
            if k_cfg in arm_cfg:
                cmd.extend([cli_flag, str(arm_cfg[k_cfg])])
        if diag_out is not None:
            cmd.extend(["--diag-out", str(diag_out)])
        t0 = time.time()
        with (out_arm_dir / "train.log").open("w") as logf:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
        train_sec = time.time() - t0
    else:
        st = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        train_sec = float(st.get("elapsed_sec", 0.0))

    # Evaluate on held-out 1920x1440 views with identical protocol as paper_eval_mac.py
    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = scene_spec.get("roi") or _default_roi(W, H)
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    gt_text = str(scene_spec.get("gt_text") or "")
    rot_ccw = int(scene_spec.get("rotate_ccw") or 0)
    ruler_specs = scene_spec.get("rulers") or ([scene_spec["ruler"]] if scene_spec.get("ruler") else [])

    with tempfile.TemporaryDirectory(dir=out_arm_dir) as td:
        tmp = Path(td)
        splat2 = tmp / "eval.splat"
        convert_ply_to_splat(ply_path, splat2, format_mode="irgs2")
        splat_bytes = splat2.stat().st_size
        itex_bytes = itex_path.stat().st_size if itex_path.exists() else 0
        total_mib = float((splat_bytes + itex_bytes) / (1024 * 1024))
        xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]

        eval_depths, actuals, raw_poses = [], [], []
        for i, f in enumerate(frames):
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            eval_depths.append((ed["z"], ed["conf"]))
            with Image.open(ref_hd / f["file_path"]) as photo:
                actuals.append(np.asarray(photo.convert("RGB")))
            c2w = np.array(f["transform_matrix"], dtype=np.float64)
            c2w[3, :] = [0, 0, 0, 1]
            raw_poses.append(c2w)

        psf_eval = int(arm_cfg["psf_filter"])
        raw_renders = _render_views_v2(splat2, xyz, raw_poses, frames, eval_depths, render_bin, shader_copy, itex_path, psf_eval)

        aligned_poses, align_diags = [], []
        for i, f in enumerate(frames):
            rgb, pred_z, _, pred_a, _ = raw_renders[i]
            c2w_al, diag = align_eval_pose_frozen_scene(
                rgb, pred_z, pred_a, actuals[i], raw_poses[i],
                (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"])),
            )
            aligned_poses.append(c2w_al)
            align_diags.append(diag)

        if any(d["aligned"] for d in align_diags):
            aligned_renders = _render_views_v2(splat2, xyz, aligned_poses, frames, eval_depths, render_bin, shader_copy, itex_path, psf_eval)
        else:
            aligned_renders = raw_renders

        ocr_paths = []
        for i in range(len(frames)):
            roi_raw_im = Image.fromarray(raw_renders[i][0][ry0:ry1, rx0:rx1])
            roi_al_im = Image.fromarray(aligned_renders[i][0][ry0:ry1, rx0:rx1])
            if rot_ccw:
                roi_raw_im = roi_raw_im.rotate(rot_ccw, expand=True)
                roi_al_im = roi_al_im.rotate(rot_ccw, expand=True)
            roi_raw_im.save(out_arm_dir / f"roi{i}.png")
            roi_al_im.save(out_arm_dir / f"roi_aligned{i}.png")
            if gt_text:
                p_raw = tmp / f"ocr_raw_{i}.png"
                p_al = tmp / f"ocr_al_{i}.png"
                roi_raw_im.save(p_raw)
                roi_al_im.save(p_al)
                ocr_paths.extend([str(p_raw), str(p_al)])

        ocr_map = {}
        if ocr_paths:
            res_ocr = subprocess.run([str(ocr_bin), *ocr_paths], capture_output=True, text=True, check=True)
            for item in json.loads(res_ocr.stdout):
                ocr_map[item["path"]] = " ".join(line["text"] for line in item["lines"])

        views_out = []
        for i, f in enumerate(frames):
            rgb_raw, pred_z, pred_std, pred_a, free_a = raw_renders[i]
            rgb_al = aligned_renders[i][0]
            actual = actuals[i]
            gz, gc = eval_depths[i]
            intr = (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"]))
            m = evaluate_e03_frame(rgb_raw, pred_a, pred_z, free_a, actual, gz, gc, intr, crop=(rx0, ry0, rx1, ry1))
            m["frame"] = int(plan["evaluation"][i])

            gt_roi = actual[ry0:ry1, rx0:rx1]
            pr_roi = rgb_raw[ry0:ry1, rx0:rx1]
            gt_mag, _, _ = sobel_magnitude(gt_roi)
            pr_mag, _, _ = sobel_magnitude(pr_roi)
            e_mask = gt_mag >= np.percentile(gt_mag, 90)
            m["roi_sharpness"] = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
            m["roi_edge_width"] = measure_edge_width_10_90(gt_roi, pr_roi)

            al_full = score_rgb(rgb_al, actual)
            al_crop = score_rgb(rgb_al[ry0:ry1, rx0:rx1], gt_roi)
            m["aligned"] = dict(full=al_full, crop=al_crop, pose_align=align_diags[i])

            if gt_text:
                t_raw = ocr_map.get(str(tmp / f"ocr_raw_{i}.png"), "")
                t_al = ocr_map.get(str(tmp / f"ocr_al_{i}.png"), "")
                m["ocr_text"] = t_raw
                m["ocr_acc_pct"] = score_ocr_text(t_raw, gt_text) * 100.0
                m["aligned"]["ocr_text"] = t_al
                m["aligned"]["ocr_acc_pct"] = score_ocr_text(t_al, gt_text) * 100.0
            else:
                m["ocr_text"] = ""
                m["ocr_acc_pct"] = None
                m["aligned"]["ocr_text"] = ""
                m["aligned"]["ocr_acc_pct"] = None

            r_errs = []
            for rspec in ruler_specs:
                if int(rspec.get("frame_index", 0)) == i:
                    rm = measure_ruler_scale_mm(pred_z, tuple(rspec["p1"]), tuple(rspec["p2"]), intr, float(rspec["true_mm"]))
                    if rm["abs_err_mm"] is not None:
                        r_errs.append(rm["abs_err_mm"])
            m["ruler_err_mm"] = float(median(r_errs)) if r_errs else None
            views_out.append(m)

    ews = [v["roi_edge_width"]["pred_width_px"] for v in views_out if v["roi_edge_width"].get("pred_width_px") is not None]
    summary = dict(
        scene=scene_name,
        arm=arm_name,
        label=arm_cfg["label"],
        seed=seed,
        steps=steps,
        splats=int(len(xyz)),
        total_mib=total_mib,
        splat_mib=float(splat_bytes / (1024 * 1024)),
        itex_mib=float(itex_bytes / (1024 * 1024)),
        train_sec=train_sec,
        median_raw_psnr=float(median(v["full"]["psnr_db"] for v in views_out)),
        median_al_psnr=float(median(v["aligned"]["full"]["psnr_db"] for v in views_out)),
        median_al_ssim=float(median(v["aligned"]["full"]["ssim"] for v in views_out)),
        median_roi_psnr=float(median(v["aligned"]["crop"]["psnr_db"] for v in views_out)),
        median_roi_ssim=float(median(v["aligned"]["crop"]["ssim"] for v in views_out)),
        median_ocr_pct=float(median(v["aligned"]["ocr_acc_pct"] for v in views_out)) if gt_text else None,
        max_ocr_pct=float(max(v["aligned"]["ocr_acc_pct"] for v in views_out)) if gt_text else None,
        median_edge_w=float(median(ews)) if ews else 0.0,
        median_sharpness=float(median(v["roi_sharpness"] for v in views_out)),
        median_floater_pct=float(median(v["floater_pct"] for v in views_out)),
        median_z_mm=float(median(v["depth_c2_safe"]["med_mm"] for v in views_out)),
        median_plane_mm=float(median(v["plane"]["plane_to_gt_rms_mm"] for v in views_out)),
        ruler_err_mm=(
            float(median([v["ruler_err_mm"] for v in views_out if v["ruler_err_mm"] is not None]))
            if any(v["ruler_err_mm"] is not None for v in views_out)
            else None
        ),
        views=views_out,
    )
    scores_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1-root", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--scans-dir", type=Path, required=True)
    p.add_argument("--scenes", nargs="+", default=["S1_bookshelf"])
    p.add_argument("--arms", nargs="+", default=["p1_psf", "p1_p2_gn", "p1_p2_full", "p1_p2_p3_iso"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=0, help="Override arm steps if > 0")
    args = p.parse_args()

    bins = build_v2_binaries(args.out_root / "bin")
    results = []
    for scene in args.scenes:
        spec = json.loads((args.scans_dir / f"{scene}.spec.json").read_text())
        v1_case = args.v1_root / scene
        # Load V1 baseline reference row if present
        v1_ref_path = v1_case / "tex16_stills_jba_42" / "scores.json"
        if v1_ref_path.exists():
            v1s = json.loads(v1_ref_path.read_text())
            vs = v1s["views"]
            ocr_v1 = median(v["aligned"]["ocr_acc_pct"] for v in vs) if spec.get("gt_text") else None
            ew_v1 = median(v["roi_edge_width"]["pred_width_px"] for v in vs)
            al_p1 = median(v["aligned"]["full"]["psnr_db"] for v in vs)
            roi_p1 = median(v["aligned"]["crop"]["psnr_db"] for v in vs)
            sh_v1 = median(v["roi_sharpness"] for v in vs)
            print(
                f"[V1 REF] {scene:12s} | AlPSNR={al_p1:5.2f}dB ROIPSNR={roi_p1:5.2f}dB "
                f"OCR={ocr_v1 if ocr_v1 is not None else -1:5.1f}% EdgeW={ew_v1:4.2f}px "
                f"Sharp={sh_v1:.3f} Size={v1s['single_file_mib']:.1f}MiB",
                flush=True,
            )

        for arm in args.arms:
            arm_cfg = V2_ARMS[arm]
            for seed in args.seeds:
                print(f"[run V2] {scene}/{arm}_{seed} ({arm_cfg['label']})...", flush=True)
                res = train_and_eval_v2_arm(
                    scene, args.scans_dir / f"{scene}.iroomscan", v1_case, spec, arm, arm_cfg, seed,
                    args.out_root / scene / f"{arm}_{seed}", bins, steps_override=args.steps,
                )
                results.append(res)
                ocr_s = f"{res['median_ocr_pct']:5.1f}% (max {res['max_ocr_pct']:5.1f}%)" if res["median_ocr_pct"] is not None else "n/a"
                rul_s = f" Ruler={res['ruler_err_mm']:.2f}mm" if res["ruler_err_mm"] is not None else ""
                print(
                    f"         AlPSNR={res['median_al_psnr']:5.2f}dB ROIPSNR={res['median_roi_psnr']:5.2f}dB "
                    f"OCR={ocr_s} EdgeW={res['median_edge_w']:4.2f}px Sharp={res['median_sharpness']:.3f} "
                    f"Float={res['median_floater_pct']:.2f}% Z={res['median_z_mm']:.1f}mm{rul_s} "
                    f"Size={res['total_mib']:.1f}MiB ({res['train_sec']:.0f}s)",
                    flush=True,
                )

    (args.out_root / "v2_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"Saved -> {args.out_root / 'v2_summary.json'}")


if __name__ == "__main__":
    main()
