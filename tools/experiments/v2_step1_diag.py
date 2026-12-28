"""Controlled Step 1 discriminant experiments for iRoom V2 textured surfels.

Implements a strict fair evaluation protocol:
  - Shared frozen SIFT+PnP aligned eval poses computed ONCE per scene against
    the frozen V1 baseline render (`paper_v1_mac/<scene>/tex16_stills_jba_42`).
  - Raw ARKit poses AND shared frozen aligned poses evaluated with unified metrics
    on the SAME rendered images (never mixing raw EdgeW with aligned PSNR).
  - Strict full-string Levenshtein CER (with I/D/S breakdown and extra_chars)
    alongside legacy semi-global target-phrase substring OCR score.
  - Decoupled inference filter evaluation (`psf_eval` in {0, 1}).
  - Reuse of existing `paper_v2_mac/<scene>/ds_jba_full4k_gated` datasets (read-only).

All outputs live under `artifacts/studio/private_runs/paper_v2_step1_diag`.
"""

from __future__ import annotations

import argparse
import json
import os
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
)
from tools.experiments.paper_eval_mac import (
    _default_roi,
    _norm_ocr_alnum,
    align_eval_pose_frozen_scene,
    measure_ruler_scale_mm,
    score_ocr_text,
)
from tools.experiments.score_poses import score as score_rgb
from tools.experiments.v2_ablation_mac import (
    ROOT,
    _render_views_v2,
    build_v2_binaries,
)
from tools.splat.ply_to_splat import convert_ply_to_splat

V1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v1_mac"
V2_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_mac"
SCANS_DIR = ROOT / "artifacts/studio/private_runs/paper_scans"
OUT_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_step1_diag"
SCENES = ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]


def _levenshtein_ids(ref: str, pred: str) -> dict:
    """Exact full-string Levenshtein edit distance with S/D/I breakdown."""
    m, n = len(ref), len(pred)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    bt = [[0] * (n + 1) for _ in range(m + 1)]  # 1=diag/match, 2=sub, 3=del, 4=ins
    for i in range(1, m + 1):
        dp[i][0] = i
        bt[i][0] = 3
    for j in range(1, n + 1):
        dp[0][j] = j
        bt[0][j] = 4
    for i in range(1, m + 1):
        rc = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == pred[j - 1] else 1
            best = dp[i - 1][j - 1] + cost
            op = 1 if cost == 0 else 2
            if dp[i - 1][j] + 1 < best:
                best = dp[i - 1][j] + 1
                op = 3
            if dp[i][j - 1] + 1 < best:
                best = dp[i][j - 1] + 1
                op = 4
            dp[i][j] = best
            bt[i][j] = op
    i, j = m, n
    sub = dele = ins = 0
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == 1:
            i -= 1
            j -= 1
        elif op == 2:
            sub += 1
            i -= 1
            j -= 1
        elif op == 3:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    ed = sub + dele + ins
    return dict(ed=ed, sub=sub, dele=dele, ins=ins, ref_len=m, pred_len=n)


def score_ocr_strict(pred: str, gt_text: str) -> dict:
    """Compute legacy substring OCR % and strict full-string CER / extra chars."""
    phrases = [_norm_ocr_alnum(p) for p in gt_text.split("|") if _norm_ocr_alnum(p)]
    ref = "".join(phrases)
    pnorm = _norm_ocr_alnum(pred)
    legacy_pct = score_ocr_text(pred, gt_text) * 100.0
    if not ref:
        return dict(
            legacy_ocr_pct=legacy_pct,
            full_cer_pct=0.0,
            sub=0,
            dele=0,
            ins=0,
            extra_chars=len(pnorm),
            ref_len=0,
            pred_len=len(pnorm),
        )
    ids = _levenshtein_ids(ref, pnorm)
    return dict(
        legacy_ocr_pct=legacy_pct,
        full_cer_pct=100.0 * ids["ed"] / max(1, len(ref)),
        sub=ids["sub"],
        dele=ids["dele"],
        ins=ids["ins"],
        extra_chars=max(0, len(pnorm) - len(ref)),
        ref_len=len(ref),
        pred_len=len(pnorm),
    )


def get_or_build_shared_poses(scene: str, bins) -> tuple[list[np.ndarray], list[dict]]:
    pose_path = OUT_ROOT / scene / "shared_eval_poses.json"
    if pose_path.exists():
        data = json.loads(pose_path.read_text())
        return [np.array(m, dtype=np.float64) for m in data["aligned_poses"]], data["diags"]

    pose_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    _, render_bin, shader_copy, _ = bins
    v1_case = V1_ROOT / scene
    ref_hd = v1_case / "reference_1920"
    eval_depth_dir = v1_case / "eval_depths"
    v1_arm = v1_case / "tex16_stills_jba_42"
    ply_path = v1_arm / "model_1500.ply"
    itex_path = v1_arm / "model_1500.itex"

    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    with tempfile.TemporaryDirectory(dir=pose_path.parent) as td:
        splat2 = Path(td) / "ref.splat"
        convert_ply_to_splat(ply_path, splat2, format_mode="irgs2")
        xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
        eval_depths, actuals, raw_poses = [], [], []
        for i, f in enumerate(frames):
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            eval_depths.append((ed["z"], ed["conf"]))
            with Image.open(ref_hd / f["file_path"]) as im:
                actuals.append(np.asarray(im.convert("RGB")))
            c2w = np.array(f["transform_matrix"], dtype=np.float64)
            c2w[3, :] = [0, 0, 0, 1]
            raw_poses.append(c2w)
        raw_renders = _render_views_v2(splat2, xyz, raw_poses, frames, eval_depths, render_bin, shader_copy, itex_path, psf_flag=0)
        aligned_poses, diags = [], []
        for i, f in enumerate(frames):
            rgb, pred_z, _, pred_a, _ = raw_renders[i]
            c2w_al, diag = align_eval_pose_frozen_scene(
                rgb, pred_z, pred_a, actuals[i], raw_poses[i],
                (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"])),
            )
            aligned_poses.append(c2w_al)
            diags.append(diag)

    payload = dict(
        reference_model=str(v1_arm.relative_to(ROOT)),
        aligned_poses=[m.tolist() for m in aligned_poses],
        diags=diags,
    )
    pose_path.write_text(json.dumps(payload, indent=2))
    print(f"[shared-poses] {scene}: {[round(d['shift_mm'], 2) for d in diags]} mm | aligned={[d['aligned'] for d in diags]}", flush=True)
    return aligned_poses, diags


def get_or_build_gt_photo_ocr(scene: str, bins) -> list[dict]:
    """Run Vision OCR once on reference_1920/gt_roi{0,1,2}.png per scene and cache."""
    cache_path = OUT_ROOT / scene / "gt_photo_ocr.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    _, _, _, ocr_bin = bins
    ref_hd = V1_ROOT / scene / "reference_1920"
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
    gt_text = str(spec.get("gt_text") or "")
    paths = [str(ref_hd / f"gt_roi{i}.png") for i in range(3) if (ref_hd / f"gt_roi{i}.png").exists()]
    ocr_map = {}
    if paths:
        res_ocr = subprocess.run([str(ocr_bin), *paths], capture_output=True, text=True, check=True)
        for item in json.loads(res_ocr.stdout):
            ocr_map[item["path"]] = " ".join(line["text"] for line in item["lines"])
    out = []
    for p in paths:
        txt = ocr_map.get(p, "")
        sc = score_ocr_strict(txt, gt_text) if gt_text else None
        out.append(dict(path=p, text=txt, norm=_norm_ocr_alnum(txt), score=sc))
    cache_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def eval_model_shared(
    scene: str,
    ply_path: Path,
    itex_path: Path | None,
    out_json: Path,
    shared_poses: list[np.ndarray],
    bins,
    psf_eval: int,
    label: str = "",
    seed: int = 42,
    train_sec: float = 0.0,
) -> dict:
    if out_json.exists():
        return json.loads(out_json.read_text())

    gt_photo_ocr = get_or_build_gt_photo_ocr(scene, bins)

    _, render_bin, shader_copy, ocr_bin = bins
    v1_case = V1_ROOT / scene
    ref_hd = v1_case / "reference_1920"
    eval_depth_dir = v1_case / "eval_depths"
    plan = json.loads((v1_case / "split.json").read_text())
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = spec.get("roi") or _default_roi(W, H)
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)
    ruler_specs = spec.get("rulers") or ([spec["ruler"]] if spec.get("ruler") else [])

    out_json.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_json.parent) as td:
        tmp = Path(td)
        splat2 = tmp / "eval.splat"
        convert_ply_to_splat(ply_path, splat2, format_mode="irgs2")
        splat_bytes = splat2.stat().st_size
        itex_bytes = itex_path.stat().st_size if (itex_path is not None and itex_path.exists()) else 0
        total_mib = float((splat_bytes + itex_bytes) / (1024 * 1024))
        xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]

        eval_depths, actuals, raw_poses = [], [], []
        for i, f in enumerate(frames):
            ed = np.load(eval_depth_dir / f"eval_{i}.npz")
            eval_depths.append((ed["z"], ed["conf"]))
            with Image.open(ref_hd / f["file_path"]) as im:
                actuals.append(np.asarray(im.convert("RGB")))
            c2w = np.array(f["transform_matrix"], dtype=np.float64)
            c2w[3, :] = [0, 0, 0, 1]
            raw_poses.append(c2w)

        raw_renders = _render_views_v2(splat2, xyz, raw_poses, frames, eval_depths, render_bin, shader_copy, itex_path, psf_eval)
        sh_renders = _render_views_v2(splat2, xyz, shared_poses, frames, eval_depths, render_bin, shader_copy, itex_path, psf_eval)

        ocr_paths = []
        for i in range(len(frames)):
            if gt_text:
                for tag, rr in [("raw", raw_renders[i][0]), ("sh", sh_renders[i][0])]:
                    im = Image.fromarray(rr[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p_ocr = tmp / f"ocr_{tag}_{i}.png"
                    im.save(p_ocr)
                    ocr_paths.append(str(p_ocr))

        ocr_map = {}
        if ocr_paths:
            res_ocr = subprocess.run([str(ocr_bin), *ocr_paths], capture_output=True, text=True, check=True)
            for item in json.loads(res_ocr.stdout):
                ocr_map[item["path"]] = " ".join(line["text"] for line in item["lines"])

        views_out = []
        for i, f in enumerate(frames):
            rgb_raw, pred_z, _, pred_a, free_a = raw_renders[i]
            rgb_sh = sh_renders[i][0]
            actual = actuals[i]
            gz, gc = eval_depths[i]
            intr = (float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"]))
            gt_roi = actual[ry0:ry1, rx0:rx1]

            m_raw = evaluate_e03_frame(rgb_raw, pred_a, pred_z, free_a, actual, gz, gc, intr, crop=(rx0, ry0, rx1, ry1))
            sh_full = score_rgb(rgb_sh, actual)
            sh_roi = score_rgb(rgb_sh[ry0:ry1, rx0:rx1], gt_roi)
            gt_mag, _, _ = sobel_magnitude(gt_roi)
            pr_mag, _, _ = sobel_magnitude(rgb_sh[ry0:ry1, rx0:rx1])
            e_mask = gt_mag >= np.percentile(gt_mag, 90)
            sh_sharp = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
            sh_ew = measure_edge_width_10_90(gt_roi, rgb_sh[ry0:ry1, rx0:rx1])

            raw_ocr_str = ocr_map.get(str(tmp / f"ocr_raw_{i}.png"), "")
            sh_ocr_str = ocr_map.get(str(tmp / f"ocr_sh_{i}.png"), "")
            raw_ocr = score_ocr_strict(raw_ocr_str, gt_text) if gt_text else None
            sh_ocr = score_ocr_strict(sh_ocr_str, gt_text) if gt_text else None
            sh_cer_vs_gt_photo = None
            if i < len(gt_photo_ocr) and gt_photo_ocr[i]["norm"]:
                ref_gt = gt_photo_ocr[i]["norm"]
                ids_gt = _levenshtein_ids(ref_gt, _norm_ocr_alnum(sh_ocr_str))
                sh_cer_vs_gt_photo = float(100.0 * ids_gt["ed"] / max(1, len(ref_gt)))

            r_errs = []
            for rspec in ruler_specs:
                if int(rspec.get("frame_index", 0)) == i:
                    rm = measure_ruler_scale_mm(pred_z, tuple(rspec["p1"]), tuple(rspec["p2"]), intr, float(rspec["true_mm"]))
                    if rm["abs_err_mm"] is not None:
                        r_errs.append(rm["abs_err_mm"])

            views_out.append(dict(
                frame=int(plan["evaluation"][i]),
                raw_full_psnr=float(m_raw["full"]["psnr_db"]),
                raw_full_ssim=float(m_raw["full"]["ssim"]),
                raw_roi_psnr=float(m_raw["crop"]["psnr_db"]),
                raw_roi_ssim=float(m_raw["crop"]["ssim"]),
                sh_full_psnr=float(sh_full["psnr_db"]),
                sh_full_ssim=float(sh_full["ssim"]),
                sh_roi_psnr=float(sh_roi["psnr_db"]),
                sh_roi_ssim=float(sh_roi["ssim"]),
                sh_edge_w=float(sh_ew["pred_width_px"]) if sh_ew.get("pred_width_px") is not None else None,
                sh_sharp=sh_sharp,
                z_c2_mm=float(m_raw["depth_c2_safe"]["med_mm"]),
                floater_pct=float(m_raw["floater_pct"]),
                ruler_err_mm=float(median(r_errs)) if r_errs else None,
                raw_ocr_text=raw_ocr_str,
                raw_ocr=raw_ocr,
                sh_ocr_text=sh_ocr_str,
                sh_ocr=sh_ocr,
                sh_cer_vs_gt_photo=sh_cer_vs_gt_photo,
            ))

    def _med(key):
        vals = [v[key] for v in views_out if v.get(key) is not None]
        return float(median(vals)) if vals else None

    def _ocr_med(branch, key):
        vals = [v[branch][key] for v in views_out if v.get(branch) is not None]
        return float(median(vals)) if vals else None

    summary = dict(
        label=label,
        scene=scene,
        seed=seed,
        psf_eval=psf_eval,
        splats=int(len(xyz)),
        total_mib=total_mib,
        splat_mib=float(splat_bytes / (1024 * 1024)),
        itex_mib=float(itex_bytes / (1024 * 1024)),
        train_sec=train_sec,
        raw_full_psnr=_med("raw_full_psnr"),
        raw_full_ssim=_med("raw_full_ssim"),
        raw_roi_psnr=_med("raw_roi_psnr"),
        raw_roi_ssim=_med("raw_roi_ssim"),
        sh_full_psnr=_med("sh_full_psnr"),
        sh_full_ssim=_med("sh_full_ssim"),
        sh_roi_psnr=_med("sh_roi_psnr"),
        sh_roi_ssim=_med("sh_roi_ssim"),
        sh_edge_w=_med("sh_edge_w"),
        sh_sharp=_med("sh_sharp"),
        z_c2_mm=_med("z_c2_mm"),
        floater_pct=_med("floater_pct"),
        ruler_err_mm=_med("ruler_err_mm"),
        raw_ocr_sub=_ocr_med("raw_ocr", "legacy_ocr_pct"),
        raw_ocr_cer=_ocr_med("raw_ocr", "full_cer_pct"),
        sh_ocr_sub=_ocr_med("sh_ocr", "legacy_ocr_pct"),
        sh_ocr_cer=_ocr_med("sh_ocr", "full_cer_pct"),
        sh_ocr_extra=_ocr_med("sh_ocr", "extra_chars"),
        sh_ocr_sub_errs=_ocr_med("sh_ocr", "sub"),
        sh_ocr_del_errs=_ocr_med("sh_ocr", "dele"),
        sh_ocr_ins_errs=_ocr_med("sh_ocr", "ins"),
        sh_cer_vs_gt_photo=_med("sh_cer_vs_gt_photo"),
        views=views_out,
    )
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def train_arm(
    scene: str,
    arm_name: str,
    arm_cfg: dict,
    seed: int,
    bins,
    shared_poses: list[np.ndarray],
    eval_psfs: tuple[int, ...] = (0,),
    want_diag: bool = False,
) -> dict[int, dict]:
    trainer_bin, _, _, _ = bins
    ds_dir = V2_ROOT / scene / "ds_jba_full4k_gated"
    if not (ds_dir / "views.json").exists():
        raise FileNotFoundError(f"Missing prepared dataset: {ds_dir}")

    arm_dir = OUT_ROOT / scene / f"{arm_name}_{seed}"
    arm_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    steps = int(arm_cfg.get("steps", 1500))
    ply_path = arm_dir / f"model_{steps}.ply"
    itex_path = arm_dir / f"model_{steps}.itex"
    stats_path = arm_dir / "stats.json"
    diag_path = arm_dir / "diag.json"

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
            "--tight-lambda", "0.0",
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
            "--tex-res", str(arm_cfg.get("tex_res", 16)),
            "--tex-start", "450",
            "--lr-tex", str(arm_cfg.get("lr_tex", 0.022)),
            "--tex-freeze-geom",
            "--psf-filter", str(arm_cfg.get("psf_filter", 0)),
            "--pose-opt", str(arm_cfg.get("pose_opt", 0)),
            "--photo-affine", str(arm_cfg.get("photo_affine", 0)),
            "--gn-tex", str(arm_cfg.get("gn_tex", 0)),
            "--adaptive-rd", str(arm_cfg.get("adaptive_rd", 0)),
            "--rd-budget-mib", str(arm_cfg.get("rd_budget_mib", 0.0)),
            "--rd-nyq-split", str(arm_cfg.get("rd_nyq_split", 0)),
            "--opac-bin-lambda", "0.0",
            "--rgb-charb", str(arm_cfg.get("rgb_charb", 1)),
            "--gn-eta-start", str(arm_cfg.get("gn_eta_start", 0.85)),
            "--gn-eta-end", str(arm_cfg.get("gn_eta_end", 0.35)),
            "--gn-gamma", str(arm_cfg.get("gn_gamma", 0.78)),
            "--gn-lm", str(arm_cfg.get("gn_lm", 2.5)),
            "--gn-max-step", str(arm_cfg.get("gn_max_step", 0.18)),
            "--gn-tv", str(arm_cfg.get("gn_tv", 0.015)),
            "--gn-l2", str(arm_cfg.get("gn_l2", 0.010)),
            "--gn-beta1", str(arm_cfg.get("gn_beta1", 0.0)),
        ]
        if arm_cfg.get("tex_freeze_opac"):
            cmd.append("--tex-freeze-opac")
        if want_diag:
            cmd.extend(["--diag-out", str(diag_path)])
        t0 = time.time()
        print(f"  [train] {scene}/{arm_name}_{seed} ...", flush=True)
        with (arm_dir / "train.log").open("w") as logf:
            subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=True)
        train_sec = time.time() - t0
    else:
        st = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        train_sec = float(st.get("elapsed_sec", 0.0))

    results = {}
    for pe in eval_psfs:
        res = eval_model_shared(
            scene, ply_path, itex_path,
            arm_dir / f"eval_shared_psf{pe}.json",
            shared_poses, bins, psf_eval=pe,
            label=f"{arm_name} (eval_psf={pe})", seed=seed, train_sec=train_sec,
        )
        results[pe] = res
        ocr_s = f"{res['sh_ocr_sub']:.1f}% (CER {res['sh_ocr_cer']:.1f}%" + (f", vsGT {res['sh_cer_vs_gt_photo']:.1f}%)" if res.get("sh_cer_vs_gt_photo") is not None else ")") if res["sh_ocr_sub"] is not None else "n/a"
        print(
            f"  [eval] {scene}/{arm_name}_{seed} psf={pe} | "
            f"shPSNR={res['sh_full_psnr']:.2f} shSSIM={res['sh_full_ssim']:.3f} "
            f"roiPSNR={res['sh_roi_psnr']:.2f} roiSSIM={res['sh_roi_ssim']:.3f} "
            f"OCR={ocr_s} EW={res['sh_edge_w']:.2f} Z={res['z_c2_mm']:.1f}mm "
            f"Fl={res['floater_pct']:.2f}% {res['total_mib']:.1f}M ({train_sec:.1f}s)",
            flush=True,
        )
    return results


def reeval_baselines(bins):
    print("=== Re-evaluating existing V1 & V2 baselines under shared frozen poses ===", flush=True)
    for sc in SCENES:
        shared_poses, _ = get_or_build_shared_poses(sc, bins)
        entries = []
        for s in (42, 43, 44):
            entries.append((f"base_V1_s{s}", V1_ROOT / sc / f"tex16_stills_jba_{s}", 0))
            entries.append((f"base_V2C_s{s}", V2_ROOT / sc / f"v2_best_compact_{s}", 1))
            entries.append((f"base_V2I_s{s}", V2_ROOT / sc / f"v2_best_iso_{s}", 1))
        for tag, d, pe in entries:
            out_j = OUT_ROOT / sc / "baselines" / f"{tag}_psf{pe}.json"
            res = eval_model_shared(
                sc, d / "model_1500.ply", d / "model_1500.itex", out_j,
                shared_poses, bins, psf_eval=pe, label=tag, seed=int(tag.split("_s")[-1]),
            )
            ocr_s = f"{res['sh_ocr_sub']:.1f}% (CER {res['sh_ocr_cer']:.1f}%" + (f", vsGT {res['sh_cer_vs_gt_photo']:.1f}%)" if res.get("sh_cer_vs_gt_photo") is not None else ")") if res["sh_ocr_sub"] is not None else "n/a"
            print(
                f"  [base] {sc}/{tag:12s} | shPSNR={res['sh_full_psnr']:.2f} shSSIM={res['sh_full_ssim']:.3f} "
                f"roiPSNR={res['sh_roi_psnr']:.2f} roiSSIM={res['sh_roi_ssim']:.3f} "
                f"OCR={ocr_s} EW={res['sh_edge_w']:.2f} Z={res['z_c2_mm']:.1f}mm Fl={res['floater_pct']:.2f}% {res['total_mib']:.1f}M",
                flush=True,
            )


def run_phase_1a(bins):
    os.umask(0o077)
    reeval_baselines(bins)
    print("\n=== Phase 1a: Root-cause fix sweep (seed 42) ===", flush=True)
    # 1. Depth fix in isolation on S2_tea_table
    s2_poses, _ = get_or_build_shared_poses("S2_tea_table", bins)
    train_arm(
        "S2_tea_table", "fix_opac_only",
        dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1, tex_freeze_opac=True, gn_beta1=0.0, gn_lm=2.5, gn_tv=0.015, gn_l2=0.010),
        42, bins, s2_poses, eval_psfs=(1,),
    )
    # 2. Momentum + LM/TV fixes across all 3 scenes
    for arm_name, gn_beta1, gn_lm, gn_tv in [
        ("fix_mom_b70", 0.70, 4.0, 0.03),
        ("fix_mom_b80", 0.80, 6.0, 0.04),
    ]:
        for sc in SCENES:
            poses, _ = get_or_build_shared_poses(sc, bins)
            train_arm(
                sc, arm_name,
                dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1, tex_freeze_opac=True, gn_beta1=gn_beta1, gn_lm=gn_lm, gn_tv=gn_tv, gn_l2=0.010),
                42, bins, poses, eval_psfs=(1,),
            )


def run_phase_1a2(bins):
    os.umask(0o077)
    print("\n=== Phase 1a2: Properly scaled MAP-GN sweep + Full-4K Adam control (seed 42) ===", flush=True)
    # 1. Isolate whether ds_jba_full4k_gated alone affects S3 SSIM (uniform 16x16 + Bilinear + Adam + Charb + FreezeOpac)
    s3_poses, _ = get_or_build_shared_poses("S3_sideboard", bins)
    train_arm(
        "S3_sideboard", "diag_adam_full4k",
        dict(psf_filter=0, pose_opt=0, photo_affine=0, gn_tex=0, adaptive_rd=0, rd_nyq_split=0, tex_freeze_opac=True, rgb_charb=1, lr_tex=0.022),
        42, bins, s3_poses, eval_psfs=(0,),
    )
    # 2. Properly scaled MAP-GN A across S1, S2, S3
    map_a = dict(
        psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1,
        tex_freeze_opac=True, rgb_charb=1,
        gn_eta_start=0.35, gn_eta_end=0.10, gn_max_step=0.04, gn_beta1=0.80, gn_lm=4.0, gn_l2=0.25, gn_tv=0.25,
    )
    for sc in SCENES:
        poses, _ = get_or_build_shared_poses(sc, bins)
        train_arm(sc, "fix_map_gn_a", map_a, 42, bins, poses, eval_psfs=(1,))
    # 3. Firmer MAP-GN B across S1, S3
    map_b = dict(
        psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1,
        tex_freeze_opac=True, rgb_charb=1,
        gn_eta_start=0.25, gn_eta_end=0.06, gn_max_step=0.03, gn_beta1=0.85, gn_lm=6.0, gn_l2=0.50, gn_tv=0.50,
    )
    for sc in ("S1_bookshelf", "S3_sideboard"):
        poses, _ = get_or_build_shared_poses(sc, bins)
        train_arm(sc, "fix_map_gn_b", map_b, 42, bins, poses, eval_psfs=(1,))


def run_phase_1a3(bins):
    os.umask(0o077)
    print("\n=== Phase 1a3: Single midpoint MAP-GN probe (seed 42, S1 & S3) ===", flush=True)
    map_c = dict(
        psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1,
        tex_freeze_opac=True, rgb_charb=1,
        gn_eta_start=0.50, gn_eta_end=0.15, gn_max_step=0.06, gn_beta1=0.80, gn_lm=4.0, gn_l2=0.08, gn_tv=0.08,
    )
    for sc in ("S1_bookshelf", "S3_sideboard"):
        poses, _ = get_or_build_shared_poses(sc, bins)
        train_arm(sc, "fix_map_gn_c", map_c, 42, bins, poses, eval_psfs=(1,))


def run_phase_1b(
    bins,
    gn_beta1: float,
    gn_lm: float,
    gn_tv: float,
    gn_eta_start: float = 0.85,
    gn_eta_end: float = 0.35,
    gn_l2: float = 0.010,
    gn_max_step: float = 0.18,
    reuse_p1a_arm: str = "",
):
    os.umask(0o077)
    gn_star = dict(
        tex_freeze_opac=True, rgb_charb=1,
        gn_beta1=gn_beta1, gn_lm=gn_lm, gn_tv=gn_tv, gn_l2=gn_l2,
        gn_eta_start=gn_eta_start, gn_eta_end=gn_eta_end, gn_max_step=gn_max_step,
    )
    print(f"\n=== Phase 1b: Controlled 2x2 factorial & simple baseline (GN*: beta1={gn_beta1}, lm={gn_lm}, tv={gn_tv}, l2={gn_l2}, eta={gn_eta_start}->{gn_eta_end}, maxStep={gn_max_step}) ===", flush=True)

    s1_poses, _ = get_or_build_shared_poses("S1_bookshelf", bins)
    factorial_arms = [
        ("A_bilin_adam_charb", dict(psf_filter=0, pose_opt=0, photo_affine=0, gn_tex=0, adaptive_rd=0, rd_nyq_split=0, tex_freeze_opac=True, rgb_charb=1)),
        ("B_ewa_adam_charb",   dict(psf_filter=1, pose_opt=0, photo_affine=0, gn_tex=0, adaptive_rd=0, rd_nyq_split=0, tex_freeze_opac=True, rgb_charb=1)),
        ("C_bilin_gn_charb",   dict(psf_filter=0, pose_opt=0, photo_affine=0, gn_tex=1, adaptive_rd=0, rd_nyq_split=0, **gn_star)),
        ("D_ewa_gn_charb",     dict(psf_filter=1, pose_opt=0, photo_affine=0, gn_tex=1, adaptive_rd=0, rd_nyq_split=0, **gn_star)),
    ]
    for arm_name, cfg in factorial_arms:
        for s in (42, 43, 44):
            want_diag = (s == 42 and arm_name in ("C_bilin_gn_charb", "D_ewa_gn_charb"))
            train_arm("S1_bookshelf", arm_name, cfg, s, bins, s1_poses, eval_psfs=(0, 1), want_diag=want_diag)

    # Full V2 Compact & High-Cap with GN* across 3 seeds on S1
    v2_arms = [
        ("E_v2_compact_fix", dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=20.0, rd_nyq_split=1, **gn_star)),
        ("F_v2_highcap_fix", dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1, **gn_star)),
    ]
    for arm_name, cfg in v2_arms:
        for s in (42, 43, 44):
            want_diag = (s == 42 and arm_name == "F_v2_highcap_fix")
            train_arm("S1_bookshelf", arm_name, cfg, s, bins, s1_poses, eval_psfs=(1,), want_diag=want_diag)

    # Single-switch isolation on S1 (seed 42)
    train_arm(
        "S1_bookshelf", "D_plus_pose_photo",
        dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=0, rd_nyq_split=0, **gn_star),
        42, bins, s1_poses, eval_psfs=(1,),
    )
    train_arm(
        "S1_bookshelf", "F_no_nyqsplit",
        dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=0, **gn_star),
        42, bins, s1_poses, eval_psfs=(1,),
    )

    # Cross-scene check on S2 & S3 (seed 42)
    for sc in ("S2_tea_table", "S3_sideboard"):
        poses, _ = get_or_build_shared_poses(sc, bins)
        train_arm(
            sc, "C_bilin_gn_charb",
            dict(psf_filter=0, pose_opt=0, photo_affine=0, gn_tex=1, adaptive_rd=0, rd_nyq_split=0, **gn_star),
            42, bins, poses, eval_psfs=(0, 1),
        )
        train_arm(
            sc, "E_v2_compact_fix",
            dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=20.0, rd_nyq_split=1, **gn_star),
            42, bins, poses, eval_psfs=(1,),
        )
        reused = False
        if reuse_p1a_arm:
            src_dir = OUT_ROOT / sc / f"{reuse_p1a_arm}_42"
            if (src_dir / "model_1500.ply").exists() and (src_dir / "eval_shared_psf1.json").exists():
                print(f"  [reuse] {sc}/F_v2_highcap_fix_42 <- {reuse_p1a_arm}_42", flush=True)
                dst_dir = OUT_ROOT / sc / "F_v2_highcap_fix_42"
                dst_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                for fn in ("model_1500.ply", "model_1500.itex", "stats.json", "eval_shared_psf1.json"):
                    sp = src_dir / fn
                    dp = dst_dir / fn
                    if sp.exists() and not dp.exists():
                        os.symlink(sp.resolve(), dp)
                reused = True
        if not reused:
            train_arm(
                sc, "F_v2_highcap_fix",
                dict(psf_filter=1, pose_opt=1, photo_affine=1, gn_tex=1, adaptive_rd=1, rd_budget_mib=0.0, rd_nyq_split=1, **gn_star),
                42, bins, poses, eval_psfs=(1,),
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["1a", "1a2", "1a3", "1b"], required=True)
    p.add_argument("--gn-beta1", type=float, default=0.80)
    p.add_argument("--gn-lm", type=float, default=4.0)
    p.add_argument("--gn-tv", type=float, default=0.25)
    p.add_argument("--gn-l2", type=float, default=0.25)
    p.add_argument("--gn-eta-start", type=float, default=0.35)
    p.add_argument("--gn-eta-end", type=float, default=0.10)
    p.add_argument("--gn-max-step", type=float, default=0.04)
    p.add_argument("--reuse-p1a-arm", type=str, default="")
    args = p.parse_args()

    OUT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    bins = build_v2_binaries(OUT_ROOT / "bin")
    if args.phase == "1a":
        run_phase_1a(bins)
    elif args.phase == "1a2":
        run_phase_1a2(bins)
    elif args.phase == "1a3":
        run_phase_1a3(bins)
    else:
        run_phase_1b(
            bins, args.gn_beta1, args.gn_lm, args.gn_tv,
            args.gn_eta_start, args.gn_eta_end, args.gn_l2, args.gn_max_step,
            args.reuse_p1a_arm,
        )


if __name__ == "__main__":
    main()
