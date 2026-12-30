"""Mac P0-3 exporter and unified Dual-OCR (Apple Vision + RapidOCR PP-OCRv4) evaluator.

Subcommands:
  export-v2:
    Export 1920x1440 held-out RGB PNGs (`shared_aligned_{0,1,2}.png`, `raw_arkit_{0,1,2}.png`)
    plus `stats.json` and `scores.json` from local Mac Metal V1/V2 checkpoints.
    Verifies PSNR/SSIM parity against cached `eval_shared_psf*.json` when present.

  eval:
    Run BOTH Apple Vision OCR (`vision_ocr`) and cross-platform RapidOCR PP-OCRv4
    (`_run_rapidocr_batch` via isolated venv) on the exact same raw cropped (and
    `rotate_ccw`-rotated when required) ROI PNGs across GT, Mac V1/V2 exports,
    Windows P0-1/P0-2 competitors, and E1-E5 research exploration renders.
    Emits CSV/JSON tables, Markdown report, labeled ROI overview grid, 3x nearest
    detail crop sheet, and offline interactive dual-OCR HTML viewer.

All private outputs live outside git-tracked directories.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from typing import Any, Callable

import numpy as np
from PIL import Image

from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import (
    _run_rapidocr_batch,
    build_detail_crop_sheet,
    build_labeled_roi_grid,
    score_ocr_extended,
    spearman_rho,
)
from tools.experiments.v2_ablation_mac import ROOT, _render_views_v2, build_v2_binaries
from tools.splat.ply_to_splat import convert_ply_to_splat

V1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v1_mac"
STEP1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_step1_diag"
CHROMA_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_chroma_diag"
SCANS_DIR = ROOT / "artifacts/studio/private_runs/paper_scans"

RGB_METRIC_KEYS = (
    "full_psnr", "full_ssim", "roi_psnr", "roi_ssim",
    "edge_w", "sharp", "contrast", "p5", "p95", "fft_mid", "fft_high",
)

OCR_METRIC_KEYS = (
    "legacy_ocr_pct", "zh_char_recall_pct", "en_num_recall_pct",
    "cer_vs_gt_photo", "full_cer_pct", "exact_phrases_matched",
    "pred_total_chars",
)

# Strict safe ROI sub-regions for 3x nearest-neighbor detail sheets (no mirror/face reflections).
DETAIL_REGIONS: dict[str, list[tuple[str, list[int]]]] = {
    "S1_bookshelf": [
        ("底部书脊·洛丽塔/童话", [650, 1085, 920, 1215]),
        ("中文书脊·素描/人体", [565, 760, 825, 945]),
        ("中文书脊·数码/CG", [860, 835, 1110, 1015]),
        ("左下木纹与合页", [512, 1140, 662, 1264]),
    ],
    "S2_tea_table": [
        ("药盒主标题(未旋)", [740, 560, 1060, 860]),
        ("英文/说明书区", [760, 860, 1090, 1140]),
        ("袋装边缘/角落", [608, 432, 820, 660]),
    ],
    "S3_sideboard": [
        ("棉签罐主标题", [520, 380, 860, 740]),
        ("鼻部冲洗器区", [700, 760, 1040, 1140]),
    ],
}


def default_v2_export_catalog(scene: str) -> list[dict[str, Any]]:
    """Return local Mac Metal checkpoint specs to export for `scene`."""
    entries: list[dict[str, Any]] = [
        {
            "name": "iroom_v1_s42",
            "label": "iRoom V1 Metal (s42)",
            "model_dir": V1_ROOT / scene / "tex16_stills_jba_42",
            "psf_eval": 0,
            "cached_eval": None,
            "note": "V1 uniform 16x16 Sparse-Tex-Adam + LiDAR",
        },
        {
            "name": "iroom_v2_E_s42",
            "label": "iRoom V2 E Compact (s42)",
            "model_dir": STEP1_ROOT / scene / "E_v2_compact_fix_42",
            "psf_eval": 1,
            "cached_eval": STEP1_ROOT / scene / "E_v2_compact_fix_42" / "eval_shared_psf1.json",
            "note": "V2 MAP-GN* + AdaptiveRD compact",
        },
        {
            "name": "iroom_v2_F_s42",
            "label": "iRoom V2 F HighCap (s42)",
            "model_dir": STEP1_ROOT / scene / "F_v2_highcap_fix_42",
            "psf_eval": 1,
            "cached_eval": STEP1_ROOT / scene / "F_v2_highcap_fix_42" / "eval_shared_psf1.json",
            "note": "V2 MAP-GN* + AdaptiveRD high-cap",
        },
    ]
    f_chroma = CHROMA_ROOT / scene / "F_chroma_c50_150"
    if (f_chroma / "model_1500.ply").is_file():
        entries.append({
            "name": "iroom_v2_F_chroma_s42",
            "label": "iRoom V2 F_chroma (s42)",
            "model_dir": f_chroma,
            "psf_eval": 1,
            "cached_eval": f_chroma / "eval_shared_psf1.json",
            "note": "V2 F + chroma L2=0.50 TV=1.50",
        })
    f_tv = CHROMA_ROOT / scene / "F_tv_chroma"
    if (f_tv / "model_1500.ply").is_file():
        entries.append({
            "name": "iroom_v2_F_tv_chroma_s42",
            "label": "iRoom V2 F_tv_chroma (s42)",
            "model_dir": f_tv,
            "psf_eval": 1,
            "cached_eval": f_tv / "eval_shared_psf1.json",
            "note": "V2 F + strong TV chroma prior",
        })
    prod_gn = CHROMA_ROOT / scene / "prod_gn_u16"
    if (prod_gn / "model_1500.ply").is_file():
        entries.append({
            "name": "iroom_prod_gn_u16_s42",
            "label": "iRoom prod_gn_u16 (s42)",
            "model_dir": prod_gn,
            "psf_eval": 0,
            "cached_eval": prod_gn / "eval_shared_psf0.json",
            "note": "IRGS v3 uniform 16x16 + MAP-GN* + chroma",
        })
    return entries


def export_single_checkpoint(
    *,
    scene: str,
    name: str,
    label: str,
    model_dir: Path,
    out_dir: Path,
    psf_eval: int,
    bins: tuple[Path, Path, Path, Path],
    cached_eval: Path | None = None,
    steps: int = 1500,
    note: str = "",
) -> dict[str, Any]:
    """Render shared_aligned and raw_arkit 1920x1440 PNGs + stats.json + scores.json."""
    _, render_bin, shader_copy, _ = bins
    ply_path = model_dir / f"model_{steps}.ply"
    itex_path = model_dir / f"model_{steps}.itex"
    if not ply_path.is_file():
        raise FileNotFoundError(f"Missing PLY checkpoint: {ply_path}")

    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    eval_depth_dir = V1_ROOT / scene / "eval_depths"
    plan = json.loads((V1_ROOT / scene / "split.json").read_text(encoding="utf-8"))
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    shared_poses = [
        np.array(m, dtype=np.float64)
        for m in json.loads((STEP1_ROOT / scene / "shared_eval_poses.json").read_text(encoding="utf-8"))["aligned_poses"]
    ]
    raw_poses = []
    actuals = []
    eval_depths = []
    for i, f in enumerate(frames):
        c2w = np.array(f["transform_matrix"], dtype=np.float64)
        c2w[3, :] = [0, 0, 0, 1]
        raw_poses.append(c2w)
        with Image.open(ref_hd / f["file_path"]) as im:
            actuals.append(np.asarray(im.convert("RGB")))
        ed = np.load(eval_depth_dir / f"eval_{i}.npz")
        eval_depths.append((ed["z"], ed["conf"]))

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        splat2 = Path(td) / "model.splat"
        convert_ply_to_splat(ply_path, splat2, format_mode="irgs2")
        splat_bytes = splat2.stat().st_size
        itex_bytes = itex_path.stat().st_size if itex_path.is_file() else 0
        total_mib = float((splat_bytes + itex_bytes) / (1024 * 1024))
        xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
        itex_arg = itex_path if itex_path.is_file() else None

        sh_renders = _render_views_v2(splat2, xyz, shared_poses, frames, eval_depths, render_bin, shader_copy, itex_arg, psf_eval)
        raw_renders = _render_views_v2(splat2, xyz, raw_poses, frames, eval_depths, render_bin, shader_copy, itex_arg, psf_eval)

    scores: dict[str, Any] = {}
    for pose_tag, renders in (("shared_aligned", sh_renders), ("raw_arkit", raw_renders)):
        views = []
        for i, rr in enumerate(renders):
            rgb = rr[0]
            Image.fromarray(rgb).save(out_dir / f"{pose_tag}_{i}.png")
            if pose_tag == "shared_aligned":
                np.save(out_dir / f"{pose_tag}_{i}_depth.npy", np.asarray(rr[1], dtype=np.float32))
                np.save(out_dir / f"{pose_tag}_{i}_alpha.npy", np.asarray(rr[3], dtype=np.float32))
            m = eval_rgb_metrics(rgb, actuals[i], roi)
            m["view"] = i
            m["frame"] = int(plan["evaluation"][i])
            views.append(m)
        med = {}
        for k in RGB_METRIC_KEYS:
            vals = [v[k] for v in views if isinstance(v.get(k), (int, float))]
            med[k] = float(median(vals)) if vals else None
        scores[pose_tag] = {"views": views, "median": med}

    # Read optional training elapsed time from stats.json
    src_stats_p = model_dir / "stats.json"
    src_stats = json.loads(src_stats_p.read_text(encoding="utf-8")) if src_stats_p.is_file() else {}
    train_sec = src_stats.get("elapsed_sec")
    parity_diff = None
    if cached_eval is not None and cached_eval.is_file():
        ce = json.loads(cached_eval.read_text(encoding="utf-8"))
        d_psnr = abs(float(scores["shared_aligned"]["median"]["full_psnr"]) - float(ce["sh_full_psnr"]))
        d_ssim = abs(float(scores["shared_aligned"]["median"]["full_ssim"]) - float(ce["sh_full_ssim"]))
        parity_diff = {"psnr_abs_diff": d_psnr, "ssim_abs_diff": d_ssim}
        if d_psnr > 1e-2 or d_ssim > 1e-3:
            raise AssertionError(
                f"Parity check failed for {scene}/{name}: d_psnr={d_psnr:.6f}, d_ssim={d_ssim:.6f}"
            )

    stats = {
        "name": name,
        "label": label,
        "scene": scene,
        "platform": "mac_m3_pro_metal",
        "psf_eval": int(psf_eval),
        "steps": int(steps),
        "splats": int(len(xyz)),
        "MiB": total_mib,
        "splat_mib": float(splat_bytes / (1024 * 1024)),
        "itex_mib": float(itex_bytes / (1024 * 1024)),
        "train_sec": float(train_sec) if isinstance(train_sec, (int, float)) else None,
        "note": note,
        "parity_vs_cached": parity_diff,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"stats": stats, "scores": scores}


def _collect_curated_methods(
    scene: str,
    data_repo: Path,
    mac_renders_dir: Path | None,
    extra_renders: list[tuple[str, str, Path]] | None = None,
) -> list[dict[str, Any]]:
    """Build ordered, deduplicated method catalog combining Mac exports and Windows iRoom-data renders."""
    win_root = data_repo / "win" / scene
    items: list[dict[str, Any]] = []

    def add(code: str, label: str, group: str, d: Path, mib_override: float | None = None, note: str = "") -> None:
        sh = [d / f"shared_aligned_{i}.png" for i in range(3)]
        if not all(p.is_file() for p in sh):
            return
        st = json.loads((d / "stats.json").read_text(encoding="utf-8")) if (d / "stats.json").is_file() else {}
        mib = mib_override if mib_override is not None else st.get("MiB") or st.get("disk_mib") or st.get("total_mib")
        items.append({
            "code": code,
            "label": label,
            "group": group,
            "dir": d,
            "shared_aligned": sh,
            "mib": float(mib) if isinstance(mib, (int, float)) else None,
            "train_sec": st.get("train_sec") or st.get("elapsed_sec"),
            "note": note or str(st.get("note") or ""),
        })

    # 1. Mac exported V1/V2/chroma/prod models
    if mac_renders_dir is not None:
        sc_mac = mac_renders_dir / scene
        if sc_mac.is_dir():
            for d in sorted(p for p in sc_mac.iterdir() if p.is_dir()):
                st_p = d / "stats.json"
                st = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {}
                lbl = str(st.get("label") or d.name)
                grp = "mac_v1" if "v1" in d.name else "mac_v2"
                add(d.name, lbl, grp, d)

    # 2. Extra caller-supplied renders (e.g. V2+E1 stills-only or E3-MultiChart)
    if extra_renders:
        for code, lbl, d in extra_renders:
            add(code, lbl, "new_breakthrough", d)

    # 3. Windows frozen benchmarks from iRoom-data
    if scene == "S1_bookshelf":
        win_specs = [
            ("win_tg_5x5_1500", "TG 5x5 半 1.5k", "win_tg", win_root / "tg/5x5_vram8g_1500", 26.39, "FP32 ckpt"),
            ("win_tg_7x7_1500", "TG 7x7 半 1.5k", "win_tg", win_root / "tg/7x7_vram8g_1500", 42.32, "FP32 ckpt"),
            ("win_tg_7x7_vram8g_7k_fp32", "T1 TG 7x7 半 7k (FP32)", "win_tg", win_root / "tg/7x7_vram8g_7k/fp32", 42.32, "2.13M tex"),
            ("win_tg_7x7_vram8g_7k_i8", "T1 TG 7x7 半 7k (i8)", "win_tg", win_root / "tg/7x7_vram8g_7k/int8", 13.44, "2.13M tex"),
            ("win_tg_7x7_4k_1500", "T2 TG 7x7 4K 1.5k", "win_tg", win_root / "tg/7x7_full4k_1500/fp32", 42.32, "2.13M tex"),
            ("win_tg_7x7_4k_7k_fp32", "T3 TG 7x7 4K 7k (FP32)", "win_tg", win_root / "tg/7x7_full4k_7k/fp32", 42.32, "2.13M tex"),
            ("win_tg_7x7_4k_7k_i8", "T3 TG 7x7 4K 7k (i8)", "win_tg", win_root / "tg/7x7_full4k_7k/int8", 13.44, "2.13M tex"),
            ("win_tg_7x7_30k_7k", "TG 7x7 30k@7k", "win_tg", win_root / "tg/7x7_vram8g_30k/step_7k", 42.32, "30k curve"),
            ("win_tg_7x7_30k_15k", "TG 7x7 30k@15k", "win_tg", win_root / "tg/7x7_vram8g_30k/step_15k", 42.32, "30k curve"),
            ("win_tg_7x7_30k_fp32", "TG 7x7 30k+30k (FP32)", "win_tg", win_root / "tg/7x7_vram8g_30k/step_30k_fp32", 42.32, "2.13M tex"),
            ("win_tg_7x7_30k_i8", "TG 7x7 30k+30k (disk i8)", "win_tg", win_root / "tg/7x7_vram8g_30k/step_30k_disk_int8", 13.44, "disk .iq8"),
            ("win_tg_16x16_7k_fp32", "TG 16x16 半 7k (FP32)", "win_tg16", win_root / "tg/16x16_vram8g_7k/fp32", 179.72, "11.14M tex"),
            ("win_tg_16x16_7k_i8", "TG 16x16 半 7k (disk i8)", "win_tg16", win_root / "tg/16x16_vram8g_7k/disk_int8", 47.79, "disk .iq8"),
            ("win_tg_16x16_4k_7k_fp32", "TG 16x16 4K 7k (FP32)", "win_tg16", win_root / "tg/16x16_full4k_7k/fp32", 179.72, "11.14M tex"),
            ("win_tg_16x16_4k_7k_i8", "TG 16x16 4K 7k (disk i8)", "win_tg16", win_root / "tg/16x16_full4k_7k/int8", 47.79, "disk .iq8"),
            ("win_a2tg_compact_1500", "A2TG compact 1.5k", "win_a2tg", win_root / "a2tg/compact_vram8g_1500", 26.88, "FP32 ckpt"),
            ("win_a2tg_high_1500", "A2TG high 1.5k", "win_a2tg", win_root / "a2tg/high_vram8g_1500", 43.59, "FP32 ckpt"),
            ("win_a2tg_high_7k_fp32", "A1 A2TG 半 7k (FP32)", "win_a2tg", win_root / "a2tg/high_vram8g_7k/fp32", 44.96, "2.39M tex"),
            ("win_a2tg_high_7k_i8", "A1 A2TG 半 7k (i8)", "win_a2tg", win_root / "a2tg/high_vram8g_7k/int8", 14.16, "2.39M tex"),
            ("win_a2tg_4k_1500", "A2 A2TG 4K 1.5k", "win_a2tg", win_root / "a2tg/high_full4k_1500/fp32", 40.93, "FP32 ckpt"),
            ("win_a2tg_4k_7k_fp32", "A3 A2TG 4K 7k (FP32)", "win_a2tg", win_root / "a2tg/high_full4k_7k/fp32", 41.83, "2.19M tex"),
            ("win_a2tg_4k_7k_i8", "A3 A2TG 4K 7k (i8)", "win_a2tg", win_root / "a2tg/high_full4k_7k/int8", 13.38, "2.19M tex"),
            ("win_a2tg_iso_7k_fp32", "A2TG 等纹素 7k (FP32)", "win_a2tg", win_root / "a2tg/isotexel_vram8g_7k/fp32", 185.28, "11.47M tex"),
            ("win_a2tg_iso_7k_i8", "A2TG 等纹素 7k (disk i8)", "win_a2tg", win_root / "a2tg/isotexel_vram8g_7k/int8", 49.56, "disk .iq8"),
            ("win_strings_3k", "STRinGS 3k", "win_strings", win_root / "strings/3k_vram8g", 116.79, "FP32 PLY"),
            ("win_v1_cuda_lidar", "iRoom V1 CUDA (LiDAR)", "win_v1", win_root / "iroom_v1_cuda/lidar", 39.05, "IRGS v3"),
            ("win_v1_cuda_nolidar", "iRoom V1 CUDA (no LiDAR)", "win_v1", win_root / "iroom_v1_cuda/nolidar", 39.06, "IRGS v3"),
        ]
        exp_root = win_root / "reports/research_explore_20261230/renders"
        win_specs.extend([
            ("win_E1_stills_tg16", "E1 纯4K静帧 TG16", "win_explore", exp_root / "e1_stills_only_tg16", 47.79, "4k steps"),
            ("win_E3v2_h128_top4", "E3v2 h128 Top4", "win_explore", exp_root / "e3v2_s1_r2_init", 1.68, "JPG-95 atlas only"),
            ("win_E3v3_h384_top1", "E3v3 h384 Top1", "win_explore", exp_root / "e3v3_s1_top1", 1.81, "2DGS gated"),
            ("win_E3v3_h384_top2", "E3v3 h384 Top2", "win_explore", exp_root / "e3v3_s1_top2", 1.71, "2DGS gated"),
            ("win_E3v3_fixref_r2", "E3v3 固定位姿 R2", "win_explore", exp_root / "e3v3_s1_fixref_r2", 1.71, "R2 sampling"),
            ("win_E3v3_fixref_rand", "E3v3 固定位姿 Rand", "win_explore", exp_root / "e3v3_s1_fixref_rand", 1.72, "Rand sampling"),
            ("win_E4_nyq_split", "E4 2x2 HF 分裂", "win_explore", exp_root / "e4_nyquist_split_tg16", 47.79, "mixed res"),
            ("win_E2_photo_pose", "E2 光度+位姿+锐度", "win_explore", exp_root / "e2_photo_pose_tg16", 47.79, "neg result"),
        ])
        for code, lbl, grp, d, mib, note in win_specs:
            add(code, lbl, grp, d, mib, note)
    elif scene == "S2_tea_table":
        exp_root = win_root / "reports/research_explore_20261230/renders"
        win_specs = [
            ("win_strings_30k", "STRinGS 30k", "win_strings", win_root / "strings/final_30k/ckpt_S2_1798534142700799600", 34.30, "FP32 PLY"),
            ("win_2dgs_7k", "2DGS 7k", "win_explore", exp_root / "s2_stage1_2dgs", 9.79, "FP32 pt"),
            ("win_tg16_mixed_3k", "TG16 混合 3k", "win_explore", exp_root / "s2_tg16_mixed_3k", 179.72, "FP32 pt"),
            ("win_E1_stills_3k", "E1 纯4K静帧 TG16 3k", "win_explore", exp_root / "s2_e1_stills_3k", 179.72, "FP32 pt"),
            ("win_E3v2_h128", "E3v2 h128 Top4", "win_explore", exp_root / "s2_e3v2_h128", 1.79, "JPG-95 atlas only"),
            ("win_E3v3_frozen", "E3v3 冻结超参 (h384)", "win_explore", exp_root / "s2_e3v3_frozen", 2.33, "JPG-95 atlas only"),
        ]
        for code, lbl, grp, d, mib, note in win_specs:
            add(code, lbl, grp, d, mib, note)
    elif scene == "S3_sideboard":
        add("win_strings_30k", "STRinGS 30k", "win_strings", win_root / "strings/final_30k/30000", 30.82, "FP32 PLY")
        add("win_strings_3k", "STRinGS 3k", "win_strings", win_root / "strings/final_30k/3000", 57.05, "FP32 PLY")

    # Deduplicate by code preserving insertion order
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        if it["code"] in seen:
            continue
        seen.add(it["code"])
        out.append(it)
    return out


def run_vision_ocr_batch(img_paths: list[str], ocr_bin: Path) -> dict[str, dict[str, Any]]:
    """Run Apple Vision OCR binary on raw cropped PNGs and return normalized dict."""
    if not img_paths:
        return {}
    proc = subprocess.run([str(ocr_bin), *img_paths], capture_output=True, text=True, check=True)
    out: dict[str, dict[str, Any]] = {}
    for item in json.loads(proc.stdout):
        lines = item.get("lines") or []
        txt = " ".join(str(ln.get("text") or "") for ln in lines)
        out[str(item["path"])] = {"lines": lines, "text": txt}
    return out


def aggregate_dual_ocr_results(
    *,
    method_order: list[dict[str, Any]],
    gt_imgs: list[np.ndarray],
    method_imgs: dict[str, list[np.ndarray]],
    vision_texts: dict[tuple[str, int], str],
    rapid_texts: dict[tuple[str, int], str],
    roi: list[int],
    gt_text: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Compute RGB + Dual-OCR metrics per view, medians, and cross-engine / metric-divergence correlations."""
    gt_vis_norm = [_norm_ocr_alnum(vision_texts.get(("GT", i), "")) for i in range(len(gt_imgs))]
    gt_rap_norm = [_norm_ocr_alnum(rapid_texts.get(("GT", i), "")) for i in range(len(gt_imgs))]

    per_view: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    all_entries = [{"code": "GT", "label": "GT 原图", "group": "gt", "mib": None, "train_sec": None, "note": ""}] + method_order
    for entry in all_entries:
        code = entry["code"]
        arrs = gt_imgs if code == "GT" else method_imgs[code]
        views: list[dict[str, Any]] = []
        for i, arr in enumerate(arrs):
            rgb_m = eval_rgb_metrics(arr, gt_imgs[i], roi) if code != "GT" else {
                "full_psnr": None, "full_ssim": 1.0, "roi_psnr": None, "roi_ssim": 1.0,
                "edge_w": eval_rgb_metrics(arr, arr, roi)["edge_w"],
                "sharp": 1.0, "contrast": 1.0,
                "p5": float(np.percentile(arr[roi[1]:roi[3], roi[0]:roi[2]], 5)),
                "p95": float(np.percentile(arr[roi[1]:roi[3], roi[0]:roi[2]], 95)),
                "fft_mid": 1.0, "fft_high": 1.0,
            }
            vt = vision_texts.get((code, i), "")
            rt = rapid_texts.get((code, i), "")
            v_sc = score_ocr_extended(vt, gt_text, gt_vis_norm[i] or None)
            r_sc = score_ocr_extended(rt, gt_text, gt_rap_norm[i] or None)
            views.append({
                "view": i,
                "rgb": rgb_m,
                "vision_text": vt,
                "vision": v_sc,
                "rapid_text": rt,
                "rapid": r_sc,
            })

        def _med(getter: Callable[[dict[str, Any]], Any]) -> float | None:
            vals = [getter(v) for v in views]
            nums = [float(x) for x in vals if isinstance(x, (int, float))]
            return float(median(nums)) if nums else None

        med_rgb = {k: _med(lambda v, kk=k: v["rgb"].get(kk)) for k in RGB_METRIC_KEYS}
        med_vis = {k: _med(lambda v, kk=k: v["vision"].get(kk)) for k in OCR_METRIC_KEYS}
        med_rap = {k: _med(lambda v, kk=k: v["rapid"].get(kk)) for k in OCR_METRIC_KEYS}
        per_view[code] = {
            "meta": {k: entry.get(k) for k in ("code", "label", "group", "mib", "train_sec", "note")},
            "median_rgb": med_rgb,
            "median_vision": med_vis,
            "median_rapid": med_rap,
            "views": views,
        }
        table_rows.append({
            "code": code,
            "label": entry["label"],
            "group": entry["group"],
            "mib": round(entry["mib"], 2) if isinstance(entry.get("mib"), (int, float)) else None,
            "train_sec": round(float(entry["train_sec"]), 1) if isinstance(entry.get("train_sec"), (int, float)) else None,
            "psnr": round(med_rgb["full_psnr"], 3) if med_rgb["full_psnr"] is not None else None,
            "ssim": round(med_rgb["full_ssim"], 4) if med_rgb["full_ssim"] is not None else None,
            "roi_psnr": round(med_rgb["roi_psnr"], 3) if med_rgb["roi_psnr"] is not None else None,
            "roi_ssim": round(med_rgb["roi_ssim"], 4) if med_rgb["roi_ssim"] is not None else None,
            "edge_w": round(med_rgb["edge_w"], 3) if med_rgb["edge_w"] is not None else None,
            "sharp": round(med_rgb["sharp"], 4) if med_rgb["sharp"] is not None else None,
            "fft_mid": round(med_rgb["fft_mid"], 4) if med_rgb["fft_mid"] is not None else None,
            "fft_high": round(med_rgb["fft_high"], 4) if med_rgb["fft_high"] is not None else None,
            "vis_ocr_pct": round(med_vis["legacy_ocr_pct"], 2) if med_vis["legacy_ocr_pct"] is not None else None,
            "vis_zh_pct": round(med_vis["zh_char_recall_pct"], 2) if med_vis["zh_char_recall_pct"] is not None else None,
            "vis_en_pct": round(med_vis["en_num_recall_pct"], 2) if med_vis["en_num_recall_pct"] is not None else None,
            "vis_cer_gt_pct": round(med_vis["cer_vs_gt_photo"], 2) if med_vis["cer_vs_gt_photo"] is not None else None,
            "vis_chars": round(med_vis["pred_total_chars"], 1) if med_vis["pred_total_chars"] is not None else None,
            "rap_ocr_pct": round(med_rap["legacy_ocr_pct"], 2) if med_rap["legacy_ocr_pct"] is not None else None,
            "rap_zh_pct": round(med_rap["zh_char_recall_pct"], 2) if med_rap["zh_char_recall_pct"] is not None else None,
            "rap_en_pct": round(med_rap["en_num_recall_pct"], 2) if med_rap["en_num_recall_pct"] is not None else None,
            "rap_cer_gt_pct": round(med_rap["cer_vs_gt_photo"], 2) if med_rap["cer_vs_gt_photo"] is not None else None,
            "rap_chars": round(med_rap["pred_total_chars"], 1) if med_rap["pred_total_chars"] is not None else None,
            "note": entry.get("note", ""),
        })

    # Correlations over non-GT methods
    non_gt = [r for r in table_rows if r["code"] != "GT"]
    corrs: dict[str, Any] = {}
    if len(non_gt) >= 3:
        vis_y = [float(r["vis_ocr_pct"] or 0.0) for r in non_gt]
        rap_y = [float(r["rap_ocr_pct"] or 0.0) for r in non_gt]
        vis_zh = [float(r["vis_zh_pct"] or 0.0) for r in non_gt]
        rap_zh = [float(r["rap_zh_pct"] or 0.0) for r in non_gt]
        corrs["vision_vs_rapid_ocr_rho"] = spearman_rho(vis_y, rap_y)
        corrs["vision_vs_rapid_zh_rho"] = spearman_rho(vis_zh, rap_zh)
        for mk in ("psnr", "ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "fft_mid", "fft_high"):
            xs = [float(r[mk]) for r in non_gt if r[mk] is not None]
            vy = [float(r["vis_ocr_pct"] or 0.0) for r in non_gt if r[mk] is not None]
            ry = [float(r["rap_ocr_pct"] or 0.0) for r in non_gt if r[mk] is not None]
            corrs[f"{mk}_vs_vis_ocr_rho"] = spearman_rho(xs, vy)
            corrs[f"{mk}_vs_rap_ocr_rho"] = spearman_rho(xs, ry)
    return table_rows, per_view, corrs


def format_dual_ocr_markdown(
    *,
    scene: str,
    rows: list[dict[str, Any]],
    corrs: dict[str, Any],
    parity_checks: list[dict[str, Any]],
    rapidocr_ver: str,
    rotate_ccw: int,
) -> str:
    fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
    lines = [
        f"# {scene} P0-3 双引擎 OCR 主对照报告（Apple Vision + RapidOCR PP-OCRv4 {rapidocr_ver}）",
        "",
        f"> `rotate_ccw={rotate_ccw}°`，零锐化/零放大/零后处理，全部指标基于 `shared_aligned` 三视角中位数。",
        "",
        "|方法|分组|MiB|耗时s|PSNR|SSIM|rPSNR|rSSIM|EW px|fft_hi|Vision OCR%↑|Vision Zh%↑|Vis CER_G↓|Rapid OCR%↑|Rapid Zh%↑|Rap CER_G↓|备注|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"|`{r['label']}`|{r['group']}|{fmt(r['mib'], 2)}|{fmt(r['train_sec'], 1)}|"
            f"{fmt(r['psnr'], 2)}|{fmt(r['ssim'], 4)}|{fmt(r['roi_psnr'], 2)}|{fmt(r['roi_ssim'], 4)}|"
            f"{fmt(r['edge_w'], 2)}|{fmt(r['fft_high'], 3)}|"
            f"**{fmt(r['vis_ocr_pct'], 1)}%**|**{fmt(r['vis_zh_pct'], 1)}%**|{fmt(r['vis_cer_gt_pct'], 1)}%|"
            f"**{fmt(r['rap_ocr_pct'], 1)}%**|**{fmt(r['rap_zh_pct'], 1)}%**|{fmt(r['rap_cer_gt_pct'], 1)}%|{r['note']}|"
        )
    if corrs:
        lines.extend([
            "",
            "## 跨引擎一致性与指标背离（Spearman ρ）",
            "",
            f"- **Apple Vision vs RapidOCR**: `OCR% ρ = {fmt(corrs.get('vision_vs_rapid_ocr_rho'), 3)}`, `Zh% ρ = {fmt(corrs.get('vision_vs_rapid_zh_rho'), 3)}`",
            f"- **PSNR vs OCR%**: `Vision ρ = {fmt(corrs.get('psnr_vs_vis_ocr_rho'), 3)}`, `Rapid ρ = {fmt(corrs.get('psnr_vs_rap_ocr_rho'), 3)}`",
            f"- **SSIM vs OCR%**: `Vision ρ = {fmt(corrs.get('ssim_vs_vis_ocr_rho'), 3)}`, `Rapid ρ = {fmt(corrs.get('ssim_vs_rap_ocr_rho'), 3)}`",
            f"- **EW px vs OCR%**: `Vision ρ = {fmt(corrs.get('edge_w_vs_vis_ocr_rho'), 3)}`, `Rapid ρ = {fmt(corrs.get('edge_w_vs_rap_ocr_rho'), 3)}`",
            f"- **fft_high vs OCR%**: `Vision ρ = {fmt(corrs.get('fft_high_vs_vis_ocr_rho'), 3)}`, `Rapid ρ = {fmt(corrs.get('fft_high_vs_rap_ocr_rho'), 3)}`",
        ])
    if parity_checks:
        lines.extend([
            "",
            "## 跨平台 RapidOCR 核验（Mac arm64 vs Windows x64）",
            "",
            "|方法|Mac PSNR|Win PSNR|ΔPSNR|Mac Rapid OCR%|Win Rapid OCR%|ΔOCR pp|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for pc in parity_checks:
            lines.append(
                f"|`{pc['code']}`|{fmt(pc.get('mac_psnr'), 3)}|{fmt(pc.get('win_psnr'), 3)}|{fmt(pc.get('delta_psnr'), 4)}|"
                f"{fmt(pc.get('mac_rap_ocr'), 2)}%|{fmt(pc.get('win_rap_ocr'), 2)}%|{fmt(pc.get('delta_ocr_pp'), 2)}|"
            )
    return "\n".join(lines) + "\n"


def _build_dual_ocr_html(
    *,
    out_html: Path,
    scene: str,
    roi: list[int],
    rows: list[dict[str, Any]],
    per_view: dict[str, Any],
    rel_img_paths: dict[str, list[str]],
) -> Path:
    payload = {
        "scene": scene,
        "roi": roi,
        "rows": rows,
        "per_view": {
            k: {
                "meta": v["meta"],
                "images": rel_img_paths.get(k, []),
                "views": [
                    {
                        "view": vw["view"],
                        "rgb": vw["rgb"],
                        "vision_text": vw["vision_text"],
                        "rapid_text": vw["rapid_text"],
                        "vis_ocr_pct": vw["vision"]["legacy_ocr_pct"],
                        "vis_zh_pct": vw["vision"]["zh_char_recall_pct"],
                        "vis_cer_gt": vw["vision"]["cer_vs_gt_photo"],
                        "rap_ocr_pct": vw["rapid"]["legacy_ocr_pct"],
                        "rap_zh_pct": vw["rapid"]["zh_char_recall_pct"],
                        "rap_cer_gt": vw["rapid"]["cer_vs_gt_photo"],
                    }
                    for vw in v["views"]
                ],
            }
            for k, v in per_view.items()
            if k in rel_img_paths
        },
    }
    data_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>{html.escape(scene)} P0-3 双引擎 OCR 交互对比</title>
<style>
  body {{ margin:0; background:#0f1217; color:#e6ecf5; font:13px/1.45 -apple-system,BlinkMacSystemFont,sans-serif; }}
  header {{ display:flex; gap:10px; align-items:center; padding:10px 14px; background:#171c24; border-bottom:1px solid #2a3342; flex-wrap:wrap; }}
  select, button {{ background:#222a36; color:#e6ecf5; border:1px solid #38465a; border-radius:6px; padding:5px 8px; }}
  .main {{ display:grid; grid-template-columns: 1fr 420px; height:calc(100vh - 54px); }}
  .stage {{ position:relative; overflow:hidden; background:#090b0f; display:flex; align-items:center; justify-content:center; }}
  .stage img {{ position:absolute; max-width:98%; max-height:98%; image-rendering:pixelated; }}
  .side {{ overflow:auto; padding:12px; border-left:1px solid #2a3342; background:#131820; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin-bottom:10px; }}
  th, td {{ border-bottom:1px solid #263040; padding:4px 6px; text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; }}
  pre {{ white-space:pre-wrap; background:#0d1016; border:1px solid #253040; border-radius:6px; padding:8px; max-height:140px; overflow:auto; font-size:12px; }}
  input[type=range] {{ width:220px; }}
</style>
</head>
<body>
<header>
  <strong>{html.escape(scene)} P0-3</strong>
  <label>视角 <select id="viewSel"><option value="0">v0</option><option value="1" selected>v1</option><option value="2">v2</option></select></label>
  <label>左 <select id="leftSel"></select></label>
  <label>右 <select id="rightSel"></select></label>
  <label>分屏 <input id="split" type="range" min="0" max="100" value="50"></label>
</header>
<div class="main">
  <div class="stage">
    <img id="imgL" alt="left">
    <img id="imgR" alt="right">
  </div>
  <div class="side">
    <table id="mtab"></table>
    <div><strong>左 · Apple Vision</strong><pre id="lv"></pre></div>
    <div><strong>左 · RapidOCR</strong><pre id="lr"></pre></div>
    <div><strong>右 · Apple Vision</strong><pre id="rv"></pre></div>
    <div><strong>右 · RapidOCR</strong><pre id="rr"></pre></div>
  </div>
</div>
<script>
const DATA = {data_json};
const keys = Object.keys(DATA.per_view);
const viewSel = document.getElementById('viewSel');
const leftSel = document.getElementById('leftSel');
const rightSel = document.getElementById('rightSel');
const split = document.getElementById('split');
keys.forEach(k => {{
  const lbl = DATA.per_view[k].meta.label;
  leftSel.add(new Option(lbl, k));
  rightSel.add(new Option(lbl, k));
}});
leftSel.value = keys[0];
rightSel.value = keys.find(k => k.includes('iroom_v2_F')) || keys[Math.min(1, keys.length-1)];
const f = (x, d=2) => (typeof x === 'number' && isFinite(x)) ? x.toFixed(d) : '—';
function refresh() {{
  const vi = Number(viewSel.value);
  const lk = leftSel.value, rk = rightSel.value;
  const lv = DATA.per_view[lk].views[vi], rv = DATA.per_view[rk].views[vi];
  const imgL = document.getElementById('imgL'), imgR = document.getElementById('imgR');
  imgL.src = DATA.per_view[lk].images[vi];
  imgR.src = DATA.per_view[rk].images[vi];
  imgR.style.clipPath = `inset(0 0 0 ${{split.value}}%)`;
  document.getElementById('lv').textContent = lv.vision_text || '(空)';
  document.getElementById('lr').textContent = lv.rapid_text || '(空)';
  document.getElementById('rv').textContent = rv.vision_text || '(空)';
  document.getElementById('rr').textContent = rv.rapid_text || '(空)';
  document.getElementById('mtab').innerHTML = `
    <tr><th>指标</th><th>左</th><th>右</th></tr>
    <tr><td>PSNR / SSIM</td><td>${{f(lv.rgb.full_psnr,2)}} / ${{f(lv.rgb.full_ssim,4)}}</td><td>${{f(rv.rgb.full_psnr,2)}} / ${{f(rv.rgb.full_ssim,4)}}</td></tr>
    <tr><td>EW px / fft_hi</td><td>${{f(lv.rgb.edge_w,2)}} / ${{f(lv.rgb.fft_high,3)}}</td><td>${{f(rv.rgb.edge_w,2)}} / ${{f(rv.rgb.fft_high,3)}}</td></tr>
    <tr><td>Vision OCR% / Zh%</td><td>${{f(lv.vis_ocr_pct,1)}}% / ${{f(lv.vis_zh_pct,1)}}%</td><td>${{f(rv.vis_ocr_pct,1)}}% / ${{f(rv.vis_zh_pct,1)}}%</td></tr>
    <tr><td>Rapid OCR% / Zh%</td><td>${{f(lv.rap_ocr_pct,1)}}% / ${{f(lv.rap_zh_pct,1)}}%</td><td>${{f(rv.rap_ocr_pct,1)}}% / ${{f(rv.rap_zh_pct,1)}}%</td></tr>`;
}}
[viewSel, leftSel, rightSel, split].forEach(el => el.addEventListener('input', refresh));
refresh();
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")
    return out_html


def _compute_win_parity_checks(scene: str, data_repo: Path, per_view: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    if scene == "S1_bookshelf":
        mapping = {
            "win_tg_16x16_7k_i8": "TG16_7k_disk_int8",
            "win_tg_16x16_4k_7k_i8": "TG16_4K_7k_int8",
            "win_a2tg_iso_7k_i8": "A2TG_iso_7k_int8",
            "win_tg_7x7_30k_i8": "TG7_30k_disk_int8",
            "win_v1_cuda_lidar": "iRoom_V1_lidar",
            "win_v1_cuda_nolidar": "iRoom_V1_nolidar",
        }
        p0_csv = data_repo / "win/S1_bookshelf/reports/s1_p0_fairness_20261230/p0_summary.csv"
        if p0_csv.is_file():
            with p0_csv.open("r", encoding="utf-8-sig") as f:
                win_rows = {r["code"]: r for r in csv.DictReader(f)}
            for mc, wc in mapping.items():
                if mc not in per_view or wc not in win_rows:
                    continue
                wr = win_rows[wc]
                m_psnr = per_view[mc]["median_rgb"]["full_psnr"]
                w_psnr = float(wr["sh_psnr"]) if wr.get("sh_psnr") else None
                m_ocr = per_view[mc]["median_rapid"]["legacy_ocr_pct"]
                w_ocr = float(wr["sh_ocr_pct"]) if wr.get("sh_ocr_pct") else None
                checks.append({
                    "code": mc,
                    "mac_psnr": m_psnr,
                    "win_psnr": w_psnr,
                    "delta_psnr": (m_psnr - w_psnr) if (m_psnr is not None and w_psnr is not None) else None,
                    "mac_rap_ocr": m_ocr,
                    "win_rap_ocr": w_ocr,
                    "delta_ocr_pp": (m_ocr - w_ocr) if (m_ocr is not None and w_ocr is not None) else None,
                })
        exp_json = data_repo / "win/S1_bookshelf/reports/research_explore_20261230/s1_explore_summary.json"
        if exp_json.is_file():
            exp = json.loads(exp_json.read_text(encoding="utf-8")).get("methods", {})
            exp_map = {
                "GT": "GT",
                "win_E1_stills_tg16": "E1_stills_tg16",
                "win_E3v2_h128_top4": "E3v2_h128_top4",
            }
            for mc, wc in exp_map.items():
                if mc not in per_view or wc not in exp:
                    continue
                wv = exp[wc].get("views") or []
                w_ocrs = [v["legacy_ocr_pct"] for v in wv if isinstance(v.get("legacy_ocr_pct"), (int, float))]
                w_psnrs = [v["full_psnr"] for v in wv if isinstance(v.get("full_psnr"), (int, float))]
                m_psnr = per_view[mc]["median_rgb"]["full_psnr"]
                w_psnr = float(median(w_psnrs)) if w_psnrs else None
                m_ocr = per_view[mc]["median_rapid"]["legacy_ocr_pct"]
                w_ocr = float(median(w_ocrs)) if w_ocrs else None
                checks.append({
                    "code": mc,
                    "mac_psnr": m_psnr,
                    "win_psnr": w_psnr,
                    "delta_psnr": (m_psnr - w_psnr) if (m_psnr is not None and w_psnr is not None) else None,
                    "mac_rap_ocr": m_ocr,
                    "win_rap_ocr": w_ocr,
                    "delta_ocr_pp": (m_ocr - w_ocr) if (m_ocr is not None and w_ocr is not None) else None,
                })
    elif scene == "S2_tea_table":
        exp_json = data_repo / "win/S2_tea_table/reports/research_explore_20261230/s2_explore_summary.json"
        if exp_json.is_file():
            exp = json.loads(exp_json.read_text(encoding="utf-8")).get("methods", {})
            exp_map = {
                "GT": "GT",
                "win_E1_stills_3k": "E1_stills_3k",
                "win_E3v2_h128": "E3v2_h128",
                "win_E3v3_frozen": "E3v3_frozen",
            }
            for mc, wc in exp_map.items():
                if mc not in per_view or wc not in exp:
                    continue
                wv = exp[wc].get("views") or []
                w_ocrs = [v["legacy_ocr_pct"] for v in wv if isinstance(v.get("legacy_ocr_pct"), (int, float))]
                w_psnrs = [v["full_psnr"] for v in wv if isinstance(v.get("full_psnr"), (int, float))]
                m_psnr = per_view[mc]["median_rgb"]["full_psnr"]
                w_psnr = float(median(w_psnrs)) if w_psnrs else None
                m_ocr = per_view[mc]["median_rapid"]["legacy_ocr_pct"]
                w_ocr = float(median(w_ocrs)) if w_ocrs else None
                checks.append({
                    "code": mc,
                    "mac_psnr": m_psnr,
                    "win_psnr": w_psnr,
                    "delta_psnr": (m_psnr - w_psnr) if (m_psnr is not None and w_psnr is not None) else None,
                    "mac_rap_ocr": m_ocr,
                    "win_rap_ocr": w_ocr,
                    "delta_ocr_pp": (m_ocr - w_ocr) if (m_ocr is not None and w_ocr is not None) else None,
                })
    return checks


def run_dual_ocr_eval(
    *,
    scene: str,
    data_repo: Path,
    mac_renders_dir: Path | None,
    out_dir: Path,
    ocr_python: Path,
    extra_renders: list[tuple[str, str, Path]] | None = None,
    overview_codes: list[str] | None = None,
) -> dict[str, Any]:
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)

    gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
    methods = _collect_curated_methods(scene, data_repo, mac_renders_dir, extra_renders)
    if not methods:
        raise RuntimeError(f"No render directories discovered for {scene}")

    method_imgs: dict[str, list[np.ndarray]] = {}
    for it in methods:
        arrs = []
        for p in it["shared_aligned"]:
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"))
                if arr.shape != (H, W, 3):
                    raise ValueError(f"Expected {(H, W, 3)}, got {arr.shape} for {p}")
                arrs.append(arr)
        method_imgs[it["code"]] = arrs

    _, _, _, ocr_bin = build_v2_binaries(STEP1_ROOT / "bin")
    raw_ocr_evidence: dict[str, Any] = {"vision": {}, "rapid": {}}
    vision_texts: dict[tuple[str, int], str] = {}
    rapid_texts: dict[tuple[str, int], str] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        crop_paths: list[str] = []
        key_map: dict[str, tuple[str, int]] = {}
        for code, arrs in [("GT", gt_imgs)] + [(m["code"], method_imgs[m["code"]]) for m in methods]:
            for i, arr in enumerate(arrs):
                im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                if rot_ccw:
                    im = im.rotate(rot_ccw, expand=True)
                p = tmp / f"{code}_{i}.png"
                im.save(p)
                sp = str(p)
                crop_paths.append(sp)
                key_map[sp] = (code, i)

        vis_res = run_vision_ocr_batch(crop_paths, ocr_bin)
        rap_res, rapidocr_ver = _run_rapidocr_batch(crop_paths, ocr_python=ocr_python)
        for sp, (code, i) in key_map.items():
            vr = vis_res.get(sp, {"lines": [], "text": ""})
            rr = rap_res.get(sp, {"lines": [], "text": ""})
            vision_texts[(code, i)] = str(vr.get("text") or "")
            rapid_texts[(code, i)] = str(rr.get("text") or "")
            raw_ocr_evidence["vision"].setdefault(code, {})[f"v{i}"] = vr
            raw_ocr_evidence["rapid"].setdefault(code, {})[f"v{i}"] = rr

    rows, per_view, corrs = aggregate_dual_ocr_results(
        method_order=methods,
        gt_imgs=gt_imgs,
        method_imgs=method_imgs,
        vision_texts=vision_texts,
        rapid_texts=rapid_texts,
        roi=roi,
        gt_text=gt_text,
    )
    parity_checks = _compute_win_parity_checks(scene, data_repo, per_view)

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out_dir / "master_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "master_table.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_view_dual_ocr.json").write_text(json.dumps(per_view, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "raw_ocr_evidence.json").write_text(json.dumps(raw_ocr_evidence, indent=2, ensure_ascii=False), encoding="utf-8")

    md = format_dual_ocr_markdown(
        scene=scene,
        rows=rows,
        corrs=corrs,
        parity_checks=parity_checks,
        rapidocr_ver=rapidocr_ver,
        rotate_ccw=rot_ccw,
    )
    (out_dir / "DUAL_OCR_MASTER_REPORT.md").write_text(md, encoding="utf-8")

    # Save ROI-only thumbnails for offline HTML viewer (never expose full mirror frames!)
    thumbs_dir = out_dir / "html_rois"
    thumbs_dir.mkdir(exist_ok=True)
    rel_img_paths: dict[str, list[str]] = {}
    for code, arrs in [("GT", gt_imgs)] + [(m["code"], method_imgs[m["code"]]) for m in methods]:
        plist = []
        for i, arr in enumerate(arrs):
            im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
            if rot_ccw:
                im = im.rotate(rot_ccw, expand=True)
            tp = thumbs_dir / f"{code}_v{i}.png"
            im.save(tp)
            plist.append(f"html_rois/{tp.name}")
        rel_img_paths[code] = plist

    _build_dual_ocr_html(
        out_html=out_dir / "compare_p03_interactive.html",
        scene=scene,
        roi=roi,
        rows=rows,
        per_view=per_view,
        rel_img_paths=rel_img_paths,
    )

    # Pick highlight columns for fig_p03_overview.png (real PNGs, no placeholder cards!)
    if overview_codes:
        pick = [c for c in overview_codes if c in per_view and c != "GT"]
    elif scene == "S1_bookshelf":
        pick = [
            c for c in (
                "e3_mc_top1",
                "iroom_v2_F_chroma_e1_s42",
                "iroom_v2_F_chroma_s42",
                "win_tg_16x16_4k_7k_i8",
                "win_a2tg_iso_7k_i8",
                "win_E1_stills_tg16",
                "win_E3v2_h128_top4",
            ) if c in per_view
        ][:6]
    elif scene == "S2_tea_table":
        pick = [
            c for c in (
                "e3_mc_top1",
                "iroom_v2_F_e1_s42",
                "iroom_v2_F_s42",
                "win_strings_30k",
                "win_E1_stills_3k",
                "win_E3v2_h128",
            ) if c in per_view
        ][:6]
    else:
        pick = [c for c in per_view if c != "GT"][:6]

    def _prep_rot(arr: np.ndarray) -> np.ndarray:
        crop = arr[ry0:ry1, rx0:rx1]
        if rot_ccw:
            return np.asarray(Image.fromarray(crop).rotate(rot_ccw, expand=True))
        return crop

    grid_cols = [{
        "header": "GT 原图",
        "subheader": f"ROI {rx1-rx0}x{ry1-ry0}",
        "accent": (88, 200, 120),
        "images": [_prep_rot(a) for a in gt_imgs],
        "captions": [
            f"v{i} | Vis {per_view['GT']['views'][i]['vision']['legacy_ocr_pct']:.0f}% / Rap {per_view['GT']['views'][i]['rapid']['legacy_ocr_pct']:.0f}%"
            for i in range(len(gt_imgs))
        ],
    }]
    for code in pick:
        pv = per_view[code]
        mib_s = f"{pv['meta']['mib']:.1f}M" if isinstance(pv["meta"].get("mib"), (int, float)) else "—"
        grid_cols.append({
            "header": str(pv["meta"]["label"])[:24],
            "subheader": f"{mib_s} | PSNR {pv['median_rgb']['full_psnr']:.2f}",
            "accent": (90, 155, 255) if pv["meta"]["group"].startswith(("mac", "new")) else (235, 165, 75),
            "images": [_prep_rot(a) for a in method_imgs[code]],
            "captions": [
                f"v{i} | V:{pv['views'][i]['vision']['legacy_ocr_pct']:.0f}% R:{pv['views'][i]['rapid']['legacy_ocr_pct']:.0f}% | EW:{pv['views'][i]['rgb']['edge_w']:.1f}"
                for i in range(len(gt_imgs))
            ],
        })

    # Pass full-ROI-sized rotated canvas coordinates so build_labeled_roi_grid uses the pre-cropped images directly
    rot_h, rot_w = grid_cols[0]["images"][0].shape[:2]
    build_labeled_roi_grid(
        out_png=out_dir / "fig_p03_overview.png",
        title=f"{scene} · P0-3 双引擎 OCR 主对照（Apple Vision + RapidOCR {rapidocr_ver}）",
        subtitle="严格 ROI 裁剪，零锐化/零放大/零后处理，shared_aligned 机位；V=Vision OCR%, R=RapidOCR%",
        row_labels=[f"v{i}" for i in range(len(gt_imgs))],
        columns=grid_cols,
        roi=[0, 0, rot_w, rot_h],
        col_width=400,
    )

    # 3x nearest-neighbor detail crop sheet on view 1 (safely inside ROI, no mirror reflections)
    if scene in DETAIL_REGIONS:
        detail_methods = [("GT 原图", gt_imgs[1])]
        for code in pick:
            pv = per_view[code]
            vo = pv["views"][1]["vision"]["legacy_ocr_pct"]
            ro = pv["views"][1]["rapid"]["legacy_ocr_pct"]
            detail_methods.append((f"{pv['meta']['label']}\nV:{vo:.0f}% R:{ro:.0f}%", method_imgs[code][1]))
        build_detail_crop_sheet(
            out_png=out_dir / "fig_p03_details_3x.png",
            title=f"{scene} · v1 3x 最近邻细节放大对比（零增强）",
            subtitle="严格裁剪自文字/书脊/药盒/木纹合页区域，无任何锐化或插值放大",
            regions=DETAIL_REGIONS[scene],
            methods=detail_methods,
            zoom=3,
        )

    summary_obj = {
        "scene": scene,
        "rapidocr_version": rapidocr_ver,
        "rotate_ccw": rot_ccw,
        "method_count": len(rows),
        "correlations": corrs,
        "parity_checks": parity_checks,
        "out_dir": str(out_dir),
    }
    (out_dir / "eval_meta.json").write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    print(md, flush=True)
    return summary_obj


def _parse_extra_arg(spec: str) -> tuple[str, str, Path]:
    parts = spec.split("=", 2)
    if len(parts) == 2:
        return parts[0], parts[0], Path(parts[1])
    if len(parts) == 3:
        return parts[0], parts[1], Path(parts[2])
    raise argparse.ArgumentTypeError(f"Expected code=path or code=label=path, got {spec!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-v2", help="Export Mac Metal V1/V2 held-out PNGs + stats/scores")
    p_exp.add_argument("--scene", action="append", choices=["S1_bookshelf", "S2_tea_table", "S3_sideboard"])
    p_exp.add_argument("--out-root", type=Path, required=True)
    p_exp.add_argument("--only", default=None, help="Comma-separated export names to run")
    p_exp.add_argument("--extra", action="append", default=[], help="name=label=model_dir:psf_eval")

    p_ev = sub.add_parser("eval", help="Run unified Apple Vision + RapidOCR evaluation")
    p_ev.add_argument("--scene", required=True, choices=["S1_bookshelf", "S2_tea_table", "S3_sideboard"])
    p_ev.add_argument("--data-repo", type=Path, default=Path("/Users/chenfeifei/Projects/iRoom-data"))
    p_ev.add_argument("--mac-renders-dir", type=Path, default=None)
    p_ev.add_argument("--out-dir", type=Path, required=True)
    p_ev.add_argument("--ocr-python", type=Path, required=True)
    p_ev.add_argument("--extra-render", action="append", type=_parse_extra_arg, default=[])
    p_ev.add_argument("--overview-codes", default=None, help="Comma-separated method codes for overview PNG")

    args = ap.parse_args(argv)
    if args.cmd == "export-v2":
        scenes = args.scene or ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]
        only = {s.strip() for s in args.only.split(",")} if args.only else None
        bins = build_v2_binaries(STEP1_ROOT / "bin")
        for sc in scenes:
            entries = default_v2_export_catalog(sc)
            for ex in args.extra:
                # Format: name=label=model_dir:psf_eval
                name, rest = ex.split("=", 1)
                lbl, path_psf = rest.split("=", 1)
                mdir_s, psf_s = path_psf.rsplit(":", 1)
                entries.append({
                    "name": name, "label": lbl, "model_dir": Path(mdir_s),
                    "psf_eval": int(psf_s), "cached_eval": None, "note": "extra export",
                })
            for e in entries:
                if only and e["name"] not in only:
                    continue
                if not (e["model_dir"] / "model_1500.ply").is_file():
                    continue
                od = args.out_root / sc / e["name"]
                res = export_single_checkpoint(
                    scene=sc, name=e["name"], label=e["label"],
                    model_dir=e["model_dir"], out_dir=od, psf_eval=e["psf_eval"],
                    bins=bins, cached_eval=e["cached_eval"], note=e["note"],
                )
                med = res["scores"]["shared_aligned"]["median"]
                print(
                    f"[EXPORT] {sc}/{e['name']} | MiB={res['stats']['MiB']:.2f} "
                    f"PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} "
                    f"parity={res['stats']['parity_vs_cached']}",
                    flush=True,
                )
        return 0

    ov_codes = [s.strip() for s in args.overview_codes.split(",") if s.strip()] if args.overview_codes else None
    run_dual_ocr_eval(
        scene=args.scene,
        data_repo=args.data_repo.resolve(),
        mac_renders_dir=args.mac_renders_dir.resolve() if args.mac_renders_dir else None,
        out_dir=args.out_dir.resolve(),
        ocr_python=args.ocr_python.absolute(),
        extra_renders=args.extra_render or None,
        overview_codes=ov_codes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
