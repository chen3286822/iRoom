"""Build and benchmark native Metal GPU `.ihyb`-only hybrid renderer on Mac M3 Pro.

Measures end-to-end strictly from a single `.ihyb` file:
  - Build: `swiftc -O` -> `artifacts/studio/private_runs/paper_v2_step1_diag/bin/render_hybrid_metal`
  - Equivalence: RGB MAE vs CPU `render_multichart_view` + Dual-OCR (`Vision` + `RapidOCR`) on held-out views
  - Real-time roaming: 30-frame continuous SLERP path at `960x720` — wall FPS, GPU-only FPS,
    static repeat MAE, mipmap OFF vs ON flicker MAE, and PathOCR stability!
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import load_multichart_atlas
from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.hybrid_container import pack_hybrid_ihyb
from tools.experiments.ihyb_strict_eval import render_ihyb_poses_strict
from tools.experiments.mac_p0_dual_ocr import SCANS_DIR, STEP1_ROOT, V1_ROOT, run_vision_ocr_batch
from tools.experiments.p4_roaming_and_perf import _build_slerp_path_from_shared, measure_hybrid_temporal_flicker
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import _run_rapidocr_batch, score_ocr_extended
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

SRC_SWIFT = Path(__file__).with_name("RenderHybridMetal.swift")
DEFAULT_BIN = STEP1_ROOT / "bin" / "render_hybrid_metal"
P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
STAGE_AB_ROOT = ROOT / "artifacts/studio/private_runs/stage_ab_20261230"


def build_metal_hybrid_binary(bin_path: Path = DEFAULT_BIN) -> Path:
    bin_path = Path(bin_path)
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    if not bin_path.is_file() or bin_path.stat().st_mtime < SRC_SWIFT.stat().st_mtime:
        cmd = [
            "swiftc", "-O", str(SRC_SWIFT), "-o", str(bin_path),
            "-framework", "Metal", "-framework", "Foundation",
            "-framework", "ImageIO", "-framework", "CoreGraphics",
        ]
        print(f"[build] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    return bin_path


def run_metal_hybrid_cli(
    bin_path: Path,
    ihyb_path: Path,
    poses_cv: list[dict[str, Any]],
    out_dir: Path,
    *,
    dump_pngs: bool = False,
    use_mipmap: bool = True,
    joint_margin: float = 0.020,
    bg_only: bool = False,
    warmup: int = 2,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    poses_json = out_dir / "poses.json"
    serial = []
    for p in poses_cv:
        serial.append({
            "w": int(p["w"]), "h": int(p["h"]),
            "fx": float(p["fx"]), "fy": float(p["fy"]),
            "cx": float(p["cx"]), "cy": float(p["cy"]),
            "w2c_cv": np.asarray(p["w2c_cv"], dtype=np.float64).tolist(),
        })
    poses_json.write_text(json.dumps({"views": serial}), encoding="utf-8")
    subprocess.run(
        [
            str(bin_path), str(ihyb_path), str(poses_json), str(out_dir),
            "--dump-pngs", "1" if dump_pngs else "0",
            "--mipmap", "1" if use_mipmap else "0",
            "--joint-margin", f"{joint_margin:.4f}",
            "--bg-only", "1" if bg_only else "0",
            "--warmup", str(warmup),
        ],
        check=True,
    )
    stats = json.loads((out_dir / "bench_stats.json").read_text(encoding="utf-8"))
    imgs: list[np.ndarray] = []
    if dump_pngs:
        for i in range(len(poses_cv)):
            with Image.open(out_dir / f"frame_{i:03d}.png") as im:
                imgs.append(np.asarray(im.convert("RGB")))
    return stats, imgs


def run_benchmark_suite(out_root: Path, ocr_python: Path, models_root: Path | None = None) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    bin_path = build_metal_hybrid_binary()
    _, render_bin, shader_copy, ocr_bin = build_v2_binaries(STEP1_ROOT / "bin")
    data_repo = ROOT.parent / "iRoom-data"

    # Pack compact `.ihyb` files for best Adaptive-TALA v2 Top1 at B=2M & B=4M alongside Stage A mc_top1
    ihyb_dir = out_root / "ihybs"
    ihyb_dir.mkdir(parents=True, exist_ok=True)
    targets: list[tuple[str, str, Path]] = []

    for sc in ("S1_bookshelf", "S2_tea_table"):
        if models_root is not None:
            for b in (1, 2):
                path = models_root / sc / "guarded" / f"b{b}_joint_dp.ihyb"
                targets.append((sc, f"tala21_b{b}M", path))
            continue
        sa_ihyb = STAGE_AB_ROOT / "ihyb_strict" / sc / f"{sc}_cheap_mc_top1.ihyb"
        if sa_ihyb.is_file():
            targets.append((sc, "mc_top1", sa_ihyb))
        cheap_ply = P0_ROOT / "models" / sc / "cheap_3dgs" / "model_1000.ply"
        for btag in ("b1M", "b2M", "b4M"):
            adir = STAGE_AB_ROOT / "stage_b" / "isobudget" / sc / f"{btag}_adaptive_v2_top1"
            if (adir / "charts_meta.json").is_file():
                out_ihyb = ihyb_dir / f"{sc}_tala_v2_{btag}.ihyb"
                charts = load_multichart_atlas(adir)
                meta = json.loads((adir / "iso_meta.json").read_text(encoding="utf-8"))
                # Always refresh if missing or older than atlas metadata
                if not out_ihyb.is_file() or out_ihyb.stat().st_mtime < (adir / "iso_meta.json").stat().st_mtime:
                    pack_hybrid_ihyb(cheap_ply, charts, out_ihyb, has_sh3=False, jpeg_quality=int(meta.get("jpeg_q", 95)))
                targets.append((sc, f"tala_v2_{btag}", out_ihyb))

    if not targets:
        raise FileNotFoundError("No hybrid benchmark inputs found")
    results: list[dict[str, Any]] = []
    for sc, tag, ihyb_path in targets:
        sc_out = out_root / f"{sc}_{tag}"
        sc_out.mkdir(parents=True, exist_ok=True)
        eval_data = json.loads((data_repo / "datasets" / sc / sc / "eval_heldout" / "eval_poses.json").read_text(encoding="utf-8"))
        spec = json.loads((SCANS_DIR / f"{sc}.spec.json").read_text(encoding="utf-8"))
        ref_hd = V1_ROOT / sc / "reference_1920"
        frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
        W_hd, H_hd = int(frames[0]["w"]), int(frames[0]["h"])
        roi = [int(v) for v in (spec.get("roi") or _default_roi(W_hd, H_hd))]
        rx0, ry0, rx1, ry1 = roi
        gt_text = str(spec.get("gt_text") or "")
        rot_ccw = int(spec.get("rotate_ccw") or 0)
        gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
        eval_poses = [
            {"w": int(vw["w"]), "h": int(vw["h"]), "fx": float(vw["fx"]), "fy": float(vw["fy"]),
             "cx": float(vw["cx"]), "cy": float(vw["cy"]), "w2c_cv": np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64)}
            for vw in eval_data["views"]
        ]

        # 1. Held-out 1920x1440 Metal GPU render vs CPU reference
        gpu_hd_stats, gpu_hd_imgs = run_metal_hybrid_cli(bin_path, ihyb_path, eval_poses, sc_out / "hd_eval", dump_pngs=True, use_mipmap=False)
        cpu_hd = render_ihyb_poses_strict(ihyb_path, eval_poses, render_bin, shader_copy, joint_z_mode="coherent", joint_depth_margin_m=0.020, use_mipmap=False)
        eq_maes = [float(np.mean(np.abs(g.astype(np.float32) - c.astype(np.float32)))) for g, c in zip(gpu_hd_imgs, cpu_hd["rgbs"])]
        psnrs = [eval_rgb_metrics(g, gt, roi)["full_psnr"] for g, gt in zip(gpu_hd_imgs, gt_imgs)]
        ssims = [eval_rgb_metrics(g, gt, roi)["full_ssim"] for g, gt in zip(gpu_hd_imgs, gt_imgs)]

        # Dual-OCR on GPU-rendered held-out views
        with tempfile.TemporaryDirectory() as td:
            paths, kmap = [], {}
            for i in range(len(eval_poses)):
                for lbl, arr in (("GPU", gpu_hd_imgs[i]), ("GT", gt_imgs[i])):
                    im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{lbl}_{i}.png"
                    im.save(p)
                    paths.append(str(p))
                    kmap[str(p)] = (lbl, i)
            vis_res = run_vision_ocr_batch(paths, ocr_bin)
            rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)
        v_scores, r_scores = [], []
        for i in range(len(eval_poses)):
            gk = next(k for k, v in kmap.items() if v == ("GT", i))
            pk = next(k for k, v in kmap.items() if v == ("GPU", i))
            v_scores.append(score_ocr_extended(vis_res[pk]["text"], gt_text, _norm_ocr_alnum(vis_res[gk]["text"]) or None)["legacy_ocr_pct"])
            r_scores.append(score_ocr_extended(rap_res[pk]["text"], gt_text, _norm_ocr_alnum(rap_res[gk]["text"]) or None)["legacy_ocr_pct"])

        # 2. 30-frame continuous SLERP roaming at 960x720 (real-time preview target)
        W_rt, H_rt = 960, 720
        sx, sy = W_rt / float(W_hd), H_rt / float(H_hd)
        path_poses = _build_slerp_path_from_shared(STEP1_ROOT / sc / "shared_eval_poses.json", ref_hd / "transforms.json", n_frames=30, out_w=W_rt, out_h=H_rt)
        for pp in path_poses:
            pp["w"], pp["h"] = W_rt, H_rt

        rt_nomip_stats, rt_nomip_imgs = run_metal_hybrid_cli(bin_path, ihyb_path, path_poses, sc_out / "rt_960_nomip", dump_pngs=True, use_mipmap=False, warmup=3)
        rt_mip_stats, rt_mip_imgs = run_metal_hybrid_cli(bin_path, ihyb_path, path_poses, sc_out / "rt_960_mip", dump_pngs=True, use_mipmap=True, warmup=3)
        # Independent static camera repeat MAE for BOTH mipmap=False and mipmap=True
        _, rep_nomip = run_metal_hybrid_cli(bin_path, ihyb_path, [path_poses[0], path_poses[0]], sc_out / "static_rep_nomip", dump_pngs=True, use_mipmap=False, warmup=1)
        static_mae_nomip = float(np.mean(np.abs(rep_nomip[0].astype(np.float32) - rep_nomip[1].astype(np.float32))))
        _, rep_mip = run_metal_hybrid_cli(bin_path, ihyb_path, [path_poses[0], path_poses[0]], sc_out / "static_rep_mip", dump_pngs=True, use_mipmap=True, warmup=1)
        static_mae_mip = float(np.mean(np.abs(rep_mip[0].astype(np.float32) - rep_mip[1].astype(np.float32))))

        # Use the reference composite depth for both versions (same geometry).
        rt_cpu_bg = render_ihyb_poses_strict(ihyb_path, path_poses, render_bin, shader_copy, joint_z_mode="coherent", joint_depth_margin_m=0.020, use_mipmap=False)
        f_nomip = measure_hybrid_temporal_flicker(rt_nomip_imgs, rt_cpu_bg["depths"], rt_cpu_bg["bg_alps"], rt_cpu_bg["masks"], path_poses)
        f_mip = measure_hybrid_temporal_flicker(rt_mip_imgs, rt_cpu_bg["depths"], rt_cpu_bg["bg_alps"], rt_cpu_bg["masks"], path_poses)

        rt_cpu_mip = render_ihyb_poses_strict(ihyb_path, path_poses, render_bin, shader_copy, joint_z_mode="coherent", joint_depth_margin_m=0.020, use_mipmap=True)
        def path_mae(images, reference):
            return round(float(median(float(np.abs(a.astype(np.float32) - b).mean())
                                      for a, b in zip(images, reference["rgbs"], strict=True))), 4)

        # Along-path Vision OCR stability (mip vs nomip)
        rx0_s, ry0_s, rx1_s, ry1_s = int(rx0 * sx), int(ry0 * sy), int(rx1 * sx), int(ry1 * sy)
        path_ocr = {}
        for mtag, imgs in (("nomip", rt_nomip_imgs), ("mip", rt_mip_imgs)):
            with tempfile.TemporaryDirectory() as td:
                ppaths = []
                for fi, im_arr in enumerate(imgs):
                    im = Image.fromarray(im_arr[ry0_s:ry1_s, rx0_s:rx1_s])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"f_{fi:03d}.png"
                    im.save(p)
                    ppaths.append(str(p))
                vr = run_vision_ocr_batch(ppaths, ocr_bin)
            f_scs = [score_ocr_extended(vr[p]["text"], gt_text, None)["legacy_ocr_pct"] for p in ppaths]
            path_ocr[mtag] = {
                "median_pct": round(float(median(f_scs)), 1),
                "ge60_frac_pct": round(100.0 * sum(1 for v in f_scs if v >= 60.0) / max(1, len(f_scs)), 1),
            }

        row = {
            "scene": sc, "tag": tag,
            "ihyb_mib": round(ihyb_path.stat().st_size / (1024 * 1024), 3),
            "load_ms": gpu_hd_stats["load_ihyb_ms"],
            "num_charts": gpu_hd_stats["num_charts"],
            "num_splats": gpu_hd_stats["num_splats"],
            "gpu_vs_cpu_mae": round(float(median(eq_maes)), 3),
            "hd_psnr": round(float(median(psnrs)), 2),
            "hd_ssim": round(float(median(ssims)), 4),
            "hd_vis_ocr": round(float(median(v_scores)), 1),
            "hd_rap_ocr": round(float(median(r_scores)), 1),
            "hd_fps_wall": gpu_hd_stats["fps_wall"],
            "rt960_mae_nomip": path_mae(rt_nomip_imgs, rt_cpu_bg),
            "rt960_mae_mip": path_mae(rt_mip_imgs, rt_cpu_mip),
            "rt960_fps_wall_nomip": rt_nomip_stats["fps_wall"],
            "rt960_sort_ms": rt_mip_stats["mean_sort_ms"],
            "rt960_gpu_ms": rt_mip_stats["mean_gpu_ms"],
            "rt960_wall_ms": rt_mip_stats["mean_wall_ms"],
            "rt960_fps_wall": rt_mip_stats["fps_wall"],
            "rt960_fps_gpu": rt_mip_stats["fps_gpu_only"],
            "static_mae_nomip": round(static_mae_nomip, 5),
            "static_mae_mip": round(static_mae_mip, 5),
            "flicker_nomip": round(f_nomip["global_mae_med"], 5),
            "flicker_mip": round(f_mip["global_mae_med"], 5),
            "path_ocr_nomip": path_ocr["nomip"]["median_pct"],
            "path_ocr_mip": path_ocr["mip"]["median_pct"],
            "ge60_mip_pct": path_ocr["mip"]["ge60_frac_pct"],
            "device": rt_mip_stats["device_name"],
        }
        results.append(row)
        (sc_out / "result.json").write_text(json.dumps(row, indent=2))
        print(f"[metal] {sc} {tag}: {row['ihyb_mib']:.2f}M MAE={row['gpu_vs_cpu_mae']:.2f} "
              f"HD Vis={row['hd_vis_ocr']:.1f}% Rap={row['hd_rap_ocr']:.1f}% "
              f"960x720={row['rt960_fps_wall']:.1f} FPS wall ({row['rt960_fps_gpu']:.1f} GPU) "
              f"flicker {row['flicker_nomip']:.5f}->{row['flicker_mip']:.5f}", flush=True)

    (out_root / "metal_hybrid_bench.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(out_root, results)
    return {"results": results}


def write_report(out_root, results):
    md = [
        "# Native Metal GPU `.ihyb` 端到端混合渲染基准（Mac M3 Pro）",
        "",
        "|场景|配置|`.ihyb` MiB|加载ms|vs CPU MAE|HD PSNR|HD Vis%|HD Rap%|960×720 排序ms|GPU ms|总帧ms|实测 FPS|GPU FPS|静态MAE(关/开)|闪烁(关→开Mip)|PathOCR(Mip)|≥60%帧|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md.append(
            f"|`{r['scene']}`|`{r['tag']}`|{r['ihyb_mib']:.2f}|{r['load_ms']:.1f}|{r['gpu_vs_cpu_mae']:.2f}|"
            f"{r['hd_psnr']:.2f}|**{r['hd_vis_ocr']:.1f}%**|**{r['hd_rap_ocr']:.1f}%**|"
            f"{r['rt960_sort_ms']:.2f}|{r['rt960_gpu_ms']:.2f}|{r['rt960_wall_ms']:.2f}|"
            f"**{r['rt960_fps_wall']:.1f}**|{r['rt960_fps_gpu']:.1f}|{r['static_mae_nomip']:.5f}/{r['static_mae_mip']:.5f}|"
            f"{r['flicker_nomip']:.5f}→{r['flicker_mip']:.5f}|{r['path_ocr_mip']:.1f}%|{r['ge60_mip_pct']:.1f}%|"
        )
    md.extend(["", "30 帧 SLERP，预热 3 帧。耗时含排序、提交和 GPU 等待，排除 PNG 回读、写盘和屏幕呈现。", "",
               "|场景|配置|960 FPS 关/开|960 RGB MAE 关/开 (0–255)|Path Vision 关/开|Path Rapid 关/开|",
               "|---|---|---:|---:|---:|---:|"])
    for r in results:
        md.append(f"|{r['scene']}|{r['tag']}|{r['rt960_fps_wall_nomip']}/{r['rt960_fps_wall']}|"
                  f"{r['rt960_mae_nomip']}/{r['rt960_mae_mip']}|{r['path_ocr_nomip']}/{r['path_ocr_mip']}|"
                  f"{r.get('rapid_path_nomip', '—')}/{r.get('rapid_path_mip', '—')}|")
    (out_root / "METAL_HYBRID_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)


def path_rapid(directory: Path, scene: str, ocr_python: Path):
    """Score archived 960x720 frames outside the timed section."""
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
    frames = json.loads((V1_ROOT / scene / "reference_1920/transforms.json").read_text())["frames"]
    w, h = frames[0]["w"], frames[0]["h"]
    roi = spec.get("roi") or _default_roi(w, h)
    crop = tuple(int(p * factor) for p, factor in zip(roi, (960/w,720/h)*2))
    with tempfile.TemporaryDirectory(dir=directory) as td:
        paths = []
        for key in ("nomip", "mip"):
            for i in range(30):
                with Image.open(directory / f"rt_960_{key}/frame_{i:03d}.png") as im:
                    dst = Path(td) / f"{key}_{i}.png"
                    im.convert("RGB").crop(crop).rotate(spec.get("rotate_ccw", 0),expand=True).save(dst)
                    paths.append(str(dst))
        rap, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)
    scores = [score_ocr_extended(rap[f]["text"], spec["gt_text"])["legacy_ocr_pct"] for f in paths]
    return {"nomip": scores[:30], "mip": scores[30:]}


def score_saved_paths(out_root, ocr_python):
    results = json.loads((out_root / "metal_hybrid_bench.json").read_text())
    for row in results:
        directory = out_root / (row["scene"] + "_" + row["tag"])
        scores = path_rapid(directory, row["scene"], ocr_python)
        (directory / "rapid_path.json").write_text(json.dumps(scores,indent=2))
        for key, values in scores.items():
            row["rapid_path_" + key] = round(float(median(values)),1)
    (out_root / "metal_hybrid_bench.json").write_text(json.dumps(results,indent=2))
    write_report(out_root, results)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/stage_b_v2_20261230/metal_gpu")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    ap.add_argument("--models-root", type=Path, help="TALA 2.1 allocation root for frozen joint DP packages")
    ap.add_argument("--score-saved-paths", action="store_true", help="Add RapidOCR scores for both sets of 30 saved frames")
    args = ap.parse_args(argv)
    if args.score_saved_paths:
        score_saved_paths(args.out_root.resolve(), args.ocr_python.absolute())
        return 0
    run_benchmark_suite(args.out_root.resolve(), args.ocr_python.absolute(), args.models_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
