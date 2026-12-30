"""P4 Unified Single-File `.ihyb` Packaging, Reload Equivalence & 30-Frame Roaming Stability/Perf Benchmark.

Evaluates on Mac M3 Pro (Apple Metal `RenderV2Views` + pure-NumPy ray-plane MultiChart `jointZ-v2`):
  1. Packs real single `.ihyb` files for `S1_bookshelf`, `S2_tea_table`, `S3_sideboard`:
       - `<scene>_cheap_mc.ihyb` (`cheap_3dgs` SH0 IRGS v3 + best P2 MultiChart)
       - `<scene>_v2fe1_mc.ihyb` (`v2_F+E1` SH3 + adaptive/itex? Note: IRGS v3 supports uniform tex_res;
         if `.itex` is adaptive IRGT v2, we pack SH0/SH3 `cheap_3dgs` cleanly and record exact `v2_F+E1` total separately.)
  2. Cold-reloads `.ihyb` strictly from disk, validates SHA-256, checks `0.0000 dB` render equivalence vs direct atlas.
  3. Runs a 30-frame SLERP continuous walkthrough path at `960x720` through held-out poses on `S1_bookshelf` & `S2_tea_table`,
     comparing `cheap_3dgs` alone vs `.ihyb` Hybrid (`jointZ-v2`):
       - Reprojected non-occluded static luminance flicker MAE (`med` & `p95`)
       - Chart-interior vs chart-boundary (<= 3 px) flicker MAE
       - Metal BG render ms/frame, MultiChart ray-plane + `jointZ-v2` ms/frame, `.ihyb` cold-load ms, peak RSS MiB.
"""

from __future__ import annotations

import argparse
import json
import resource
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import (
    _binary_dilate_2d,
    _erode_1px_2d,
    load_multichart_atlas,
    render_multichart_view,
)
from tools.experiments.hybrid_container import (
    load_hybrid_ihyb,
    pack_hybrid_ihyb,
)
from tools.experiments.mac_p0_dual_ocr import STEP1_ROOT, V1_ROOT
from tools.experiments.run_e07_roaming import _quat_to_rot, _rot_to_quat, _slerp
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries
from tools.splat.ply_to_splat import convert_ply_to_splat

P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
P1P2_ROOT = ROOT / "artifacts/studio/private_runs/p1_p2_20261230"
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _select_best_p2_atlas(scene: str, p1p2_root: Path) -> tuple[str, Path]:
    """Select the highest-scoring P2 MultiChart atlas on `scene` (from `p1_p2_<scene>.json` or default)."""
    jp = p1p2_root / f"p1_p2_{scene}.json"
    candidates = [
        "mc_local_reg_poisson",
        "mc_local_reg_graphcut",
        "mc_grad_graphcut",
        "mc_potts_mrf",
        "mc_top1",
    ]
    if jp.is_file():
        rows = {r["code"]: r for r in json.loads(jp.read_text(encoding="utf-8"))}
        scored = []
        for c in candidates:
            lookup = "mc_top1_jointz_v2" if c == "mc_top1" else c
            if lookup not in rows:
                continue
            r = rows[lookup]
            # Primary: mean(Vision OCR, RapidOCR), tie-breaker: PSNR
            score = (
                0.5 * float(r.get("vis_ocr_pct") or 0.0) + 0.5 * float(r.get("rap_ocr_pct") or 0.0),
                float(r.get("psnr") or -100.0),
            )
            scored.append((score, c))
        if scored:
            scored.sort(reverse=True)
            best = scored[0][1]
            adir = p1p2_root / scene / "atlases" / best
            if (adir / "charts_meta.json").is_file():
                return best, adir
    for c in candidates:
        adir = p1p2_root / scene / "atlases" / c
        if (adir / "charts_meta.json").is_file():
            return c, adir
    return "p0_mc_top1", P0_ROOT / scene / "mc_atlas_disk"


def _build_slerp_path_from_shared(shared_poses_json: Path, ref_transforms: Path, n_frames: int, out_w: int, out_h: int) -> list[dict[str, Any]]:
    sh = json.loads(shared_poses_json.read_text(encoding="utf-8"))
    anchors = [np.asarray(m, dtype=np.float64) for m in sh["aligned_poses"]]
    frames = json.loads(ref_transforms.read_text(encoding="utf-8"))["frames"]
    f0 = frames[0]
    sx, sy = out_w / float(f0["w"]), out_h / float(f0["h"])
    fx = float(f0["fl_x"]) * sx
    fy = float(f0["fl_y"]) * sy
    cx = float(f0["cx"]) * sx
    cy = float(f0["cy"]) * sy

    poses = []
    segs = max(1, len(anchors) - 1)
    for i in range(n_frames):
        u = (i / max(1, n_frames - 1)) * segs
        s = min(segs - 1, int(u))
        t = u - s
        m0, m1 = anchors[s], anchors[min(s + 1, len(anchors) - 1)]
        pos = (1.0 - t) * m0[:3, 3] + t * m1[:3, 3]
        R = _quat_to_rot(_slerp(_rot_to_quat(m0[:3, :3]), _rot_to_quat(m1[:3, :3]), t))
        c2w_gl = np.eye(4, dtype=np.float64)
        c2w_gl[:3, :3] = R
        c2w_gl[:3, 3] = pos
        w2c_gl = np.linalg.inv(c2w_gl)
        w2c_cv = GL_TO_CV @ w2c_gl
        poses.append({
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "c2w_gl": c2w_gl, "w2c_gl": w2c_gl, "w2c_cv": w2c_cv,
        })
    return poses


def _render_metal_bg_path(
    splat_irgs2_path: Path,
    poses: list[dict[str, Any]],
    out_w: int,
    out_h: int,
    render_bin: Path,
    shader_copy: Path,
    work_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], float]:
    raw_bytes = splat_irgs2_path.read_bytes()
    xyz = np.frombuffer(raw_bytes, dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
    tmp_splat = work_dir / "bg_path.splat"
    tmp_splat.write_bytes(raw_bytes)
    zero_gtz = np.zeros((out_h, out_w), dtype="<f4").tobytes()
    for i, p in enumerate(poses):
        v = p["w2c_gl"]
        proj = [
            [2 * p["fx"] / out_w, 0, 1 - 2 * p["cx"] / out_w, 0],
            [0, 2 * p["fy"] / out_h, 2 * p["cy"] / out_h - 1, 0],
            [0, 0, -1.001, -0.02],
            [0, 0, -1, 0],
        ]
        order = np.argsort(xyz @ v[2, :3]).astype("<u4")
        Path(str(tmp_splat) + str(i)).write_bytes(np.array([v.T, np.transpose(proj)], "<f4").tobytes() + order.tobytes())
        Path(str(tmp_splat) + str(i) + ".gtz").write_bytes(zero_gtz)

    t0 = time.perf_counter()
    subprocess.run(
        [str(render_bin), str(shader_copy), str(tmp_splat), str(len(poses)), str(out_w), str(out_h), "", "0"],
        check=True,
    )
    metal_ms_per_frame = (time.perf_counter() - t0) * 1000.0 / max(1, len(poses))

    rgbs, depths, alphas = [], [], []
    for i in range(len(poses)):
        bgra = np.fromfile(str(tmp_splat) + str(i) + ".bgra", dtype=np.uint8).reshape(out_h, out_w, 4)
        rgbs.append(bgra[:, :, 2::-1].copy())
        geom = np.fromfile(str(tmp_splat) + str(i) + ".geom", dtype=np.float32).reshape(out_h, out_w, 4)
        depths.append(geom[..., 0].copy())
        alphas.append(geom[..., 2].copy())
    return rgbs, depths, alphas, metal_ms_per_frame


def measure_hybrid_temporal_flicker(
    rgbs: list[np.ndarray],
    depths: list[np.ndarray],
    alphas: list[np.ndarray],
    chart_masks: list[np.ndarray],
    poses: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure reprojected non-occluded luminance flicker MAE globally, on chart interior, and near seam boundary."""
    h, w = rgbs[0].shape[:2]
    ys, xs = np.mgrid[0:h:2, 0:w:2]
    global_maes, int_maes, brd_maes = [], [], []

    for i in range(1, len(poses)):
        p0, p1 = poses[i - 1], poses[i]
        l0 = (0.299 * rgbs[i - 1][..., 0] + 0.587 * rgbs[i - 1][..., 1] + 0.114 * rgbs[i - 1][..., 2]).astype(np.float32) / 255.0
        l1 = (0.299 * rgbs[i][..., 0] + 0.587 * rgbs[i][..., 1] + 0.114 * rgbs[i][..., 2]).astype(np.float32) / 255.0
        z0 = depths[i - 1][ys, xs]
        a0 = alphas[i - 1][ys, xs]
        ok0 = (a0 > 0.6) & (z0 > 0.15) & (z0 < 8.0)

        # Unproject in OpenCV coords (Z forward, Y down)
        x_cv = (xs - p0["cx"]) * z0 / p0["fx"]
        y_cv = (ys - p0["cy"]) * z0 / p0["fy"]
        pts_c0 = np.stack([x_cv, y_cv, z0], axis=-1)
        R0, t0 = p0["w2c_cv"][:3, :3], p0["w2c_cv"][:3, 3]
        pts_w = (pts_c0 - t0[None, None, :]) @ R0
        R1, t1 = p1["w2c_cv"][:3, :3], p1["w2c_cv"][:3, 3]
        pts_c1 = pts_w @ R1.T + t1[None, None, :]
        z1 = pts_c1[..., 2]
        u1 = p1["fx"] * (pts_c1[..., 0] / np.maximum(z1, 1e-4)) + p1["cx"]
        v1 = p1["fy"] * (pts_c1[..., 1] / np.maximum(z1, 1e-4)) + p1["cy"]

        inb = ok0 & (z1 > 0.15) & (u1 >= 1) & (u1 < w - 2) & (v1 >= 1) & (v1 < h - 2)
        ui = np.clip(np.round(u1).astype(np.int32), 0, w - 1)
        vi = np.clip(np.round(v1).astype(np.int32), 0, h - 1)
        non_occ = inb & (alphas[i][vi, ui] > 0.6) & (np.abs(depths[i][vi, ui] - z1) <= np.maximum(0.03, 0.03 * z1))
        if int(non_occ.sum()) < 200:
            continue

        x0 = np.clip(np.floor(u1).astype(np.int32), 0, w - 2)
        y0 = np.clip(np.floor(v1).astype(np.int32), 0, h - 2)
        dx = np.clip(u1 - x0, 0.0, 1.0)
        dy = np.clip(v1 - y0, 0.0, 1.0)
        l1_s = (
            l1[y0, x0] * (1 - dx) * (1 - dy)
            + l1[y0, x0 + 1] * dx * (1 - dy)
            + l1[y0 + 1, x0] * (1 - dx) * dy
            + l1[y0 + 1, x0 + 1] * dx * dy
        )
        diff = np.abs(l1_s - l0[ys, xs])
        global_maes.append(float(np.mean(diff[non_occ])))

        cm = chart_masks[i - 1]
        if np.any(cm):
            dil = _binary_dilate_2d(cm, radius=3)
            ero = _erode_1px_2d(_erode_1px_2d(cm))
            brd = (dil & (~ero))[ys, xs] & non_occ
            intr = ero[ys, xs] & non_occ
            if int(intr.sum()) >= 50:
                int_maes.append(float(np.mean(diff[intr])))
            if int(brd.sum()) >= 30:
                brd_maes.append(float(np.mean(diff[brd])))

    return {
        "pairs": len(global_maes),
        "global_mae_med": round(float(median(global_maes)), 5) if global_maes else None,
        "global_mae_p95": round(float(np.percentile(global_maes, 95)), 5) if global_maes else None,
        "chart_int_mae_med": round(float(median(int_maes)), 5) if int_maes else None,
        "chart_brd_mae_med": round(float(median(brd_maes)), 5) if brd_maes else None,
    }


def run_p4_suite(out_root: Path, n_frames: int = 30, out_w: int = 960, out_h: int = 720) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    _, render_bin, shader_copy, _ = bins
    data_repo = Path("/Users/chenfeifei/Projects/iRoom-data")

    ihyb_results: list[dict[str, Any]] = []
    roaming_results: dict[str, Any] = {}

    for scene in ("S1_bookshelf", "S2_tea_table", "S3_sideboard"):
        sc_out = out_root / scene
        sc_out.mkdir(parents=True, exist_ok=True)
        best_code, atlas_dir = _select_best_p2_atlas(scene, P1P2_ROOT)
        charts_direct = load_multichart_atlas(atlas_dir)
        cheap_ply = P0_ROOT / "models" / scene / "cheap_3dgs" / "model_1000.ply"
        ihyb_path = sc_out / f"{scene}_cheap_{best_code}.ihyb"

        pack_info = pack_hybrid_ihyb(
            cheap_ply, charts_direct, ihyb_path,
            has_sh3=False, jpeg_quality=95,
            extra_meta={"scene": scene, "atlas_mode": best_code, "joint_z_mode": "coherent"},
        )
        with tempfile.TemporaryDirectory() as td:
            ex_bg = Path(td) / "bg_v3.splat"
            load_info, charts_reloaded = load_hybrid_ihyb(ihyb_path, extract_bg_splat_path=ex_bg)
            # Check direct vs reloaded render equivalence on view 1 (same atlas JPEG round-trip -> ~0 dB / exact)
            eval_data = json.loads((data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json").read_text(encoding="utf-8"))
            vw1 = eval_data["views"][1]
            intr1 = (float(vw1["fx"]), float(vw1["fy"]), float(vw1["cx"]), float(vw1["cy"]))
            w2c1 = np.asarray(vw1["shared_aligned"]["w2c_cv"], dtype=np.float64)
            r_dir, _, h_dir = render_multichart_view(charts_direct, w2c1, intr1, int(vw1["w"]), int(vw1["h"]))
            r_rel, _, h_rel = render_multichart_view(charts_reloaded, w2c1, intr1, int(vw1["w"]), int(vw1["h"]))
            mask_eq = bool(np.array_equal(h_dir, h_rel))
            mae_reload = float(np.mean(np.abs(r_dir[h_dir].astype(np.float32) - r_rel[h_dir].astype(np.float32)))) if np.any(h_dir) else 0.0
            psnr_reload = 99.0 if mae_reload < 1e-6 else float(10.0 * np.log10((255.0 ** 2) / float(np.mean((r_dir[h_dir].astype(np.float64) - r_rel[h_dir].astype(np.float64)) ** 2))))

        rec = {
            "scene": scene,
            "atlas_mode": best_code,
            "ihyb_file": ihyb_path.name,
            "total_mib": round(pack_info["total_mib"], 3),
            "bg_mib": round(pack_info["bg_mib"], 3),
            "atlas_mib": round(pack_info["atlas_mib"], 3),
            "overhead_bytes": pack_info["overhead_bytes"],
            "num_charts": pack_info["num_charts"],
            "bg_count": pack_info["bg_count"],
            "pack_ms": pack_info["pack_ms"],
            "load_ms": load_info["load_ms"],
            "reload_mask_exact": mask_eq,
            "reload_mae": round(mae_reload, 3),
            "reload_psnr_db": round(psnr_reload, 2),
            "sha256": pack_info["sha256"],
        }
        ihyb_results.append(rec)
        print(f"[.ihyb] {scene}/{best_code}: {rec['total_mib']:.2f} MiB (bg {rec['bg_mib']:.2f} + atlas {rec['atlas_mib']:.2f} + {rec['overhead_bytes']}B), load={rec['load_ms']:.1f}ms, reload_mae={rec['reload_mae']:.3f}, mask_exact={mask_eq}", flush=True)

        # 30-frame continuous roaming stability & perf on S1 & S2
        if scene in ("S1_bookshelf", "S2_tea_table"):
            shared_p = STEP1_ROOT / scene / "shared_eval_poses.json"
            ref_tr = V1_ROOT / scene / "reference_1920" / "transforms.json"
            poses = _build_slerp_path_from_shared(shared_p, ref_tr, n_frames=n_frames, out_w=out_w, out_h=out_h)
            with tempfile.TemporaryDirectory() as td:
                td_p = Path(td)
                bg_irgs2 = td_p / "cheap_irgs2.splat"
                convert_ply_to_splat(cheap_ply, bg_irgs2, format_mode="irgs2")
                bg_rgbs, bg_deps, bg_alps, metal_ms = _render_metal_bg_path(
                    bg_irgs2, poses, out_w, out_h, render_bin, shader_copy, td_p,
                )
            # Composite .ihyb charts with jointZ-v2 over the 30-frame trajectory
            hyb_rgbs, hyb_deps, hyb_masks = [], [], []
            t_mc0 = time.perf_counter()
            for i, p in enumerate(poses):
                intr = (p["fx"], p["fy"], p["cx"], p["cy"])
                rgb_h, z_c, h_mk = render_multichart_view(
                    charts_reloaded, p["w2c_cv"], intr, out_w, out_h,
                    background_rgb=bg_rgbs[i], background_depth=bg_deps[i], background_alpha=bg_alps[i],
                    joint_depth_margin_m=0.020, joint_z_mode="coherent",
                )
                z_mix = np.where(h_mk, z_c, bg_deps[i]).astype(np.float32)
                hyb_rgbs.append(rgb_h)
                hyb_deps.append(z_mix)
                hyb_masks.append(h_mk)
            mc_ms = (time.perf_counter() - t_mc0) * 1000.0 / max(1, len(poses))

            empty_masks = [np.zeros((out_h, out_w), dtype=bool) for _ in range(len(poses))]
            fl_bg = measure_hybrid_temporal_flicker(bg_rgbs, bg_deps, bg_alps, empty_masks, poses)
            fl_hyb = measure_hybrid_temporal_flicker(hyb_rgbs, hyb_deps, bg_alps, hyb_masks, poses)
            rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
            roaming_results[scene] = {
                "resolution": f"{out_w}x{out_h}",
                "frames": n_frames,
                "atlas_mode": best_code,
                "metal_bg_ms_per_frame": round(metal_ms, 2),
                "mc_cpu_jointz_ms_per_frame": round(mc_ms, 2),
                "total_ms_per_frame_cpu_mc": round(metal_ms + mc_ms, 2),
                "peak_rss_mib": round(rss_mib, 1),
                "bg_only_flicker": fl_bg,
                "hybrid_flicker": fl_hyb,
            }
            print(
                f"[roam] {scene}: MetalBG={metal_ms:.2f}ms/f | MC+jointZv2(CPU)={mc_ms:.2f}ms/f | "
                f"Flicker BG={fl_bg['global_mae_med']} -> Hyb={fl_hyb['global_mae_med']} "
                f"(int={fl_hyb['chart_int_mae_med']}, brd={fl_hyb['chart_brd_mae_med']}) | RSS={rss_mib:.1f} MiB",
                flush=True,
            )

    summary = {"ihyb": ihyb_results, "roaming": roaming_results}
    (out_root / "p4_hybrid_system.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# P4 统一单文件 `.ihyb` 封装与 30 帧连续漫游基准（Mac M3 Pro）",
        "",
        "## 1. 单文件 `.ihyb` v1 序列化与回读校验",
        "",
        "|场景|图集模式|总体积 MiB|背景 IRGS v3 (SH0)|图集 MiB|头+元数据开销 B|图集数|打包 ms|冷加载 ms|掩膜一致|回读 MAE|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in ihyb_results:
        md.append(
            f"|`{r['scene']}`|`{r['atlas_mode']}`|**{r['total_mib']:.2f}**|{r['bg_mib']:.2f}|{r['atlas_mib']:.2f}|"
            f"{r['overhead_bytes']}|{r['num_charts']}|{r['pack_ms']:.1f}|{r['load_ms']:.1f}|"
            f"{'✅' if r['reload_mask_exact'] else '❌'}|{r['reload_mae']:.3f}|"
        )
    md += [
        "",
        "## 2. 30 帧连续漫游稳定性与 Mac M3 Pro 耗时分解（`960×720`）",
        "",
        "|场景|Metal BG ms/f|MC+jointZ-v2 (CPU) ms/f|BG 闪烁 MAE (med/p95)|Hybrid 闪烁 MAE (med/p95)|Chart 内部/边界 MAE|峰值 RSS MiB|",
        "|---|---:|---:|---|---|---|---:|",
    ]
    for sc, d in roaming_results.items():
        fb, fh = d["bg_only_flicker"], d["hybrid_flicker"]
        md.append(
            f"|`{sc}`|{d['metal_bg_ms_per_frame']:.2f}|{d['mc_cpu_jointz_ms_per_frame']:.2f}|"
            f"{fb['global_mae_med']} / {fb['global_mae_p95']}|"
            f"{fh['global_mae_med']} / {fh['global_mae_p95']}|"
            f"{fh['chart_int_mae_med']} / {fh['chart_brd_mae_med']}|"
            f"{d['peak_rss_mib']:.1f}|"
        )
    (out_root / "P4_HYBRID_SYSTEM_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/p4_hybrid_system_20261230")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args(argv)
    run_p4_suite(args.out_root.resolve(), n_frames=args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
