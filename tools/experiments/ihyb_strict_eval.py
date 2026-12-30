"""Strict `.ihyb`-only independent renderer, Dual-OCR evaluator & 30-frame roaming stability suite.

Enforces a hard isolation contract:
  `render_ihyb_poses_strict(ihyb_path, views, ...)` accepts ONLY the single `.ihyb` file
  and target camera poses — ZERO access to source PLY, checkpoints, external atlases, or pre-rendered backgrounds!

Also measures (using the exact SH0 32 B/splat `IRGS v3` background embedded inside `.ihyb`):
  - Static-camera repeat MAE (frame 0 rendered twice -> exact 0.00000)
  - 30-frame continuous SLERP roaming flicker MAE (BG-only vs `.ihyb` no-mip vs `.ihyb` mipmap)
  - Chart visibility switch rate across consecutive frames
  - Along-path per-frame Vision OCR stability (% of frames with exact phrase hit & >= 60% OCR)
"""

from __future__ import annotations

import argparse
import csv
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
    load_multichart_atlas,
    render_multichart_view,
)
from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.hybrid_container import (
    load_hybrid_ihyb,
    pack_hybrid_ihyb,
    validate_hybrid_ihyb,
)
from tools.experiments.mac_p0_dual_ocr import (
    SCANS_DIR,
    STEP1_ROOT,
    V1_ROOT,
    run_vision_ocr_batch,
)
from tools.experiments.p0_hybrid_ablation import _decode_s2_qr_payloads
from tools.experiments.p3_eval_protocol import compute_readability_metrics
from tools.experiments.p4_roaming_and_perf import (
    GL_TO_CV,
    _build_slerp_path_from_shared,
    measure_hybrid_temporal_flicker,
)
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import _run_rapidocr_batch, score_ocr_extended
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries

P0_ROOT = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
P1P2_ROOT = ROOT / "artifacts/studio/private_runs/p1_p2_20261230"


def _read_irgs_xyz(splat_path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    raw = splat_path.read_bytes()
    if len(raw) < 32 or raw[:4] != b"IRGS":
        raise ValueError(f"Invalid IRGS header in {splat_path}")
    ver, cnt, tex_res, flags = struct.unpack_from("<IIII", raw, 4)
    has_sh3 = (ver == 2) or (ver == 3 and bool(flags & 1))
    stride_f32 = 32 if has_sh3 else 8
    xyz = np.frombuffer(raw, dtype="<f4", offset=32, count=cnt * stride_f32).reshape(cnt, stride_f32)[:, :3].copy()
    return xyz, {"version": int(ver), "count": int(cnt), "tex_res": int(tex_res), "has_sh3": has_sh3, "bytes": len(raw)}


def render_irgs_views_strict(
    bg_splat_path: Path,
    poses_cv: list[dict[str, Any]],
    render_bin: Path,
    shader_copy: Path,
    work_dir: Path,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], float, dict[str, Any]]:
    """Render arbitrary camera poses natively from an embedded IRGS v1/v2/v3 file using Metal `render_v2`."""
    xyz, info = _read_irgs_xyz(bg_splat_path)
    out_w = int(poses_cv[0]["w"])
    out_h = int(poses_cv[0]["h"])
    tmp_splat = work_dir / "strict_bg.splat"
    tmp_splat.write_bytes(bg_splat_path.read_bytes())
    zero_gtz = np.zeros((out_h, out_w), dtype="<f4").tobytes()

    for i, p in enumerate(poses_cv):
        w2c_cv = np.asarray(p["w2c_cv"], dtype=np.float64)
        w2c_gl = GL_TO_CV @ w2c_cv  # F is involutive (F^-1 == F)
        fx, fy, cx, cy = float(p["fx"]), float(p["fy"]), float(p["cx"]), float(p["cy"])
        proj = [
            [2 * fx / out_w, 0, 1 - 2 * cx / out_w, 0],
            [0, 2 * fy / out_h, 2 * cy / out_h - 1, 0],
            [0, 0, -1.001, -0.02],
            [0, 0, -1, 0],
        ]
        order = np.argsort(xyz @ w2c_gl[2, :3]).astype("<u4")
        Path(str(tmp_splat) + str(i)).write_bytes(np.array([w2c_gl.T, np.transpose(proj)], "<f4").tobytes() + order.tobytes())
        Path(str(tmp_splat) + str(i) + ".gtz").write_bytes(zero_gtz)

    t0 = time.perf_counter()
    subprocess.run(
        [str(render_bin), str(shader_copy), str(tmp_splat), str(len(poses_cv)), str(out_w), str(out_h), "", "0"],
        check=True,
    )
    metal_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(poses_cv))

    rgbs, depths, alphas = [], [], []
    for i in range(len(poses_cv)):
        bgra = np.fromfile(str(tmp_splat) + str(i) + ".bgra", dtype=np.uint8).reshape(out_h, out_w, 4)
        rgbs.append(bgra[:, :, 2::-1].copy())
        geom = np.fromfile(str(tmp_splat) + str(i) + ".geom", dtype=np.float32).reshape(out_h, out_w, 4)
        depths.append(geom[..., 0].copy())
        alphas.append(geom[..., 2].copy())
    return rgbs, depths, alphas, metal_ms, info


def render_ihyb_poses_strict(
    ihyb_path: Path,
    poses_cv: list[dict[str, Any]],
    render_bin: Path,
    shader_copy: Path,
    *,
    joint_z_mode: str = "coherent",
    joint_depth_margin_m: float = 0.020,
    use_mipmap: bool = False,
) -> dict[str, Any]:
    """STRICT `.ihyb`-ONLY render entry point. Never touches any external PLY/checkpoint/atlas directory."""
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        bg_v3 = td_p / "bg_v3.splat"
        info, charts = load_hybrid_ihyb(ihyb_path, extract_bg_splat_path=bg_v3)
        bg_rgbs, bg_deps, bg_alps, metal_ms, bg_info = render_irgs_views_strict(
            bg_v3, poses_cv, render_bin, shader_copy, td_p,
        )

    out_rgbs, out_deps, out_masks, occ_pcts = [], [], [], []
    t_mc = time.perf_counter()
    for i, p in enumerate(poses_cv):
        w, h = int(p["w"]), int(p["h"])
        intr = (float(p["fx"]), float(p["fy"]), float(p["cx"]), float(p["cy"]))
        w2c_cv = np.asarray(p["w2c_cv"], dtype=np.float64)
        rgb, z_c, hit, occ = render_multichart_view(
            charts, w2c_cv, intr, w, h,
            background_rgb=bg_rgbs[i], background_depth=bg_deps[i], background_alpha=bg_alps[i],
            joint_depth_margin_m=joint_depth_margin_m, joint_z_mode=joint_z_mode,
            use_mipmap=use_mipmap, return_occluded_mask=True,
        )
        z_mix = np.where(hit, z_c, bg_deps[i]).astype(np.float32)
        out_rgbs.append(rgb)
        out_deps.append(z_mix)
        out_masks.append(hit)
        raw_tot = int((hit | occ).sum())
        occ_pcts.append(100.0 * int(occ.sum()) / max(1, raw_tot) if raw_tot > 0 else 0.0)
    mc_ms = (time.perf_counter() - t_mc) * 1000.0 / max(1, len(poses_cv))

    return {
        "ihyb_info": info,
        "bg_info": bg_info,
        "bg_rgbs": bg_rgbs,
        "bg_deps": bg_deps,
        "bg_alps": bg_alps,
        "rgbs": out_rgbs,
        "depths": out_deps,
        "masks": out_masks,
        "occ_pcts": occ_pcts,
        "metal_bg_ms_per_frame": metal_ms,
        "mc_cpu_ms_per_frame": mc_ms,
    }


def compute_visibility_switch_rate(
    chart_masks: list[np.ndarray],
    depths: list[np.ndarray],
    alphas: list[np.ndarray],
    poses_cv: list[dict[str, Any]],
) -> float:
    """Fraction of reprojected valid pixels that flip between chart and background across consecutive frames."""
    h, w = chart_masks[0].shape[:2]
    ys, xs = np.mgrid[0:h:2, 0:w:2]
    rates = []
    for i in range(1, len(poses_cv)):
        p0, p1 = poses_cv[i - 1], poses_cv[i]
        z0 = depths[i - 1][ys, xs]
        ok0 = (alphas[i - 1][ys, xs] > 0.6) & (z0 > 0.15) & (z0 < 8.0)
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
        inb = ok0 & (z1 > 0.15) & (u1 >= 0) & (u1 < w - 1) & (v1 >= 0) & (v1 < h - 1)
        ui = np.clip(np.round(u1).astype(np.int32), 0, w - 1)
        vi = np.clip(np.round(v1).astype(np.int32), 0, h - 1)
        valid = inb & (alphas[i][vi, ui] > 0.6) & (np.abs(depths[i][vi, ui] - z1) <= np.maximum(0.03, 0.03 * z1))
        if int(valid.sum()) >= 200:
            flips = chart_masks[i][vi, ui][valid] != chart_masks[i - 1][ys, xs][valid]
            rates.append(float(np.mean(flips)))
    return float(median(rates)) if rates else 0.0


def eval_along_path_ocr(
    rgbs: list[np.ndarray],
    roi_scaled: list[int],
    rot_ccw: int,
    gt_text: str,
    ocr_bin: Path,
) -> dict[str, Any]:
    rx0, ry0, rx1, ry1 = roi_scaled
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i, arr in enumerate(rgbs):
            im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
            if rot_ccw:
                im = im.rotate(rot_ccw, expand=True)
            p = Path(td) / f"f_{i:03d}.png"
            im.save(p)
            paths.append(str(p))
        vis = run_vision_ocr_batch(paths, ocr_bin)
    ocr_pcts, hit_flags = [], []
    for p in paths:
        txt = vis[p]["text"]
        sc = score_ocr_extended(txt, gt_text, None)
        ocr_pcts.append(float(sc["legacy_ocr_pct"]))
        hit_flags.append(int(sc["exact_phrases_matched"]) >= 1)
    return {
        "frames": len(rgbs),
        "vis_ocr_med": round(float(median(ocr_pcts)), 1),
        "vis_ocr_min": round(float(min(ocr_pcts)), 1),
        "vis_ocr_max": round(float(max(ocr_pcts)), 1),
        "pct_frames_ge_60": round(100.0 * sum(1 for x in ocr_pcts if x >= 60.0) / max(1, len(ocr_pcts)), 1),
        "pct_frames_phrase_hit": round(100.0 * sum(1 for h in hit_flags if h) / max(1, len(hit_flags)), 1),
    }


def run_strict_ihyb_suite(
    out_root: Path,
    ocr_python: Path,
    *,
    atlas_modes: tuple[str, ...] = ("mc_top1", "mc_grad_graphcut"),
    n_frames: int = 30,
    roam_w: int = 960,
    roam_h: int = 720,
) -> dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    _, render_bin, shader_copy, ocr_bin = bins
    barcode_bin = STEP1_ROOT / "bin" / "vision_barcode"
    data_repo = Path("/Users/chenfeifei/Projects/iRoom-data")

    heldout_rows: list[dict[str, Any]] = []
    roam_rows: list[dict[str, Any]] = []

    for scene in ("S1_bookshelf", "S2_tea_table", "S3_sideboard"):
        sc_out = out_root / scene
        sc_out.mkdir(parents=True, exist_ok=True)
        eval_data = json.loads((data_repo / "datasets" / scene / scene / "eval_heldout" / "eval_poses.json").read_text(encoding="utf-8"))
        spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
        ref_hd = V1_ROOT / scene / "reference_1920"
        frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
        W, H = int(frames[0]["w"]), int(frames[0]["h"])
        roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
        rx0, ry0, rx1, ry1 = roi
        gt_text = str(spec.get("gt_text") or "")
        rot_ccw = int(spec.get("rotate_ccw") or 0)
        gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
        n_views = len(eval_data["views"])

        eval_poses_cv = [
            {
                "w": int(vw["w"]), "h": int(vw["h"]),
                "fx": float(vw["fx"]), "fy": float(vw["fy"]), "cx": float(vw["cx"]), "cy": float(vw["cy"]),
                "w2c_cv": np.asarray(vw["shared_aligned"]["w2c_cv"], dtype=np.float64),
            }
            for vw in eval_data["views"]
        ]

        # Pre-pack frozen .ihyb files (using cheap_3dgs SH0 + frozen P2 atlas, NO test-set selection!)
        cheap_ply = P0_ROOT / "models" / scene / "cheap_3dgs" / "model_1000.ply"
        for mode in atlas_modes:
            adir = P1P2_ROOT / scene / "atlases" / mode
            if not (adir / "charts_meta.json").is_file():
                adir = P0_ROOT / scene / "mc_atlas_disk"
            ihyb_p = sc_out / f"{scene}_cheap_{mode}.ihyb"
            if not ihyb_p.is_file():
                charts = load_multichart_atlas(adir)
                pack_hybrid_ihyb(
                    cheap_ply, charts, ihyb_p,
                    has_sh3=False, jpeg_quality=95,
                    extra_meta={"scene": scene, "atlas_mode": mode, "joint_z_mode": "coherent"},
                )

            # Now invoke STRICT .ihyb-only renderer (ZERO external files!)
            res = render_ihyb_poses_strict(
                ihyb_p, eval_poses_cv, render_bin, shader_copy,
                joint_z_mode="coherent", joint_depth_margin_m=0.020, use_mipmap=False,
            )
            info = res["ihyb_info"]
            # Dual-OCR strictly from .ihyb renders
            with tempfile.TemporaryDirectory() as td:
                paths, kmap = [], {}
                for tag, imgs in (("GT", gt_imgs), ("HYB", res["rgbs"]), ("BG", res["bg_rgbs"])):
                    for i in range(n_views):
                        im = Image.fromarray(imgs[i][ry0:ry1, rx0:rx1])
                        if rot_ccw:
                            im = im.rotate(rot_ccw, expand=True)
                        p = Path(td) / f"{tag}_{i}.png"
                        im.save(p)
                        paths.append(str(p))
                        kmap[str(p)] = (tag, i)
                vis_res = run_vision_ocr_batch(paths, ocr_bin)
                rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

            gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
            gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", i))]["text"]) for i in range(n_views)]
            qr_res = _decode_s2_qr_payloads(res["rgbs"], roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[] for _ in range(n_views)]
            gt_qr = _decode_s2_qr_payloads(gt_imgs, roi, barcode_bin, rot_ccw=rot_ccw) if scene == "S2_tea_table" else [[] for _ in range(n_views)]
            gt_qr_t = [x[0] for x in gt_qr if x]
            qr_ok = sum(1 for x in qr_res if x and (not gt_qr_t or x[0] == gt_qr_t[0]))

            psnrs, ssims, rpsnrs, bg_psnrs, bg_ssims = [], [], [], [], []
            v_sc, r_sc, v_rm, r_rm = [], [], [], []
            for i in range(n_views):
                mh = eval_rgb_metrics(res["rgbs"][i], gt_imgs[i], roi)
                mb = eval_rgb_metrics(res["bg_rgbs"][i], gt_imgs[i], roi)
                psnrs.append(mh["full_psnr"]); ssims.append(mh["full_ssim"]); rpsnrs.append(mh["roi_psnr"])
                bg_psnrs.append(mb["full_psnr"]); bg_ssims.append(mb["full_ssim"])
                sp = next(k for k, v in kmap.items() if v == ("HYB", i))
                vt, rt = vis_res[sp]["text"], rap_res[sp]["text"]
                v_sc.append(score_ocr_extended(vt, gt_text, gt_vis_n[i] or None))
                r_sc.append(score_ocr_extended(rt, gt_text, gt_rap_n[i] or None))
                v_rm.append(compute_readability_metrics(vt, gt_text))
                r_rm.append(compute_readability_metrics(rt, gt_text))

            vh_tot = v_rm[0]["total_phrases"]
            rec = {
                "scene": scene, "mode": mode, "ihyb_file": ihyb_p.name,
                "total_mib": round(info["total_mib"], 3),
                "bg_sh0_mib": round(info["bg_mib"], 3),
                "atlas_mib": round(info["atlas_mib"], 3),
                "load_ms": info["load_ms"],
                "psnr": round(float(median(psnrs)), 2),
                "ssim": round(float(median(ssims)), 4),
                "roi_psnr": round(float(median(rpsnrs)), 2),
                "bg_sh0_psnr": round(float(median(bg_psnrs)), 2),
                "bg_sh0_ssim": round(float(median(bg_ssims)), 4),
                "vis_ocr_pct": round(float(median(x["legacy_ocr_pct"] for x in v_sc)), 1),
                "vis_word_pct": round(float(median(x["exact_token_acc_pct"] for x in v_rm)), 1),
                "vis_hits": f"{int(median(x['exact_phrases'] for x in v_rm))}/{vh_tot}",
                "rap_ocr_pct": round(float(median(x["legacy_ocr_pct"] for x in r_sc)), 1),
                "rap_zh_pct": round(float(median(x["zh_char_recall_pct"] for x in r_sc)), 1),
                "rap_word_pct": round(float(median(x["exact_token_acc_pct"] for x in r_rm)), 1),
                "rap_hits": f"{int(median(x['exact_phrases'] for x in r_rm))}/{vh_tot}",
                "qr": f"{qr_ok}/{n_views}" if scene == "S2_tea_table" else "—",
                "chart_reject_pct": round(float(median(res["occ_pcts"])), 2),
                "metal_bg_ms": round(res["metal_bg_ms_per_frame"], 2),
                "sha256_prefix": info["sha256"][:12],
            }
            heldout_rows.append(rec)
            print(f"[strict-ihyb] {scene}/{mode} ({rec['total_mib']:.2f} MiB, SH0 BG {rec['bg_sh0_psnr']:.2f}dB): PSNR={rec['psnr']:.2f} Vis={rec['vis_ocr_pct']:.1f}%({rec['vis_hits']}) Rap={rec['rap_ocr_pct']:.1f}%({rec['rap_hits']}) QR={rec['qr']}", flush=True)

            # Save held-out renders for visual spot-check/archival
            rdir = sc_out / f"renders_{mode}"
            rdir.mkdir(exist_ok=True)
            for i, arr in enumerate(res["rgbs"]):
                Image.fromarray(arr).save(rdir / f"shared_aligned_{i}.png")

            # Strict `.ihyb`-only 30-frame continuous roaming + static repeat + mipmap + along-path OCR stability
            if scene in ("S1_bookshelf", "S2_tea_table"):
                shared_p = STEP1_ROOT / scene / "shared_eval_poses.json"
                ref_tr = V1_ROOT / scene / "reference_1920" / "transforms.json"
                raw_path = _build_slerp_path_from_shared(shared_p, ref_tr, n_frames=n_frames, out_w=roam_w, out_h=roam_h)
                poses_roam = [
                    {"w": roam_w, "h": roam_h, "fx": p["fx"], "fy": p["fy"], "cx": p["cx"], "cy": p["cy"], "w2c_cv": p["w2c_cv"]}
                    for p in raw_path
                ]
                sx, sy = roam_w / float(W), roam_h / float(H)
                roi_s = [int(round(rx0 * sx)), int(round(ry0 * sy)), int(round(rx1 * sx)), int(round(ry1 * sy))]

                # Static repeat test (frame 0 rendered twice strictly from .ihyb)
                rep = render_ihyb_poses_strict(ihyb_p, [poses_roam[0], poses_roam[0]], render_bin, shader_copy, joint_z_mode="coherent", use_mipmap=False)
                static_mae = float(np.mean(np.abs(rep["rgbs"][0].astype(np.float32) - rep["rgbs"][1].astype(np.float32))))

                for use_mip in (False, True):
                    rr = render_ihyb_poses_strict(ihyb_p, poses_roam, render_bin, shader_copy, joint_z_mode="coherent", use_mipmap=use_mip)
                    empty_mk = [np.zeros((roam_h, roam_w), dtype=bool) for _ in range(n_frames)]
                    fl_bg = measure_hybrid_temporal_flicker(rr["bg_rgbs"], rr["bg_deps"], rr["bg_alps"], empty_mk, poses_roam)
                    fl_hyb = measure_hybrid_temporal_flicker(rr["rgbs"], rr["depths"], rr["bg_alps"], rr["masks"], poses_roam)
                    sw_rate = compute_visibility_switch_rate(rr["masks"], rr["depths"], rr["bg_alps"], poses_roam)
                    path_ocr = eval_along_path_ocr(rr["rgbs"], roi_s, rot_ccw, gt_text, ocr_bin)
                    roam_rows.append({
                        "scene": scene, "mode": mode, "mipmap": use_mip,
                        "static_repeat_mae": round(static_mae, 5),
                        "bg_sh0_flicker_mae": fl_bg["global_mae_med"],
                        "hyb_flicker_mae": fl_hyb["global_mae_med"],
                        "hyb_int_mae": fl_hyb["chart_int_mae_med"],
                        "hyb_brd_mae": fl_hyb["chart_brd_mae_med"],
                        "vis_switch_pct": round(100.0 * sw_rate, 3),
                        "path_vis_ocr_med": path_ocr["vis_ocr_med"],
                        "path_vis_ocr_min": path_ocr["vis_ocr_min"],
                        "path_vis_ocr_max": path_ocr["vis_ocr_max"],
                        "pct_frames_ge_60": path_ocr["pct_frames_ge_60"],
                        "pct_frames_phrase_hit": path_ocr["pct_frames_phrase_hit"],
                        "metal_bg_ms": round(rr["metal_bg_ms_per_frame"], 2),
                        "mc_cpu_ms": round(rr["mc_cpu_ms_per_frame"], 2),
                    })
                    print(
                        f"[strict-roam] {scene}/{mode} mip={use_mip}: repeat={static_mae:.5f} "
                        f"BG_fl={fl_bg['global_mae_med']} Hyb_fl={fl_hyb['global_mae_med']} (int={fl_hyb['chart_int_mae_med']}) "
                        f"sw={100*sw_rate:.2f}% | PathOCR={path_ocr['vis_ocr_med']:.1f}% (>=60%: {path_ocr['pct_frames_ge_60']:.0f}%, hit: {path_ocr['pct_frames_phrase_hit']:.0f}%)",
                        flush=True,
                    )

    # Save CSV / JSON / MD
    with (out_root / "ihyb_strict_heldout.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(heldout_rows[0].keys()))
        w.writeheader(); w.writerows(heldout_rows)
    with (out_root / "ihyb_strict_roaming.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(roam_rows[0].keys()))
        w.writeheader(); w.writerows(roam_rows)
    (out_root / "ihyb_strict_summary.json").write_text(json.dumps({"heldout": heldout_rows, "roaming": roam_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# 严格 `.ihyb`-Only 端到端闭环评测与 30 帧漫游稳定性报告（SH0 32B 原生 Metal 直渲）",
        "",
        "> 渲染入口仅接受 `scene.ihyb` 与相机位姿，**严禁读取原始 PLY、检查点、独立图集或预渲染背景**；图集拒绝占比（`Rej%`）为背景深度拒绝图集像素比例，不等同于真值遮挡误差。",
        "",
        "## 1. 留出视角全链路 `.ihyb` 闭环指标",
        "",
        "|场景|模式|总MiB|SH0 BG MiB|图集MiB|冷加载ms|PSNR|SSIM|SH0 BG PSNR|VisOCR%(Hit)|VisW%|RapOCR%(Hit)|RapZh%|RapW%|QR|Rej%|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---:|---:|---|---:|",
    ]
    for r in heldout_rows:
        md.append(
            f"|`{r['scene']}`|`{r['mode']}`|**{r['total_mib']:.2f}**|{r['bg_sh0_mib']:.2f}|{r['atlas_mib']:.2f}|{r['load_ms']:.1f}|"
            f"{r['psnr']:.2f}|{r['ssim']:.4f}|{r['bg_sh0_psnr']:.2f}|"
            f"**{r['vis_ocr_pct']:.1f}% ({r['vis_hits']})**|{r['vis_word_pct']:.1f}%|"
            f"**{r['rap_ocr_pct']:.1f}% ({r['rap_hits']})**|{r['rap_zh_pct']:.1f}%|{r['rap_word_pct']:.1f}%|"
            f"{r['qr']}|{r['chart_reject_pct']:.2f}%|"
        )
    md += [
        "",
        "## 2. 30 帧连续漫游（SH0 32B 原生直渲）：静态重复、Mipmap 与沿路径逐帧 OCR 稳定性",
        "",
        "|场景|模式|Mipmap|静态重复MAE|BG闪烁MAE|Hyb闪烁MAE|内/边MAE|可见切换%|路径OCR中位[最小–最大]|≥60%帧占比|短语命中帧占比|BG/CPU ms/f|",
        "|---|---|---|---:|---:|---:|---|---:|---|---:|---:|---|",
    ]
    for r in roam_rows:
        md.append(
            f"|`{r['scene']}`|`{r['mode']}`|{'✅' if r['mipmap'] else '—'}|{r['static_repeat_mae']:.5f}|"
            f"{r['bg_sh0_flicker_mae']}|{r['hyb_flicker_mae']}|{r['hyb_int_mae']}/{r['hyb_brd_mae']}|"
            f"{r['vis_switch_pct']:.2f}%|{r['path_vis_ocr_med']:.1f}% [{r['path_vis_ocr_min']:.0f}–{r['path_vis_ocr_max']:.0f}]|"
            f"{r['pct_frames_ge_60']:.0f}%|{r['pct_frames_phrase_hit']:.0f}%|{r['metal_bg_ms']}/{r['mc_cpu_ms']}|"
        )
    (out_root / "IHBY_STRICT_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_root / "IHYB_STRICT_REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    # Remove typo filename
    (out_root / "IHBY_STRICT_REPORT.md").unlink(missing_ok=True)
    print("\n".join(md), flush=True)
    return {"heldout": heldout_rows, "roaming": roam_rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/stage_ab_20261230/ihyb_strict")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    ap.add_argument("--frames", type=int, default=30)
    args = ap.parse_args(argv)
    run_strict_ihyb_suite(args.out_root.resolve(), args.ocr_python.absolute(), n_frames=args.frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
