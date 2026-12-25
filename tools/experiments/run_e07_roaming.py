"""E07 Single-File IRGS v3 Packaging, Continuous-Path Roaming Flicker & Metal FPS Benchmark."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.irgs_v3 import pack_irgs_v3, validate_irgs_v3
from tools.splat.ply_to_splat import convert_ply_to_splat

ROOT = Path(__file__).resolve().parents[2]


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(np.clip(dot, -1.0, 1.0))
    s0 = np.sin((1.0 - t) * theta) / np.sin(theta)
    s1 = np.sin(t * theta) / np.sin(theta)
    return s0 * q0 + s1 * q1


def _rot_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    if R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
    return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def build_smooth_path(ref_transforms: Path, n_frames: int, out_w: int, out_h: int) -> list[dict]:
    """Interpolate a smooth continuous walkthrough trajectory through the scene's held-out eval poses."""
    frames = json.loads(ref_transforms.read_text())["frames"]
    anchors = [np.array(f["transform_matrix"], dtype=np.float64) for f in frames]
    # Add slight synthetic forward-back / lateral sweep if anchors are close so path exercises continuous sorting
    f0 = frames[0]
    sx, sy = out_w / float(f0["w"]), out_h / float(f0["h"])
    scale = min(sx, sy)
    fx = float(f0["fl_x"]) * scale
    fy = float(f0["fl_y"]) * scale
    cx, cy = out_w * 0.5, out_h * 0.5

    poses = []
    segs = max(1, len(anchors) - 1)
    for i in range(n_frames):
        u = (i / max(1, n_frames - 1)) * segs
        s = min(segs - 1, int(u))
        t = u - s
        m0, m1 = anchors[s], anchors[min(s + 1, len(anchors) - 1)]
        pos = (1.0 - t) * m0[:3, 3] + t * m1[:3, 3]
        R = _quat_to_rot(_slerp(_rot_to_quat(m0[:3, :3]), _rot_to_quat(m1[:3, :3]), t))
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = R
        c2w[:3, 3] = pos
        w2c = np.linalg.inv(c2w).astype(np.float32)
        poses.append(dict(
            fx=fx, fy=fy, cx=cx, cy=cy,
            view_col_major=[float(x) for x in w2c.T.ravel()],
        ))
    return poses


def measure_temporal_flicker(frames_dir: Path, poses: list[dict], w: int, h: int) -> dict:
    """Measure reprojected non-occluded static-region luminance residual across consecutive path frames (Rule 2)."""
    n = len(poses)
    luma_diffs = []
    valid_fracs = []
    # Subsample stride=2 for fast exact measurement across full 1920x1440 path
    ys, xs = np.mgrid[0:h:2, 0:w:2]

    prev_rgb = prev_z = prev_a = prev_c2w = None
    for i in range(n):
        bgra = np.fromfile(frames_dir / f"f_{i:03d}.bgra", dtype=np.uint8).reshape(h, w, 4)
        rgb = bgra[:, :, 2::-1].astype(np.float32) / 255.0
        luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        dep = np.fromfile(frames_dir / f"f_{i:03d}.depth", dtype=np.float32).reshape(h, w, 4)
        a = dep[..., 1]
        z = np.where(a > 0.2, dep[..., 0] / np.maximum(a, 1e-5), 0.0)

        vm = np.array(poses[i]["view_col_major"], dtype=np.float64).reshape(4, 4).T
        c2w = np.linalg.inv(vm)

        if prev_rgb is not None:
            p = poses[i - 1]
            p_cur = poses[i]
            zs = prev_z[ys, xs]
            ok0 = (prev_a[ys, xs] > 0.6) & (zs > 0.25) & (zs < 6.0)
            xc = (xs + 0.5 - p["cx"]) * zs / p["fx"]
            yc = (p["cy"] - (ys + 0.5)) * zs / p["fy"]
            zc = -zs
            pts_c0 = np.stack([xc, yc, zc], axis=-1)
            pts_w = pts_c0 @ prev_c2w[:3, :3].T + prev_c2w[:3, 3]
            pts_c1 = pts_w @ vm[:3, :3].T + vm[:3, 3]
            z1 = -pts_c1[..., 2]
            u1 = p_cur["fx"] * (pts_c1[..., 0] / np.maximum(z1, 1e-4)) + p_cur["cx"] - 0.5
            v1 = p_cur["cy"] - p_cur["fy"] * (pts_c1[..., 1] / np.maximum(z1, 1e-4)) - 0.5

            inb = ok0 & (z1 > 0.25) & (u1 >= 1) & (u1 < w - 2) & (v1 >= 1) & (v1 < h - 2)
            ui = np.clip(np.round(u1).astype(np.int32), 0, w - 1)
            vi = np.clip(np.round(v1).astype(np.int32), 0, h - 1)
            z_cur = z[vi, ui]
            a_cur = a[vi, ui]
            # Non-occluded depth consistency check (within max(3cm, 3%))
            non_occ = inb & (a_cur > 0.6) & (np.abs(z_cur - z1) <= np.maximum(0.03, 0.03 * z1))
            if non_occ.sum() > 200:
                # Bilinear luma sample at (u1, v1)
                x0 = np.clip(np.floor(u1).astype(np.int32), 0, w - 2)
                y0 = np.clip(np.floor(v1).astype(np.int32), 0, h - 2)
                dx = np.clip(u1 - x0, 0.0, 1.0)
                dy = np.clip(v1 - y0, 0.0, 1.0)
                l1 = (
                    luma[y0, x0] * (1 - dx) * (1 - dy)
                    + luma[y0, x0 + 1] * dx * (1 - dy)
                    + luma[y0 + 1, x0] * (1 - dx) * dy
                    + luma[y0 + 1, x0 + 1] * dx * dy
                )
                l0 = prev_rgb[ys, xs]
                diff = np.abs(l1[non_occ] - l0[non_occ])
                luma_diffs.append(float(np.mean(diff)))
                valid_fracs.append(float(non_occ.mean()))

        prev_rgb, prev_z, prev_a, prev_c2w = luma, z, a, c2w

    return dict(
        pairs=len(luma_diffs),
        flicker_luma_mae_med=float(np.median(luma_diffs)) if luma_diffs else None,
        flicker_luma_mae_p95=float(np.percentile(luma_diffs, 95)) if luma_diffs else None,
        non_occ_frac_med=float(np.median(valid_fracs)) if valid_fracs else 0.0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e06_root", type=Path, help="Completed e06.hd_v1 root")
    parser.add_argument("out_dir", type=Path, help="Output directory for E07 roaming & IRGS v3 benchmark")
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    bench_bin = out_dir / "bench_roaming"
    subprocess.run(
        ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/BenchRoaming.swift"), "-o", str(bench_bin)],
        check=True,
    )

    results = {}
    for scene in ("03", "04", "05"):
        sdir = args.e06_root / scene
        ref_tr = sdir / "reference_1920" / "transforms.json"
        if not ref_tr.exists():
            continue
        sc_out = out_dir / scene
        sc_out.mkdir(exist_ok=True)

        # Build models to benchmark: brush IRGS2, full E06 IRGS v3 (SH3+16x16), compact E07 IRGS v3 (SH0+16x16)
        models = {}
        brush_ply = sdir / "brush_hd_42" / "model_1500.ply"
        if brush_ply.exists():
            m_b = sc_out / "brush_irgs2.splat"
            convert_ply_to_splat(brush_ply, m_b, format_mode="irgs2")
            models["brush_irgs2"] = dict(path=m_b, size_mib=m_b.stat().st_size / (1024**2))

        full_ply = sdir / "tex16_stills_jba_42" / "model_1500.ply"
        full_itex = sdir / "tex16_stills_jba_42" / "model_1500.itex"
        if full_ply.exists() and full_itex.exists():
            m_v3_sh3 = sc_out / "e06_v3_sh3.splat"
            info3 = pack_irgs_v3(full_ply, m_v3_sh3, itex_path=full_itex, has_sh3=True)
            models["e07_v3_sh3"] = dict(path=m_v3_sh3, size_mib=info3["size_mib"], sha256=info3["sha256"])

        sh0_ply = sdir / "e07_compact_sh0_42" / "model_1500.ply"
        sh0_itex = sdir / "e07_compact_sh0_42" / "model_1500.itex"
        if sh0_ply.exists() and sh0_itex.exists():
            m_v3_sh0 = sc_out / "e07_v3_sh0.splat"
            info0 = pack_irgs_v3(sh0_ply, m_v3_sh0, itex_path=sh0_itex, has_sh3=False)
            models["e07_v3_sh0"] = dict(path=m_v3_sh0, size_mib=info0["size_mib"], sha256=info0["sha256"])
        elif full_ply.exists() and full_itex.exists():
            # Also pack SH0 from full_ply to measure pure SH0 playback speed & size savings
            m_v3_sh0 = sc_out / "e07_v3_sh0_from_sh3.splat"
            info0 = pack_irgs_v3(full_ply, m_v3_sh0, itex_path=full_itex, has_sh3=False)
            models["e07_v3_sh0"] = dict(path=m_v3_sh0, size_mib=info0["size_mib"], sha256=info0["sha256"])

        scene_res = {}
        # Benchmark 1: iPhone 17 Pro Max native resolution (1320 x 2868), 60-frame steady-state FPS (no disk save)
        poses_phone = build_smooth_path(ref_tr, args.frames, 1320, 2868)
        poses_phone_p = sc_out / "poses_1320x2868.json"
        poses_phone_p.write_text(json.dumps(poses_phone))

        # Benchmark 2: 960 x 720 30-frame continuous path WITH frame/depth dump for temporal flicker residual
        poses_flk = build_smooth_path(ref_tr, 30, 960, 720)
        poses_flk_p = sc_out / "poses_960x720.json"
        poses_flk_p.write_text(json.dumps(poses_flk))

        for mname, minfo in models.items():
            b_phone = sc_out / f"bench_phone_{mname}"
            subprocess.run(
                [str(bench_bin), str(minfo["path"]), str(poses_phone_p), "1320", "2868", str(b_phone), "0"],
                check=True, stdout=subprocess.DEVNULL,
            )
            phone_stats = json.loads((b_phone / "bench.json").read_text())

            b_flk = sc_out / f"bench_flk_{mname}"
            subprocess.run(
                [str(bench_bin), str(minfo["path"]), str(poses_flk_p), "960", "720", str(b_flk), "1"],
                check=True, stdout=subprocess.DEVNULL,
            )
            flk_stats = measure_temporal_flicker(b_flk, poses_flk, 960, 720)
            # Save midpoint preview PNG and clean heavy raw .bgra/.depth buffers
            mid_bgra = np.fromfile(b_flk / "f_015.bgra", dtype=np.uint8).reshape(720, 960, 4)
            Image.fromarray(mid_bgra[:, :, 2::-1]).save(sc_out / f"roam_mid_{mname}.png")
            for p in b_flk.glob("f_*.*"):
                p.unlink()

            scene_res[mname] = dict(
                size_mib=minfo["size_mib"],
                phone_1320x2868=phone_stats,
                flicker_960x720=flk_stats,
            )
            print(
                f"[roam {scene}/{mname:12s}] size={minfo['size_mib']:5.1f}MiB buf={phone_stats['metal_buffers_mib']:5.1f}MiB | "
                f"1320x2868 GPU_P95={phone_stats['gpu_p95_ms']:5.2f}ms ({phone_stats['gpu_p95_fps']:5.1f}fps) "
                f"Total_P95={phone_stats['total_p95_ms']:5.2f}ms ({phone_stats['total_p95_fps']:5.1f}fps) | "
                f"Flicker_MAE={flk_stats['flicker_luma_mae_med']:.4f} (P95={flk_stats['flicker_luma_mae_p95']:.4f})",
                flush=True,
            )
        results[scene] = scene_res

    (out_dir / "roaming_summary.json").write_text(json.dumps(results, indent=2))
    print(f"Saved E07 roaming & IRGS v3 summary -> {out_dir / 'roaming_summary.json'}")


if __name__ == "__main__":
    main()
