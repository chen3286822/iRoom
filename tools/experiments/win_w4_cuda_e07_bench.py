"""W4 Part 2: Parameterized CUDA E07 `< 8 GiB` baseline runner for S1/S2/S3.

Mirrors `p1_iroom_cuda_s1.py` cleanly for any canonical `iRoom-data/datasets/<scene>` scene,
supports `--stage2-stills-only 0|1` (aligned with Mac `MetalV2Trainer.swift`), verifies
`stage2_rgbd_steps == 0` when `--stage2-stills-only 1`, packs single-file `IRGS v3 SH3`,
and reloads exported `.ply` + quantized `int8` `.itex` to render all 6 held-out 1920x1440 PNGs.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.experiments.depth_priors import (
    depth_discontinuity_mask,
    depth_to_normals,
    load_depth_buffer,
    scale_intrinsics,
    sobel_magnitude,
    upsample_nearest_grid,
)
from tools.experiments.irgs_v3 import pack_irgs_v3
from tools.experiments.s1_competitors_win import _median_metrics, eval_rgb_metrics

VRAM_LIMIT_MIB = 8192.0


def _open_scan_zip(scan_path: Path) -> zipfile.ZipFile:
    data = scan_path.read_bytes()
    if data[:8] not in (b"IRSCAN02", b"IRSCAN\x02\n"):
        raise ValueError(f"Unsupported scan magic: {data[:8]!r}")
    zip_len = struct.unpack_from("<Q", data, 8)[0]
    zip_bytes = data[48 : 48 + zip_len]
    if hashlib.sha256(zip_bytes).digest() != data[16:48]:
        raise ValueError("Scan inner ZIP SHA-256 mismatch")
    return zipfile.ZipFile(io.BytesIO(zip_bytes))


def _image_edge_weight(rgb_f32: np.ndarray) -> np.ndarray:
    gray = 0.299 * rgb_f32[..., 0] + 0.587 * rgb_f32[..., 1] + 0.114 * rgb_f32[..., 2]
    p = np.pad(gray, 1, mode="edge")
    gx = np.abs(p[1:-1, 2:] - p[1:-1, :-2])
    gy = np.abs(p[2:, 1:-1] - p[:-2, 1:-1])
    return np.clip(np.exp(-4.0 * np.hypot(gx, gy)), 0.1, 1.0).astype(np.float32)


def _select_high_detail_still_crops(still_rgb: np.ndarray, crop_w: int = 960, crop_h: int = 720, max_crops: int = 4):
    H, W = still_rgb.shape[:2]
    small = np.asarray(Image.fromarray(still_rgb).resize((W // 4, H // 4), Image.Resampling.BILINEAR))
    mag, _, _ = sobel_magnitude(small)
    cw, ch = crop_w // 4, crop_h // 4
    sx, sy = cw // 2, ch // 2
    candidates = []
    for y0 in range(0, mag.shape[0] - ch + 1, sy):
        for x0 in range(0, mag.shape[1] - cw + 1, sx):
            candidates.append((float(np.mean(mag[y0 : y0 + ch, x0 : x0 + cw] ** 2)), x0 * 4, y0 * 4))
    candidates.sort(key=lambda t: -t[0])
    chosen = []
    for energy, x0, y0 in candidates:
        if len(chosen) >= max_crops:
            break
        overlap = any(
            (max(0, min(x0 + crop_w, cx0 + crop_w) - max(x0, cx0)) * max(0, min(y0 + crop_h, cy0 + crop_h) - max(y0, cy0)))
            / float(crop_w * crop_h)
            > 0.25
            for _, cx0, cy0 in chosen
        )
        if not overlap:
            chosen.append((energy, x0, y0))
    return [(x0, y0, crop_w, crop_h) for _, x0, y0 in chosen]


def _read_colmap_cameras_bin(path: Path) -> dict[int, dict[str, Any]]:
    cams: dict[int, dict[str, Any]] = {}
    model_params = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
            np_ = model_params[mid]
            params = struct.unpack(f"<{np_}d", f.read(8 * np_))
            cams[cid] = {"model": mid, "w": int(w), "h": int(h), "params": list(params)}
    return cams


def _qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _read_colmap_images_bin(path: Path) -> dict[str, dict[str, Any]]:
    imgs: dict[str, dict[str, Any]] = {}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<4d", f.read(32))
            tvec = struct.unpack("<3d", f.read(24))
            cid = struct.unpack("<i", f.read(4))[0]
            name_b = bytearray()
            while (ch := f.read(1)) != b"\x00":
                name_b.extend(ch)
            name = name_b.decode("utf-8")
            n_pts2d = struct.unpack("<Q", f.read(8))[0]
            f.seek(n_pts2d * 24, 1)
            w2c_cv = np.eye(4, dtype=np.float64)
            w2c_cv[:3, :3] = _qvec_to_rotmat(qvec)
            w2c_cv[:3, 3] = tvec
            w2c_gl = np.diag([1.0, -1.0, -1.0, 1.0]) @ w2c_cv
            imgs[name] = {"id": iid, "camera_id": cid, "w2c_cv": w2c_cv, "w2c_gl": w2c_gl}
    return imgs


def prepare_dataset(scan_path: Path, colmap_dir: Path, eval_dir: Path, ds_dir: Path) -> None:
    if (ds_dir / "views.json").is_file() and (ds_dir / "points3d.ply").is_file():
        print(f"[prep] Reusing existing dataset: {ds_dir}", flush=True)
        return
    ds_dir.mkdir(parents=True, exist_ok=True)
    split = json.loads((eval_dir / "split.json").read_text(encoding="utf-8"))
    scan_sha = hashlib.sha256(scan_path.read_bytes()).hexdigest()
    assert scan_sha == split["scan_sha256"], f"Scan SHA mismatch: {scan_sha} != {split['scan_sha256']}"

    cams = _read_colmap_cameras_bin(colmap_dir / "sparse/0/cameras.bin")
    imgs = _read_colmap_images_bin(colmap_dir / "sparse/0/images.bin")

    src_ply = colmap_dir / "sparse/0/points3D.ply"
    raw = src_ply.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr_txt = raw[:hdr_end].decode("ascii")
    if "property float nx" in hdr_txt:
        n_pts = [int(ln.split()[2]) for ln in hdr_txt.splitlines() if ln.startswith("element vertex")][0]
        dt_in = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr_in = np.frombuffer(raw, dtype=dt_in, offset=hdr_end, count=n_pts)
        dt_out = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr_out = np.empty(n_pts, dtype=dt_out)
        for fn in ("x", "y", "z", "r", "g", "b"):
            arr_out[fn] = arr_in[fn]
        out_hdr = (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {n_pts}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode("ascii")
        (ds_dir / "points3d.ply").write_bytes(out_hdr + arr_out.tobytes())
    else:
        shutil.copy2(src_ply, ds_dir / "points3d.ply")

    (ds_dir / "zero_z.bin").write_bytes(np.zeros((720, 960), dtype="<f4").tobytes())
    (ds_dir / "zero_m.bin").write_bytes(np.zeros((720, 960), dtype=np.uint8).tobytes())
    (ds_dir / "zero_n.bin").write_bytes(np.zeros((720, 960, 4), dtype="<f4").tobytes())

    views_meta: list[dict[str, Any]] = []
    eval_set = set(split["evaluation"]) | set(split["excluded"])

    with _open_scan_zip(scan_path) as zf:
        cap = json.loads(zf.read("capture.json"))
        rows = cap["frames"]

        n_rgbd = 0
        n_skipped = 0
        for k, ti in enumerate(split["train"]):
            assert ti not in eval_set, f"Leak detected at frame {ti}"
            name = f"train_rgbd_{k:03d}.jpg"
            if name not in imgs:
                n_skipped += 1
                continue
            im_info = imgs[name]
            cam = cams[im_info["camera_id"]]
            row = rows[ti]
            stem = row["photo"]
            z_low, c_low = load_depth_buffer(zf.read(f"depth/{stem}.bin"), row["depthWidth"], row["depthHeight"])
            dw, dh = row["depthWidth"], row["depthHeight"]
            fx_d, fy_d, cx_d, cy_d = scale_intrinsics(row["intrinsics"], row["width"], row["height"], dw, dh)
            valid_c2, _, _, safe_c2 = depth_discontinuity_mask(z_low, c_low, min_conf=2, dilate=1)
            n_low, planar_low = depth_to_normals(z_low, valid_c2, safe_c2, fx_d, fy_d, cx_d, cy_d)

            with Image.open(io.BytesIO(zf.read(f"images/{stem}.jpg"))) as im:
                im_rgb = im.convert("RGB")
                rw, rh = im_rgb.size
                rgb_f32 = np.asarray(im_rgb, dtype=np.float32) / 255.0
            edge_w = _image_edge_weight(rgb_f32)
            rgb_edge = np.concatenate([rgb_f32, edge_w[..., None]], axis=-1).astype("<f4")
            z_hi = upsample_nearest_grid(np.where(np.isfinite(z_low), z_low, 0.0).astype("<f4"), rh, rw)
            m_hi = upsample_nearest_grid(safe_c2, rh, rw).astype(np.uint8)
            n_hi = upsample_nearest_grid(n_low, rh, rw)
            pl_hi = upsample_nearest_grid(planar_low, rh, rw).astype(np.float32)
            norm_plan = np.concatenate([n_hi, pl_hi[..., None]], axis=-1).astype("<f4")

            re_name, z_name, m_name, n_name = f"re1920_{k:03d}.bin", f"z1920_{k:03d}.bin", f"m1920_{k:03d}.bin", f"n1920_{k:03d}.bin"
            (ds_dir / re_name).write_bytes(rgb_edge.tobytes())
            (ds_dir / z_name).write_bytes(z_hi.tobytes())
            (ds_dir / m_name).write_bytes(m_hi.tobytes())
            (ds_dir / n_name).write_bytes(norm_plan.tobytes())

            p = cam["params"]
            fx_c, fy_c, cx_c, cy_c = (p[0], p[1], p[2], p[3]) if len(p) >= 4 else (p[0], p[0], p[1], p[2])
            views_meta.append({
                "w": rw, "h": rh, "fx": float(fx_c), "fy": float(fy_c), "cx": float(cx_c), "cy": float(cy_c),
                "rgb_edge_file": re_name, "depth_file": z_name, "mask_file": m_name, "normal_file": n_name,
                "is_still": False, "view_col_major": [float(x) for x in im_info["w2c_gl"].astype(np.float32).T.ravel()],
            })
            n_rgbd += 1

        n_stills = 0
        n_crops = 0
        for name in sorted(imgs):
            m_st = re.match(r"^train_still_(\d+)\.jpg$", name)
            if not m_st:
                continue
            ti = int(m_st.group(1))
            assert ti not in eval_set, f"Still leak detected at frame {ti}"
            row = rows[ti]
            stem = row["photo"]
            im_info = imgs[name]
            cam = cams[im_info["camera_id"]]
            with Image.open(io.BytesIO(zf.read(f"stills/{stem}.jpg"))) as sim:
                st_rgb = np.asarray(sim.convert("RGB"))
            crops = _select_high_detail_still_crops(st_rgb, crop_w=960, crop_h=720, max_crops=4)
            p = cam["params"]
            fx_s, fy_s, cx_s, cy_s = (p[0], p[1], p[2], p[3]) if len(p) >= 4 else (p[0], p[0], p[1], p[2])
            w2c_gl_col = [float(x) for x in im_info["w2c_gl"].astype(np.float32).T.ravel()]
            for ci, (x0, y0, cw, ch) in enumerate(crops):
                crop_rgb = st_rgb[y0 : y0 + ch, x0 : x0 + cw].astype(np.float32) / 255.0
                edge_w = _image_edge_weight(crop_rgb)
                re_name = f"still_{ti:04d}_c{ci}.bin"
                (ds_dir / re_name).write_bytes(np.concatenate([crop_rgb, edge_w[..., None]], axis=-1).astype("<f4").tobytes())
                views_meta.append({
                    "w": cw, "h": ch, "fx": float(fx_s), "fy": float(fy_s),
                    "cx": float(cx_s - x0), "cy": float(cy_s - y0),
                    "rgb_edge_file": re_name, "depth_file": "zero_z.bin",
                    "mask_file": "zero_m.bin", "normal_file": "zero_n.bin",
                    "is_still": True, "view_col_major": w2c_gl_col,
                })
                n_crops += 1
            n_stills += 1

    (ds_dir / "views.json").write_text(json.dumps(views_meta, indent=2), encoding="utf-8")
    print(f"[prep OK] {ds_dir}: {n_rgbd} RGB-D (skipped {n_skipped} unreg) + {n_stills} stills ({n_crops} crops) = {len(views_meta)} views", flush=True)


def _load_exported_and_render(torch, ply_path: Path, itex_path: Path, eval_dir: Path, out_dir: Path, tag: str) -> dict[str, Any]:
    from tools.experiments.cuda_e07_backend import CameraUniforms, CudaSurfelTrainer

    raw = ply_path.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    hdr_txt = raw[:hdr_end].decode("ascii")
    n = [int(ln.split()[2]) for ln in hdr_txt.splitlines() if ln.startswith("element vertex")][0]
    body = np.frombuffer(raw, dtype="<f4", offset=hdr_end, count=n * 59).reshape(n, 59)

    t_raw = itex_path.read_bytes()
    magic, ver, tn, tex_res = struct.unpack_from("<4sIII", t_raw, 0)
    assert magic == b"IRGT" and ver == 1 and tn == n, f"Bad IRGT header: {magic} v{ver} n={tn}!={n}"
    q_tex = np.frombuffer(t_raw, dtype=np.int8, offset=16, count=n * tex_res * tex_res * 3).reshape(n, tex_res, tex_res, 3)
    tex_f32 = q_tex.astype(np.float32) * (0.75 / 127.0)

    sh_k = np.zeros((n, 16, 3), dtype=np.float32)
    sh_k[:, 0, :] = body[:, 3:6]
    sh_k[:, 1:, :] = np.transpose(body[:, 6:51].reshape(n, 3, 15), (0, 2, 1))

    trainer = CudaSurfelTrainer(torch, "cuda")
    trainer.allocate_splats(n, tex_res=tex_res)
    trainer.num_splats = n
    trainer.pos[:n].copy_(torch.from_numpy(body[:, 0:3].copy()))
    trainer.sh[:n].copy_(torch.from_numpy(sh_k.reshape(n, 48).copy()))
    trainer.opac[:n].copy_(torch.from_numpy(body[:, 51].copy()))
    trainer.scale[:n].copy_(torch.from_numpy(body[:, 52:55].copy()))
    trainer.rot[:n].copy_(torch.from_numpy(body[:, 55:59].copy()))
    trainer.tex[:n].copy_(torch.from_numpy(tex_f32.copy()))

    eval_meta = json.loads((eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    gt_dir = eval_dir / "gt_views"
    dummy_cache: dict[tuple[int, int], dict[str, Any]] = {}
    scores: dict[str, Any] = {}

    with torch.no_grad():
        for pose_tag in ("shared_aligned", "raw_arkit"):
            rows = []
            for v in eval_meta["views"]:
                idx = int(v["index"])
                W, H = int(v["w"]), int(v["h"])
                if (W, H) not in dummy_cache:
                    dummy_cache[(W, H)] = {
                        "re_t": torch.zeros((W * H, 4), dtype=torch.float32, device=trainer.device),
                        "d_t": torch.zeros((W * H,), dtype=torch.float32, device=trainer.device),
                        "m_t": torch.zeros((W * H,), dtype=torch.uint8, device=trainer.device),
                        "n_t": torch.zeros((W * H, 4), dtype=torch.float32, device=trainer.device),
                    }
                w2c_gl = np.linalg.inv(np.array(v[pose_tag]["c2w_gl"], dtype=np.float64)).astype(np.float32)
                view_c = (ctypes.c_float * 16)(*[float(x) for x in w2c_gl.T.ravel()])
                u = CameraUniforms(
                    view=view_c,
                    fx=float(v["fx"]), fy=float(v["fy"]), cx=float(v["cx"]), cy=float(v["cy"]),
                    width=W, height=H, tilesX=(W + 15) // 16, tilesY=(H + 15) // 16,
                    numSplats=n, shDegree=3,
                    depthLambda=0.0, freeLambda=0.0, normalLambda=0.0, surfNormalLambda=0.0,
                    ssimWeight=0.0, scaleFlatLambda=0.0, scaleMaxLambda=0.0, scaleMaxThresh=0.065,
                    useEdgeWeight=0, normalEdgeMin=0.0, texRes=tex_res, texWeight=1.0,
                    tightLambda=0.0, padTight=0.0,
                )
                trainer.forward_and_backward(dummy_cache[(W, H)], u, run_backward=False, compute_scalar_loss=False)
                torch.cuda.synchronize(trainer.device)
                rgb = trainer.out_color_alpha[: W * H, :3].clamp(0.0, 1.0).cpu().numpy().reshape(H, W, 3)
                pr_u8 = (rgb * 255.0).round().astype(np.uint8)
                Image.fromarray(pr_u8).save(out_dir / f"{pose_tag}_{idx}.png")
                with Image.open(gt_dir / v["image"]) as gim:
                    gt_u8 = np.asarray(gim.convert("RGB"))
                m = eval_rgb_metrics(pr_u8, gt_u8, roi)
                m["view"] = idx
                m["frame"] = int(v["frame"])
                rows.append(m)
            scores[pose_tag] = {"views": rows, "median": _median_metrics(rows)}
            med = scores[pose_tag]["median"]
            print(
                f"  [{tag} {pose_tag:14s}] PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} "
                f"| rPSNR={med['roi_psnr']:.3f} EW={med['edge_w']:.2f} sharp={med['sharp']:.3f}",
                flush=True,
            )
    (out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["prep", "train"])
    ap.add_argument("--scene", required=True)
    ap.add_argument("--scan-path", type=Path, required=True)
    ap.add_argument("--colmap-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--ds-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--stage2-stills-only", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.mode == "prep":
        prepare_dataset(args.scan_path, args.colmap_dir, args.eval_dir, args.ds_dir)
        return 0

    _nvrtc_so = Path("/opt/tg/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12")
    if _nvrtc_so.is_file():
        _orig_cdll = ctypes.CDLL
        def _patched_cdll(name, *a, **kw):
            return _orig_cdll(str(_nvrtc_so), *a, **kw) if name == "libnvrtc.so" else _orig_cdll(name, *a, **kw)
        ctypes.CDLL = _patched_cdll  # type: ignore[misc]

    import torch
    from tools.experiments.cuda_e07_backend import TrainConfig, run_cuda_train

    assert args.out_dir is not None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = TrainConfig(
        steps=args.steps,
        seed=args.seed,
        sh_degree=3,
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
        stage2_stills_only=int(args.stage2_stills_only),
        tex_res=16,
        tex_start=450,
        lr_tex=0.022,
        tex_freeze_geom=True,
    )
    ply_path = args.out_dir / f"model_{args.steps}.ply"
    tex_path = args.out_dir / f"model_{args.steps}.itex"
    stats_path = args.out_dir / "train_stats.json"
    run_cuda_train(torch, args.ds_dir, ply_path, tex_path, stats_path, cfg, "cuda")

    t_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    if cfg.stage2_stills_only == 1 and int(t_stats.get("stage2_rgbd_steps", -1)) != 0:
        raise RuntimeError(f"stage2_stills_only=1 leaked RGB-D steps: {t_stats}")
    if float(t_stats["peak_vram_mib"]) >= VRAM_LIMIT_MIB:
        raise RuntimeError(f"VRAM exceeded 8 GiB limit: {t_stats['peak_vram_mib']} MiB")

    irgs3_path = args.out_dir / "model_single.splat"
    v3_info = pack_irgs_v3(ply_path, irgs3_path, itex_path=tex_path, has_sh3=True)
    tag = f"{args.scene}_s2_{args.stage2_stills_only}"
    _load_exported_and_render(torch, ply_path, tex_path, args.eval_dir, args.out_dir, tag)

    t_stats.update({
        "scene": args.scene,
        "tag": tag,
        "MiB": float(v3_info["size_mib"]),
        "points": int(v3_info["count"]),
        "total_texels": int(v3_info["count"]) * 16 * 16,
        "irgs3_sha256": v3_info["sha256"],
        "vram_under_8gib": float(t_stats["peak_vram_mib"]) < VRAM_LIMIT_MIB,
        "physical_rtx3070_verified": False,
        "host_note": "Measured on RTX 5080 (16 GiB) confirming < 8 GiB VRAM budget; physical RTX 3070 run pending.",
    })
    (args.out_dir / "stats.json").write_text(json.dumps(t_stats, indent=2), encoding="utf-8")
    print(f"[W4 OK] {tag} | {v3_info['size_mib']:.2f} MiB | peak_vram={t_stats['peak_vram_mib']:.1f} MiB | {t_stats['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
