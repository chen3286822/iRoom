"""Real disk-serialized symmetric int8 texture codec & reload evaluator for TG / A2TG.

Supports both pure-numpy pack/unpack (unit-testable anywhere without torch/CUDA) and
a CLI mode (runs inside WSL2 `/opt/tg/bin/python` or `/opt/a2/bin/python`) that:
  1. Loads an upstream FP32 checkpoint `.pt` (`--method tg|a2tg`).
  2. Quantizes textures symmetrically per channel to `int8`.
  3. Actually serializes TWO compact binary `.iq8` files to disk:
     - `<tag>_int8_rgba_fp32geom.iq8`: FP32 geometry arrays + int8 RGBA texture bytes + scales
       (+ A2TG `int32` `texture_dims` and `texture_offsets`).
     - `<tag>_int8_rgba_irgs2.iq8`: IRGS2-width geometry (128 B/splat) + int8 RGBA texture bytes
       + scales (+ A2TG `int32` `texture_dims` and `texture_offsets`).
  4. Frees the original FP32 checkpoint from memory, reloads `<tag>_int8_rgba_fp32geom.iq8`
     directly from disk, dequantizes into `runner.splats`, renders all 6 held-out views
     (`shared_aligned_{0,1,2}.png`, `raw_arkit_{0,1,2}.png`), computes `eval_rgb_metrics`,
     and writes `scores.json` + `quant_audit.json`.

Binary format (`IRQC01`):
  - 6 bytes magic: `b"IRQC01"`
  - 2 bytes reserved: `b"\\x00\\x00"`
  - 8 bytes little-endian uint64: JSON header length `L`
  - `L` bytes UTF-8 JSON header describing arrays: `[{name, dtype, shape, offset, nbytes}, ...]`
  - Concatenated raw C-order array payloads aligned to the offsets stored in the header.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"IRQC01\x00\x00"
HEADER_PREFIX_FMT = "<8sQ"
HEADER_PREFIX_LEN = struct.calcsize(HEADER_PREFIX_FMT)
TARGET_TEXELS = 11_136_000  # TG 16x16 x 43,500 reference


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def quantize_symmetric_int8(arr: np.ndarray, ch_axis: int) -> tuple[np.ndarray, np.ndarray, dict[str, float | list[float]]]:
    """Symmetric per-channel int8 quantization matching p1_quant_eval.py."""
    x = np.asarray(arr, dtype=np.float32)
    reduce_axes = tuple(i for i in range(x.ndim) if i != (ch_axis % x.ndim))
    abs_max = np.max(np.abs(x), axis=reduce_axes, keepdims=True)
    abs_max = np.maximum(abs_max, np.float32(1e-8))
    scale = (abs_max / np.float32(127.0)).astype(np.float32)
    q = np.clip(np.rint(x / scale), -127.0, 127.0).astype(np.int8)
    deq = q.astype(np.float32) * scale
    err = np.abs(deq - x)
    stats: dict[str, float | list[float]] = {
        "scales": [round(float(v), 6) for v in scale.reshape(-1).tolist()],
        "max_abs_err": round(float(err.max()), 6),
        "mean_abs_err": round(float(err.mean()), 6),
    }
    return q, scale.reshape(-1).astype(np.float32), stats


def dequantize_symmetric_int8(q: np.ndarray, scales: np.ndarray, ch_axis: int) -> np.ndarray:
    """Inverse of `quantize_symmetric_int8`."""
    axis = ch_axis % q.ndim
    shape = [1] * q.ndim
    shape[axis] = int(scales.size)
    return q.astype(np.float32) * scales.astype(np.float32).reshape(shape)


def write_iq8(path: Path, meta: dict[str, Any], arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Serialize metadata + named numpy arrays into a single IRQC01 binary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    offset = 0
    ordered_payloads: list[tuple[str, bytes]] = []
    for name, arr in arrays.items():
        c_arr = np.ascontiguousarray(arr)
        raw = c_arr.tobytes(order="C")
        entries.append(
            {
                "name": name,
                "dtype": str(c_arr.dtype),
                "shape": list(c_arr.shape),
                "offset": offset,
                "nbytes": len(raw),
            }
        )
        ordered_payloads.append((name, raw))
        offset += len(raw)

    header_obj = {"format": "IRQC01", "meta": meta, "arrays": entries}
    header_bytes = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack(HEADER_PREFIX_FMT, MAGIC, len(header_bytes)))
        f.write(header_bytes)
        for _, raw in ordered_payloads:
            f.write(raw)

    total_bytes = path.stat().st_size
    return {
        "path": str(path),
        "bytes": int(total_bytes),
        "mib": round(total_bytes / 1048576.0, 4),
        "header_bytes": int(HEADER_PREFIX_LEN + len(header_bytes)),
        "payload_bytes": int(offset),
        "sha256": _sha256_file(path),
    }


def read_iq8(path: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Deserialize an IRQC01 binary file back into (meta, arrays)."""
    with path.open("rb") as f:
        prefix = f.read(HEADER_PREFIX_LEN)
        if len(prefix) != HEADER_PREFIX_LEN:
            raise ValueError(f"Truncated IRQC01 header in {path}")
        magic, header_len = struct.unpack(HEADER_PREFIX_FMT, prefix)
        if magic != MAGIC:
            raise ValueError(f"Bad IRQC01 magic in {path}: {magic!r}")
        header_bytes = f.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated IRQC01 JSON header in {path}")
        header = json.loads(header_bytes.decode("utf-8"))
        base_offset = HEADER_PREFIX_LEN + header_len
        arrays: dict[str, np.ndarray] = {}
        for ent in header["arrays"]:
            f.seek(base_offset + int(ent["offset"]))
            raw = f.read(int(ent["nbytes"]))
            if len(raw) != int(ent["nbytes"]):
                raise ValueError(f"Truncated payload for array {ent['name']} in {path}")
            arr = np.frombuffer(raw, dtype=np.dtype(ent["dtype"])).copy().reshape(ent["shape"])
            arrays[ent["name"]] = arr
    return dict(header["meta"]), arrays


def pack_irgs2_geometry_stub(splats_np: dict[str, np.ndarray]) -> np.ndarray:
    """Pack per-splat geometry into exact IRGS v2 width (128 B/splat = 32 float32/splat)."""
    n_pts = int(splats_np["means"].shape[0])
    # Exact 128 B/splat layout: means(3)+scales(3)+quats(4)+opacities(1)+sh0(3)+shN[:18] = 32 float32
    buf = np.zeros((n_pts, 32), dtype=np.float32)
    buf[:, 0:3] = splats_np["means"].astype(np.float32).reshape(n_pts, 3)
    if "scales" in splats_np:
        sc = splats_np["scales"].astype(np.float32).reshape(n_pts, -1)
        buf[:, 3 : 3 + min(3, sc.shape[1])] = sc[:, :3]
    if "quats" in splats_np:
        buf[:, 6:10] = splats_np["quats"].astype(np.float32).reshape(n_pts, 4)
    if "opacities" in splats_np:
        buf[:, 10] = splats_np["opacities"].astype(np.float32).reshape(n_pts)
    if "sh0" in splats_np:
        buf[:, 11:14] = splats_np["sh0"].astype(np.float32).reshape(n_pts, 3)
    if "shN" in splats_np:
        shn = splats_np["shN"].astype(np.float32).reshape(n_pts, -1)
        take = min(18, shn.shape[1])
        buf[:, 14 : 14 + take] = shn[:, :take]
    return buf


def serialize_checkpoint_pair(
    *,
    splats_np: dict[str, np.ndarray],
    extras_np: dict[str, np.ndarray],
    method: str,
    tag: str,
    out_dir: Path,
    source_ckpt_path: Path,
) -> dict[str, Any]:
    """Quantize and serialize both FP32-geom+int8 and IRGS2-width+int8 files to disk."""
    tex_key = "textures" if method == "tg" else "textures_packed"
    ch_axis = -1 if method == "tg" else 0
    if tex_key not in splats_np:
        raise KeyError(f"Missing texture tensor {tex_key!r} for method={method!r}")

    tex_fp32 = splats_np[tex_key]
    q_tex, scales, q_stats = quantize_symmetric_int8(tex_fp32, ch_axis=ch_axis)

    n_pts = int(splats_np["means"].shape[0])
    tex_shape = list(tex_fp32.shape)
    n_texels = int(tex_shape[0] * tex_shape[1] * tex_shape[2]) if method == "tg" else int(tex_shape[1])

    geom_arrays: dict[str, np.ndarray] = {}
    geom_fp32_bytes = 0
    tex_fp32_bytes = int(tex_fp32.nbytes)
    for k, v in splats_np.items():
        if k == tex_key:
            continue
        geom_arrays[f"splat::{k}"] = np.ascontiguousarray(v)
        geom_fp32_bytes += int(v.nbytes)

    extra_arrays: dict[str, np.ndarray] = {}
    for k, v in extras_np.items():
        extra_arrays[f"extra::{k}"] = np.ascontiguousarray(v)

    meta = {
        "tag": tag,
        "method": method,
        "tex_key": tex_key,
        "ch_axis": ch_axis,
        "points": n_pts,
        "tex_shape": tex_shape,
        "total_texels": n_texels,
        "geom_keys": [k for k in splats_np.keys() if k != tex_key],
        "extra_keys": list(extras_np.keys()),
    }

    fp32geom_payload = dict(geom_arrays)
    fp32geom_payload[f"splat_q::{tex_key}"] = q_tex
    fp32geom_payload[f"splat_s::{tex_key}"] = scales
    fp32geom_payload.update(extra_arrays)

    irgs2_payload = {
        "irgs2_geom": pack_irgs2_geometry_stub(splats_np),
        f"splat_q::{tex_key}": q_tex,
        f"splat_s::{tex_key}": scales,
    }
    irgs2_payload.update(extra_arrays)

    fp32geom_path = out_dir / f"{tag}_int8_rgba_fp32geom.iq8"
    irgs2_path = out_dir / f"{tag}_int8_rgba_irgs2.iq8"
    fp32geom_info = write_iq8(fp32geom_path, meta, fp32geom_payload)
    irgs2_info = write_iq8(irgs2_path, {**meta, "geom_layout": "irgs2_128b_per_splat"}, irgs2_payload)

    # Analytical RGB-only IRGS2 estimate for reference alongside actual serialized RGBA files
    irgs2_header_and_geom = 32 + n_pts * 128
    extra_meta_bytes = sum(int(v.nbytes) for v in extra_arrays.values())
    est_int8_rgb_irgs2_b = irgs2_header_and_geom + n_texels * 3 + 16 + extra_meta_bytes

    audit: dict[str, Any] = {
        "tag": tag,
        "method": method,
        "ckpt_file": str(source_ckpt_path),
        "ckpt_fp32_mib": round(source_ckpt_path.stat().st_size / 1048576.0, 4) if source_ckpt_path.is_file() else None,
        "splats_fp32_mib": round((geom_fp32_bytes + tex_fp32_bytes) / 1048576.0, 4),
        "geom_fp32_mib": round(geom_fp32_bytes / 1048576.0, 4),
        "tex_fp32_mib": round(tex_fp32_bytes / 1048576.0, 4),
        "points": n_pts,
        "tex_shape": tex_shape,
        "total_texels": n_texels,
        "texel_delta_vs_11_14m_pct": round((n_texels - TARGET_TEXELS) * 100.0 / TARGET_TEXELS, 2),
        "avg_texels_per_pt": round(n_texels / max(1, n_pts), 2),
        "actual_disk_fp32geom_int8_bytes": fp32geom_info["bytes"],
        "actual_disk_fp32geom_int8_mib": fp32geom_info["mib"],
        "actual_disk_fp32geom_int8_sha256": fp32geom_info["sha256"],
        "actual_disk_irgs2_int8_bytes": irgs2_info["bytes"],
        "actual_disk_irgs2_int8_mib": irgs2_info["mib"],
        "actual_disk_irgs2_int8_sha256": irgs2_info["sha256"],
        "est_int8_rgb_plus_irgs2_mib": round(est_int8_rgb_irgs2_b / 1048576.0, 4),
        "est_int8_rgba_plus_irgs2_mib": irgs2_info["mib"],
        "quant_stats": q_stats,
        "reloaded_from_disk": False,
        "fp32geom_file": str(fp32geom_path),
        "irgs2_file": str(irgs2_path),
    }

    if method == "a2tg" and "texture_dims" in extras_np:
        dims = np.asarray(extras_np["texture_dims"], dtype=np.int32)
        uniq, cnts = np.unique(dims, axis=0, return_counts=True)
        hist = []
        for (h, w), c in zip(uniq.tolist(), cnts.tolist()):
            hist.append({"h": int(h), "w": int(w), "count": int(c), "texels": int(h * w * c)})
        audit["texture_dims_histogram"] = hist
        audit["texture_dims_sum_check"] = int(np.sum(dims[:, 0] * dims[:, 1]))
        audit["max_dim_h"] = int(dims[:, 0].max())
        audit["max_dim_w"] = int(dims[:, 1].max())

    return audit


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["tg", "a2tg"])
    ap.add_argument("--repo-dir", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--eval-dir", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    import importlib
    import os
    import types

    import torch
    import yaml
    from PIL import Image

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from tools.experiments.s1_competitors_win import _median_metrics, eval_rgb_metrics

    args.out_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = args.repo_dir.resolve()
    for p in (str(repo_dir / "examples"), str(repo_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    pkg = os.environ.get("BENCH_PACKAGE", "textured_gaussians" if args.method == "tg" else "a2tg")
    if f"{pkg}.cuda._backend" not in sys.modules:
        sys.modules[f"{pkg}.cuda._backend"] = types.SimpleNamespace(_C=importlib.import_module(f"{pkg}.csrc"))

    if args.method == "tg":
        import simple_trainer_textured_gaussians as mod
    else:
        import trainer as mod
    from datasets.normalize import transform_cameras

    # Step 1 & 2: Load FP32 checkpoint, quantize & write real .iq8 binaries to disk
    ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    splats_np: dict[str, np.ndarray] = {
        k: v.detach().cpu().numpy() for k, v in ck["splats"].items()
    }
    extras_np: dict[str, np.ndarray] = {}
    if args.method == "a2tg":
        for ek in ("texture_dims", "texture_offsets"):
            if ek in ck:
                extras_np[ek] = ck[ek].detach().cpu().numpy()

    audit = serialize_checkpoint_pair(
        splats_np=splats_np,
        extras_np=extras_np,
        method=args.method,
        tag=args.tag,
        out_dir=args.out_dir,
        source_ckpt_path=args.ckpt,
    )
    fp32geom_path = Path(audit["fp32geom_file"])

    # Step 3: Free original FP32 checkpoint completely before reloading from disk
    del ck, splats_np, extras_np
    gc.collect()

    # Step 4: Reload strictly from disk .iq8 file
    meta, loaded = read_iq8(fp32geom_path)
    tex_key = meta["tex_key"]
    ch_axis = int(meta["ch_axis"])
    deq_tex = dequantize_symmetric_int8(
        loaded[f"splat_q::{tex_key}"], loaded[f"splat_s::{tex_key}"], ch_axis=ch_axis
    )
    audit["reloaded_from_disk"] = True
    audit["reload_sha256_verified"] = (_sha256_file(fp32geom_path) == audit["actual_disk_fp32geom_int8_sha256"])

    saved = yaml.unsafe_load((args.run_dir / "cfg.yml").read_text(encoding="utf-8"))
    cfg = mod.Config(**saved) if isinstance(saved, dict) else saved
    cfg.data_dir = str(args.data_dir.resolve())
    cfg.disable_viewer = True
    cfg.result_dir = str(args.out_dir.resolve())
    if getattr(cfg, "init_type", "") == "pretrained" and (
        not cfg.pretrained_path or not Path(cfg.pretrained_path).exists()
    ):
        cfg.init_type = "sfm"
        cfg.pretrained_path = None
    mod.cfg = cfg

    runner = mod.Runner(cfg)
    for k in runner.splats.keys():
        if k == tex_key:
            runner.splats[k].data = torch.from_numpy(deq_tex).to(device=runner.device, dtype=runner.splats[k].dtype)
        elif f"splat::{k}" in loaded:
            runner.splats[k].data = torch.from_numpy(loaded[f"splat::{k}"]).to(
                device=runner.device, dtype=runner.splats[k].dtype
            )
    if args.method == "a2tg" and hasattr(runner, "constants"):
        for k in list(runner.constants.keys()):
            if f"extra::{k}" in loaded:
                runner.constants[k] = torch.from_numpy(loaded[f"extra::{k}"]).to(runner.device)

    eval_meta = json.loads((args.eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    norm_tf = runner.parser.transform
    gt_dir = args.eval_dir / "gt_views"
    if not gt_dir.exists():
        gt_dir = args.eval_dir

    scores: dict[str, Any] = {}
    with torch.no_grad():
        for pose_tag in ("shared_aligned", "raw_arkit"):
            rows = []
            for v in eval_meta["views"]:
                idx = int(v["index"])
                W, H = int(v["w"]), int(v["h"])
                K = np.array([[v["fx"], 0.0, v["cx"]], [0.0, v["fy"], v["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
                c2w_cv = np.linalg.inv(np.array(v[pose_tag]["w2c_cv"], dtype=np.float64))
                c2w_norm = transform_cameras(norm_tf, c2w_cv[None])[0]
                out = runner.rasterize_splats(
                    camtoworlds=torch.from_numpy(c2w_norm).float().to(runner.device)[None],
                    Ks=torch.from_numpy(K).float().to(runner.device)[None],
                    width=W,
                    height=H,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    render_mode="RGB+ED",
                )
                pr_u8 = (out[0][0, ..., :3].clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(pr_u8).save(args.out_dir / f"{pose_tag}_{idx}.png")
                with Image.open(gt_dir / v["image"]) as gim:
                    gt_u8 = np.asarray(gim.convert("RGB"))
                m = eval_rgb_metrics(pr_u8, gt_u8, roi)
                m["view"] = idx
                m["frame"] = int(v["frame"])
                rows.append(m)
            scores[pose_tag] = {"views": rows, "median": _median_metrics(rows)}
            med = scores[pose_tag]["median"]
            print(
                f"  [{args.tag} disk-int8 {pose_tag:14s}] PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} "
                f"| rPSNR={med['roi_psnr']:.3f} EW={med['edge_w']:.2f} sharp={med['sharp']:.3f}",
                flush=True,
            )

    (args.out_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    (args.out_dir / "quant_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[p0-int8-codec OK] {args.tag} | texels={audit['total_texels']:,} "
        f"({audit['texel_delta_vs_11_14m_pct']:+.2f}%) | "
        f"FP32={audit['ckpt_fp32_mib']:.2f} MiB | "
        f"disk_fp32geom_int8={audit['actual_disk_fp32geom_int8_mib']:.2f} MiB | "
        f"disk_irgs2_int8={audit['actual_disk_irgs2_int8_mib']:.2f} MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
