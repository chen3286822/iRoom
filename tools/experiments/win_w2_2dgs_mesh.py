"""W2 Pipeline B: Official `2DGS` TSDF Mesh extraction + background RGB/depth exporter.

Loads a frozen Stage-1 7k 2DGS checkpoint (`bchao1/textured-gaussians @ b7ed080`),
renders ONLY training views (`colmap_full4k`, ZERO held-out frames) to integrate an
explicit TSDF triangle mesh in world coordinates via `open3d` (matching
`hbb1/2d-gaussian-splatting/utils/mesh_utils.py`), exports `2dgs_tsdf_mesh_world.ply`
for texturing by official `mvs-texturing` (`texrecon`), and also renders the 6 held-out
2DGS background PNGs + world-scale depth `.npy` maps for z-buffered hybrid compositing.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path("/mnt/d/GitProjects/iRoom")
TG_REPO = Path("/opt/textured-gaussians")
for p in (str(REPO_ROOT), str(TG_REPO / "examples"), str(TG_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

if "textured_gaussians.cuda._backend" not in sys.modules:
    sys.modules["textured_gaussians.cuda._backend"] = types.SimpleNamespace(
        _C=importlib.import_module("textured_gaussians.csrc")
    )


def _scale_K(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    K2 = K.copy().astype(np.float64)
    K2[0, 0] *= sx
    K2[0, 2] *= sx
    K2[1, 1] *= sy
    K2[1, 2] *= sy
    return K2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--pts", type=int, default=43500)
    ap.add_argument("--tsdf-width", type=int, default=960)
    ap.add_argument("--voxel-mm", type=float, default=8.0)
    ap.add_argument("--depth-trunc-m", type=float, default=4.5)
    ap.add_argument("--max-train-views", type=int, default=84)
    args = ap.parse_args()

    import open3d as o3d
    import torch
    import simple_trainer_textured_gaussians as mod
    from datasets.normalize import transform_cameras

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bg_dir = args.out_dir / "bg_2dgs"
    bg_depth_dir = args.out_dir / "bg_depth"
    bg_dir.mkdir(parents=True, exist_ok=True)
    bg_depth_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    cfg = mod.Config(strategy=mod.MCMCStrategy())
    cfg.data_dir = str(args.data_dir.resolve())
    cfg.data_factor = 1
    cfg.result_dir = str(args.out_dir.resolve())
    cfg.test_every = 999999
    cfg.max_steps = 1
    cfg.disable_viewer = True
    cfg.model_type = "2dgs"
    cfg.init_type = "sfm"
    cfg.init_num_pts = args.pts
    cfg.strategy.cap_max = args.pts
    mod.cfg = cfg

    runner = mod.Runner(cfg)
    ck = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    for k in runner.splats.keys():
        if k in ck["splats"]:
            runner.splats[k] = torch.nn.Parameter(
                ck["splats"][k].to(device=runner.device, dtype=runner.splats[k].dtype)
            )
    n_splats = int(runner.splats["means"].shape[0])

    norm_tf = np.asarray(runner.parser.transform, dtype=np.float64)
    inv_tf = np.linalg.inv(norm_tf)
    # Estimate uniform similarity scale factor world -> norm
    norm_scale = float(np.linalg.norm(norm_tf[:3, 0]))
    print(f"[2dgs-mesh] Loaded {n_splats} splats | norm_scale={norm_scale:.6f}", flush=True)

    # 1. Extract TSDF mesh from training views ONLY (zero held-out leakage!)
    # Use UniformTSDFVolume (open3d 0.20.0 ScalableTSDFVolume returns empty mesh)
    means_np = runner.splats["means"].detach().cpu().numpy()
    lo = np.percentile(means_np, 2, axis=0) - 0.15 * norm_scale
    hi = np.percentile(means_np, 98, axis=0) + 0.15 * norm_scale
    center = 0.5 * (lo + hi)
    vol_len = float(np.max(hi - lo))
    vol_res = 320
    origin = center - 0.5 * vol_len
    voxel_len = vol_len / float(vol_res)
    sdf_trunc = voxel_len * 5.0
    depth_trunc = args.depth_trunc_m * norm_scale
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=vol_len,
        resolution=vol_res,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )

    train_idxs = [int(i) for i in runner.trainset.indices]
    # Prefer RGB-D + stills evenly if > max_train_views
    if len(train_idxs) > args.max_train_views:
        pick = np.linspace(0, len(train_idxs) - 1, args.max_train_views).round().astype(int)
        train_idxs = [train_idxs[k] for k in pick]

    with torch.no_grad():
        for k, ti in enumerate(train_idxs):
            c2w_norm = runner.parser.camtoworlds[ti]
            cid = runner.parser.camera_ids[ti]
            K_orig = runner.parser.Ks_dict[cid]
            ow, oh = runner.parser.imsize_dict[cid]
            rw = int(args.tsdf_width)
            rh = int(round(oh * rw / ow))
            K_s = _scale_K(K_orig, rw / float(ow), rh / float(oh))

            out = runner.rasterize_splats(
                camtoworlds=torch.from_numpy(c2w_norm).float().to(runner.device)[None],
                Ks=torch.from_numpy(K_s).float().to(runner.device)[None],
                width=rw, height=rh, sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="RGB+ED",
            )
            arr = out[0][0].cpu().numpy()
            rgb_u8 = np.ascontiguousarray((np.clip(arr[..., :3], 0.0, 1.0) * 255.0).round().astype(np.uint8))
            depth_f32 = np.ascontiguousarray(np.clip(arr[..., 3], 0.0, depth_trunc).astype(np.float32))
            alpha = out[1][0, ..., 0].cpu().numpy()
            if k == 0:
                print(
                    f"[2dgs-mesh diag v0] rgb=({rgb_u8.min()},{rgb_u8.max()}) "
                    f"depth=({depth_f32.min():.3f},{np.median(depth_f32):.3f},{depth_f32.max():.3f}) "
                    f"alpha=({alpha.min():.3f},{np.median(alpha):.3f},{alpha.max():.3f}) "
                    f"depth_trunc={depth_trunc:.3f} voxel={voxel_len:.5f} ow={ow} oh={oh} rw={rw} rh={rh}",
                    flush=True,
                )
            depth_f32[alpha < 0.1] = 0.0

            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb_u8),
                o3d.geometry.Image(depth_f32),
                depth_scale=1.0,
                depth_trunc=depth_trunc,
                convert_rgb_to_intensity=False,
            )
            intr = o3d.camera.PinholeCameraIntrinsic(rw, rh, K_s[0, 0], K_s[1, 1], K_s[0, 2], K_s[1, 2])
            w2c_norm = np.linalg.inv(c2w_norm)
            volume.integrate(rgbd, intr, w2c_norm)

    mesh = volume.extract_triangle_mesh()
    print(f"[2dgs-mesh] Raw TSDF mesh before transform/clean: V={len(mesh.vertices)} F={len(mesh.triangles)}", flush=True)
    mesh.transform(inv_tf)
    # Remove tiny isolated floaters (keep triangles belonging to clusters >= 1% of largest cluster)
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    if len(cluster_n_tris) > 0:
        keep_thresh = max(100, int(0.01 * cluster_n_tris.max()))
        remove_mask = cluster_n_tris[tri_clusters] < keep_thresh
        mesh.remove_triangles_by_mask(remove_mask)
        mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    mesh_path = args.out_dir / "2dgs_tsdf_mesh_world.ply"
    if len(mesh.vertices) == 0:
        raise RuntimeError("TSDF extraction produced 0 vertices!")
    o3d.io.write_triangle_mesh(str(mesh_path), mesh, write_ascii=False)
    n_v = len(mesh.vertices)
    n_f = len(mesh.triangles)
    print(f"[2dgs-mesh] Extracted world TSDF mesh: V={n_v} F={n_f} -> {mesh_path}", flush=True)

    # 2. Render 6 held-out 2DGS background views + world-metric depth maps
    eval_meta = json.loads((args.eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    with torch.no_grad():
        for pose_tag in ("shared_aligned", "raw_arkit"):
            for v in eval_meta["views"]:
                idx = int(v["index"])
                W, H = int(v["w"]), int(v["h"])
                K = np.array([[v["fx"], 0.0, v["cx"]], [0.0, v["fy"], v["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
                c2w_cv = np.linalg.inv(np.array(v[pose_tag]["w2c_cv"], dtype=np.float64))
                c2w_norm = transform_cameras(norm_tf, c2w_cv[None])[0]
                out = runner.rasterize_splats(
                    camtoworlds=torch.from_numpy(c2w_norm).float().to(runner.device)[None],
                    Ks=torch.from_numpy(K).float().to(runner.device)[None],
                    width=W, height=H, sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane, far_plane=cfg.far_plane, render_mode="RGB+ED",
                )
                arr = out[0][0].cpu().numpy()
                rgb_u8 = (np.clip(arr[..., :3], 0.0, 1.0) * 255.0).round().astype(np.uint8)
                z_world = (arr[..., 3] / max(1e-8, norm_scale)).astype(np.float32)
                Image.fromarray(rgb_u8).save(bg_dir / f"{pose_tag}_{idx}.png")
                np.save(bg_depth_dir / f"{pose_tag}_{idx}.npy", z_world)

    elapsed = time.time() - t0
    ckpt_bytes = int(args.ckpt.stat().st_size)
    # Compact 2DGS BG estimate: 128 B/splat (IRGS2-equivalent) vs raw FP32 ckpt
    meta = {
        "ckpt": str(args.ckpt),
        "ckpt_fp32_bytes": ckpt_bytes,
        "ckpt_fp32_mib": round(ckpt_bytes / 1048576.0, 4),
        "bg_irgs2_est_bytes": 32 + n_splats * 128,
        "bg_irgs2_est_mib": round((32 + n_splats * 128) / 1048576.0, 4),
        "splats": n_splats,
        "norm_scale": norm_scale,
        "tsdf_views_used": len(train_idxs),
        "voxel_mm": args.voxel_mm,
        "mesh_vertices": n_v,
        "mesh_faces": n_f,
        "mesh_ply_bytes": int(mesh_path.stat().st_size),
        "elapsed_sec": round(elapsed, 2),
    }
    (args.out_dir / "tsdf_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[2dgs-mesh OK] {elapsed:.1f}s V={n_v} F={n_f} bg_fp32={meta['ckpt_fp32_mib']:.2f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
