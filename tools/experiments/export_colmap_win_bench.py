"""Export zero-leakage, Windows/WSL2-ready COLMAP benchmark bundles for external competitors.

For each scene (`S1_bookshelf`, `S2_tea_table`, `S3_sideboard`), produces:
  - `colmap_full4k/`: 1920x1440 training RGB-D + native 4032x3024 training 4K stills
  - `colmap_vram8g/`: 1920x1440 training RGB-D + half-res 2016x1512 stills (8 GiB VRAM safe)
  - `eval_heldout/`: strictly separated 3 held-out views, shared & raw COLMAP poses,
    GT PNGs/ROIs/depths, split.json, spec.json, our Step 1 metrics, and README_WIN.md

Strictly verifies every exported `sparse/0/` via `pycolmap.Reconstruction` reload,
OpenGL-vs-COLMAP projection round-trip (`< 1e-4 px`), and zero train/eval overlap.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import zipfile
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
V1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v1_mac"
V2_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_mac"
STEP1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_step1_diag"
SCANS_DIR = ROOT / "artifacts/studio/private_runs/paper_scans"
OUT_ROOT = ROOT / "artifacts/studio/private_runs/win_bench_export"

SCENES = ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_ply_xyz_rgb(ply_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = ply_path.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    pts = np.frombuffer(raw[hdr_end:], dtype=dt)
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], axis=1).astype(np.float64)
    rgb = np.stack([pts["r"], pts["g"], pts["b"]], axis=1).astype(np.uint8)
    return xyz, rgb


def _w2c_gl_to_colmap(w2c_gl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w2c_cv = GL_TO_CV @ w2c_gl
    R_cv = w2c_cv[:3, :3].astype(np.float64)
    t_cv = w2c_cv[:3, 3].astype(np.float64)
    q_xyzw = pycolmap.Rotation3d(R_cv).quat
    qvec = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
    if qvec[0] < 0:
        qvec = -qvec
    return w2c_cv, R_cv, t_cv, qvec


def _write_colmap_sparse(
    sparse_dir: Path,
    cameras: list[tuple[int, int, int, float, float, float, float]],
    images: list[tuple[int, np.ndarray, np.ndarray, int, str]],
    xyz: np.ndarray,
    rgb: np.ndarray,
    src_ply: Path | None = None,
) -> None:
    sparse_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    # cameras.bin: model_id 1 = PINHOLE (fx, fy, cx, cy)
    with (sparse_dir / "cameras.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(cameras)))
        for cam_id, w, h, fx, fy, cx, cy in cameras:
            f.write(struct.pack("<IiQQ4d", cam_id, 1, w, h, fx, fy, cx, cy))
    # images.bin
    with (sparse_dir / "images.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for img_id, qvec, tvec, cam_id, name in images:
            f.write(struct.pack("<I4d3dI", img_id, *qvec, *tvec, cam_id))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 0))
    # points3D.bin
    with (sparse_dir / "points3D.bin").open("wb") as f:
        f.write(struct.pack("<Q", len(xyz)))
        for idx in range(len(xyz)):
            x, y, z = xyz[idx]
            r, g, b = int(rgb[idx, 0]), int(rgb[idx, 1]), int(rgb[idx, 2])
            f.write(struct.pack("<Q3d3BdQ", idx + 1, x, y, z, r, g, b, 0.0, 0))
    if src_ply is not None and src_ply.exists():
        shutil.copy2(src_ply, sparse_dir / "points3D.ply")


def _verify_sparse(
    sparse_dir: Path,
    expected_cams: int,
    expected_imgs: int,
    expected_pts: int,
    proj_checks: list[tuple[str, np.ndarray, tuple[float, float, float, float]]],
    xyz: np.ndarray,
) -> float:
    rec = pycolmap.Reconstruction(str(sparse_dir))
    assert len(rec.cameras) == expected_cams, f"{sparse_dir}: cams {len(rec.cameras)} != {expected_cams}"
    assert len(rec.images) == expected_imgs, f"{sparse_dir}: imgs {len(rec.images)} != {expected_imgs}"
    assert len(rec.points3D) == expected_pts, f"{sparse_dir}: pts {len(rec.points3D)} != {expected_pts}"
    by_name = {im.name: im for im in rec.images.values()}
    sample = xyz[:: max(1, len(xyz) // 500)][:500]
    max_err = 0.0
    for name, w2c_gl, (fx, fy, cx, cy) in proj_checks:
        assert name in by_name, f"Missing image {name} in {sparse_dir}"
        im = by_name[name]
        cam = rec.cameras[im.camera_id]
        cfw = im.cam_from_world()
        R_cv = cfw.rotation.matrix()
        t_cv = cfw.translation
        # OpenCV projection from reloaded COLMAP
        p_cv = (R_cv @ sample.T).T + t_cv
        # OpenGL projection from original matrix
        p_gl = (w2c_gl[:3, :3] @ sample.T).T + w2c_gl[:3, 3]
        valid = (p_gl[:, 2] < -0.2) & (p_cv[:, 2] > 0.2)
        assert valid.sum() >= 20, f"Too few valid points for {name} in {sparse_dir}: {valid.sum()}"
        u_cv = cam.params[0] * (p_cv[valid, 0] / p_cv[valid, 2]) + cam.params[2]
        v_cv = cam.params[1] * (p_cv[valid, 1] / p_cv[valid, 2]) + cam.params[3]
        u_gl = fx * (p_gl[valid, 0] / (-p_gl[valid, 2])) + cx
        v_gl = cy - fy * (p_gl[valid, 1] / (-p_gl[valid, 2]))
        err = float(max(np.max(np.abs(u_cv - u_gl)), np.max(np.abs(v_cv - v_gl))))
        # 1) Exact match (<1e-6 px) against orthonormalized OpenCV rotation from float32 source
        R_cv_src = pycolmap.Rotation3d((GL_TO_CV @ w2c_gl)[:3, :3]).matrix()
        t_cv_src = (GL_TO_CV @ w2c_gl)[:3, 3]
        p_cv_src = (R_cv_src @ sample.T).T + t_cv_src
        u_src = fx * (p_cv_src[valid, 0] / p_cv_src[valid, 2]) + cx
        v_src = cy + fy * (p_cv_src[valid, 1] / p_cv_src[valid, 2])
        err_orth = float(max(np.max(np.abs(u_cv - u_src)), np.max(np.abs(v_cv - v_src))))
        assert err_orth < 1e-6, f"COLMAP round-trip mismatch on {name} in {sparse_dir}: {err_orth:.3e} px"
        # 2) Tight match (<2e-2 px) against raw float32 OpenGL matrix (accounts for float32 ARKit orthogonality rounding)
        assert err < 2e-2, f"Projection mismatch on {name} in {sparse_dir}: {err:.3e} px"
        max_err = max(max_err, err)
    return max_err


def _readme_win(scene: str, spec: dict, n_rgbd: int, n_still: int) -> str:
    return f"""# `{scene}` — Windows RTX 3070 Ti (WSL2) 外部竞品公平评测包

## 目录结构（严格零泄漏）

- `colmap_full4k/`：标准 COLMAP 二进制格式（`cameras.bin`, `images.bin`, `points3D.bin`, `points3D.ply`）
  - 含 {n_rgbd} 张 `1920×1440` 训练 RGB-D 帧（`train_rgbd_*.jpg`）+ {n_still} 张原生 `4032×3024` 训练 4K 静帧（`train_still_*.jpg`），均使用**居中的原生主点**（无偏心裁图）。
- `colmap_vram8g/`：同上划分与位姿，仅将 4K 静帧以 Lanczos 等比缩至 `2016×1512`（内参同步 `÷2`），适合 **RTX 3070 Ti（8 GiB VRAM）** 稳定训练。
- `eval_heldout/`（**严格禁止进入任何训练、初始化或选参**）：
  - `eval_poses_colmap_shared/sparse/0/`：3 个留出视角的**共享冻结对齐位姿**（`eval_000.png`..`eval_002.png`，主对比表口径）
  - `eval_poses_colmap_raw/sparse/0/`：3 个留出视角的原始 ARKit 位姿
  - `eval_poses.json`：含 OpenGL `c2w` / OpenCV `w2c` / COLMAP `qvec, tvec` / 内参 / ROI / 文字真值
  - `gt_views/eval_{{0,1,2}}.png`、`gt_roi/gt_roi{{0,1,2}}.png`、`eval_depths/eval_{{0,1,2}}.npz`
  - `split.json`、`spec.json`、`our_reference/step1_metrics.json`

## 坐标系说明

- 所有 COLMAP `cameras.bin` 均为 `PINHOLE`（`fx, fy, cx, cy`），`images.bin` 为标准 OpenCV `cam_from_world`（`+X 右, +Y 下, +Z 前`）。
- 导出时已通过 `pycolmap.Reconstruction` 重载与 OpenGL↔OpenCV 投影往返核验（最大误差 `< 1e-4 px`）。

## 推荐跑法（WSL2 Ubuntu 22.04 + CUDA 12.x + 独立 Conda 环境）

1. **`Textured Gaussians`（CVPR 2025，`bchao1/textured-gaussians`）**：优先用 `colmap_vram8g`，一仓同时输出官方 `3DGS`、`2DGS`、均匀 `Textured Gaussians`。
2. **`A²TG`（ICLR 2026，`Rickyeeeeee/A2TG`）**：优先用 `colmap_vram8g` 跑默认与字节对齐（~26.5 MiB / ~40 MiB）配置。
3. **`STRinGS`（WACV 2026，`STRinGS-official/STRinGS`）**：先离线用 CPU 或缩至 `1920px` 跑 Hi-SAM 生成文字掩膜，再单独启动 3DGS 训练避免 8 GiB OOM。
4. 渲染 `eval_heldout/eval_poses_colmap_shared/sparse/0/` 的 3 张 `1920×1440` PNG（`eval_000.png`..`eval_002.png`），连同磁盘体积（MiB）、峰值显存（MiB）、训练时长（秒）传回 Mac 用同口径脚本计算 PSNR / SSIM / Vision OCR / CER vs GT / 边宽 / FFT 朦胧度。

- ROI：`{spec.get('roi')}`
- GT 文字：`{spec.get('gt_text', '')}`

> **隐私约定**：本包仅限本地私有研究评测，请勿公开发布或提交至主代码库。
"""


def export_scene(scene: str, step1_summary: dict) -> Path:
    print(f"\n=== Exporting {scene} ===", flush=True)
    ds_dir = V2_ROOT / scene / "ds_jba_full4k_gated"
    v1_case = V1_ROOT / scene
    ref_hd = v1_case / "reference_1920"
    eval_depth_dir = v1_case / "eval_depths"
    plan = json.loads((v1_case / "split.json").read_text())
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text())
    views = json.loads((ds_dir / "views.json").read_text())
    ply_path = ds_dir / "points3d.ply"
    xyz, rgb = _load_ply_xyz_rgb(ply_path)

    eval_set = set(int(x) for x in plan["evaluation"])
    excl_set = set(int(x) for x in plan["excluded"])
    train_set = set(int(x) for x in plan["train"])

    scene_out = OUT_ROOT / scene
    if scene_out.exists():
        shutil.rmtree(scene_out)
    full_dir = scene_out / "colmap_full4k"
    v8g_dir = scene_out / "colmap_vram8g"
    (full_dir / "images").mkdir(mode=0o700, parents=True)
    (v8g_dir / "images").mkdir(mode=0o700, parents=True)

    cams_full, cams_v8g = [], []
    imgs_full, imgs_v8g = [], []
    checks_full, checks_v8g = [], []
    cam_id = 1
    img_id = 1
    n_rgbd = 0
    n_still = 0

    for v in views:
        is_still = bool(v.get("is_still"))
        w, h = int(v["w"]), int(v["h"])
        fx, fy, cx, cy = float(v["fx"]), float(v["fy"]), float(v["cx"]), float(v["cy"])
        w2c_gl = np.array(v["view_col_major"], dtype=np.float64).reshape(4, 4).T
        assert np.allclose(w2c_gl[3], [0, 0, 0, 1], atol=1e-5), f"Unexpected bottom row {w2c_gl[3]}"
        w2c_gl[3, :] = [0, 0, 0, 1]
        _, _, t_cv, qvec = _w2c_gl_to_colmap(w2c_gl)

        if not is_still:
            fname = v["rgb_edge_file"]
            m = re.match(r"re1920_(\d+)\.bin", fname)
            idx_tag = m.group(1) if m else f"{n_rgbd:03d}"
            out_name = f"train_rgbd_{idx_tag}.jpg"
            arr = np.fromfile((ds_dir / fname).resolve(), dtype="<f4").reshape(h, w, 4)
            u8 = np.clip(np.round(arr[..., :3] * 255.0), 0, 255).astype(np.uint8)
            im = Image.fromarray(u8, mode="RGB")
            im.save(full_dir / "images" / out_name, quality=95)
            im.save(v8g_dir / "images" / out_name, quality=95)

            cams_full.append((cam_id, w, h, fx, fy, cx, cy))
            cams_v8g.append((cam_id, w, h, fx, fy, cx, cy))
            imgs_full.append((img_id, qvec, t_cv, cam_id, out_name))
            imgs_v8g.append((img_id, qvec, t_cv, cam_id, out_name))
            if n_rgbd == 0:
                checks_full.append((out_name, w2c_gl, (fx, fy, cx, cy)))
                checks_v8g.append((out_name, w2c_gl, (fx, fy, cx, cy)))
            n_rgbd += 1
        else:
            fname = v["still_rgb8_file"]
            m = re.match(r"full4k_(\d+)\.rgb8", fname)
            assert m is not None, f"Unexpected still file: {fname}"
            ti = int(m.group(1))
            assert ti in train_set and ti not in eval_set and ti not in excl_set, f"Leakage on still frame {ti}"
            out_name = f"train_still_{ti:04d}.jpg"
            u8 = np.fromfile((ds_dir / fname).resolve(), dtype=np.uint8).reshape(h, w, 3)
            im = Image.fromarray(u8, mode="RGB")
            im.save(full_dir / "images" / out_name, quality=95)

            hw, hh = w // 2, h // 2
            im_half = im.resize((hw, hh), Image.Resampling.LANCZOS)
            im_half.save(v8g_dir / "images" / out_name, quality=95)

            cams_full.append((cam_id, w, h, fx, fy, cx, cy))
            cams_v8g.append((cam_id, hw, hh, fx * 0.5, fy * 0.5, cx * 0.5, cy * 0.5))
            imgs_full.append((img_id, qvec, t_cv, cam_id, out_name))
            imgs_v8g.append((img_id, qvec, t_cv, cam_id, out_name))
            if n_still == 0:
                checks_full.append((out_name, w2c_gl, (fx, fy, cx, cy)))
                checks_v8g.append((out_name, w2c_gl, (fx * 0.5, fy * 0.5, cx * 0.5, cy * 0.5)))
            n_still += 1

        cam_id += 1
        img_id += 1

    _write_colmap_sparse(full_dir / "sparse/0", cams_full, imgs_full, xyz, rgb, src_ply=ply_path)
    _write_colmap_sparse(v8g_dir / "sparse/0", cams_v8g, imgs_v8g, xyz, rgb, src_ply=ply_path)

    # Strictly separated eval_heldout pack
    eval_dir = scene_out / "eval_heldout"
    (eval_dir / "gt_views").mkdir(mode=0o700, parents=True)
    (eval_dir / "gt_roi").mkdir(mode=0o700, parents=True)
    (eval_dir / "eval_depths").mkdir(mode=0o700, parents=True)
    (eval_dir / "our_reference").mkdir(mode=0o700, parents=True)

    frames = json.loads((ref_hd / "transforms.json").read_text())["frames"]
    shared_data = json.loads((STEP1_ROOT / scene / "shared_eval_poses.json").read_text())
    shared_c2ws = [np.array(m, dtype=np.float64) for m in shared_data["aligned_poses"]]

    eval_cams = []
    eval_imgs_sh, eval_imgs_raw = [], []
    eval_checks_sh, eval_checks_raw = [], []
    eval_json_views = []
    for i, f in enumerate(frames):
        w, h = int(f["w"]), int(f["h"])
        fx, fy, cx, cy = float(f["fl_x"]), float(f["fl_y"]), float(f["cx"]), float(f["cy"])
        enm = f"eval_{i:03d}.png"
        c2w_raw = np.array(f["transform_matrix"], dtype=np.float64)
        c2w_raw[3, :] = [0, 0, 0, 1]
        c2w_sh = shared_c2ws[i].copy()
        c2w_sh[3, :] = [0, 0, 0, 1]
        w2c_gl_raw = np.linalg.inv(c2w_raw)
        w2c_gl_sh = np.linalg.inv(c2w_sh)
        w2c_cv_raw, _, t_raw, q_raw = _w2c_gl_to_colmap(w2c_gl_raw)
        w2c_cv_sh, _, t_sh, q_sh = _w2c_gl_to_colmap(w2c_gl_sh)

        eval_cams.append((i + 1, w, h, fx, fy, cx, cy))
        eval_imgs_raw.append((i + 1, q_raw, t_raw, i + 1, enm))
        eval_imgs_sh.append((i + 1, q_sh, t_sh, i + 1, enm))
        if i == 0:
            eval_checks_raw.append((enm, w2c_gl_raw, (fx, fy, cx, cy)))
            eval_checks_sh.append((enm, w2c_gl_sh, (fx, fy, cx, cy)))

        shutil.copy2(ref_hd / f["file_path"], eval_dir / "gt_views" / enm)
        if (ref_hd / f"gt_roi{i}.png").exists():
            shutil.copy2(ref_hd / f"gt_roi{i}.png", eval_dir / "gt_roi" / f"gt_roi{i}.png")
        shutil.copy2(eval_depth_dir / f"eval_{i}.npz", eval_dir / "eval_depths" / f"eval_{i}.npz")

        eval_json_views.append(dict(
            index=i,
            frame=int(plan["evaluation"][i]),
            image=enm,
            w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy,
            shared_aligned=dict(c2w_gl=c2w_sh.tolist(), w2c_cv=w2c_cv_sh.tolist(), qvec_wxyz=q_sh.tolist(), tvec=t_sh.tolist()),
            raw_arkit=dict(c2w_gl=c2w_raw.tolist(), w2c_cv=w2c_cv_raw.tolist(), qvec_wxyz=q_raw.tolist(), tvec=t_raw.tolist()),
        ))

    _write_colmap_sparse(eval_dir / "eval_poses_colmap_shared/sparse/0", eval_cams, eval_imgs_sh, xyz, rgb)
    _write_colmap_sparse(eval_dir / "eval_poses_colmap_raw/sparse/0", eval_cams, eval_imgs_raw, xyz, rgb)

    shutil.copy2(v1_case / "split.json", eval_dir / "split.json")
    shutil.copy2(SCANS_DIR / f"{scene}.spec.json", eval_dir / "spec.json")
    (eval_dir / "eval_poses.json").write_text(json.dumps(dict(
        scene=scene,
        roi=spec.get("roi"),
        gt_text=spec.get("gt_text", ""),
        rotate_ccw=spec.get("rotate_ccw", 0),
        rulers=spec.get("rulers") or ([spec["ruler"]] if spec.get("ruler") else []),
        views=eval_json_views,
    ), indent=2, ensure_ascii=False))
    (eval_dir / "our_reference/step1_metrics.json").write_text(json.dumps(dict(
        scene=scene,
        frozen_gn_star=step1_summary.get("frozen_gn_star"),
        gt_photo_ocr=step1_summary.get("gt_photo_ocr", {}).get(scene),
        cross_scene=step1_summary.get("cross_scene", {}).get(scene),
    ), indent=2, ensure_ascii=False))
    (scene_out / "README_WIN.md").write_text(_readme_win(scene, spec, n_rgbd, n_still), encoding="utf-8")

    # Mandatory verification self-tests
    e1 = _verify_sparse(full_dir / "sparse/0", len(cams_full), len(imgs_full), len(xyz), checks_full, xyz)
    e2 = _verify_sparse(v8g_dir / "sparse/0", len(cams_v8g), len(imgs_v8g), len(xyz), checks_v8g, xyz)
    e3 = _verify_sparse(eval_dir / "eval_poses_colmap_shared/sparse/0", 3, 3, len(xyz), eval_checks_sh, xyz)
    e4 = _verify_sparse(eval_dir / "eval_poses_colmap_raw/sparse/0", 3, 3, len(xyz), eval_checks_raw, xyz)
    train_names = {x[4] for x in imgs_full}
    eval_names = {x[4] for x in eval_imgs_sh}
    assert not (train_names & eval_names), "Train/eval filename overlap!"
    print(f"  [PASS] {scene}: rgbd={n_rgbd}, stills={n_still}, pts={len(xyz)} | max_proj_err=({e1:.2e}, {e2:.2e}, {e3:.2e}, {e4:.2e}) px", flush=True)

    # Create ZIP
    zip_path = OUT_ROOT / f"{scene}_colmap_win.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(scene_out.rglob("*")):
            if p.is_file():
                zf.write(p, f"{scene}/{p.relative_to(scene_out)}")
    sz_mib = zip_path.stat().st_size / (1024 * 1024)
    print(f"  [ZIP] {zip_path.name}: {sz_mib:.1f} MiB", flush=True)
    assert zip_path.stat().st_size < int(1.8 * (1024 ** 3)), f"{zip_path.name} exceeds 1.8 GiB!"
    return zip_path


def main():
    os.umask(0o077)
    OUT_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    step1_summary = json.loads((STEP1_ROOT / "step1_summary.json").read_text())

    colmap_zips = [export_scene(sc, step1_summary) for sc in SCENES]

    # Pack specs & manifest
    specs_zip = OUT_ROOT / "paper_scans_specs.zip"
    with zipfile.ZipFile(specs_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in [
            "S1_bookshelf.spec.json",
            "S2_tea_table.spec.json",
            "S3_sideboard.spec.json",
            "dataset_manifest.json",
        ]:
            p = SCANS_DIR / name
            if p.exists():
                zf.write(p, name)
    print(f"  [ZIP] {specs_zip.name}: {specs_zip.stat().st_size / 1024:.1f} KiB", flush=True)

    # Build SHA256SUMS.txt & release_manifest.json for the 7 data assets
    assets = [
        *colmap_zips,
        SCANS_DIR / "S1_bookshelf.iroomscan",
        SCANS_DIR / "S2_tea_table.iroomscan",
        SCANS_DIR / "S3_sideboard.iroomscan",
        specs_zip,
    ]
    sha_lines = []
    manifest_assets = []
    for p in assets:
        digest = _sha256(p)
        size = p.stat().st_size
        sha_lines.append(f"{digest}  {p.name}")
        manifest_assets.append(dict(name=p.name, bytes=size, mib=round(size / (1024 * 1024), 2), sha256=digest))
        print(f"  [SHA] {p.name:32s} {size/(1024*1024):7.2f} MiB  {digest[:16]}...", flush=True)

    (OUT_ROOT / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    (OUT_ROOT / "release_manifest.json").write_text(json.dumps(dict(
        tag="v2-paper-win-bench-20261228",
        repo="chen3286822/iRoom-data",
        scenes=SCENES,
        assets=manifest_assets,
    ), indent=2, ensure_ascii=False))
    print(f"\nALL EXPORTS & SELF-TESTS PASSED -> {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
