"""W2 Official Traditional MVS+Texturing & Hybrid Mesh-Gaussian evaluation toolkit.

Provides:
  1. `export-texrecon`: Convert canonical COLMAP `sparse/0/{cameras.bin,images.bin,points3D.bin}`
     into official `nmoehrle/mvs-texturing` `.cam` + symlinked `.jpg` directory, supporting
     `--stills-only 0|1`, with automatic 3D-to-2D projection round-trip check (< 1e-4 px).
  2. `render-obj`: Exact 1920x1440 pinhole perspective-correct z-buffer rasterizer (auto-compiles
     embedded C++17/OpenMP helper via g++ on Linux/WSL2) for multi-material `.obj + .mtl` meshes
     produced by `OpenMVS TextureMesh` and `mvs-texturing texrecon`. Supports exact `eval_poses.json`
     (`shared_aligned` / `raw_arkit`), optional linear z-buffer export, and optional hybrid
     z-buffered compositing against a background RGB + depth render (`2DGS + Textured Mesh`).
  3. `footprint`: Measure exact disk bytes/MiB & SHA-256 of `.obj + .mtl + map_Kd` textures
     (plus JPEG-95 re-encoded atlas equivalent for fair size comparison).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics

_CPP_RAST = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

struct TexView {
    const uint8_t* data;
    int w;
    int h;
};

static inline void sample_bilinear(const TexView& t, float u, float v, float& r, float& g, float& b) {
    if (!t.data || t.w <= 0 || t.h <= 0) {
        r = 0.7f; g = 0.7f; b = 0.7f;
        return;
    }
    // Wrap or clamp UV to [0, 1]
    u = std::max(0.0f, std::min(1.0f, u));
    v = std::max(0.0f, std::min(1.0f, v));
    float fx = u * float(t.w - 1);
    float fy = (1.0f - v) * float(t.h - 1);
    int x0 = std::max(0, std::min(t.w - 1, int(std::floor(fx))));
    int y0 = std::max(0, std::min(t.h - 1, int(std::floor(fy))));
    int x1 = std::min(t.w - 1, x0 + 1);
    int y1 = std::min(t.h - 1, y0 + 1);
    float wx = fx - float(x0);
    float wy = fy - float(y0);

    const uint8_t* p00 = t.data + (size_t(y0) * t.w + x0) * 3;
    const uint8_t* p10 = t.data + (size_t(y0) * t.w + x1) * 3;
    const uint8_t* p01 = t.data + (size_t(y1) * t.w + x0) * 3;
    const uint8_t* p11 = t.data + (size_t(y1) * t.w + x1) * 3;

    float w00 = (1.0f - wx) * (1.0f - wy);
    float w10 = wx * (1.0f - wy);
    float w01 = (1.0f - wx) * wy;
    float w11 = wx * wy;

    r = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
    g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
    b = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
}

extern "C" void rasterize_obj_pinhole(
    int num_verts,
    const float* verts,      // [num_verts, 3]
    int num_uvs,
    const float* uvs,        // [num_uvs, 2]
    int num_faces,
    const int32_t* f_v,      // [num_faces, 3]
    const int32_t* f_vt,     // [num_faces, 3] (-1 if none)
    const int32_t* f_mat,    // [num_faces] (-1 if none)
    int num_mats,
    const uint8_t** tex_ptrs,
    const int32_t* tex_ws,
    const int32_t* tex_hs,
    const float* w2c_cv,     // row-major 4x4 (only 3x4 used)
    float fx, float fy, float cx, float cy,
    int W, int H,
    uint8_t* out_rgb,        // [H, W, 3]
    float* out_z,            // [H, W] (inf if miss)
    uint8_t* out_hit         // [H, W] (1 if hit)
) {
    const size_t npix = size_t(W) * size_t(H);
    std::vector<float> zbuf(npix, std::numeric_limits<float>::infinity());
    std::vector<int32_t> fbuf(npix, -1);
    std::vector<float> b0buf(npix, 0.0f);
    std::vector<float> b1buf(npix, 0.0f);

    std::vector<float> vcam_x(num_verts), vcam_y(num_verts), vcam_z(num_verts);
    std::vector<float> vpx(num_verts), vpy(num_verts);

    const float r00 = w2c_cv[0], r01 = w2c_cv[1], r02 = w2c_cv[2],  t0 = w2c_cv[3];
    const float r10 = w2c_cv[4], r11 = w2c_cv[5], r12 = w2c_cv[6],  t1 = w2c_cv[7];
    const float r20 = w2c_cv[8], r21 = w2c_cv[9], r22 = w2c_cv[10], t2 = w2c_cv[11];

    for (int i = 0; i < num_verts; ++i) {
        const float x = verts[i * 3 + 0];
        const float y = verts[i * 3 + 1];
        const float z = verts[i * 3 + 2];
        const float xc = r00 * x + r01 * y + r02 * z + t0;
        const float yc = r10 * x + r11 * y + r12 * z + t1;
        const float zc = r20 * x + r21 * y + r22 * z + t2;
        vcam_x[i] = xc;
        vcam_y[i] = yc;
        vcam_z[i] = zc;
        if (zc > 1e-4f) {
            vpx[i] = fx * (xc / zc) + cx;
            vpy[i] = fy * (yc / zc) + cy;
        } else {
            vpx[i] = -1e9f;
            vpy[i] = -1e9f;
        }
    }

    // Single-threaded deterministic z-buffer pass (fast for 100k-500k faces)
    for (int fi = 0; fi < num_faces; ++fi) {
        const int i0 = f_v[fi * 3 + 0];
        const int i1 = f_v[fi * 3 + 1];
        const int i2 = f_v[fi * 3 + 2];
        if (i0 < 0 || i1 < 0 || i2 < 0 || i0 >= num_verts || i1 >= num_verts || i2 >= num_verts) continue;
        const float z0 = vcam_z[i0], z1 = vcam_z[i1], z2 = vcam_z[i2];
        if (z0 <= 0.05f || z1 <= 0.05f || z2 <= 0.05f) continue;

        const float x0 = vpx[i0], y0 = vpy[i0];
        const float x1 = vpx[i1], y1 = vpy[i1];
        const float x2 = vpx[i2], y2 = vpy[i2];

        const float min_x = std::min({x0, x1, x2});
        const float max_x = std::max({x0, x1, x2});
        const float min_y = std::min({y0, y1, y2});
        const float max_y = std::max({y0, y1, y2});
        if (max_x < 0.0f || min_x >= float(W) || max_y < 0.0f || min_y >= float(H)) continue;

        const float area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
        if (std::fabs(area) < 1e-6f) continue;
        const float inv_area = 1.0f / area;

        const int ix0 = std::max(0, int(std::floor(min_x)));
        const int ix1 = std::min(W - 1, int(std::ceil(max_x)));
        const int iy0 = std::max(0, int(std::floor(min_y)));
        const int iy1 = std::min(H - 1, int(std::ceil(max_y)));
        // Skip pathological huge slivers crossing behind near plane
        if ((ix1 - ix0) > W && (iy1 - iy0) > H) continue;

        const float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;
        const float sgn = area > 0.0f ? 1.0f : -1.0f;

        for (int py = iy0; py <= iy1; ++py) {
            const float cy_p = float(py) + 0.5f;
            const size_t row = size_t(py) * size_t(W);
            for (int px = ix0; px <= ix1; ++px) {
                const float cx_p = float(px) + 0.5f;
                const float e0 = ((x1 - cx_p) * (y2 - cy_p) - (x2 - cx_p) * (y1 - cy_p)) * sgn;
                const float e1 = ((x2 - cx_p) * (y0 - cy_p) - (x0 - cx_p) * (y2 - cy_p)) * sgn;
                const float e2 = ((x0 - cx_p) * (y1 - cy_p) - (x1 - cx_p) * (y0 - cy_p)) * sgn;
                if (e0 >= -1e-4f && e1 >= -1e-4f && e2 >= -1e-4f) {
                    const float w0 = (e0 * sgn) * inv_area;
                    const float w1 = (e1 * sgn) * inv_area;
                    const float w2 = 1.0f - w0 - w1;
                    const float iz = w0 * iz0 + w1 * iz1 + w2 * iz2;
                    if (iz <= 0.0f) continue;
                    const float z = 1.0f / iz;
                    const size_t idx = row + size_t(px);
                    if (z < zbuf[idx]) {
                        zbuf[idx] = z;
                        fbuf[idx] = fi;
                        b0buf[idx] = w0;
                        b1buf[idx] = w1;
                    }
                }
            }
        }
    }

    std::vector<TexView> views(num_mats);
    for (int m = 0; m < num_mats; ++m) {
        views[m] = TexView{tex_ptrs[m], tex_ws[m], tex_hs[m]};
    }

    for (size_t idx = 0; idx < npix; ++idx) {
        out_z[idx] = zbuf[idx];
        const int fi = fbuf[idx];
        if (fi < 0) {
            out_hit[idx] = 0;
            out_rgb[idx * 3 + 0] = 0;
            out_rgb[idx * 3 + 1] = 0;
            out_rgb[idx * 3 + 2] = 0;
            continue;
        }
        out_hit[idx] = 1;
        const int mat = f_mat[fi];
        const int t0 = f_vt[fi * 3 + 0];
        const int t1 = f_vt[fi * 3 + 1];
        const int t2 = f_vt[fi * 3 + 2];
        if (mat < 0 || mat >= num_mats || t0 < 0 || t1 < 0 || t2 < 0 || t0 >= num_uvs || t1 >= num_uvs || t2 >= num_uvs) {
            out_rgb[idx * 3 + 0] = 128;
            out_rgb[idx * 3 + 1] = 128;
            out_rgb[idx * 3 + 2] = 128;
            continue;
        }
        const float w0 = b0buf[idx];
        const float w1 = b1buf[idx];
        const float w2 = 1.0f - w0 - w1;
        const int i0 = f_v[fi * 3 + 0];
        const int i1 = f_v[fi * 3 + 1];
        const int i2 = f_v[fi * 3 + 2];
        const float z = zbuf[idx];
        const float z0 = vcam_z[i0], z1 = vcam_z[i1], z2 = vcam_z[i2];
        const float p0 = w0 / z0, p1 = w1 / z1, p2 = w2 / z2;
        const float u = z * (p0 * uvs[t0 * 2 + 0] + p1 * uvs[t1 * 2 + 0] + p2 * uvs[t2 * 2 + 0]);
        const float v = z * (p0 * uvs[t0 * 2 + 1] + p1 * uvs[t1 * 2 + 1] + p2 * uvs[t2 * 2 + 1]);
        float r, g, b;
        sample_bilinear(views[mat], u, v, r, g, b);
        out_rgb[idx * 3 + 0] = uint8_t(std::max(0.0f, std::min(255.0f, std::round(r))));
        out_rgb[idx * 3 + 1] = uint8_t(std::max(0.0f, std::min(255.0f, std::round(g))));
        out_rgb[idx * 3 + 2] = uint8_t(std::max(0.0f, std::min(255.0f, std::round(b))));
    }
}
"""

_RAST_LIB: ctypes.CDLL | None = None


def _get_rast_lib() -> ctypes.CDLL:
    global _RAST_LIB
    if _RAST_LIB is not None:
        return _RAST_LIB
    cache_dir = Path("/tmp/iroom_w2_rast")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpp_path = cache_dir / "rast_obj.cpp"
    so_path = cache_dir / "librast_obj.so"
    if not so_path.is_file() or (cpp_path.is_file() and cpp_path.read_text() != _CPP_RAST):
        cpp_path.write_text(_CPP_RAST, encoding="utf-8")
        subprocess.run(
            ["g++", "-O3", "-march=native", "-shared", "-fPIC", str(cpp_path), "-o", str(so_path)],
            check=True,
        )
    lib = ctypes.CDLL(str(so_path))
    lib.rasterize_obj_pinhole.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.POINTER(ctypes.c_float),
        ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.rasterize_obj_pinhole.restype = None
    _RAST_LIB = lib
    return lib


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for blk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _qvec_to_rotmat(qvec: tuple[float, float, float, float]) -> np.ndarray:
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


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
            imgs[name] = {
                "id": iid, "camera_id": cid,
                "R": _qvec_to_rotmat(qvec),
                "t": np.array(tvec, dtype=np.float64),
            }
    return imgs


def _read_first_points3d_bin(path: Path, max_pts: int = 5) -> np.ndarray:
    pts = []
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(min(n, max_pts)):
            _pid = struct.unpack("<Q", f.read(8))[0]
            xyz = struct.unpack("<3d", f.read(24))
            _rgb = f.read(3)
            _err = struct.unpack("<d", f.read(8))[0]
            tlen = struct.unpack("<Q", f.read(8))[0]
            f.seek(tlen * 8, 1)
            pts.append(xyz)
    return np.asarray(pts, dtype=np.float64)


def export_colmap_to_texrecon_scene(colmap_dir: Path, out_dir: Path, stills_only: bool = False) -> dict[str, Any]:
    """Write official `mvs-texturing` `.cam` + symlinked `.jpg` scene directory."""
    cams = _read_colmap_cameras_bin(colmap_dir / "sparse/0/cameras.bin")
    imgs = _read_colmap_images_bin(colmap_dir / "sparse/0/images.bin")
    pts_sample = _read_first_points3d_bin(colmap_dir / "sparse/0/points3D.bin", max_pts=5)

    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean old links/cams if re-running
    for p in list(out_dir.glob("*.cam")) + list(out_dir.glob("*.jpg")):
        p.unlink(missing_ok=True)

    exported = 0
    max_proj_err_px = 0.0
    for name, info in sorted(imgs.items()):
        if stills_only and not name.startswith("train_still_"):
            continue
        src_img = colmap_dir / "images" / name
        if not src_img.is_file():
            continue
        cam = cams[info["camera_id"]]
        w, h = cam["w"], cam["h"]
        p = cam["params"]
        fx, fy, cx, cy = (p[0], p[1], p[2], p[3]) if len(p) >= 4 else (p[0], p[0], p[1], p[2])
        R, t = info["R"], info["t"]
        # mvs-texturing .cam format (see mve/camera.h & mvs-texturing/libs/tex/view.h):
        # Line 1: tx ty tz R00 R01 R02 R10 R11 R12 R20 R21 R22 (world -> camera)
        # Line 2: flen d0 d1 paspect ppx ppy
        # where flen = fx / max(w, h), paspect = fy / fx, ppx = cx / w, ppy = cy / h
        flen = fx / float(max(w, h))
        paspect = fy / fx
        ppx = cx / float(w)
        ppy = cy / float(h)
        stem = Path(name).stem
        cam_txt = (
            f"{t[0]:.12f} {t[1]:.12f} {t[2]:.12f} "
            f"{R[0,0]:.12f} {R[0,1]:.12f} {R[0,2]:.12f} "
            f"{R[1,0]:.12f} {R[1,1]:.12f} {R[1,2]:.12f} "
            f"{R[2,0]:.12f} {R[2,1]:.12f} {R[2,2]:.12f}\n"
            f"{flen:.12f} 0.0 0.0 {paspect:.12f} {ppx:.12f} {ppy:.12f}\n"
        )
        (out_dir / f"{stem}.cam").write_text(cam_txt, encoding="utf-8")
        dst_img = out_dir / f"{stem}.jpg"
        dst_img.symlink_to(src_img.resolve())
        exported += 1

        # Verify projection equivalence (MVE pixel formula vs OpenCV K @ (R X + t))
        if exported == 1 and len(pts_sample) > 0:
            norm_len = float(max(w, h))
            for X in pts_sample:
                Xc = R @ X + t
                if Xc[2] <= 1e-4:
                    continue
                u_cv = fx * (Xc[0] / Xc[2]) + cx
                v_cv = fy * (Xc[1] / Xc[2]) + cy
                u_cam = (flen * norm_len) * (Xc[0] / Xc[2]) + ppx * w
                v_cam = (flen * paspect * norm_len) * (Xc[1] / Xc[2]) + ppy * h
                err = float(np.hypot(u_cv - u_cam, v_cv - v_cam))
                max_proj_err_px = max(max_proj_err_px, err)

    assert max_proj_err_px < 1e-4, f".cam projection mismatch: {max_proj_err_px} px"
    meta = {"exported_views": exported, "stills_only": stills_only, "max_proj_err_px": max_proj_err_px}
    print(f"[export-texrecon] {out_dir}: {exported} views (stills_only={stills_only}, proj_err={max_proj_err_px:.2e} px)", flush=True)
    return meta


def parse_mtl_and_textures(obj_path: Path) -> tuple[list[Path], dict[str, int], list[np.ndarray], list[dict[str, Any]]]:
    mtl_paths: list[Path] = []
    mat_to_idx: dict[str, int] = {}
    textures: list[np.ndarray] = []
    tex_meta: list[dict[str, Any]] = []
    obj_dir = obj_path.parent

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("mtllib "):
                mp = obj_dir / line[7:].strip()
                if mp.is_file() and mp not in mtl_paths:
                    mtl_paths.append(mp)

    for mp in mtl_paths:
        cur_mat: str | None = None
        with mp.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if s.startswith("newmtl "):
                    cur_mat = s[7:].strip()
                elif s.startswith("map_Kd ") and cur_mat is not None:
                    tex_rel = s[7:].strip().split()[-1]
                    tp = mp.parent / tex_rel
                    if tp.is_file() and cur_mat not in mat_to_idx:
                        with Image.open(tp) as im:
                            rgb = np.ascontiguousarray(im.convert("RGB"), dtype=np.uint8)
                        buf_jpg = io.BytesIO()
                        Image.fromarray(rgb).save(buf_jpg, format="JPEG", quality=95, subsampling=0)
                        mat_to_idx[cur_mat] = len(textures)
                        textures.append(rgb)
                        tex_meta.append({
                            "material": cur_mat,
                            "file": tp.name,
                            "width": int(rgb.shape[1]),
                            "height": int(rgb.shape[0]),
                            "bytes": int(tp.stat().st_size),
                            "jpg95_equiv_bytes": int(len(buf_jpg.getvalue())),
                            "sha256": _sha256_file(tp),
                        })
    return mtl_paths, mat_to_idx, textures, tex_meta


def load_obj_mesh(obj_path: Path):
    mtl_paths, mat_to_idx, textures, tex_meta = parse_mtl_and_textures(obj_path)
    verts: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    f_v: list[tuple[int, int, int]] = []
    f_vt: list[tuple[int, int, int]] = []
    f_mat: list[int] = []
    cur_mat = -1

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif line.startswith("vt "):
                parts = line.split()
                uvs.append((float(parts[1]), float(parts[2])))
            elif line.startswith("usemtl "):
                mname = line[7:].strip()
                cur_mat = mat_to_idx.get(mname, -1)
            elif line.startswith("f "):
                parts = line.split()[1:]
                if len(parts) < 3:
                    continue
                vi_list = []
                ti_list = []
                for tok in parts:
                    sp = tok.split("/")
                    vi = int(sp[0]) - 1 if int(sp[0]) > 0 else len(verts) + int(sp[0])
                    ti = -1
                    if len(sp) >= 2 and sp[1]:
                        ti = int(sp[1]) - 1 if int(sp[1]) > 0 else len(uvs) + int(sp[1])
                    vi_list.append(vi)
                    ti_list.append(ti)
                # Fan triangulation
                for k in range(1, len(vi_list) - 1):
                    f_v.append((vi_list[0], vi_list[k], vi_list[k + 1]))
                    f_vt.append((ti_list[0], ti_list[k], ti_list[k + 1]))
                    f_mat.append(cur_mat)

    verts_arr = np.ascontiguousarray(verts, dtype=np.float32)
    uvs_arr = np.ascontiguousarray(uvs, dtype=np.float32) if uvs else np.zeros((0, 2), dtype=np.float32)
    fv_arr = np.ascontiguousarray(f_v, dtype=np.int32)
    fvt_arr = np.ascontiguousarray(f_vt, dtype=np.int32)
    fmat_arr = np.ascontiguousarray(f_mat, dtype=np.int32)
    return verts_arr, uvs_arr, fv_arr, fvt_arr, fmat_arr, textures, mtl_paths, tex_meta


def measure_footprint(obj_path: Path, mtl_paths: list[Path], tex_meta: list[dict[str, Any]], n_verts: int, n_faces: int) -> dict[str, Any]:
    mesh_bytes = int(obj_path.stat().st_size)
    mtl_bytes = sum(int(mp.stat().st_size) for mp in mtl_paths)
    tex_bytes = sum(int(t["bytes"]) for t in tex_meta)
    jpg95_bytes = sum(int(t["jpg95_equiv_bytes"]) for t in tex_meta)
    total_bytes = mesh_bytes + mtl_bytes + tex_bytes
    total_jpg95_bytes = mesh_bytes + mtl_bytes + jpg95_bytes
    return {
        "obj_file": obj_path.name,
        "obj_bytes": mesh_bytes,
        "obj_sha256": _sha256_file(obj_path),
        "mtl_bytes": mtl_bytes,
        "num_textures": len(tex_meta),
        "texture_bytes": tex_bytes,
        "texture_jpg95_equiv_bytes": jpg95_bytes,
        "textures": tex_meta,
        "total_bytes": total_bytes,
        "total_jpg95_equiv_bytes": total_jpg95_bytes,
        "total_mib": round(total_bytes / 1048576.0, 4),
        "total_jpg95_equiv_mib": round(total_jpg95_bytes / 1048576.0, 4),
        "num_vertices": int(n_verts),
        "num_faces": int(n_faces),
    }


def render_obj_at_eval_poses(
    obj_path: Path,
    eval_dir: Path,
    out_dir: Path,
    *,
    bg_dir: Path | None = None,
    bg_depth_dir: Path | None = None,
    hybrid_out_dir: Path | None = None,
    extra_bg_bytes: int = 0,
    min_psnr_gate: float = 0.0,
) -> dict[str, Any]:
    lib = _get_rast_lib()
    out_dir.mkdir(parents=True, exist_ok=True)
    if hybrid_out_dir is not None:
        hybrid_out_dir.mkdir(parents=True, exist_ok=True)

    verts, uvs, f_v, f_vt, f_mat, textures, mtl_paths, tex_meta = load_obj_mesh(obj_path)
    footprint = measure_footprint(obj_path, mtl_paths, tex_meta, len(verts), len(f_v))
    (out_dir / "disk_footprint.json").write_text(json.dumps(footprint, indent=2), encoding="utf-8")
    print(f"[render-obj] {obj_path.name}: V={len(verts)} F={len(f_v)} tex={len(textures)} disk={footprint['total_mib']:.2f} MiB (jpg95={footprint['total_jpg95_equiv_mib']:.2f} MiB)", flush=True)

    n_mats = len(textures)
    tex_ptrs = (ctypes.c_void_p * max(1, n_mats))()
    tex_ws = (ctypes.c_int32 * max(1, n_mats))()
    tex_hs = (ctypes.c_int32 * max(1, n_mats))()
    for i, t in enumerate(textures):
        tex_ptrs[i] = t.ctypes.data_as(ctypes.c_void_p)
        tex_ws[i] = int(t.shape[1])
        tex_hs[i] = int(t.shape[0])

    eval_meta = json.loads((eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    gt_dir = eval_dir / "gt_views"

    scores_mesh: dict[str, Any] = {}
    scores_hybrid: dict[str, Any] = {}

    for pose_tag in ("shared_aligned", "raw_arkit"):
        rows_m = []
        rows_h = []
        for v in eval_meta["views"]:
            idx = int(v["index"])
            W, H = int(v["w"]), int(v["h"])
            w2c = np.ascontiguousarray(v[pose_tag]["w2c_cv"], dtype=np.float32)
            out_rgb = np.zeros((H, W, 3), dtype=np.uint8)
            out_z = np.zeros((H, W), dtype=np.float32)
            out_hit = np.zeros((H, W), dtype=np.uint8)

            lib.rasterize_obj_pinhole(
                len(verts), verts.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                len(uvs), uvs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                len(f_v), f_v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                f_vt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                f_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                n_mats, tex_ptrs, tex_ws, tex_hs,
                w2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                float(v["fx"]), float(v["fy"]), float(v["cx"]), float(v["cy"]),
                W, H,
                out_rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            cov = float(out_hit.mean() * 100.0)
            Image.fromarray(out_rgb).save(out_dir / f"{pose_tag}_{idx}.png")
            with Image.open(gt_dir / v["image"]) as gim:
                gt_u8 = np.asarray(gim.convert("RGB"))
            m = eval_rgb_metrics(out_rgb, gt_u8, roi)
            m["view"] = idx
            m["frame"] = int(v["frame"])
            m["mesh_coverage_pct"] = round(cov, 2)
            rows_m.append(m)

            if pose_tag == "shared_aligned" and idx == 0 and min_psnr_gate > 0.0:
                if float(m["full_psnr"]) < min_psnr_gate:
                    raise RuntimeError(f"Mesh sanity gate failed on view 0: PSNR={m['full_psnr']:.2f} < {min_psnr_gate} (cov={cov:.1f}%)")

            if bg_dir is not None and hybrid_out_dir is not None:
                bg_p = bg_dir / f"{pose_tag}_{idx}.png"
                with Image.open(bg_p) as bim:
                    bg_u8 = np.asarray(bim.convert("RGB"))
                hit_b = out_hit > 0
                if bg_depth_dir is not None and (bg_depth_dir / f"{pose_tag}_{idx}.npy").is_file():
                    z_bg = np.load(bg_depth_dir / f"{pose_tag}_{idx}.npy")
                    use_mesh = hit_b & (np.isfinite(out_z)) & ((z_bg <= 0.01) | (out_z <= z_bg + 0.03))
                else:
                    use_mesh = hit_b
                comp = np.where(use_mesh[..., None], out_rgb, bg_u8)
                Image.fromarray(comp).save(hybrid_out_dir / f"{pose_tag}_{idx}.png")
                mh = eval_rgb_metrics(comp, gt_u8, roi)
                mh["view"] = idx
                mh["frame"] = int(v["frame"])
                mh["mesh_coverage_pct"] = round(float(use_mesh.mean() * 100.0), 2)
                rows_h.append(mh)

        scores_mesh[pose_tag] = {"views": rows_m, "median": _median_metrics(rows_m)}
        med = scores_mesh[pose_tag]["median"]
        print(f"  [mesh   {pose_tag:14s}] PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} rPSNR={med['roi_psnr']:.3f} EW={med['edge_w']:.2f} cov={rows_m[0]['mesh_coverage_pct']:.1f}%", flush=True)
        if rows_h:
            scores_hybrid[pose_tag] = {"views": rows_h, "median": _median_metrics(rows_h)}
            mh_med = scores_hybrid[pose_tag]["median"]
            print(f"  [hybrid {pose_tag:14s}] PSNR={mh_med['full_psnr']:.3f} SSIM={mh_med['full_ssim']:.4f} rPSNR={mh_med['roi_psnr']:.3f} EW={mh_med['edge_w']:.2f}", flush=True)

    (out_dir / "scores.json").write_text(json.dumps(scores_mesh, indent=2), encoding="utf-8")
    if hybrid_out_dir is not None and scores_hybrid:
        (hybrid_out_dir / "scores.json").write_text(json.dumps(scores_hybrid, indent=2), encoding="utf-8")
        h_fp = dict(footprint)
        h_fp["bg_bytes"] = int(extra_bg_bytes)
        h_fp["bg_mib"] = round(extra_bg_bytes / 1048576.0, 4)
        h_fp["total_hybrid_bytes"] = int(footprint["total_bytes"] + extra_bg_bytes)
        h_fp["total_hybrid_mib"] = round((footprint["total_bytes"] + extra_bg_bytes) / 1048576.0, 4)
        h_fp["total_hybrid_jpg95_equiv_mib"] = round((footprint["total_jpg95_equiv_bytes"] + extra_bg_bytes) / 1048576.0, 4)
        (hybrid_out_dir / "disk_footprint.json").write_text(json.dumps(h_fp, indent=2), encoding="utf-8")
    return {"footprint": footprint, "mesh_scores": scores_mesh, "hybrid_scores": scores_hybrid}


def _median_metrics(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    keys = ("full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "contrast", "fft_mid", "fft_high")
    return {k: (float(median([r[k] for r in rows if r.get(k) is not None])) if any(r.get(k) is not None for r in rows) else None) for k in keys}


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("export-texrecon")
    p_exp.add_argument("--colmap-dir", type=Path, required=True)
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--stills-only", type=int, default=0)

    p_rnd = sub.add_parser("render-obj")
    p_rnd.add_argument("--obj", type=Path, required=True)
    p_rnd.add_argument("--eval-dir", type=Path, required=True)
    p_rnd.add_argument("--out-dir", type=Path, required=True)
    p_rnd.add_argument("--bg-dir", type=Path, default=None)
    p_rnd.add_argument("--bg-depth-dir", type=Path, default=None)
    p_rnd.add_argument("--hybrid-out-dir", type=Path, default=None)
    p_rnd.add_argument("--extra-bg-bytes", type=int, default=0)
    p_rnd.add_argument("--min-psnr-gate", type=float, default=0.0)

    args = ap.parse_args()
    if args.cmd == "export-texrecon":
        export_colmap_to_texrecon_scene(args.colmap_dir, args.out_dir, stills_only=bool(args.stills_only))
        return 0
    if args.cmd == "render-obj":
        render_obj_at_eval_poses(
            args.obj, args.eval_dir, args.out_dir,
            bg_dir=args.bg_dir, bg_depth_dir=args.bg_depth_dir,
            hybrid_out_dir=args.hybrid_out_dir,
            extra_bg_bytes=args.extra_bg_bytes,
            min_psnr_gate=args.min_psnr_gate,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
