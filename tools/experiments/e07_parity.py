"""E07 Cross-Platform Micro-Input FP32 Parity Verifier (experiments.md Rule 4 & E07).

Independently computes in pure FP32 NumPy:
  1. 3DGS + Surfel projection (mean2d, radius, zCam, conic, opacity, SH3 color, normalCam)
  2. Ray-plane bilinear per-splat texture sampling + tiled rasterization (RGB, alpha, depth, free-space, tight, normal)
  3. Scalar losses (L1 + 5x5 SSIM + EdgeAwareLogL1 depth + free-space + tight + normal + surf-normal + scale reg)
  4. Finite-difference FP32 gradients (all 6 parameter groups: pos, scale, rot, opac, sh, tex)
  5. Single Adam + Sparse Tex Adam step update

Verifies every stage against MetalE03Trainer `--mode parity` (or any portable Windows/CUDA backend dump)
within experiments.md Rule 4 tolerance: atol=1e-5, rtol=1e-4.
"""

import argparse
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _sigmoid(x):
    return np.float32(1.0) / (np.float32(1.0) + np.exp(np.clip(-np.asarray(x, np.float32), -40.0, 40.0)))


def _quat_to_mat(q):
    q = np.asarray(q, dtype=np.float32)
    q = q / max(np.float32(1e-7), np.float32(np.linalg.norm(q)))
    w, x, y, z = q
    # Columns matching MSL quatToMat
    c0 = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dtype=np.float32)
    c1 = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dtype=np.float32)
    c2 = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dtype=np.float32)
    return np.stack([c0, c1, c2], axis=1)


def _sh_basis(d):
    x, y, z = np.float32(d[0]), np.float32(d[1]), np.float32(d[2])
    xx, yy, zz = x * x, y * y, z * z
    return np.array([
        0.2820947918,
        -0.4886025119 * y,
        0.4886025119 * z,
        -0.4886025119 * x,
        1.0925484306 * x * y,
        -1.0925484306 * y * z,
        0.3153915653 * (2.0 * zz - xx - yy),
        -1.0925484306 * x * z,
        0.5462742153 * (xx - yy),
        -0.5900435899 * y * (3.0 * xx - yy),
        2.8906114426 * x * y * z,
        -0.4570457995 * y * (4.0 * zz - xx - yy),
        0.3731763326 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
        -0.4570457995 * x * (4.0 * zz - xx - yy),
        1.4453057213 * z * (xx - yy),
        -0.5900435899 * x * (xx - 3.0 * yy),
    ], dtype=np.float32)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return np.float32(t * t * (3.0 - 2.0 * t))


def reference_forward(pos, scale, rot, opac, sh, tex, w=16, h=16, tex_res=4):
    """Exact FP32 NumPy mirror of MetalE03Shaders.metal forward projection, rasterization & losses."""
    n = pos.shape[0]
    fx = fy = np.float32(24.0)
    cx = cy = np.float32(8.0)

    # Synthetic micro-input target matching MetalE03Trainer.swift
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    gt_rgb = np.stack([0.2 + 0.6 * xx / w, 0.3 + 0.5 * yy / h, np.full_like(xx, 0.72)], axis=-1).astype(np.float32)
    edge_w = np.full((h, w), 0.75, dtype=np.float32)
    gt_depth = (1.65 + 0.05 * (xx - w / 2.0) / w).astype(np.float32)
    gt_mask = np.ones((h, w), dtype=np.uint8)
    n_gt_vec = np.array([0.15, -0.1, 0.98], dtype=np.float32)
    n_gt_vec /= np.linalg.norm(n_gt_vec)
    gt_norm = np.broadcast_to(n_gt_vec, (h, w, 3)).copy()
    gt_planar = np.ones((h, w), dtype=np.float32)

    # 1. Project splats
    projs = []
    tfs = []
    for i in range(n):
        p = pos[i].astype(np.float32)
        z = np.float32(-p[2])
        op = _sigmoid(opac[i])
        u_px = fx * (p[0] / z) + cx
        v_px = cy - fy * (p[1] / z)
        ls = np.clip(scale[i].astype(np.float32), -12.0, 2.0)
        sc = np.exp(ls)
        R = _quat_to_mat(rot[i])
        M = R * sc[None, :]

        x_min, x_max = (0.0 - cx) / fx, (w - cx) / fx
        pad_x = 0.15 * (x_max - x_min)
        y_min, y_max = (cy - h) / fy, cy / fy
        pad_y = 0.15 * (y_max - y_min)
        tx = np.clip(p[0] / z, x_min - pad_x, x_max + pad_x) * z
        ty = np.clip(p[1] / z, y_min - pad_y, y_max + pad_y) * z
        j0 = np.array([fx / z, 0.0, fx * tx / (z * z)], dtype=np.float32)
        j1 = np.array([0.0, -fy / z, -fy * ty / (z * z)], dtype=np.float32)
        a0 = j0 @ M
        a1 = j1 @ M
        cov_a = float(np.dot(a0, a0)) + 0.3
        cov_b = float(np.dot(a0, a1))
        cov_d = float(np.dot(a1, a1)) + 0.3
        det = cov_a * cov_d - cov_b * cov_b
        inv_det = 1.0 / det
        conic = np.array([cov_d * inv_det, -cov_b * inv_det, cov_a * inv_det], dtype=np.float32)
        mid = 0.5 * (cov_a + cov_d)
        disc = math.sqrt(max(0.0, mid * mid - det))
        radius = min(220.0, math.ceil(3.0 * math.sqrt(max(0.1, mid + disc))))

        # SH3 color (view = identity, viewDir = normalize(pos))
        vdir = p / max(np.float32(1e-7), np.float32(np.linalg.norm(p)))
        basis = _sh_basis(vdir)
        rgb = np.array([0.5, 0.5, 0.5], dtype=np.float32) + basis @ sh[i].reshape(16, 3)
        rgb = np.maximum(rgb, np.float32(0.0))

        # Shortest axis normal oriented toward camera
        min_ax = int(np.argmin(sc))
        n_cam = R[:, min_ax].copy()
        n_sign = np.float32(1.0)
        if float(np.dot(n_cam, -p)) < 0.0:
            n_cam = -n_cam
            n_sign = np.float32(-1.0)
        n_cam = n_cam / max(np.float32(1e-7), np.float32(np.linalg.norm(n_cam)))

        projs.append(dict(
            sid=i, mean2d=np.array([u_px, v_px], dtype=np.float32),
            radius=np.float32(radius), zCam=z, conic=conic, opacity=op,
            color=rgb, normalCam=n_cam, valid=1,
        ))
        # Local tangent frame (+/- 1.8 sigma), matching MSL (minAxis+1)%3, (minAxis+2)%3
        u_ax = (min_ax + 1) % 3
        v_ax = (min_ax + 2) % 3
        u_vec = R[:, u_ax] / max(np.float32(1e-4), np.float32(1.8 * sc[u_ax]))
        v_vec = R[:, v_ax] / max(np.float32(1e-4), np.float32(1.8 * sc[v_ax]))
        tfs.append(dict(
            camPos=p, dPlane=np.float32(np.dot(p, n_cam)),
            uCam=u_vec, vCam=v_vec, nCam=n_cam,
        ))

    # Sort ascending by zCam
    order = sorted(range(n), key=lambda idx: float(projs[idx]["zCam"]))

    # 2. Forward rasterize
    out_ca = np.zeros((h, w, 4), dtype=np.float32)
    out_df = np.zeros((h, w, 4), dtype=np.float32)
    out_nm = np.zeros((h, w, 4), dtype=np.float32)
    tight_map = np.zeros((h, w), dtype=np.float32)

    for y in range(h):
        for x in range(w):
            pxf = np.array([x + 0.5, y + 0.5], dtype=np.float32)
            ray = np.array([(pxf[0] - cx) / fx, (cy - pxf[1]) / fy, -1.0], dtype=np.float32)
            ray_u = ray / np.linalg.norm(ray)
            gtz = gt_depth[y, x]
            z_cut = gtz - max(0.06, 0.05 * gtz)

            rgb = np.zeros(3, dtype=np.float32)
            depth_num = np.float32(0.0)
            free_a = np.float32(0.0)
            tight_e = np.float32(0.0)
            norm_acc = np.zeros(3, dtype=np.float32)
            T = np.float32(1.0)
            contrib = 0
            for k_ord, sid in enumerate(order):
                s = projs[sid]
                d = pxf - s["mean2d"]
                c = s["conic"]
                power = np.float32(-0.5) * (c[0] * d[0] * d[0] + 2.0 * c[1] * d[0] * d[1] + c[2] * d[1] * d[1])
                if power > 0.0 or power < -4.5:
                    continue
                alpha = min(np.float32(0.99), np.float32(s["opacity"] * math.exp(float(power))))
                if alpha < (1.0 / 255.0):
                    continue
                next_T = T * (np.float32(1.0) - alpha)
                if next_T < 1e-4:
                    break
                wt = T * alpha
                col = s["color"].copy()
                if tex_res > 0:
                    tf = tfs[sid]
                    denom = float(np.dot(ray, tf["nCam"]))
                    cos_inc = abs(float(np.dot(ray_u, tf["nCam"])))
                    w_tex = float(_smoothstep(0.12, 0.30, cos_inc))
                    if w_tex > 0.0 and abs(denom) >= 1e-4:
                        t_hit = float(tf["dPlane"]) / denom
                        if t_hit > 0.0:
                            delta = t_hit * ray - tf["camPos"]
                            xi = float(np.dot(delta, tf["uCam"]))
                            eta = float(np.dot(delta, tf["vCam"]))
                            gx = float(np.clip(xi * 0.5 + 0.5, 0.0, 1.0)) * (tex_res - 1)
                            gy = float(np.clip(eta * 0.5 + 0.5, 0.0, 1.0)) * (tex_res - 1)
                            x0 = int(math.floor(gx)); y0 = int(math.floor(gy))
                            x1 = min(x0 + 1, tex_res - 1); y1 = min(y0 + 1, tex_res - 1)
                            txf = gx - x0; tyf = gy - y0
                            tgrid = tex[sid]
                            tcol = (
                                tgrid[y0, x0] * ((1 - txf) * (1 - tyf))
                                + tgrid[y0, x1] * (txf * (1 - tyf))
                                + tgrid[y1, x0] * ((1 - txf) * tyf)
                                + tgrid[y1, x1] * (txf * tyf)
                            )
                            col = np.clip(col + np.float32(w_tex) * tcol, np.float32(0.0), np.float32(1.0))
                rgb += wt * col
                depth_num += wt * s["zCam"]
                norm_acc += wt * s["normalCam"]
                if s["zCam"] < z_cut:
                    free_a += wt
                tight_e += np.float32(wt * abs(float(s["zCam"] - gtz)))
                T = next_T
                contrib = k_ord + 1

            total_a = np.float32(1.0) - T
            exp_z = depth_num / (total_a + np.float32(1e-6)) if total_a > 1e-4 else np.float32(0.0)
            out_ca[y, x] = [rgb[0], rgb[1], rgb[2], total_a]
            out_df[y, x] = [exp_z, tight_e, free_a, T]
            out_nm[y, x] = [norm_acc[0], norm_acc[1], norm_acc[2], np.float32(contrib)]
            tight_map[y, x] = tight_e

    # 3. Scalar losses matching computePixelLosses + ssimWindowStats + surfaceNormalLoss + scale reg
    inv_pix = 1.0 / (w * h)
    pred_rgb = out_ca[..., :3]
    alpha_map = out_ca[..., 3]
    exp_z_map = out_df[..., 0]
    free_map = out_df[..., 2]

    # Exact L1 RGB matching computePixelLosses
    diff_rgb = pred_rgb - gt_rgb
    l1_loss = float(np.sum((1.0 - 0.25) * inv_pix / 3.0 * np.abs(diff_rgb)))

    # 5x5 clamped-border box SSIM (exact two-pass variance matching MSL ssimWindowStats)
    ssim_loss = 0.0
    C1, C2 = 0.01 * 0.01, 0.03 * 0.03
    for y in range(h):
        for x in range(w):
            ys_w = np.clip(np.arange(y - 2, y + 3), 0, h - 1)
            xs_w = np.clip(np.arange(x - 2, x + 3), 0, w - 1)
            win_p = pred_rgb[np.ix_(ys_w, xs_w)].reshape(25, 3)
            win_g = gt_rgb[np.ix_(ys_w, xs_w)].reshape(25, 3)
            mu_x = win_p.mean(axis=0)
            mu_y = win_g.mean(axis=0)
            dx = win_p - mu_x
            dy = win_g - mu_y
            sx = np.maximum(0.0, np.mean(dx * dx, axis=0))
            sy = np.maximum(0.0, np.mean(dy * dy, axis=0))
            sxy = np.mean(dx * dy, axis=0)
            num = (2.0 * mu_x * mu_y + C1) * (2.0 * sxy + C2)
            den = (mu_x * mu_x + mu_y * mu_y + C1) * (sx + sy + C2)
            ssim = num / np.maximum(1e-7, den)
            ssim_loss += float(0.25 * inv_pix * np.mean(1.0 - ssim))
    rgb_loss = l1_loss + ssim_loss

    # Geometry losses: depth EdgeAwareLogL1 + linear free + tight + normal + surfNormal + scale reg
    geom_loss = 0.0
    for y in range(h):
        for x in range(w):
            ew = float(edge_w[y, x])
            gtz = float(gt_depth[y, x])
            a = float(alpha_map[y, x])
            ez = float(exp_z_map[y, x])
            if a > 0.05:
                abs_d = abs(ez - gtz)
                geom_loss += 0.4 * inv_pix * ew * math.log(1.0 + abs_d)
            geom_loss += 0.5 * inv_pix * float(free_map[y, x])
            geom_loss += 0.4 * inv_pix * ew * float(tight_map[y, x])
            na = out_nm[y, x, :3]
            nlen = float(np.linalg.norm(na))
            if a > 0.25 and nlen > 1e-4:
                n_unit = na / nlen
                dot_n = float(np.dot(n_unit, gt_norm[y, x]))
                ndiff = n_unit - gt_norm[y, x]
                geom_loss += 0.3 * inv_pix * ew * ((1.0 - dot_n) + 0.5 * float(np.sum(np.abs(ndiff))))

    # Surface normal consistency from rendered depth finite differences
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if (alpha_map[y, x - 1] < 0.35 or alpha_map[y, x + 1] < 0.35
                    or alpha_map[y - 1, x] < 0.35 or alpha_map[y + 1, x] < 0.35):
                continue
            zr, zl = float(exp_z_map[y, x + 1]), float(exp_z_map[y, x - 1])
            zd, zu = float(exp_z_map[y + 1, x]), float(exp_z_map[y - 1, x])
            if zr <= 0.1 or zl <= 0.1 or zd <= 0.1 or zu <= 0.1:
                continue
            def pt(ix, iy, zz):
                return np.array([(ix + 0.5 - cx) * zz / fx, (cy - (iy + 0.5)) * zz / fy, -zz], dtype=np.float64)
            du = pt(x + 1, y, zr) - pt(x - 1, y, zl)
            dv = pt(x, y + 1, zd) - pt(x, y - 1, zu)
            cr = np.cross(dv, du)
            cl = float(np.linalg.norm(cr))
            if cl > 1e-6:
                n_surf = cr / cl
                geom_loss += 0.2 * inv_pix * float(edge_w[y, x]) * (1.0 - float(np.dot(n_surf, gt_norm[y, x])))

    # Scale regularization
    sc_all = np.exp(np.clip(scale, -12.0, 2.0))
    for i in range(n):
        sx, sy, sz = float(sc_all[i, 0]), float(sc_all[i, 1]), float(sc_all[i, 2])
        geom_loss += (0.05 / n) * min(sx, sy, sz)
        for s_val in (sx, sy, sz):
            if s_val > 0.30:
                geom_loss += (0.1 / n) * (s_val - 0.30) ** 2

    return dict(
        projs=projs, out_ca=out_ca, out_df=out_df, out_nm=out_nm,
        rgb_loss=rgb_loss, geom_loss=geom_loss, total_loss=rgb_loss + geom_loss,
    )


def reference_adam_step1(param, grad, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    m = (1.0 - beta1) * grad
    v = (1.0 - beta2) * grad * grad
    m_hat = m / (1.0 - beta1)
    v_hat = v / (1.0 - beta2)
    return param - lr * m_hat / (np.sqrt(v_hat) + eps)


def reference_sparse_tex_adam_step1(tex, grad, lr=0.02, l2=1e-7, tv=3e-7, beta1=0.9, beta2=0.999, eps=1e-8):
    out = tex.copy()
    n, tr, _, _ = tex.shape
    for sid in range(n):
        for ty in range(tr):
            for tx in range(tr):
                for ch in range(3):
                    g = float(grad[sid, ty, tx, ch])
                    if not math.isfinite(g) or g == 0.0:
                        continue
                    val = float(tex[sid, ty, tx, ch])
                    g += l2 * val
                    lap = 0.0
                    if tx > 0: lap += val - float(tex[sid, ty, tx - 1, ch])
                    if tx + 1 < tr: lap += val - float(tex[sid, ty, tx + 1, ch])
                    if ty > 0: lap += val - float(tex[sid, ty - 1, tx, ch])
                    if ty + 1 < tr: lap += val - float(tex[sid, ty + 1, tx, ch])
                    g += tv * lap
                    m = (1.0 - beta1) * g
                    v = (1.0 - beta2) * g * g
                    m_hat = m / (1.0 - beta1)
                    v_hat = v / (1.0 - beta2)
                    out[sid, ty, tx, ch] = np.clip(val - lr * m_hat / (math.sqrt(v_hat) + eps), -0.75, 0.75)
    return out


def verify_parity(dump: dict, atol: float = 1e-5, rtol: float = 1e-4):
    n = dump["n"]
    w, h, tr = dump["w"], dump["h"], dump["tex_res"]
    pos = np.array(dump["init"]["pos"], dtype=np.float32).reshape(n, 3)
    scl = np.array(dump["init"]["scale"], dtype=np.float32).reshape(n, 3)
    rot = np.array(dump["init"]["rot"], dtype=np.float32).reshape(n, 4)
    opc = np.array(dump["init"]["opac"], dtype=np.float32).reshape(n)
    sh = np.array(dump["init"]["sh"], dtype=np.float32).reshape(n, 48)
    tex = np.array(dump["init"]["tex"], dtype=np.float32).reshape(n, tr, tr, 3)

    ref = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=tr)
    report = {}

    def check(name, a, b, tol_a=atol, tol_r=rtol):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        diff = np.abs(a - b)
        tol = tol_a + tol_r * np.maximum(np.abs(a), np.abs(b))
        fails = int(np.sum(diff > tol))
        report[name] = dict(max_abs=float(np.max(diff)), fails=fails, count=int(a.size))
        return fails == 0

    ok = True
    # 1. Projection parity
    for field in ("mean2d", "radius", "zCam", "conic", "opacity", "color", "normalCam"):
        a = [p[field] for p in dump["projection"]]
        b = [p[field] for p in ref["projs"]]
        ok &= check(f"proj.{field}", a, b)

    # 2. Rendered color, depth, free-space, normal parity
    ok &= check("render.color_alpha", np.array(dump["out_color_alpha"]).reshape(h, w, 4), ref["out_ca"])
    ok &= check("render.depth_free", np.array(dump["out_depth_free"]).reshape(h, w, 4), ref["out_df"])
    ok &= check("render.normal_tight", np.array(dump["out_normal"]).reshape(h, w, 4), ref["out_nm"])

    # 3. Scalar loss parity
    ok &= check("loss.rgb", dump["losses"]["rgb"], ref["rgb_loss"])
    ok &= check("loss.geom", dump["losses"]["geom"], ref["geom_loss"])
    ok &= check("loss.total", dump["losses"]["total"], ref["total_loss"])

    # 4. Single Adam step update parity (exact formula from dumped gradients!)
    g_pos = np.array(dump["grads"]["pos"], dtype=np.float32).reshape(n, 3)
    g_scl = np.array(dump["grads"]["scale"], dtype=np.float32).reshape(n, 3)
    g_rot = np.array(dump["grads"]["rot"], dtype=np.float32).reshape(n, 4)
    g_opc = np.array(dump["grads"]["opac"], dtype=np.float32).reshape(n)
    g_sh = np.array(dump["grads"]["sh"], dtype=np.float32).reshape(n, 48)
    g_tex = np.array(dump["grads"]["tex"], dtype=np.float32).reshape(n, tr, tr, 3)

    ok &= check("step1.pos", np.array(dump["after_step1"]["pos"]).reshape(n, 3), reference_adam_step1(pos, g_pos, 0.0005))
    ok &= check("step1.scale", np.array(dump["after_step1"]["scale"]).reshape(n, 3), reference_adam_step1(scl, g_scl, 0.005))
    ok &= check("step1.rot", np.array(dump["after_step1"]["rot"]).reshape(n, 4), reference_adam_step1(rot, g_rot, 0.001))
    ok &= check("step1.opac", np.array(dump["after_step1"]["opac"]).reshape(n), reference_adam_step1(opc, g_opc, 0.03))
    sh_lr = np.full((n, 48), 0.000125, dtype=np.float32)
    sh_lr[:, :3] = 0.0025
    sh_step = np.where(g_sh != 0.0, reference_adam_step1(sh, g_sh, sh_lr), sh)
    ok &= check("step1.sh", np.array(dump["after_step1"]["sh"]).reshape(n, 48), sh_step)
    ok &= check("step1.tex", np.array(dump["after_step1"]["tex"]).reshape(n, tr, tr, 3), reference_sparse_tex_adam_step1(tex, g_tex, lr=0.02))

    # 5. Cross-check Stage-1 (tex_res=0) geometry analytical grads & Stage-2 (tex_res=4) tex/opac/sh grads vs NumPy FD!
    eps_fd = np.float32(1e-3)
    if "grads_stage1" in dump:
        ref_s1 = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=0)
        ok &= check("loss_s1.total", dump["losses_stage1"]["total"], ref_s1["total_loss"])
        gs1_pos = np.array(dump["grads_stage1"]["pos"], dtype=np.float32).reshape(n, 3)
        gs1_scl = np.array(dump["grads_stage1"]["scale"], dtype=np.float32).reshape(n, 3)
        gs1_rot = np.array(dump["grads_stage1"]["rot"], dtype=np.float32).reshape(n, 4)
        gs1_opc = np.array(dump["grads_stage1"]["opac"], dtype=np.float32).reshape(n)
        gs1_sh = np.array(dump["grads_stage1"]["sh"], dtype=np.float32).reshape(n, 48)
        for gname, arr_p, arr_g, idxs in [
            ("s1.pos", pos, gs1_pos, [(0, 0), (1, 2), (3, 1)]),
            ("s1.scale", scl, gs1_scl, [(0, 0), (2, 1)]),
            ("s1.rot", rot, gs1_rot, [(0, 1), (1, 2)]),
            ("s1.opac", opc, gs1_opc, [(0,), (3,)]),
            ("s1.sh", sh, gs1_sh, [(0, 0), (0, 7), (1, 15)]),
        ]:
            ana_vals, num_vals = [], []
            for idx in idxs:
                orig = arr_p[idx]
                arr_p[idx] = orig + eps_fd
                lp = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=0)["total_loss"]
                arr_p[idx] = orig - eps_fd
                lm = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=0)["total_loss"]
                arr_p[idx] = orig
                ana_vals.append(float(arr_g[idx]))
                num_vals.append((lp - lm) / (2.0 * float(eps_fd)))
            ok &= check(f"grad_fd.{gname}", ana_vals, num_vals, tol_a=2e-5, tol_r=5e-4)

    for gname, arr_p, arr_g, idxs in [
        ("s2.opac", opc, g_opc, [(0,), (3,)]),
        ("s2.sh_dc", sh, g_sh, [(0, 0), (1, 2)]),
        ("s2.tex", tex, g_tex, [(0, 1, 1, 0), (1, 2, 2, 2)]),
    ]:
        ana_vals, num_vals = [], []
        for idx in idxs:
            orig = arr_p[idx]
            arr_p[idx] = orig + eps_fd
            lp = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=tr)["total_loss"]
            arr_p[idx] = orig - eps_fd
            lm = reference_forward(pos, scl, rot, opc, sh, tex, w=w, h=h, tex_res=tr)["total_loss"]
            arr_p[idx] = orig
            ana_vals.append(float(arr_g[idx]))
            num_vals.append((lp - lm) / (2.0 * float(eps_fd)))
        ok &= check(f"grad_fd.{gname}", ana_vals, num_vals, tol_a=2e-5, tol_r=5e-4)

    return ok, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, help="Existing parity JSON dump (if omitted, compiles & runs MetalE03Trainer)")
    args = parser.parse_args()

    if args.dump:
        dump = json.loads(args.dump.read_text())
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            trainer = tmp / "e03_trainer"
            subprocess.run(
                ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/MetalE03Trainer.swift"), "-o", str(trainer)],
                check=True,
            )
            dump_p = tmp / "parity.json"
            subprocess.run(
                [str(trainer), "--mode", "parity", "--shader", str(ROOT / "tools/experiments/MetalE03Shaders.metal"), "--out", str(dump_p)],
                check=True,
            )
            dump = json.loads(dump_p.read_text())

    ok, rep = verify_parity(dump)
    for k, v in rep.items():
        status = "PASS" if v["fails"] == 0 else "FAIL"
        print(f"  [{status}] {k:22s}: max_abs={v['max_abs']:.3e} (fails={v['fails']}/{v['count']})")
    if not ok:
        raise SystemExit("E07 FP32 parity verification FAILED")
    print("E07 MICRO-INPUT FP32 PARITY PASSED (projection, color, depth, loss, grads, step1)")


if __name__ == "__main__":
    main()
