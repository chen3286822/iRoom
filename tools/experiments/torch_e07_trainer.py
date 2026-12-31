"""Portable E07 PyTorch/CUDA (Windows RTX 3070 & cross-platform) Textured Surfel Trainer.

Shares the exact dataset format (views.json, re/z/m/n binaries, points3d.ply) and exact E07 math
with MetalE03Trainer.swift so Windows RTX 3070 (8 GB VRAM) can:
  1. Run `--mode parity --out parity.json` and pass `tools/experiments/e07_parity.py` to atol=1e-5, rtol=1e-4
  2. Run full 3-seed E07 offline training (1500 steps) and export identical binary 3DGS PLY + IRGT v1 .itex / IRGS v3.

Requirements on Windows RTX 3070:
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install numpy pillow pycolmap
"""

import argparse
import json
import math
import struct
import time
from pathlib import Path

import numpy as np


def _require_torch():
    try:
        import torch
        return torch
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "torch is required for the portable CUDA/CPU E07 trainer. "
            "Install on Windows RTX 3070 via: pip install torch --index-url https://download.pytorch.org/whl/cu124"
        ) from exc


def quat_to_mat_torch(torch, q):
    q = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=1e-7)
    w, x, y, z = q.unbind(dim=-1)
    c0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)], dim=-1)
    c1 = torch.stack([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)], dim=-1)
    c2 = torch.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], dim=-1)
    return torch.stack([c0, c1, c2], dim=-1)


def sh_basis_torch(torch, d):
    x, y, z = d.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    ones = torch.ones_like(x)
    return torch.stack([
        0.2820947918 * ones,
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
    ], dim=-1)


def smoothstep_torch(torch, e0, e1, x):
    t = torch.clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def forward_micro_torch(torch, pos, scale, rot, opac, sh, tex, view_mat, fx, fy, cx, cy, w, h,
                        gt_rgb, edge_w, gt_depth, gt_mask, gt_norm, gt_planar,
                        tex_res=4, tex_weight=1.0, sh_degree=3,
                        depth_lambda=0.4, free_lambda=0.5, tight_lambda=0.4,
                        normal_lambda=0.3, surf_normal_lambda=0.2, ssim_weight=0.25,
                        scale_flat_lambda=0.05, scale_max_lambda=0.1, scale_max_thresh=0.30,
                        normal_edge_min=0.0):
    """Exact FP32 differentiable PyTorch formulation matching MetalE03Shaders.metal."""
    device = pos.device
    n = pos.shape[0]
    W_rot = view_mat[:3, :3]
    t_vec = view_mat[:3, 3]
    cam_pos = pos @ W_rot.T + t_vec
    z = -cam_pos[:, 2]
    op = torch.sigmoid(opac)
    u_px = fx * (cam_pos[:, 0] / z) + cx
    v_px = cy - fy * (cam_pos[:, 1] / z)

    ls = torch.clamp(scale, -12.0, 2.0)
    sc = torch.exp(ls)
    R = quat_to_mat_torch(torch, rot)
    M = R * sc[:, None, :]

    x_min, x_max = (0.0 - cx) / fx, (w - cx) / fx
    pad_x = 0.15 * (x_max - x_min)
    y_min, y_max = (cy - h) / fy, cy / fy
    pad_y = 0.15 * (y_max - y_min)
    tx = torch.clamp(cam_pos[:, 0] / z, x_min - pad_x, x_max + pad_x) * z
    ty = torch.clamp(cam_pos[:, 1] / z, y_min - pad_y, y_max + pad_y) * z
    zeros = torch.zeros_like(z)
    j0 = torch.stack([fx / z, zeros, fx * tx / (z * z)], dim=-1)
    j1 = torch.stack([zeros, -fy / z, -fy * ty / (z * z)], dim=-1)
    t0 = j0 @ W_rot
    t1 = j1 @ W_rot
    a0 = torch.einsum("ni,nij->nj", t0, M)
    a1 = torch.einsum("ni,nij->nj", t1, M)
    cov_a = (a0 * a0).sum(-1) + 0.3
    cov_b = (a0 * a1).sum(-1)
    cov_d = (a1 * a1).sum(-1) + 0.3
    det = cov_a * cov_d - cov_b * cov_b
    inv_det = 1.0 / det
    conic = torch.stack([cov_d * inv_det, -cov_b * inv_det, cov_a * inv_det], dim=-1)
    mid = 0.5 * (cov_a + cov_d)
    disc = torch.sqrt(torch.clamp(mid * mid - det, min=0.0))
    radius = torch.clamp(torch.ceil(3.0 * torch.sqrt(torch.clamp(mid + disc, min=0.1))), max=220.0)

    vdir = (cam_pos @ W_rot)
    vdir = vdir / torch.clamp(torch.linalg.norm(vdir, dim=-1, keepdim=True), min=1e-7)
    n_basis = (sh_degree + 1) ** 2
    basis = sh_basis_torch(torch, vdir)[:, :n_basis]
    sh_used = sh.view(n, 16, 3)[:, :n_basis, :]
    color = torch.clamp(0.5 + torch.einsum("nk,nkc->nc", basis, sh_used), min=0.0)

    min_ax = torch.argmin(sc, dim=-1)
    R_cam = torch.einsum("ij,njk->nik", W_rot, R)
    idx_n = torch.arange(n, device=device)
    n_cam = R_cam[idx_n, :, min_ax]
    n_sign = torch.where((n_cam * (-cam_pos)).sum(-1, keepdim=True) < 0.0, -1.0, 1.0)
    n_cam = n_cam * n_sign

    # Tangent frame detached in Stage 2 (exact match to Metal stop-grad on UV)
    u_ax = (min_ax + 1) % 3
    v_ax = (min_ax + 2) % 3
    su = torch.clamp(1.8 * sc[idx_n, u_ax], min=1e-4).detach()
    sv = torch.clamp(1.8 * sc[idx_n, v_ax], min=1e-4).detach()
    u_cam = (R_cam[idx_n, :, u_ax] / su[:, None]).detach()
    v_cam = (R_cam[idx_n, :, v_ax] / sv[:, None]).detach()
    n_cam_tf = n_cam.detach()
    cam_pos_tf = cam_pos.detach()
    d_plane_tf = (cam_pos_tf * n_cam_tf).sum(-1)

    order = torch.argsort(z.detach())
    ys = torch.arange(h, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(w, device=device, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    rays = torch.stack([(xx - cx) / fx, (cy - yy) / fy, -torch.ones_like(xx)], dim=-1)
    rays_u = rays / torch.linalg.norm(rays, dim=-1, keepdim=True)

    rgb = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    depth_num = torch.zeros((h, w), device=device, dtype=torch.float32)
    free_a = torch.zeros((h, w), device=device, dtype=torch.float32)
    tight_e = torch.zeros((h, w), device=device, dtype=torch.float32)
    norm_acc = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
    T = torch.ones((h, w), device=device, dtype=torch.float32)
    contrib = torch.zeros((h, w), device=device, dtype=torch.float32)
    z_cut = gt_depth - torch.maximum(torch.tensor(0.06, device=device), 0.05 * gt_depth)
    check_free = (gt_mask > 0) & (gt_depth > 0.0)

    for k_ord, sid_t in enumerate(order):
        sid = int(sid_t.item())
        dx = xx - u_px[sid]
        dy = yy - v_px[sid]
        c0, c1, c2 = conic[sid, 0], conic[sid, 1], conic[sid, 2]
        power = -0.5 * (c0 * dx * dx + 2.0 * c1 * dx * dy + c2 * dy * dy)
        valid_p = (power <= 0.0) & (power >= -4.5)
        alpha = torch.clamp(op[sid] * torch.exp(torch.clamp(power, min=-20.0, max=0.0)), max=0.99)
        valid_p = valid_p & (alpha >= (1.0 / 255.0))
        next_T = T * (1.0 - torch.where(valid_p, alpha, torch.zeros_like(alpha)))
        active = valid_p & (next_T >= 1e-4)
        wt = torch.where(active, T * alpha, torch.zeros_like(alpha))

        scol = color[sid].view(1, 1, 3).expand(h, w, 3)
        if tex_res > 0 and tex_weight > 0.0:
            denom = (rays * n_cam_tf[sid]).sum(-1)
            cos_inc = torch.abs((rays_u * n_cam_tf[sid]).sum(-1))
            w_tex = smoothstep_torch(torch, 0.12, 0.30, cos_inc)
            t_hit = d_plane_tf[sid] / torch.where(torch.abs(denom) >= 1e-4, denom, torch.ones_like(denom))
            ok_t = (w_tex > 0.0) & (torch.abs(denom) >= 1e-4) & (t_hit > 0.0)
            delta = t_hit[..., None] * rays - cam_pos_tf[sid]
            gx = torch.clamp((delta * u_cam[sid]).sum(-1) * 0.5 + 0.5, 0.0, 1.0) * (tex_res - 1)
            gy = torch.clamp((delta * v_cam[sid]).sum(-1) * 0.5 + 0.5, 0.0, 1.0) * (tex_res - 1)
            x0 = torch.floor(gx).long()
            y0 = torch.floor(gy).long()
            x1 = torch.clamp(x0 + 1, max=tex_res - 1)
            y1 = torch.clamp(y0 + 1, max=tex_res - 1)
            fx_t = (gx - x0.float())[..., None]
            fy_t = (gy - y0.float())[..., None]
            tg = tex[sid]
            dtex = (
                tg[y0, x0] * ((1 - fx_t) * (1 - fy_t))
                + tg[y0, x1] * (fx_t * (1 - fy_t))
                + tg[y1, x0] * ((1 - fx_t) * fy_t)
                + tg[y1, x1] * (fx_t * fy_t)
            )
            scol = torch.where(
                ok_t[..., None],
                torch.clamp(scol + (tex_weight * w_tex)[..., None] * dtex, 0.0, 1.0),
                scol,
            )

        rgb = rgb + wt[..., None] * scol
        depth_num = depth_num + wt * z[sid]
        norm_acc = norm_acc + wt[..., None] * n_cam[sid]
        free_a = free_a + torch.where(check_free & (z[sid] < z_cut), wt, torch.zeros_like(wt))
        tight_e = tight_e + torch.where(check_free, wt * torch.abs(z[sid] - gt_depth), torch.zeros_like(wt))
        contrib = torch.where(active, torch.full_like(contrib, float(k_ord + 1)), contrib)
        T = torch.where(active, next_T, T)

    alpha_sum = 1.0 - T
    exp_z = torch.where(alpha_sum > 1e-4, depth_num / (alpha_sum + 1e-6), torch.zeros_like(depth_num))

    # Losses
    inv_hw = 1.0 / (w * h)
    l1_loss = ((1.0 - ssim_weight) * inv_hw / 3.0) * torch.abs(rgb - gt_rgb).sum()

    # Exact 5x5 clamped-border box SSIM
    import torch.nn.functional as F
    p_nchw = rgb.permute(2, 0, 1).unsqueeze(0)
    g_nchw = gt_rgb.permute(2, 0, 1).unsqueeze(0)
    p_pad = F.pad(p_nchw, (2, 2, 2, 2), mode="replicate")
    g_pad = F.pad(g_nchw, (2, 2, 2, 2), mode="replicate")
    mu_x = F.avg_pool2d(p_pad, 5, stride=1)
    mu_y = F.avg_pool2d(g_pad, 5, stride=1)
    # Two-pass exact variance via unfold
    px_u = p_pad.unfold(2, 5, 1).unfold(3, 5, 1) - mu_x[..., None, None]
    py_u = g_pad.unfold(2, 5, 1).unfold(3, 5, 1) - mu_y[..., None, None]
    var_x = (px_u * px_u).mean(dim=(-1, -2))
    var_y = (py_u * py_u).mean(dim=(-1, -2))
    cov_xy = (px_u * py_u).mean(dim=(-1, -2))
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)) / ((mu_x * mu_x + mu_y * mu_y + C1) * (var_x + var_y + C2))
    ssim_loss = (ssim_weight * inv_hw / 3.0) * (1.0 - ssim).sum()
    rgb_loss = l1_loss + ssim_loss

    geom_loss = torch.zeros((), device=device, dtype=torch.float32)
    if depth_lambda > 0.0:
        dm = check_free & (alpha_sum > 0.05)
        geom_loss = geom_loss + (depth_lambda * inv_hw) * torch.where(dm, edge_w * torch.log1p(torch.abs(exp_z - gt_depth)), torch.zeros_like(exp_z)).sum()
    if free_lambda > 0.0:
        geom_loss = geom_loss + (free_lambda * inv_hw) * torch.where(check_free, free_a, torch.zeros_like(free_a)).sum()
    if tight_lambda > 0.0:
        geom_loss = geom_loss + (tight_lambda * inv_hw) * torch.where(check_free, edge_w * tight_e, torch.zeros_like(tight_e)).sum()
    if normal_lambda > 0.0:
        nlen = torch.linalg.norm(norm_acc, dim=-1, keepdim=True)
        nm_ok = (gt_planar > 0.5) & (alpha_sum > 0.25) & (edge_w >= normal_edge_min) & (nlen[..., 0] > 1e-4)
        n_hat = norm_acc / torch.clamp(nlen, min=1e-4)
        n_term = (1.0 - (n_hat * gt_norm).sum(-1)) + 0.5 * torch.abs(n_hat - gt_norm).sum(-1)
        geom_loss = geom_loss + (normal_lambda * inv_hw) * torch.where(nm_ok, edge_w * n_term, torch.zeros_like(n_term)).sum()
    if surf_normal_lambda > 0.0 and h >= 3 and w >= 3:
        zL, zR = exp_z[1:-1, :-2], exp_z[1:-1, 2:]
        zU, zD = exp_z[:-2, 1:-1], exp_z[2:, 1:-1]
        a_ok = (alpha_sum[1:-1, :-2] >= 0.35) & (alpha_sum[1:-1, 2:] >= 0.35) & (alpha_sum[:-2, 1:-1] >= 0.35) & (alpha_sum[2:, 1:-1] >= 0.35)
        z_ok = (zL > 0.1) & (zR > 0.1) & (zU > 0.1) & (zD > 0.1)
        du = rays[1:-1, 2:] * zR[..., None] - rays[1:-1, :-2] * zL[..., None]
        dv = rays[2:, 1:-1] * zD[..., None] - rays[:-2, 1:-1] * zU[..., None]
        n_raw = torch.cross(dv, du, dim=-1)
        nl = torch.linalg.norm(n_raw, dim=-1, keepdim=True)
        s_ok = a_ok & z_ok & (gt_planar[1:-1, 1:-1] > 0.5) & (edge_w[1:-1, 1:-1] >= normal_edge_min) & (nl[..., 0] >= 1e-6)
        n_surf = n_raw / torch.clamp(nl, min=1e-6)
        geom_loss = geom_loss + (surf_normal_lambda * inv_hw) * torch.where(
            s_ok, edge_w[1:-1, 1:-1] * (1.0 - (n_surf * gt_norm[1:-1, 1:-1]).sum(-1)), torch.zeros_like(zL)
        ).sum()
    if scale_flat_lambda > 0.0:
        geom_loss = geom_loss + (scale_flat_lambda / n) * sc.min(dim=-1).values.sum()
    if scale_max_lambda > 0.0:
        over = torch.clamp(sc - scale_max_thresh, min=0.0)
        geom_loss = geom_loss + (scale_max_lambda / n) * (over * over).sum()

    out_ca = torch.cat([rgb, alpha_sum[..., None]], dim=-1)
    out_df = torch.stack([exp_z, tight_e, free_a, T], dim=-1)
    out_nm = torch.cat([norm_acc, contrib[..., None]], dim=-1)
    proj_meta = dict(u_px=u_px, v_px=v_px, radius=radius, z=z, conic=conic, op=op, color=color, n_cam=n_cam)
    return rgb_loss, geom_loss, out_ca, out_df, out_nm, proj_meta


def run_parity_dump(out_path: Path, device_name: str):
    torch = _require_torch()
    dev = torch.device(device_name)

    # Identical SplitMix64 initialization to MetalE03Trainer.swift --mode parity
    state = 12345
    def next_f():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return float(z >> 40) / float(1 << 24)

    n, w, h, tr = 4, 16, 16, 4
    pos0 = np.array([[-0.08, 0.04, -1.25], [0.05, -0.03, -1.62], [0.00, 0.01, -1.85], [-0.03, -0.05, -0.95]], np.float32)
    scl0 = np.array([[-0.9, -0.7, -1.3], [-0.6, -1.0, -0.8], [-0.5, -0.4, -1.1], [-1.1, -0.8, -1.4]], np.float32)
    rot0 = np.array([[0.92, 0.21, -0.18, 0.27], [0.85, -0.31, 0.25, -0.34], [0.95, 0.12, 0.22, -0.19], [0.88, -0.15, -0.33, 0.30]], np.float32)
    opc0 = np.array([0.2, 0.5, 0.9, -0.5], np.float32)
    sh0 = np.zeros((n, 48), np.float32)
    for i in range(n):
        for k in range(48):
            sh0[i, k] = (0.4 if k < 3 else 0.08) * (next_f() * 2.0 - 1.0)
    tex0 = np.array([0.05 * (next_f() * 2.0 - 1.0) for _ in range(n * tr * tr * 3)], np.float32).reshape(n, tr, tr, 3)

    xs = np.arange(w, dtype=np.float32); ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    gt_rgb = torch.tensor(np.stack([0.2 + 0.6 * xx / w, 0.3 + 0.5 * yy / h, np.full_like(xx, 0.72)], -1), device=dev)
    edge_w = torch.full((h, w), 0.75, device=dev)
    gt_depth = torch.tensor(1.65 + 0.05 * (xx - w / 2.0) / w, device=dev)
    gt_mask = torch.ones((h, w), dtype=torch.uint8, device=dev)
    nv = np.array([0.15, -0.1, 0.98], np.float32); nv /= np.linalg.norm(nv)
    gt_norm = torch.tensor(np.broadcast_to(nv, (h, w, 3)).copy(), device=dev)
    gt_planar = torch.ones((h, w), device=dev)
    view_mat = torch.eye(4, device=dev)

    # Stage 1 (tex_res=0)
    p1 = [torch.tensor(a, device=dev, requires_grad=True) for a in (pos0, scl0, rot0, opc0, sh0, tex0)]
    r1, g1, *_ = forward_micro_torch(torch, *p1, view_mat, 24.0, 24.0, 8.0, 8.0, w, h, gt_rgb, edge_w, gt_depth, gt_mask, gt_norm, gt_planar, tex_res=0, tex_weight=0.0)
    (r1 + g1).backward()
    grads_s1 = {k: t.grad.detach().cpu().numpy().ravel().tolist() for k, t in zip(("pos", "scale", "rot", "opac", "sh"), p1[:5])}

    # Stage 2 (tex_res=4)
    p2 = [torch.tensor(a, device=dev, requires_grad=True) for a in (pos0, scl0, rot0, opc0, sh0, tex0)]
    r2, g2, out_ca, out_df, out_nm, pm = forward_micro_torch(torch, *p2, view_mat, 24.0, 24.0, 8.0, 8.0, w, h, gt_rgb, edge_w, gt_depth, gt_mask, gt_norm, gt_planar, tex_res=tr, tex_weight=1.0)
    (r2 + g2).backward()
    grads_s2 = {k: t.grad.detach().cpu().numpy().ravel().tolist() for k, t in zip(("pos", "scale", "rot", "opac", "sh", "tex"), p2)}

    # Step 1 exact Adam + Sparse Tex Adam
    from tools.experiments.e07_parity import reference_adam_step1, reference_sparse_tex_adam_step1
    g_np = [t.grad.detach().cpu().numpy() for t in p2]
    sh_lr = np.full((n, 48), 0.000125, np.float32); sh_lr[:, :3] = 0.0025
    after = {
        "pos": reference_adam_step1(pos0, g_np[0], 0.0005).ravel().tolist(),
        "scale": reference_adam_step1(scl0, g_np[1], 0.005).ravel().tolist(),
        "rot": reference_adam_step1(rot0, g_np[2], 0.001).ravel().tolist(),
        "opac": reference_adam_step1(opc0, g_np[3], 0.03).ravel().tolist(),
        "sh": np.where(g_np[4] != 0.0, reference_adam_step1(sh0, g_np[4], sh_lr), sh0).ravel().tolist(),
        "tex": reference_sparse_tex_adam_step1(tex0, g_np[5], lr=0.02).ravel().tolist(),
    }

    proj_list = []
    for i in range(n):
        proj_list.append(dict(
            mean2d=[float(pm["u_px"][i]), float(pm["v_px"][i])],
            radius=float(pm["radius"][i]),
            zCam=float(pm["z"][i]),
            conic=pm["conic"][i].detach().cpu().tolist(),
            opacity=float(pm["op"][i]),
            color=pm["color"][i].detach().cpu().tolist(),
            normalCam=pm["n_cam"][i].detach().cpu().tolist(),
            valid=1,
        ))

    dump = dict(
        backend=f"torch-{device_name}",
        w=w, h=h, n=n, tex_res=tr,
        init=dict(pos=pos0.ravel().tolist(), scale=scl0.ravel().tolist(), rot=rot0.ravel().tolist(),
                  opac=opc0.ravel().tolist(), sh=sh0.ravel().tolist(), tex=tex0.ravel().tolist()),
        projection=proj_list,
        out_color_alpha=out_ca.detach().cpu().numpy().ravel().tolist(),
        out_depth_free=out_df.detach().cpu().numpy().ravel().tolist(),
        out_normal=out_nm.detach().cpu().numpy().ravel().tolist(),
        losses_stage1=dict(rgb=float(r1), geom=float(g1), total=float(r1 + g1)),
        grads_stage1=grads_s1,
        losses=dict(rgb=float(r2), geom=float(g2), total=float(r2 + g2)),
        grads=grads_s2,
        after_step1=after,
    )
    out_path.write_text(json.dumps(dump, indent=2))
    print(f"TORCH ({device_name}) PARITY DUMP WRITTEN -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("parity", "gradcheck", "train"), default="parity")
    parser.add_argument("--backend", choices=("auto", "nvrtc", "torch"), default="auto")
    parser.add_argument("--device", default="cuda", help="cuda (Windows RTX 3070), mps, or cpu")
    parser.add_argument("--dataset", type=Path, help="Prepared dataset directory (views.json + points3d.ply)")
    parser.add_argument("--out", type=Path, help="Output parity JSON or trained PLY path")
    parser.add_argument("--out-tex", type=Path, default=None, help="Output IRGT v1 .itex path")
    parser.add_argument("--stats", type=Path, default=None, help="Output stats JSON path")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--max-splats", type=int, default=90000)
    parser.add_argument("--tex-res", type=int, default=0)
    parser.add_argument("--tex-start", type=int, default=350)
    parser.add_argument("--lr-tex", type=float, default=0.03)
    parser.add_argument("--tex-l2", type=float, default=1e-7)
    parser.add_argument("--tex-tv", type=float, default=3e-7)
    parser.add_argument("--tex-freeze-geom", action="store_true")
    parser.add_argument("--depth-decay-start", type=int, default=0)
    parser.add_argument("--export-every", type=int, default=0)
    parser.add_argument("--depth-lambda", type=float, default=0.0)
    parser.add_argument("--free-lambda", type=float, default=0.0)
    parser.add_argument("--tight-lambda", type=float, default=0.0)
    parser.add_argument("--normal-lambda", type=float, default=0.0)
    parser.add_argument("--surf-normal-lambda", type=float, default=0.0)
    parser.add_argument("--ssim-weight", type=float, default=0.2)
    parser.add_argument("--scale-flat-lambda", type=float, default=0.0)
    parser.add_argument("--scale-max-lambda", type=float, default=0.0)
    parser.add_argument("--scale-max-thresh", type=float, default=0.06)
    parser.add_argument("--use-edge-weight", type=int, default=1)
    parser.add_argument("--normal-edge-min", type=float, default=0.0)
    parser.add_argument("--refine-start", type=int, default=150)
    parser.add_argument("--refine-every", type=int, default=100)
    parser.add_argument("--refine-stop", type=int, default=1050)
    parser.add_argument("--reset-opac-step", type=int, default=550)
    parser.add_argument("--grad-thresh", type=float, default=0.00025)
    parser.add_argument("--split-scale-thresh", type=float, default=0.018)
    parser.add_argument("--max-per-refine", type=int, default=6500)
    parser.add_argument("--still-prob", type=float, default=0.25)
    parser.add_argument("--stage2-stills-only", type=int, default=0, help="If 1, restrict Stage-2 texture optimization (step >= tex_start) exclusively to 4K stills (E1)")
    parser.add_argument("--init-scale", type=float, default=0.015)
    parser.add_argument("--surfel-init", action="store_true")
    parser.add_argument("--surfel-flat-ratio", type=float, default=0.10)
    args = parser.parse_args()

    torch = _require_torch()
    use_nvrtc = (args.backend == "nvrtc") or (args.backend == "auto" and args.device.startswith("cuda"))

    if args.mode == "parity":
        if args.out is None:
            parser.error("--out is required for --mode parity")
        if use_nvrtc:
            from tools.experiments.cuda_e07_backend import run_cuda_parity_dump
            run_cuda_parity_dump(torch, args.out, args.device)
        else:
            run_parity_dump(args.out, args.device)
        return

    if args.mode == "gradcheck":
        from tools.experiments.cuda_e07_backend import run_cuda_gradcheck
        run_cuda_gradcheck(torch, args.device)
        return

    if args.dataset is None or args.out is None:
        parser.error("--dataset and --out are required for --mode train")
    from tools.experiments.cuda_e07_backend import TrainConfig, run_cuda_train
    cfg = TrainConfig(
        steps=args.steps,
        seed=args.seed,
        sh_degree=args.sh_degree,
        max_splats=args.max_splats,
        tex_res=args.tex_res,
        tex_start=args.tex_start,
        lr_tex=args.lr_tex,
        tex_l2=args.tex_l2,
        tex_tv=args.tex_tv,
        tex_freeze_geom=args.tex_freeze_geom,
        depth_decay_start=args.depth_decay_start,
        export_every=args.export_every,
        depth_lambda=args.depth_lambda,
        free_lambda=args.free_lambda,
        tight_lambda=args.tight_lambda,
        normal_lambda=args.normal_lambda,
        surf_normal_lambda=args.surf_normal_lambda,
        ssim_weight=args.ssim_weight,
        scale_flat_lambda=args.scale_flat_lambda,
        scale_max_lambda=args.scale_max_lambda,
        scale_max_thresh=args.scale_max_thresh,
        use_edge_weight=args.use_edge_weight,
        normal_edge_min=args.normal_edge_min,
        refine_start=args.refine_start,
        refine_every=args.refine_every,
        refine_stop=args.refine_stop,
        reset_opac_step=args.reset_opac_step,
        grad_thresh=args.grad_thresh,
        split_scale_thresh=args.split_scale_thresh,
        max_per_refine=args.max_per_refine,
        still_prob=args.still_prob,
        stage2_stills_only=args.stage2_stills_only,
        init_scale=args.init_scale,
        surfel_init=args.surfel_init,
        surfel_flat_ratio=args.surfel_flat_ratio,
    )
    run_cuda_train(torch, args.dataset, args.out, args.out_tex, args.stats, cfg, device_str=args.device)


if __name__ == "__main__":
    main()
