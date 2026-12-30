"""Unit tests for P0 hybrid ablation matrix helpers, error decomposition, Mesh+Texture & Best-Still."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.experiments.p0_hybrid_ablation import (
    S2_QR_REL_BOX_PER_VIEW,
    _decode_s2_qr_payloads,
    build_and_eval_mesh_texture,
    decompose_psnr_errors,
    format_p0_markdown,
    warp_source_view_via_plane,
)


def _look_at_w2c(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - cam_pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ cam_pos
    return w2c


def _synth_plane_img(w2c: np.ndarray, intr: tuple[float, float, float, float], w: int, h: int) -> np.ndarray:
    fx, fy, cx, cy = intr
    R, t = w2c[:3, :3], w2c[:3, 3]
    cam_c = -R.T @ t
    yy, xx = np.mgrid[0:h, 0:w]
    dirs_w = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx, dtype=np.float64)], axis=-1) @ R
    tz = (0.0 - cam_c[2]) / np.where(np.abs(dirs_w[..., 2]) > 1e-6, dirs_w[..., 2], 1e-6)
    pw = cam_c[None, None, :] + tz[..., None] * dirs_w
    m = (tz > 0.1) & (np.abs(pw[..., 0]) <= 0.25) & (np.abs(pw[..., 1]) <= 0.20)
    chk = ((np.floor((pw[..., 0] + 0.5) / 0.03).astype(np.int32) + np.floor((pw[..., 1] + 0.5) / 0.03).astype(np.int32)) % 2) == 0
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    img[m & chk] = (235, 235, 235)
    img[m & (~chk)] = (40, 80, 210)
    return img


class TestP0HybridAblation(unittest.TestCase):
    def test_decompose_psnr_errors_recovers_shift(self) -> None:
        rng = np.random.default_rng(0)
        gt = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        # Shift predicted image by dx=-2, dy=+1 so shifting pred by (+2, -1) aligns it
        pred = np.roll(np.roll(gt, -2, axis=1), 1, axis=0)
        mask = np.zeros((120, 160), dtype=bool)
        mask[20:100, 30:130] = True
        res = decompose_psnr_errors(pred, gt, roi=[10, 10, 150, 110], chart_mask=mask, max_shift=4)
        self.assertEqual(res["best_dx"], -2)
        self.assertEqual(res["best_dy"], 1)
        self.assertGreater(res["roi_shift_gain_db"], 40.0)
        self.assertIsNotNone(res["chart_interior_psnr"])
        self.assertIsNotNone(res["chart_border_psnr"])
        self.assertIsNotNone(res["bg_psnr"])

    def test_homography_warp_and_mesh_texture_roundtrip(self) -> None:
        intr = (320.0, 320.0, 120.0, 90.0)
        c0 = np.array([-0.05, 0.0, -0.55])
        c1 = np.array([0.05, 0.0, -0.55])
        w0 = _look_at_w2c(c0, np.array([0.0, 0.0, 0.0]))
        w1 = _look_at_w2c(c1, np.array([0.0, 0.0, 0.0]))
        im0 = _synth_plane_img(w0, intr, 240, 180)
        im1 = _synth_plane_img(w1, intr, 240, 180)
        src = {"R": w0[:3, :3], "t": w0[:3, 3], "cam_c": c0, "fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3], "image": im0}
        warped, hit = warp_source_view_via_plane(src, w1, intr, 240, 180, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
        self.assertGreater(float(hit.mean()), 0.5)
        mae = float(np.mean(np.abs(warped[hit].astype(np.float32) - im1[hit].astype(np.float32))))
        self.assertLess(mae, 12.0)

        gx, gy = np.meshgrid(np.linspace(-0.22, 0.22, 30), np.linspace(-0.18, 0.18, 25))
        pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
        stills = [
            src,
            {"R": w1[:3, :3], "t": w1[:3, 3], "cam_c": c1, "fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3], "image": im1},
        ]
        ev = [{"index": 0, "w": 240, "h": 180, "fx": intr[0], "fy": intr[1], "cx": intr[2], "cy": intr[3], "w2c_cv": w1.tolist()}]
        with tempfile.TemporaryDirectory() as td:
            st = build_and_eval_mesh_texture(
                pts=pts, stills=stills, eval_views=ev, out_dir=Path(td),
                grid_res=48, texel_mm=3.0, max_dim=512,
            )
            self.assertGreater(st["disk_bytes"], 0)
            self.assertGreater(st["mean_full_coverage"], 0.4)

    def test_format_p0_markdown(self) -> None:
        md = format_p0_markdown("S2_tea_table", [{
            "label": "v2_F+E1+MC (jointZ)", "atlas_mib": 3.48, "bg_mib": 40.32, "total_est_mib": 43.80,
            "atlas_sec": 25.0, "bg_sec": 179.5, "e2e_sec": 204.5, "psnr": 15.5, "ssim": 0.60, "roi_psnr": 16.5,
            "roi_shift_gain_db": 1.2, "chart_psnr": 15.2, "chart_int_psnr": 15.6, "chart_brd_psnr": 13.8, "bg_psnr": 21.0,
            "vis_ocr_pct": 69.0, "vis_hits": "0/4", "rap_ocr_pct": 92.9, "rap_zh_pct": 89.5, "rap_hits": "2/4",
            "qr_ok": "1/3", "full_cov": 0.84, "roi_cov": 0.98, "occ_bg_pct": 2.3,
        }], [["http://example.com"], [], []])
        self.assertIn("Atlas MiB", md)
        self.assertIn("1/3", md)

    def test_decode_s2_qr_applies_rotate_ccw_before_crop(self) -> None:
        import json
        import subprocess
        from unittest.mock import patch
        from PIL import Image

        # Construct a 100x200 ROI (H=200, W=100); after rotate(270, expand=True) -> size (200, 100).
        bx0, by0, bx1, by1 = S2_QR_REL_BOX_PER_VIEW[1]
        upright = np.zeros((100, 200, 3), dtype=np.uint8)
        upright[int(100 * by0):int(100 * by1), int(200 * bx0):int(200 * bx1)] = 255
        # Inverse of rotate(270) is rotate(90)
        img = np.asarray(Image.fromarray(upright).rotate(90, expand=True))

        def fake_run(cmd, capture_output=True, text=True, check=True):
            out = []
            for p in cmd[1:]:
                with Image.open(p) as im:
                    arr = np.asarray(im)
                    out.append({"path": p, "barcodes": [{"payload": f"{im.size[0]}x{im.size[1]}:{int(arr.mean())}"}]})
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(out), stderr="")

        with patch("tools.experiments.p0_hybrid_ablation.subprocess.run", side_effect=fake_run):
            res = _decode_s2_qr_payloads([img, img], [0, 0, 100, 200], Path("fake_barcode"), rot_ccw=270)
        ew = int(200 * bx1) - int(200 * bx0)
        eh = int(100 * by1) - int(100 * by0)
        self.assertEqual(res[1][0], f"{ew}x{eh}:255")


if __name__ == "__main__":
    unittest.main()
