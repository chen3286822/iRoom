"""Turnkey WSL2 / RTX 3070 Ti (8 GiB VRAM) runner, held-out renderer, and packager for S1_bookshelf.

Supports official upstream:
  - Textured Gaussians (bchao1/textured-gaussians @ b7ed080)
  - A²TG (Rickyeeeeee/A2TG @ 90108a6)

Subcommands:
  run          Train Stage-1 2DGS (cached/reused if present) + Stage-2 textured model, then render-eval.
  render-eval  Render held-out views from a saved checkpoint at exact eval_poses.json cameras and score.
  package      Zip ONLY lightweight renders/scores/stats/cfg/logs (NO .pt/.ply weights) + SHA256SUMS.txt.

Top-level imports use stdlib + numpy + PIL only so this script runs cleanly inside any conda env.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

PRESETS: dict[str, dict[str, Any]] = {
    "tg_compact_1500": {
        "method": "tg",
        "model_type": "textured_gaussians",
        "pre_steps": 1500,
        "steps": 1500,
        "pre_pts": 43500,
        "pts": 43500,
        "tex_res": 5,
        "approx_mib": 26.4,
        "label": "TG 5x5 Compact (1.5k+1.5k)",
    },
    "tg_high_1500": {
        "method": "tg",
        "model_type": "textured_gaussians",
        "pre_steps": 1500,
        "steps": 1500,
        "pre_pts": 43500,
        "pts": 43500,
        "tex_res": 7,
        "approx_mib": 42.3,
        "label": "TG 7x7 High (1.5k+1.5k)",
    },
    "a2tg_compact_1500": {
        "method": "a2tg",
        "model_type": "a2tg",
        "pre_steps": 1500,
        "steps": 1500,
        "pre_pts": 46000,
        "pts": 40500,
        "tex_res": 4,
        "max_tex_res": 16,
        "upscale_grad2d": 2.0e-5,
        "upscale_stop_iter": 1002,
        "approx_mib": 26.9,
        "label": "A2TG init4 Compact (1.5k+1.5k)",
    },
    "a2tg_high_1500": {
        "method": "a2tg",
        "model_type": "a2tg",
        "pre_steps": 1500,
        "steps": 1500,
        "pre_pts": 46000,
        "pts": 35600,
        "tex_res": 6,
        "max_tex_res": 16,
        "upscale_grad2d": 2.0e-5,
        "upscale_stop_iter": 1002,
        "approx_mib": 43.6,
        "label": "A2TG init6 High (1.5k+1.5k)",
    },
    "tg_compact_7000": {
        "method": "tg",
        "model_type": "textured_gaussians",
        "pre_steps": 7000,
        "steps": 7000,
        "pre_pts": 43500,
        "pts": 43500,
        "tex_res": 5,
        "approx_mib": 26.4,
        "label": "TG 5x5 Compact (7k+7k)",
    },
    "tg_high_7000": {
        "method": "tg",
        "model_type": "textured_gaussians",
        "pre_steps": 7000,
        "steps": 7000,
        "pre_pts": 43500,
        "pts": 43500,
        "tex_res": 7,
        "approx_mib": 42.3,
        "label": "TG 7x7 High (7k+7k)",
    },
    "a2tg_compact_7000": {
        "method": "a2tg",
        "model_type": "a2tg",
        "pre_steps": 7000,
        "steps": 7000,
        "pre_pts": 46000,
        "pts": 40500,
        "tex_res": 4,
        "max_tex_res": 16,
        "upscale_grad2d": 2.0e-5,
        "upscale_stop_iter": 5002,
        "approx_mib": 26.9,
        "label": "A2TG init4 Compact (7k+7k)",
    },
    "a2tg_high_7000": {
        "method": "a2tg",
        "model_type": "a2tg",
        "pre_steps": 7000,
        "steps": 7000,
        "pre_pts": 46000,
        "pts": 35600,
        "tex_res": 6,
        "max_tex_res": 16,
        "upscale_grad2d": 2.0e-5,
        "upscale_stop_iter": 5002,
        "approx_mib": 43.6,
        "label": "A2TG init6 High (7k+7k)",
    },
}

NEVER_EVAL_STEP = 1_000_000
FREEZE_REFINE_START = 1_000_000_000_000


def _trainer_relpath(method: str) -> str:
    if method == "tg":
        return "examples/simple_trainer_textured_gaussians.py"
    if method == "a2tg":
        return "examples/trainer.py"
    raise ValueError(f"Unsupported method: {method!r}")


def build_stage_cmd(
    *,
    python_exe: str,
    repo_dir: Path,
    preset_name: str,
    stage: str,
    data_dir: Path,
    result_dir: Path,
    test_every: int = 999_999,
    pretrained_ckpt: Path | None = None,
    upscale_stop_iter: int | None = None,
) -> list[str]:
    """Build exact upstream tyro CLI command list for Stage 1 ('pre') or Stage 2 ('model')."""
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name!r}. Valid: {sorted(PRESETS)}")
    p = PRESETS[preset_name]
    method = p["method"]
    trainer = str(repo_dir / _trainer_relpath(method))

    if stage == "pre":
        steps = int(p["pre_steps"])
        pts = int(p["pre_pts"])
        cmd = [
            python_exe, trainer, "mcmc",
            "--data-dir", str(data_dir),
            "--data-factor", "1",
            "--result-dir", str(result_dir),
            "--test-every", str(int(test_every)),
            "--max-steps", str(steps),
            "--save-steps", str(steps),
            "--eval-steps", str(NEVER_EVAL_STEP),
            "--disable-viewer",
            "--model-type", "2dgs",
            "--init-type", "sfm",
            "--init-num-pts", str(pts),
            "--strategy.cap-max", str(pts),
        ]
        if method == "a2tg":
            # 2DGS has no texture gradients. A²TG otherwise logs a missing
            # grad2d at step 100, even though texture updates are inactive.
            cmd.extend(["--absgrad", "--upscale-start-iter", str(steps)])
        return cmd

    if stage == "model":
        if pretrained_ckpt is None:
            raise ValueError("pretrained_ckpt is required for stage='model'")
        steps = int(p["steps"])
        pts = int(p["pts"])
        cmd = [
            python_exe, trainer, "mcmc",
            "--data-dir", str(data_dir),
            "--data-factor", "1",
            "--result-dir", str(result_dir),
            "--test-every", str(int(test_every)),
            "--max-steps", str(steps),
            "--save-steps", str(steps),
            "--eval-steps", str(NEVER_EVAL_STEP),
            "--disable-viewer",
            "--model-type", p["model_type"],
            "--init-type", "pretrained",
            "--pretrained-path", str(pretrained_ckpt),
            "--init-num-pts", str(pts),
            "--strategy.cap-max", str(pts),
            "--strategy.refine-start-iter", str(FREEZE_REFINE_START),
            "--texture-resolution", str(int(p["tex_res"])),
            "--textured-rgb",
            "--textured-alpha",
        ]
        if method == "a2tg":
            cmd.extend([
                "--absgrad",
                "--max-tex-res", str(int(p["max_tex_res"])),
                "--upscale-grad2d", str(p["upscale_grad2d"]),
                "--upscale-start-iter", "0",
                "--upscale-stop-iter", str(int(p["upscale_stop_iter"] if upscale_stop_iter is None else upscale_stop_iter)),
                "--upscale-every", "500",
            ])
        return cmd

    raise ValueError(f"Unsupported stage: {stage!r}")


# ---- Self-contained metrics (match tools/experiments/score_poses.py & depth_priors.py) ----

def score_rgb_blocks(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    """Non-overlapping 8x8 block PSNR & SSIM matching tools/experiments/score_poses.py."""
    h, w, c = a.shape
    h8, w8 = (h // 8) * 8, (w // 8) * 8
    x = a[:h8, :w8].astype(np.float64).reshape(h8 // 8, 8, w8 // 8, 8, c)
    y = b[:h8, :w8].astype(np.float64).reshape(h8 // 8, 8, w8 // 8, 8, c)
    mse = float(np.mean((x - y) ** 2))
    m = x.mean((1, 3))
    n = y.mean((1, 3))
    cov = (x * y).mean((1, 3)) - m * n
    lum = (2.0 * m * n + 2.55 ** 2) / (m * m + n * n + 2.55 ** 2)
    con = (2.0 * cov + 7.65 ** 2) / (x.var((1, 3)) + y.var((1, 3)) + 7.65 ** 2)
    return {
        "psnr_db": float(10.0 * np.log10((255.0 ** 2) / mse)) if mse else None,
        "ssim": float(np.mean(lum * con)),
    }


def sobel_magnitude(rgb_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gray = (0.299 * rgb_u8[..., 0] + 0.587 * rgb_u8[..., 1] + 0.114 * rgb_u8[..., 2]) / 255.0
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    return np.hypot(gx, gy), gx, gy


def measure_edge_width_10_90(gt_rgb: np.ndarray, pred_rgb: np.ndarray, max_samples: int = 400) -> dict[str, Any]:
    gt_gray = (0.299 * gt_rgb[..., 0] + 0.587 * gt_rgb[..., 1] + 0.114 * gt_rgb[..., 2]) / 255.0
    pr_gray = (0.299 * pred_rgb[..., 0] + 0.587 * pred_rgb[..., 1] + 0.114 * pred_rgb[..., 2]) / 255.0
    mag, gx, gy = sobel_magnitude(gt_rgb)
    h, w = gt_gray.shape
    interior = np.zeros((h, w), dtype=bool)
    interior[8:-8, 8:-8] = True
    if not np.any(interior):
        return {"gt_width_px": None, "pred_width_px": None, "width_ratio": None, "count": 0}
    thresh = max(0.35, float(np.percentile(mag[interior], 95)))
    ang_x = gx / np.maximum(mag, 1e-6)
    ang_y = gy / np.maximum(mag, 1e-6)
    ys, xs = np.where(interior & (mag >= thresh))
    if len(ys) == 0:
        return {"gt_width_px": None, "pred_width_px": None, "width_ratio": None, "count": 0}

    order = np.argsort(-mag[ys, xs])
    ys, xs = ys[order], xs[order]

    def sample_bilinear(img: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
        y0 = np.floor(fy).astype(np.int32)
        x0 = np.floor(fx).astype(np.int32)
        wy = fy - y0
        wx = fx - x0
        return (
            (1 - wy) * (1 - wx) * img[y0, x0]
            + (1 - wy) * wx * img[y0, x0 + 1]
            + wy * (1 - wx) * img[y0 + 1, x0]
            + wy * wx * img[y0 + 1, x0 + 1]
        )

    t = np.linspace(-6.0, 6.0, 49, dtype=np.float32)
    gt_widths, pr_widths = [], []
    used = np.zeros((h // 6 + 1, w // 6 + 1), dtype=bool)

    def width_10_90(prof: np.ndarray) -> float | None:
        lo = float(np.mean(prof[:5]))
        hi = float(np.mean(prof[-5:]))
        span = hi - lo
        if abs(span) < 0.15:
            return None
        if span < 0:
            prof = -prof
            lo, hi = -lo, -hi
            span = hi - lo
        v10 = lo + 0.10 * span
        v50 = lo + 0.50 * span
        v90 = lo + 0.90 * span
        c_mid = len(prof) // 2
        crossings = [k for k in range(len(prof) - 1) if prof[k] <= v50 <= prof[k + 1]]
        if not crossings:
            return None
        c = min(crossings, key=lambda k: abs(k - c_mid))
        i10 = None
        for k in range(c + 1, 0, -1):
            if prof[k - 1] <= v10 <= prof[k]:
                denom = max(1e-6, float(prof[k] - prof[k - 1]))
                i10 = float(t[k - 1] + (v10 - prof[k - 1]) / denom * (t[k] - t[k - 1]))
                break
        i90 = None
        for k in range(c, len(prof) - 1):
            if prof[k] <= v90 <= prof[k + 1]:
                denom = max(1e-6, float(prof[k + 1] - prof[k]))
                i90 = float(t[k] + (v90 - prof[k]) / denom * (t[k + 1] - t[k]))
                break
        if i10 is None or i90 is None or i90 <= i10:
            return None
        return float(i90 - i10)

    for y, x in zip(ys, xs):
        if len(pr_widths) >= max_samples:
            break
        gy_b, gx_b = int(y) // 6, int(x) // 6
        if used[gy_b, gx_b]:
            continue
        nx, ny = float(ang_x[y, x]), float(ang_y[y, x])
        py = y + t * ny
        px = x + t * nx
        if py.min() < 0 or py.max() >= h - 1 or px.min() < 0 or px.max() >= w - 1:
            continue
        gw = width_10_90(sample_bilinear(gt_gray, py, px))
        if gw is None or gw > 4.5:
            continue
        pw = width_10_90(sample_bilinear(pr_gray, py, px))
        if pw is None:
            continue
        used[gy_b, gx_b] = True
        gt_widths.append(gw)
        pr_widths.append(pw)

    if not pr_widths:
        return {"gt_width_px": None, "pred_width_px": None, "width_ratio": None, "count": 0}
    gm = float(median(gt_widths))
    pm = float(median(pr_widths))
    return {"gt_width_px": gm, "pred_width_px": pm, "width_ratio": pm / max(gm, 1e-6), "count": len(pr_widths)}


def fft_band_ratios(gt_roi: np.ndarray, pr_roi: np.ndarray) -> tuple[float, float]:
    def lum(a: np.ndarray) -> np.ndarray:
        return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]

    g = lum(gt_roi.astype(np.float64))
    p = lum(pr_roi.astype(np.float64))
    g -= g.mean()
    p -= p.mean()
    h, w = g.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    fg = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2
    fp = np.abs(np.fft.fftshift(np.fft.fft2(p * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=0.5))
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=0.5))
    rr = np.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    m_mid = (rr >= 0.15) & (rr < 0.35)
    m_hi = (rr >= 0.35) & (rr < 0.70)
    return (
        float(fp[m_mid].sum() / max(float(fg[m_mid].sum()), 1e-9)),
        float(fp[m_hi].sum() / max(float(fg[m_hi].sum()), 1e-9)),
    )


def eval_rgb_metrics(pr: np.ndarray, gt: np.ndarray, roi: list[int]) -> dict[str, float | None]:
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    full = score_rgb_blocks(pr, gt)
    gt_roi = gt[ry0:ry1, rx0:rx1]
    pr_roi = pr[ry0:ry1, rx0:rx1]
    roim = score_rgb_blocks(pr_roi, gt_roi)
    gt_mag, _, _ = sobel_magnitude(gt_roi)
    pr_mag, _, _ = sobel_magnitude(pr_roi)
    e_mask = gt_mag >= np.percentile(gt_mag, 90)
    sharp = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
    ew = measure_edge_width_10_90(gt_roi, pr_roi)
    contrast = float(pr_roi.astype(np.float64).std() / max(float(gt_roi.astype(np.float64).std()), 1e-6))
    fft_mid, fft_hi = fft_band_ratios(gt_roi, pr_roi)
    return {
        "full_psnr": full["psnr_db"],
        "full_ssim": full["ssim"],
        "roi_psnr": roim["psnr_db"],
        "roi_ssim": roim["ssim"],
        "edge_w": ew["pred_width_px"],
        "sharp": sharp,
        "contrast": contrast,
        "p5": float(np.percentile(pr_roi, 5)),
        "p95": float(np.percentile(pr_roi, 95)),
        "fft_mid": fft_mid,
        "fft_high": fft_hi,
    }


def _median_metrics(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    keys = [
        "full_psnr", "full_ssim", "roi_psnr", "roi_ssim",
        "edge_w", "sharp", "contrast", "p5", "p95", "fft_mid", "fft_high",
    ]
    out: dict[str, float | None] = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(median(vals)) if vals else None
    return out


# ---- GPU peak memory monitor ----

class _GpuPeakMonitor:
    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> float:
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if r.returncode == 0 and r.stdout.strip():
                vals = [float(x.strip()) for x in r.stdout.strip().splitlines() if x.strip()]
                return max(vals) if vals else 0.0
        except Exception:
            pass
        return 0.0

    def _loop(self) -> None:
        while not self._stop.is_set():
            v = self._sample()
            if v > self.peak_mib:
                self.peak_mib = v
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.peak_mib = max(self.peak_mib, self._sample())
        self._thread.start()

    def stop(self) -> float:
        self._stop.set()
        self._thread.join(timeout=5)
        self.peak_mib = max(self.peak_mib, self._sample())
        return self.peak_mib


def _run_and_log(cmd: list[str], log_path: Path, cwd: Path) -> tuple[float, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mon = _GpuPeakMonitor()
    mon.start()
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            if any(k in line for k in ("Model initialized", "Running evaluation", "Error", "Traceback", "OOM", "Upscale", "1500/1500", "7000/7000")):
                print(line, end="", flush=True)
        rc = proc.wait()
    elapsed = time.monotonic() - t0
    peak_mib = mon.stop()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}). See log: {log_path}")
    return elapsed, peak_mib


def _find_latest_ckpt(result_dir: Path, target_steps: int) -> Path:
    ckpt_dir = result_dir / "ckpts"
    expected = ckpt_dir / f"ckpt_{target_steps - 1}.pt"
    if expected.exists():
        return expected
    cands = sorted(
        ckpt_dir.glob("ckpt_*.pt"),
        key=lambda p: int(m.group(1)) if (m := re.search(r"ckpt_(\d+)\.pt$", p.name)) else -1,
    )
    if not cands:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    return cands[-1]


# ---- Subcommand: render-eval ----

def cmd_render_eval(args: argparse.Namespace) -> None:
    import torch
    import yaml

    repo_dir = Path(args.repo_dir).resolve()
    run_dir = Path(args.run_dir).resolve()
    eval_dir = Path(args.eval_dir).resolve()
    cfg_path = run_dir / "cfg.yml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")

    examples_dir = str(repo_dir / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))

    method = args.method
    if method == "tg":
        import simple_trainer_textured_gaussians as mod
    elif method == "a2tg":
        import trainer as mod
    else:
        raise ValueError(f"Unsupported method: {method!r}")

    from datasets.normalize import transform_cameras

    # Both upstream trainers dump vars(cfg), including the strategy object.
    # Only load the local training output, never configs from downloaded archives.
    saved = yaml.unsafe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = mod.Config(**saved) if isinstance(saved, dict) else saved
    if args.data_dir is not None:
        cfg.data_dir = str(Path(args.data_dir).resolve())
    cfg.disable_viewer = True
    cfg.result_dir = str(run_dir)

    ckpt_path = Path(args.ckpt).resolve() if args.ckpt else _find_latest_ckpt(run_dir, int(cfg.max_steps))
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    # Load checkpoint first so we don't fail if an old pretrained_path moved.
    if getattr(cfg, "init_type", "") == "pretrained" and (
        not cfg.pretrained_path or not Path(cfg.pretrained_path).exists()
    ):
        cfg.init_type = "sfm"
        cfg.pretrained_path = None

    mod.cfg = cfg  # Match the upstream CLI's module-level configuration.
    runner = mod.Runner(cfg)
    ckpt = torch.load(str(ckpt_path), map_location=runner.device, weights_only=False)
    for k in runner.splats.keys():
        if k in ckpt["splats"]:
            runner.splats[k].data = ckpt["splats"][k].to(runner.device)
    if method == "a2tg" and hasattr(runner, "constants"):
        for k in list(runner.constants.keys()):
            if k in ckpt:
                v = ckpt[k]
                runner.constants[k] = v.to(runner.device) if hasattr(v, "to") else v

    eval_meta = json.loads((eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    norm_tf = runner.parser.transform
    gt_dir = eval_dir / "gt_views"
    if not gt_dir.exists():
        gt_dir = eval_dir

    scores: dict[str, Any] = {}
    with torch.no_grad():
        for pose_tag in ("shared_aligned", "raw_arkit"):
            view_rows = []
            for v in eval_meta["views"]:
                idx = int(v["index"])
                W, H = int(v["w"]), int(v["h"])
                K = np.array(
                    [[v["fx"], 0.0, v["cx"]], [0.0, v["fy"], v["cy"]], [0.0, 0.0, 1.0]],
                    dtype=np.float64,
                )
                w2c_cv = np.array(v[pose_tag]["w2c_cv"], dtype=np.float64)
                c2w_cv = np.linalg.inv(w2c_cv)
                c2w_norm = transform_cameras(norm_tf, c2w_cv[None])[0]

                c2w_t = torch.from_numpy(c2w_norm).float().to(runner.device)[None]
                K_t = torch.from_numpy(K).float().to(runner.device)[None]
                out = runner.rasterize_splats(
                    camtoworlds=c2w_t,
                    Ks=K_t,
                    width=W,
                    height=H,
                    sh_degree=cfg.sh_degree,
                    near_plane=cfg.near_plane,
                    far_plane=cfg.far_plane,
                    render_mode="RGB+ED",
                )
                colors = out[0][0, ..., :3]
                if not torch.isfinite(colors).all():
                    raise ValueError(f"Non-finite RGB in {pose_tag} view {idx}")
                colors = colors.clamp(0.0, 1.0)
                pr_u8 = (colors.cpu().numpy() * 255.0).round().astype(np.uint8)
                Image.fromarray(pr_u8).save(run_dir / f"{pose_tag}_{idx}.png")

                gt_path = gt_dir / v["image"]
                with Image.open(gt_path) as gim:
                    gt_u8 = np.asarray(gim.convert("RGB"))
                m = eval_rgb_metrics(pr_u8, gt_u8, roi)
                m["view"] = idx
                m["frame"] = int(v["frame"])
                view_rows.append(m)

            scores[pose_tag] = {"views": view_rows, "median": _median_metrics(view_rows)}
            med = scores[pose_tag]["median"]
            print(
                f"  [{pose_tag:14s}] PSNR={med['full_psnr']:.3f} SSIM={med['full_ssim']:.4f} "
                f"| rPSNR={med['roi_psnr']:.3f} rSSIM={med['roi_ssim']:.4f} "
                f"| EW={med['edge_w']:.2f} sharp={med['sharp']:.3f} ctr={med['contrast']:.3f} "
                f"fft={med['fft_mid']:.3f}/{med['fft_high']:.3f}",
                flush=True,
            )

    (run_dir / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    ckpt_mib = float(ckpt_path.stat().st_size / (1024 * 1024))
    points = int(runner.splats["means"].shape[0])
    stats_path = run_dir / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats.update({
        "method": method,
        "ckpt": ckpt_path.name,
        "MiB": ckpt_mib,
        "points": points,
        "eval_step": int(ckpt.get("step", -1)),
    })
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[render-eval OK] {run_dir} ({points} pts, {ckpt_mib:.2f} MiB)", flush=True)


# ---- Subcommand: run ----

def cmd_run(args: argparse.Namespace) -> None:
    preset_name = args.preset
    p = PRESETS[preset_name]
    if args.upscale_stop_iter is not None and (p["method"] != "a2tg" or args.upscale_stop_iter < 1):
        raise ValueError("--upscale-stop-iter requires A2TG and a positive step")
    repo_dir = Path(args.repo_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    eval_dir = Path(args.eval_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    pre_dir = Path(args.pre_dir).resolve() if args.pre_dir else work_dir / f"pre_{p['method']}_{p['pre_pts']}_{p['pre_steps']}"
    run_dir = work_dir / preset_name
    run_dir.mkdir(parents=True, exist_ok=True)

    pre_expected = pre_dir / "ckpts" / f"ckpt_{int(p['pre_steps']) - 1}.pt"
    if pre_expected.exists() and not args.force_pre:
        print(f"[Stage-1 REUSE] {pre_expected}", flush=True)
        pre_sec, pre_peak = 0.0, 0.0
    else:
        pre_cmd = build_stage_cmd(
            python_exe=sys.executable,
            repo_dir=repo_dir,
            preset_name=preset_name,
            stage="pre",
            data_dir=data_dir,
            result_dir=pre_dir,
            test_every=args.test_every,
        )
        print(f"[Stage-1 RUN] {preset_name} -> {pre_dir}", flush=True)
        pre_sec, pre_peak = _run_and_log(pre_cmd, pre_dir / "train.log", cwd=work_dir)
        pre_expected = _find_latest_ckpt(pre_dir, int(p["pre_steps"]))

    model_cmd = build_stage_cmd(
        python_exe=sys.executable,
        repo_dir=repo_dir,
        preset_name=preset_name,
        stage="model",
        data_dir=data_dir,
        result_dir=run_dir,
        test_every=args.test_every,
        pretrained_ckpt=pre_expected,
        upscale_stop_iter=args.upscale_stop_iter,
    )
    print(f"[Stage-2 RUN] {preset_name} -> {run_dir}", flush=True)
    sec, peak = _run_and_log(model_cmd, run_dir / "train.log", cwd=work_dir)
    ckpt_path = _find_latest_ckpt(run_dir, int(p["steps"]))

    stats = {
        "preset": preset_name,
        "label": p["label"],
        "method": p["method"],
        "data_dir": str(data_dir),
        "test_every": int(args.test_every),
        "upscale_stop_iter": args.upscale_stop_iter or p.get("upscale_stop_iter"),
        "pre_seconds": pre_sec,
        "pre_peak_MiB": pre_peak,
        "seconds": sec,
        "peak_MiB": peak,
        "MiB": float(ckpt_path.stat().st_size / (1024 * 1024)),
        "steps": int(p["steps"]),
    }
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Run render-eval in a clean subprocess so peak VRAM accounting is isolated.
    re_cmd = [
        sys.executable, str(Path(__file__).resolve()), "render-eval",
        "--method", p["method"],
        "--repo-dir", str(repo_dir),
        "--run-dir", str(run_dir),
        "--data-dir", str(data_dir),
        "--eval-dir", str(eval_dir),
        "--ckpt", str(ckpt_path),
    ]
    print(f"[render-eval] {preset_name}", flush=True)
    _run_and_log(re_cmd, run_dir / "render_eval.log", cwd=work_dir)


# ---- Subcommand: package ----

_ALLOWED_FILENAMES = {
    "shared_aligned_0.png", "shared_aligned_1.png", "shared_aligned_2.png",
    "raw_arkit_0.png", "raw_arkit_1.png", "raw_arkit_2.png",
    "scores.json", "stats.json", "cfg.yml", "train.log", "render_eval.log",
}
_FORBIDDEN_SUFFIXES = {".pt", ".pth", ".ply", ".ckpt", ".splat", ".itex"}
_FORBIDDEN_DIRS = {"ckpts", "tb", "renders", "__pycache__"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_runs(work_dir: Path, out_zip: Path, sums_path: Path | None = None) -> dict[str, Any]:
    """Pack ONLY lightweight renders/scores/stats/cfg/logs (zero weights) + SUMMARY.md + SHA256SUMS.txt."""
    work_dir = work_dir.resolve()
    out_zip = out_zip.resolve()
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    if sums_path is None:
        sums_path = out_zip.with_name("SHA256SUMS.txt")

    collected: list[tuple[Path, str]] = []
    summaries: list[dict[str, Any]] = []

    for sub in sorted(p for p in work_dir.iterdir() if p.is_dir()):
        if sub.name in _FORBIDDEN_DIRS:
            continue
        scores_p = sub / "scores.json"
        stats_p = sub / "stats.json"
        if not scores_p.exists():
            continue
        for f in sorted(sub.iterdir()):
            if not f.is_file():
                continue
            if f.suffix.lower() in _FORBIDDEN_SUFFIXES:
                continue
            if f.name in _ALLOWED_FILENAMES:
                collected.append((f, f"{sub.name}/{f.name}"))
        sc = json.loads(scores_p.read_text(encoding="utf-8"))
        st = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.exists() else {}
        summaries.append({"name": sub.name, "stats": st, "scores": sc})

    if not collected:
        raise RuntimeError(f"No completed run folders with scores.json found under {work_dir}")

    lines = [
        "# S1_bookshelf Render Package",
        "",
        "Contains held-out renders (`shared_aligned_{0,1,2}.png`, `raw_arkit_{0,1,2}.png`),",
        "`scores.json`, `stats.json`, `cfg.yml`, and logs. Model weights (`.pt`/`.ply`) are excluded.",
        "",
        "|Run|Pts|MiB|Peak VRAM MiB|Train s|shPSNR|shSSIM|roiPSNR|roiSSIM|EW px|Sharp|FFT mid/high|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in summaries:
        st = item["stats"]
        sh = item["scores"].get("shared_aligned", {}).get("median", {})
        fmt = lambda v, d=3: f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
        fft_str = f"{fmt(sh.get('fft_mid'))} / {fmt(sh.get('fft_high'))}"
        lines.append(
            f"|`{item['name']}`|{st.get('points', '—')}|{fmt(st.get('MiB'), 2)}|"
            f"{fmt(st.get('peak_MiB'), 0)}|{fmt(st.get('seconds'), 1)}|"
            f"{fmt(sh.get('full_psnr'), 2)}|{fmt(sh.get('full_ssim'), 4)}|"
            f"{fmt(sh.get('roi_psnr'), 2)}|{fmt(sh.get('roi_ssim'), 4)}|"
            f"{fmt(sh.get('edge_w'), 2)}|{fmt(sh.get('sharp'), 3)}|{fft_str}|"
        )
    summary_md = "\n".join(lines) + "\n"

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("SUMMARY.md", summary_md)
        for src, arc in collected:
            zf.write(src, arcname=arc)

    digest = _sha256_file(out_zip)
    sums_path.write_text(f"{digest}  {out_zip.name}\n", encoding="utf-8")
    return {
        "zip": str(out_zip),
        "bytes": out_zip.stat().st_size,
        "sha256": digest,
        "sums": str(sums_path),
        "runs": [s["name"] for s in summaries],
        "files": len(collected) + 1,
    }


def cmd_package(args: argparse.Namespace) -> None:
    info = package_runs(Path(args.work_dir), Path(args.out), Path(args.sums) if args.sums else None)
    print(json.dumps(info, indent=2), flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    p_run = sp.add_parser("run", help="Run Stage-1 + Stage-2 training and render-eval for one preset.")
    p_run.add_argument("--preset", required=True, choices=sorted(PRESETS))
    p_run.add_argument("--repo-dir", required=True)
    p_run.add_argument("--data-dir", required=True)
    p_run.add_argument("--eval-dir", required=True)
    p_run.add_argument("--work-dir", required=True)
    p_run.add_argument("--pre-dir", default=None)
    p_run.add_argument("--test-every", type=int, default=999_999)
    p_run.add_argument("--upscale-stop-iter", type=int, help="A2TG only. Use 1002 for the fixed-memory two-upscale schedule.")
    p_run.add_argument("--force-pre", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_re = sp.add_parser("render-eval", help="Render held-out views from a saved checkpoint and score.")
    p_re.add_argument("--method", required=True, choices=["tg", "a2tg"])
    p_re.add_argument("--repo-dir", required=True)
    p_re.add_argument("--run-dir", required=True)
    p_re.add_argument("--eval-dir", required=True)
    p_re.add_argument("--data-dir", default=None)
    p_re.add_argument("--ckpt", default=None)
    p_re.set_defaults(func=cmd_render_eval)

    p_pkg = sp.add_parser("package", help="Package renders/scores/logs only (no weights) + SHA256SUMS.txt.")
    p_pkg.add_argument("--work-dir", required=True)
    p_pkg.add_argument("--out", required=True)
    p_pkg.add_argument("--sums", default=None)
    p_pkg.set_defaults(func=cmd_package)

    args = ap.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
