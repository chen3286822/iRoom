"""Cross-platform CUDA (Windows RTX 3070 / NVIDIA GPU) textured surfel training pipeline (IRGS v3 SH3).

Reuses the exact dataset preparation, Global Loop-Closure PyCOLMAP BA, optical-LiDAR point fusion,
4K still crop extraction, and training schedule from `tools/splat/metal_trainer.py`, and executes
the clean-room NVRTC CUDA kernel backend (`tools/experiments/torch_e07_trainer.py` + `CudaE07Shaders.cu`).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from tools.splat.metal_trainer import prepare_metal_dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
_CUDA_PROBE_CACHE: bool | None = None


def cuda_surfel_available() -> bool:
    """Return True when PyTorch + NVIDIA CUDA + NVRTC shader are available for Windows/Linux GPU training."""
    global _CUDA_PROBE_CACHE
    if _CUDA_PROBE_CACHE is not None:
        return _CUDA_PROBE_CACHE
    if os.environ.get("IROOM_FORCE_BRUSH") == "1":
        _CUDA_PROBE_CACHE = False
        return False
    try:
        import torch
        if not torch.cuda.is_available():
            _CUDA_PROBE_CACHE = False
            return False
        shader = REPO_ROOT / "tools/experiments/CudaE07Shaders.cu"
        meipass = getattr(sys, "_MEIPASS", None)
        if not shader.is_file() and meipass:
            shader = Path(meipass) / "cuda-trainer/CudaE07Shaders.cu"
        _CUDA_PROBE_CACHE = shader.is_file()
        return _CUDA_PROBE_CACHE
    except Exception:
        _CUDA_PROBE_CACHE = False
        return False


def run_cuda_training(
    dataset_dir: Path,
    work_dir: Path,
    steps: int = 1500,
    seed: int = 42,
    check_cancel=None,
    on_prepare=None,
    on_train_start=None,
    on_progress=None,
    stop_event: threading.Event | None = None,
    device: str = "cuda",
) -> tuple[Path, Path, dict]:
    """Run full clean-room CUDA textured surfel training matching macOS Metal schedule & IRGS v3 output."""
    if check_cancel:
        check_cancel()

    cuda_ds = work_dir / "cuda_ds"
    prep_info = prepare_metal_dataset(dataset_dir, cuda_ds, check_cancel=check_cancel, on_progress=on_prepare)
    if check_cancel:
        check_cancel()

    exports = work_dir / "exports"
    exports.mkdir(parents=True, exist_ok=True)

    is_large = bool(prep_info.get("is_large_room", False))
    n_vid = int(prep_info.get("frames", 1))
    effective_steps = max(steps, min(5000, n_vid * 48)) if (is_large and steps >= 500) else steps
    ply_out = exports / f"model_{effective_steps}.ply"
    tex_out = exports / f"model_{effective_steps}.itex"
    stats_out = exports / "stats.json"

    has_stills = prep_info["still_crops"] > 0
    init_pts = int(prep_info.get("init_pts", 20000))
    max_splats = min(135000, max(95000, init_pts + 45000)) if is_large else max(50000, init_pts + 15000)

    if effective_steps >= 600:
        if is_large:
            tex_start = int(round(effective_steps * 0.50))
            refine_stop = int(round(effective_steps * 0.44))
            depth_decay = int(round(effective_steps * 0.22))
            lr_tex = "0.020" if has_stills else "0.015"
        else:
            tex_start = int(round(effective_steps * 0.30))
            refine_stop = int(round(effective_steps * 0.27))
            depth_decay = int(round(effective_steps * 0.10))
            lr_tex = "0.022"
    else:
        tex_start = max(20, effective_steps // 2)
        refine_stop = max(10, int(round(effective_steps * 0.40)))
        depth_decay = max(10, int(round(effective_steps * 0.20)))
        lr_tex = "0.022"

    if getattr(sys, "frozen", False):
        cmd_prefix = [sys.executable, "--cuda-train"]
    else:
        cmd_prefix = [sys.executable, "-u", "-m", "tools.experiments.torch_e07_trainer"]

    cmd = cmd_prefix + [
        "--mode", "train",
        "--device", device,
        "--dataset", str(cuda_ds),
        "--out", str(ply_out),
        "--out-tex", str(tex_out),
        "--stats", str(stats_out),
        "--steps", str(effective_steps),
        "--seed", str(seed),
        "--sh-degree", "3",
        "--max-splats", str(max_splats),
        "--init-scale", "0.006" if is_large else "0.0045",
        "--surfel-init",
        "--surfel-flat-ratio", "0.10" if is_large else "0.08",
        "--split-scale-thresh", "0.009" if is_large else "0.0065",
        "--max-per-refine", "6000" if is_large else "5000",
        "--depth-lambda", "0.14" if is_large else "0.12",
        "--free-lambda", "0.55" if is_large else "0.60",
        "--tight-lambda", "0.0",
        "--normal-lambda", "0.14" if is_large else "0.15",
        "--surf-normal-lambda", "0.025",
        "--normal-edge-min", "0.0",
        "--scale-flat-lambda", "0.14" if is_large else "0.15",
        "--scale-max-lambda", "0.25",
        "--scale-max-thresh", "0.075" if is_large else "0.065",
        "--use-edge-weight", "1",
        "--depth-decay-start", str(depth_decay),
        "--refine-stop", str(refine_stop),
        "--reset-opac-step", "0",
        "--still-prob", ("0.48" if is_large else "0.60") if has_stills else "0.0",
        "--tex-res", "16",
        "--tex-start", str(tex_start),
        "--lr-tex", lr_tex,
        "--tex-freeze-geom",
    ]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc_opts = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}

    log_path = work_dir / "cuda_trainer.log"
    with (
        log_path.open("wb") as log,
        log_path.open("rb") as reader,
        subprocess.Popen(
            cmd,
            cwd=work_dir,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            **proc_opts,
        ) as proc,
    ):
        if on_train_start:
            on_train_start(effective_steps)
        try:
            while proc.poll() is None:
                if stop_event is not None:
                    stop_event.wait(0.3)
                else:
                    threading.Event().wait(0.3)
                if check_cancel:
                    check_cancel()
                chunk = reader.read()
                if chunk and on_progress:
                    matches = re.findall(rb"step\s+(\d+)\s+\|\s+splats=\s*(\d+)", chunk)
                    if matches:
                        step_i, splat_n = map(int, matches[-1])
                        on_progress(step_i, splat_n)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if check_cancel:
        check_cancel()
    if proc.returncode or not ply_out.is_file() or not tex_out.is_file():
        raise RuntimeError(f"CUDA 重建未生成最终模型（退出码 {proc.returncode}），请查看任务目录的 cuda_trainer.log")

    stats = json.loads(stats_out.read_text(encoding="utf8")) if stats_out.is_file() else {}
    stats["prepare"] = prep_info
    return ply_out, tex_out, stats
