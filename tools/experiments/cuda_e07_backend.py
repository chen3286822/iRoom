"""Clean-room NVRTC + CUDA Driver backend for iRoom E07 / M6 Textured Surfel Training.

Compiles `tools/experiments/CudaE07Shaders.cu` at runtime using PyTorch's bundled NVRTC
(`nvrtc64_*.dll` on Windows / `libnvrtc.so*` on Linux) and launches kernels directly on
PyTorch's active CUDA stream via `nvcuda.dll` / `libcuda.so`.

Zero MSVC compiler, zero CUDA Toolkit install, zero third-party non-commercial code.
Memory-budgeted for 8 GB VRAM GPUs (RTX 3070 / 3070 Ti): training views live in CPU RAM
and only the active step's single view is transferred to pre-allocated GPU buffers.
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHADER_PATH = Path(__file__).resolve().parent / "CudaE07Shaders.cu"
K_PROJECTED_STRIDE = 96
K_GRAD2D_STRIDE = 64
K_TEXFRAME_STRIDE = 64


# ============================================================================
# ctypes mirrors of CudaE07Shaders.cu structs (exact 4-byte aligned layout)
# ============================================================================
class CameraUniforms(ctypes.Structure):
    _fields_ = [
        ("view", ctypes.c_float * 16),
        ("fx", ctypes.c_float),
        ("fy", ctypes.c_float),
        ("cx", ctypes.c_float),
        ("cy", ctypes.c_float),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("tilesX", ctypes.c_uint32),
        ("tilesY", ctypes.c_uint32),
        ("numSplats", ctypes.c_uint32),
        ("shDegree", ctypes.c_uint32),
        ("depthLambda", ctypes.c_float),
        ("freeLambda", ctypes.c_float),
        ("normalLambda", ctypes.c_float),
        ("surfNormalLambda", ctypes.c_float),
        ("ssimWeight", ctypes.c_float),
        ("scaleFlatLambda", ctypes.c_float),
        ("scaleMaxLambda", ctypes.c_float),
        ("scaleMaxThresh", ctypes.c_float),
        ("useEdgeWeight", ctypes.c_uint32),
        ("normalEdgeMin", ctypes.c_float),
        ("texRes", ctypes.c_uint32),
        ("texWeight", ctypes.c_float),
        ("tightLambda", ctypes.c_float),
        ("padTight", ctypes.c_float),
    ]


class AdamParams(ctypes.Structure):
    _fields_ = [
        ("lr", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("bc1", ctypes.c_float),
        ("bc2", ctypes.c_float),
        ("count", ctypes.c_uint32),
    ]


class TexAdamParams(ctypes.Structure):
    _fields_ = [
        ("lr", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("eps", ctypes.c_float),
        ("bc1", ctypes.c_float),
        ("bc2", ctypes.c_float),
        ("l2Lambda", ctypes.c_float),
        ("tvLambda", ctypes.c_float),
        ("texRes", ctypes.c_uint32),
        ("numSplats", ctypes.c_uint32),
    ]


# ============================================================================
# NVRTC + CUDA Driver dynamic loader
# ============================================================================
def _load_nvrtc_and_cuda(torch):
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if sys.platform == "win32":
        if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
        nvrtc_candidates = sorted(torch_lib.glob("nvrtc64_*.dll"))
        if not nvrtc_candidates:
            # Fallback to NVIDIA site-package or system PATH
            site_nvidia = Path(torch.__file__).resolve().parent.parent / "nvidia" / "cuda_nvrtc" / "bin"
            if site_nvidia.is_dir():
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(str(site_nvidia))
                nvrtc_candidates = sorted(site_nvidia.glob("nvrtc64_*.dll"))
        if not nvrtc_candidates:
            raise RuntimeError(
                f"找不到 nvrtc64_*.dll（已搜索 {torch_lib}）。请确认安装的是 CUDA 版 PyTorch。"
            )
        nvrtc = ctypes.CDLL(str(nvrtc_candidates[-1]))
        cuda = ctypes.CDLL("nvcuda.dll")
    else:
        nvrtc_candidates = sorted(torch_lib.glob("libnvrtc.so*"))
        if nvrtc_candidates:
            nvrtc = ctypes.CDLL(str(nvrtc_candidates[0]))
        else:
            nvrtc = ctypes.CDLL("libnvrtc.so")
        cuda = ctypes.CDLL("libcuda.so.1")

    # Configure NVRTC signatures
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
    ]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTX.restype = ctypes.c_int
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

    # Configure CUDA Driver API signatures
    cuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cuda.cuModuleLoadData.restype = ctypes.c_int
    cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cuda.cuModuleGetFunction.restype = ctypes.c_int
    cuda.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    cuda.cuLaunchKernel.restype = ctypes.c_int
    cuda.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    cuda.cuGetErrorString.restype = ctypes.c_int
    return nvrtc, cuda


def _resolve_shader_path(shader_path: Path | None = None) -> Path:
    if shader_path is not None and shader_path.is_file():
        return shader_path
    if SHADER_PATH.is_file():
        return SHADER_PATH
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "cuda-trainer" / "CudaE07Shaders.cu"
        if bundled.is_file():
            return bundled
    raise FileNotFoundError(f"找不到 CUDA 训练着色器 · {SHADER_PATH}")


class CudaModule:
    """NVRTC-compiled CUDA kernel module bound to PyTorch's active CUDA context."""

    KERNEL_NAMES = (
        "projectForward",
        "emitPairs",
        "buildTileRanges",
        "rasterizeForward",
        "computePixelLosses",
        "ssimWindowStats",
        "ssimGatherGrads",
        "surfNormalAndDepthChain",
        "finalizeDepthGrads",
        "rasterizeBackward",
        "projectBackward",
        "adamStep",
        "shAdamStep",
        "texAdamStep",
    )

    def __init__(self, torch, device, shader_path: Path = SHADER_PATH):
        self.torch = torch
        dev_idx = 0 if device.index is None else int(device.index)
        self.device = torch.device(f"cuda:{dev_idx}")
        # Ensure PyTorch initializes and binds the primary CUDA context for `device`
        torch.cuda.set_device(self.device)
        _ = torch.empty(1, device=self.device)

        self.nvrtc, self.cuda = _load_nvrtc_and_cuda(torch)
        src_bytes = _resolve_shader_path(shader_path).read_bytes()
        major, minor = torch.cuda.get_device_capability(self.device)
        # Clamp compute target to safe PTX level supported by CUDA 12.x NVRTC (e.g. compute_86 for RTX 3070)
        arch_opt = f"--gpu-architecture=compute_{major}{minor}".encode("ascii")

        prog = ctypes.c_void_p()
        rc = self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, b"CudaE07Shaders.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: code={rc}")
        try:
            opts = (ctypes.c_char_p * 2)(arch_opt, b"--std=c++17")
            rc = self.nvrtc.nvrtcCompileProgram(prog, 2, opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                log_buf = ctypes.create_string_buffer(max(1, log_sz.value))
                self.nvrtc.nvrtcGetProgramLog(prog, log_buf)
                raise RuntimeError(f"NVRTC compile failed (rc={rc}):\n{log_buf.value.decode('utf8', 'replace')}")
            ptx_sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            self._ptx = ctypes.create_string_buffer(ptx_sz.value)
            self.nvrtc.nvrtcGetPTX(prog, self._ptx)
        finally:
            self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))

        self.module = ctypes.c_void_p()
        rc = self.cuda.cuModuleLoadData(ctypes.byref(self.module), self._ptx)
        self._check_cu(rc, "cuModuleLoadData")

        self.funcs = {}
        for name in self.KERNEL_NAMES:
            fn = ctypes.c_void_p()
            rc = self.cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, name.encode("ascii"))
            self._check_cu(rc, f"cuModuleGetFunction({name})")
            self.funcs[name] = fn

    def _check_cu(self, rc: int, where: str):
        if rc != 0:
            msg = ctypes.c_char_p()
            self.cuda.cuGetErrorString(rc, ctypes.byref(msg))
            err = msg.value.decode("utf8", "replace") if msg.value else f"code={rc}"
            raise RuntimeError(f"CUDA error in {where}: {err} ({rc})")

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args: list):
        fn = self.funcs[name]
        c_args = []
        ptrs = (ctypes.c_void_p * len(args))()
        for i, a in enumerate(args):
            if hasattr(a, "data_ptr"):
                val = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, ctypes.Structure):
                val = a
            elif isinstance(a, ctypes._SimpleCData):
                val = a
            else:
                raise TypeError(f"Unsupported kernel arg type: {type(a)}")
            c_args.append(val)
            ptrs[i] = ctypes.cast(ctypes.byref(val), ctypes.c_void_p)
        stream = ctypes.c_void_p(self.torch.cuda.current_stream(self.device).cuda_stream)
        rc = self.cuda.cuLaunchKernel(
            fn,
            int(grid[0]), int(grid[1]), int(grid[2]),
            int(block[0]), int(block[1]), int(block[2]),
            0, stream, ptrs, None,
        )
        self._check_cu(rc, f"cuLaunchKernel({name})")


# ============================================================================
# Deterministic SplitMix64 RNG matching MetalE03Trainer.swift
# ============================================================================
class SplitMix64:
    def __init__(self, state: int):
        self.state = state & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def next_float(self) -> float:
        return float(self.next_u64() >> 40) / float(1 << 24)

    def next_gaussian(self) -> float:
        u1 = max(1e-7, self.next_float())
        u2 = self.next_float()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def next_int(self, upper: int) -> int:
        return self.next_u64() % upper


def _process_peak_rss_mib() -> float:
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF)
    denom = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
    return float(ru.ru_maxrss) / denom


@dataclass
class TrainConfig:
    steps: int = 1500
    seed: int = 42
    sh_degree: int = 3
    max_splats: int = 90000
    tex_res: int = 0
    tex_start: int = 350
    lr_tex: float = 0.03
    tex_l2: float = 1e-7
    tex_tv: float = 3e-7
    tex_freeze_geom: bool = False
    depth_decay_start: int = 0
    export_every: int = 0
    depth_lambda: float = 0.0
    free_lambda: float = 0.0
    tight_lambda: float = 0.0
    normal_lambda: float = 0.0
    surf_normal_lambda: float = 0.0
    ssim_weight: float = 0.2
    scale_flat_lambda: float = 0.0
    scale_max_lambda: float = 0.0
    scale_max_thresh: float = 0.06
    use_edge_weight: int = 1
    normal_edge_min: float = 0.0
    lr_pos_start: float = 0.0005
    lr_pos_end: float = 0.00005
    lr_scale: float = 0.005
    lr_rot: float = 0.001
    lr_opac: float = 0.03
    lr_sh_dc: float = 0.0025
    lr_sh_rest: float = 0.000125
    refine_start: int = 150
    refine_every: int = 100
    refine_stop: int = 1050
    reset_opac_step: int = 550
    grad_thresh: float = 0.00025
    split_scale_thresh: float = 0.018
    max_per_refine: int = 6500
    still_prob: float = 0.25
    stage2_stills_only: int = 0
    init_scale: float = 0.015
    surfel_init: bool = False
    surfel_flat_ratio: float = 0.10


def resolve_active_still_prob(cfg: TrainConfig, step: int, has_stills: bool) -> float:
    """Resolve still-frame sampling probability for step (mirrors MetalV2Trainer.swift)."""
    if not has_stills:
        return 0.0
    if cfg.tex_res > 0 and cfg.tex_freeze_geom and step < cfg.tex_start:
        return min(cfg.still_prob, 0.15) if step > 120 else 0.0
    if cfg.tex_res > 0 and cfg.stage2_stills_only and step >= cfg.tex_start:
        return 1.0
    return cfg.still_prob if step > 120 else 0.0


class CudaSurfelTrainer:
    """Exact CUDA counterpart of MetalE03Trainer.swift's MetalTrainer."""

    def __init__(self, torch, device_str: str = "cuda", shader_path: Path = SHADER_PATH):
        self.torch = torch
        dev = torch.device(device_str)
        if dev.type != "cuda":
            raise ValueError("CudaSurfelTrainer requires a CUDA device")
        self.device = torch.device(f"cuda:{0 if dev.index is None else dev.index}")
        self.mod = CudaModule(torch, self.device, shader_path=shader_path)

        self.capacity = 0
        self.num_splats = 0
        self.tex_res = 0
        self.tex_step_count = 0
        self.max_pairs = 1_500_000

        self.alloc_pixels = 0
        self.alloc_tiles = 0

    def allocate_splats(self, capacity: int, tex_res: int = 0):
        torch = self.torch
        dev = self.device
        self.capacity = int(capacity)
        self.tex_res = int(tex_res)

        self.pos = torch.zeros((capacity, 3), dtype=torch.float32, device=dev)
        self.scale = torch.zeros((capacity, 3), dtype=torch.float32, device=dev)
        self.rot = torch.zeros((capacity, 4), dtype=torch.float32, device=dev)
        self.opac = torch.zeros((capacity,), dtype=torch.float32, device=dev)
        self.sh = torch.zeros((capacity, 48), dtype=torch.float32, device=dev)

        self.g_pos = torch.zeros_like(self.pos)
        self.g_scale = torch.zeros_like(self.scale)
        self.g_rot = torch.zeros_like(self.rot)
        self.g_opac = torch.zeros_like(self.opac)
        self.g_sh = torch.zeros_like(self.sh)

        self.m_pos = torch.zeros_like(self.pos);     self.v_pos = torch.zeros_like(self.pos)
        self.m_scale = torch.zeros_like(self.scale); self.v_scale = torch.zeros_like(self.scale)
        self.m_rot = torch.zeros_like(self.rot);     self.v_rot = torch.zeros_like(self.rot)
        self.m_opac = torch.zeros_like(self.opac);   self.v_opac = torch.zeros_like(self.opac)
        self.m_sh = torch.zeros_like(self.sh);       self.v_sh = torch.zeros_like(self.sh)

        if tex_res > 0:
            self.tex = torch.zeros((capacity, tex_res, tex_res, 3), dtype=torch.float32, device=dev)
            self.g_tex = torch.zeros_like(self.tex)
            self.m_tex = torch.zeros_like(self.tex)
            self.v_tex = torch.zeros_like(self.tex)
            self.tex_frames = torch.zeros((capacity, K_TEXFRAME_STRIDE), dtype=torch.uint8, device=dev)
        else:
            self.tex = torch.zeros((1,), dtype=torch.float32, device=dev)
            self.g_tex = torch.zeros((1,), dtype=torch.float32, device=dev)
            self.m_tex = torch.zeros((1,), dtype=torch.float32, device=dev)
            self.v_tex = torch.zeros((1,), dtype=torch.float32, device=dev)
            self.tex_frames = torch.zeros((K_TEXFRAME_STRIDE,), dtype=torch.uint8, device=dev)

        self.grad2d_accum = torch.zeros((capacity,), dtype=torch.float32, device=dev)
        self.grad2d_count = torch.zeros((capacity,), dtype=torch.int32, device=dev)

        self.proj = torch.zeros((capacity, K_PROJECTED_STRIDE), dtype=torch.uint8, device=dev)
        self.tile_counts = torch.zeros((capacity,), dtype=torch.int32, device=dev)
        self.offsets = torch.zeros((capacity,), dtype=torch.int32, device=dev)
        self.grads2d = torch.zeros((capacity, K_GRAD2D_STRIDE), dtype=torch.uint8, device=dev)

        self.keys = torch.zeros((self.max_pairs,), dtype=torch.int64, device=dev)
        self.vals = torch.zeros((self.max_pairs,), dtype=torch.int32, device=dev)

    def ensure_image_buffers(self, w: int, h: int):
        torch = self.torch
        dev = self.device
        npix = w * h
        tiles = ((w + 15) // 16) * ((h + 15) // 16)
        if tiles > self.alloc_tiles:
            self.alloc_tiles = tiles
            self.tile_ranges = torch.zeros((tiles, 2), dtype=torch.int32, device=dev)
        if npix > self.alloc_pixels:
            self.alloc_pixels = npix
            self.out_color_alpha = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.out_depth_free = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.out_normal = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.d_rgb_free = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.d_depth_alpha = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.d_norm_aux = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.ssim_win_a = torch.zeros((npix * 3, 4), dtype=torch.float32, device=dev)
            self.ssim_loss_out = torch.zeros((npix,), dtype=torch.float32, device=dev)
            self.surf_grad_tmp = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.surf_loss_out = torch.zeros((npix,), dtype=torch.float32, device=dev)
            # Reusable single-view GPU staging buffers (keeps 100-view datasets well inside 8 GB VRAM!)
            self.view_re_gpu = torch.zeros((npix, 4), dtype=torch.float32, device=dev)
            self.view_d_gpu = torch.zeros((npix,), dtype=torch.float32, device=dev)
            self.view_m_gpu = torch.zeros((npix,), dtype=torch.uint8, device=dev)
            self.view_n_gpu = torch.zeros((npix, 4), dtype=torch.float32, device=dev)

    def ensure_pairs_capacity(self, needed: int):
        if needed <= self.max_pairs:
            return
        self.max_pairs = max(needed + needed // 2, self.max_pairs * 2)
        self.keys = self.torch.zeros((self.max_pairs,), dtype=self.torch.int64, device=self.device)
        self.vals = self.torch.zeros((self.max_pairs,), dtype=self.torch.int32, device=self.device)

    def load_point_cloud_ply(self, ply_path: Path, init_scale: float, max_cap: int, tex_res: int = 0):
        raw = ply_path.read_bytes()
        marker = b"end_header\n"
        end_idx = raw.find(marker)
        if end_idx < 0:
            raise ValueError(f"Invalid PLY header: {ply_path}")
        hdr = raw[:end_idx].decode("ascii")
        n = 0
        for line in hdr.splitlines():
            if line.startswith("element vertex "):
                n = int(line.split()[-1])
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        arr = np.frombuffer(raw, dtype=dt, count=n, offset=end_idx + len(marker))

        cap = max(max_cap, n)
        self.allocate_splats(cap, tex_res=tex_res)
        self.num_splats = n

        xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
        rgb = np.stack([arr["r"], arr["g"], arr["b"]], axis=-1).astype(np.float32) / 255.0
        sh_c0 = 0.28209479177387814
        ls = math.log(init_scale)
        init_logit = math.log(0.25 / 0.75)

        torch = self.torch
        self.pos[:n].copy_(torch.from_numpy(xyz))
        self.scale[:n].fill_(ls)
        self.rot[:n].zero_()
        self.rot[:n, 0].fill_(1.0)
        self.opac[:n].fill_(init_logit)
        self.sh[:n].zero_()
        self.sh[:n, :3].copy_(torch.from_numpy((rgb - 0.5) / sh_c0))

    def initialize_surfels_from_views(self, views: list[dict], flat_ratio: float):
        """Adaptive 3-KNN tangent scale + LiDAR normal alignment (exact match to MetalE03Trainer)."""
        rgbd = [v for v in views if not v["meta"].get("is_still", False)]
        if not rgbd or self.num_splats == 0:
            return
        n = self.num_splats
        pos_np = self.pos[:n].detach().cpu().numpy()
        min_s = float(math.exp(float(self.scale[0, 0].item())))
        max_s = 0.045
        cell = 0.06
        inv_cell = 1.0 / cell
        log_flat = math.log(max(0.02, min(1.0, flat_ratio)))

        # Fast spatial hash grid for 3-KNN tangent radius
        coords = np.floor(pos_np * inv_cell).astype(np.int32)
        grid: dict[tuple[int, int, int], list[int]] = {}
        for i in range(n):
            k = (int(coords[i, 0]), int(coords[i, 1]), int(coords[i, 2]))
            bucket = grid.get(k)
            if bucket is None:
                grid[k] = [i]
            else:
                bucket.append(i)

        radii = np.full(n, max_s, dtype=np.float32)
        # Process bucket-by-bucket in vectorized NumPy (100x faster than scalar Python loop)
        for (gx, gy, gz), idxs in grid.items():
            neigh = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        b = grid.get((gx + dx, gy + dy, gz + dz))
                        if b:
                            neigh.extend(b)
            if len(neigh) <= 1:
                continue
            pts_i = pos_np[idxs]
            pts_j = pos_np[neigh]
            # (len(idxs), len(neigh)) squared distances
            diff = pts_i[:, None, :] - pts_j[None, :, :]
            d2 = np.sum(diff * diff, axis=-1)
            d2[d2 < 1e-10] = 1e9
            if d2.shape[1] >= 3:
                part = np.partition(d2, 2, axis=1)[:, :3]
                has3 = np.all(part < 1e8, axis=1)
                d1 = np.min(part, axis=1)
                r = np.where(
                    has3,
                    np.sqrt(np.mean(part, axis=1)) * 0.72,
                    np.where(d1 < 1e8, np.sqrt(d1) * 0.85, max_s),
                )
            else:
                d1 = np.min(d2, axis=1)
                r = np.where(d1 < 1e8, np.sqrt(d1) * 0.85, max_s)
            radii[idxs] = np.clip(r, min_s, max_s).astype(np.float32)

        log_r = np.log(radii)
        scl_np = np.stack([log_r, log_r, log_r + log_flat], axis=-1).astype(np.float32)

        # Vectorized LiDAR surface normal accumulation across RGB-D views
        n_sum = np.zeros((n, 3), dtype=np.float32)
        w_sum = np.zeros((n,), dtype=np.float32)
        for v in rgbd:
            m = v["meta"]
            w_img, h_img = int(m["w"]), int(m["h"])
            fx, fy, cx, cy = float(m["fx"]), float(m["fy"]), float(m["cx"]), float(m["cy"])
            vm = np.array(m["view_col_major"], dtype=np.float32).reshape(4, 4).T
            R_w2c = vm[:3, :3]
            t_w2c = vm[:3, 3]
            cam = pos_np @ R_w2c.T + t_w2c
            z = -cam[:, 2]
            ok = (z > 0.15) & (z <= 6.5)
            if not np.any(ok):
                continue
            idx_ok = np.nonzero(ok)[0]
            cam_ok = cam[idx_ok]
            z_ok = z[idx_ok]
            ux = (fx * (cam_ok[:, 0] / z_ok) + cx).astype(np.int32)
            uy = (cy - fy * (cam_ok[:, 1] / z_ok)).astype(np.int32)
            inb = (ux >= 0) & (ux < w_img) & (uy >= 0) & (uy < h_img)
            if not np.any(inb):
                continue
            idx_ok = idx_ok[inb]; ux = ux[inb]; uy = uy[inb]; z_ok = z_ok[inb]
            pidx = uy * w_img + ux
            mask_vals = v["mask"][pidx]
            has_m = mask_vals != 0
            if not np.any(has_m):
                continue
            idx_ok = idx_ok[has_m]; pidx = pidx[has_m]; z_ok = z_ok[has_m]
            z_gt = v["depth"][pidx]
            z_match = np.isfinite(z_gt) & (np.abs(z_ok - z_gt) <= 0.085)
            if not np.any(z_match):
                continue
            idx_ok = idx_ok[z_match]; pidx = pidx[z_match]; z_ok = z_ok[z_match]
            n4 = v["normal"][pidx]
            n_cam = n4[:, :3]
            nl = np.linalg.norm(n_cam, axis=-1)
            n_ok = nl >= 0.5
            if not np.any(n_ok):
                continue
            idx_ok = idx_ok[n_ok]; n4 = n4[n_ok]; n_cam = n_cam[n_ok]; z_ok = z_ok[n_ok]
            # World normal = R_c2w * n_cam = R_w2c.T @ n_cam -> n_cam @ R_w2c
            n_w = n_cam @ R_w2c
            n_w_len = np.maximum(1e-7, np.linalg.norm(n_w, axis=-1, keepdims=True))
            n_w = n_w / n_w_len
            wt = np.where(n4[:, 3] > 0.5, 2.0, 0.5) / np.maximum(0.3, z_ok)
            n_sum[idx_ok] += n_w * wt[:, None]
            w_sum[idx_ok] += wt

        n_len = np.linalg.norm(n_sum, axis=-1)
        aligned = (w_sum > 0.0) & (n_len > 1e-4)
        rot_np = np.zeros((n, 4), dtype=np.float32)
        rot_np[:, 0] = 1.0
        if np.any(aligned):
            na = n_sum[aligned] / n_len[aligned, None]
            q = np.zeros((na.shape[0], 4), dtype=np.float32)
            non_deg = na[:, 2] > -0.9999
            q[non_deg, 0] = 1.0 + na[non_deg, 2]
            q[non_deg, 1] = -na[non_deg, 1]
            q[non_deg, 2] = na[non_deg, 0]
            q[non_deg, 3] = 0.0
            qn = np.maximum(1e-7, np.linalg.norm(q[non_deg], axis=-1, keepdims=True))
            q[non_deg] /= qn
            q[~non_deg, 1] = 1.0
            rot_np[aligned] = q

        torch = self.torch
        self.scale[:n].copy_(torch.from_numpy(scl_np))
        self.rot[:n].copy_(torch.from_numpy(rot_np))
        print(
            f"Surfel init: aligned {int(aligned.sum())}/{n} splats to LiDAR surface normals "
            f"(flatRatio={flat_ratio:.2f}, meanR={float(radii.mean()) * 1000.0:.1f}mm)",
            flush=True,
        )

    def _upload_view(self, view: dict, npix: int):
        torch = self.torch
        re_t = view["re_t"]
        d_t = view["d_t"]
        m_t = view["m_t"]
        n_t = view["n_t"]
        if re_t.device == self.device:
            return re_t, d_t, m_t, n_t
        self.view_re_gpu[:npix].copy_(re_t, non_blocking=True)
        self.view_d_gpu[:npix].copy_(d_t, non_blocking=True)
        self.view_m_gpu[:npix].copy_(m_t, non_blocking=True)
        self.view_n_gpu[:npix].copy_(n_t, non_blocking=True)
        return self.view_re_gpu, self.view_d_gpu, self.view_m_gpu, self.view_n_gpu

    def forward_and_backward(
        self,
        view: dict,
        uniforms: CameraUniforms,
        run_backward: bool = True,
        compute_scalar_loss: bool = True,
    ) -> tuple[float, float, float]:
        torch = self.torch
        w, h = int(uniforms.width), int(uniforms.height)
        npix = w * h
        n = int(uniforms.numSplats)
        tiles_x, tiles_y = int(uniforms.tilesX), int(uniforms.tilesY)
        total_tiles = tiles_x * tiles_y

        self.ensure_image_buffers(w, h)
        re_buf, d_buf, m_buf, n_buf = self._upload_view(view, npix)

        # 1. Project forward
        grid_n = ((n + 255) // 256, 1, 1)
        block_1d = (256, 1, 1)
        self.mod.launch("projectForward", grid_n, block_1d, [
            self.pos, self.scale, self.rot, self.opac, self.sh,
            self.proj, self.tile_counts, uniforms, self.tex_frames,
        ])

        # 2. Prefix sum tileCounts -> offsets on GPU
        counts_active = self.tile_counts[:n].to(torch.int64)
        cs = torch.cumsum(counts_active, dim=0)
        pair_count = int(cs[-1].item()) if n > 0 else 0
        if pair_count > 0:
            self.offsets[:n].copy_((cs - counts_active).to(torch.int32))
            self.ensure_pairs_capacity(pair_count)
            self.mod.launch("emitPairs", grid_n, block_1d, [
                self.proj, self.offsets, self.keys, self.vals, uniforms,
            ])
            # Hardware CUB radix sort on GPU (tileId in upper 32 bits < 2^31 -> int64 order == uint64 order)
            sorted_keys, perm = torch.sort(self.keys[:pair_count])
            sorted_vals = self.vals[:pair_count].index_select(0, perm).contiguous()
            self.tile_ranges[:total_tiles].zero_()
            grid_p = ((pair_count + 255) // 256, 1, 1)
            self.mod.launch("buildTileRanges", grid_p, block_1d, [
                sorted_keys, self.tile_ranges, ctypes.c_uint32(pair_count),
            ])
        else:
            sorted_vals = self.vals
            self.tile_ranges[:total_tiles].zero_()

        if run_backward:
            self.grads2d[:n].zero_()
            if uniforms.texRes > 0 and uniforms.texWeight > 0.0:
                self.g_tex[:n].zero_()

        grid_2d = (tiles_x, tiles_y, 1)
        block_2d = (16, 16, 1)

        # 3a. Rasterize forward
        self.mod.launch("rasterizeForward", grid_2d, block_2d, [
            self.proj, sorted_vals, self.tile_ranges,
            d_buf, m_buf,
            self.out_color_alpha, self.out_depth_free, self.out_normal,
            uniforms, self.tex_frames, self.tex,
        ])

        # 3b. Pixel losses
        self.mod.launch("computePixelLosses", grid_2d, block_2d, [
            self.out_color_alpha, self.out_depth_free, self.out_normal,
            re_buf, d_buf, m_buf, n_buf,
            self.d_rgb_free, self.d_depth_alpha, self.d_norm_aux, uniforms,
        ])

        # 3c. SSIM window stats + gather
        self.mod.launch("ssimWindowStats", grid_2d, block_2d, [
            self.out_color_alpha, re_buf, self.ssim_win_a, self.ssim_loss_out, uniforms,
        ])
        if run_backward and uniforms.ssimWeight > 0.0:
            self.mod.launch("ssimGatherGrads", grid_2d, block_2d, [
                self.out_color_alpha, re_buf, self.ssim_win_a, self.d_rgb_free, uniforms,
            ])

        # 3d. Surface normal loss + finalize depth chain
        self.mod.launch("surfNormalAndDepthChain", grid_2d, block_2d, [
            self.out_color_alpha, self.out_depth_free, n_buf, re_buf,
            self.surf_grad_tmp, self.surf_loss_out, uniforms,
        ])
        if run_backward:
            self.mod.launch("finalizeDepthGrads", grid_2d, block_2d, [
                self.out_color_alpha, self.out_depth_free, self.surf_grad_tmp,
                self.d_depth_alpha, uniforms,
            ])

            # 3e. Rasterize backward
            self.mod.launch("rasterizeBackward", grid_2d, block_2d, [
                self.proj, sorted_vals, self.tile_ranges,
                d_buf, m_buf,
                self.out_depth_free, self.out_normal,
                self.d_rgb_free, self.d_depth_alpha, self.d_norm_aux,
                self.grads2d, uniforms, self.tex_frames, self.tex, self.g_tex, re_buf,
            ])

            # 3f. Project backward
            self.mod.launch("projectBackward", grid_n, block_1d, [
                self.pos, self.scale, self.rot, self.opac, self.sh,
                self.proj, self.grads2d,
                self.g_pos, self.g_scale, self.g_rot, self.g_opac, self.g_sh,
                self.grad2d_accum, self.grad2d_count, uniforms,
            ])

        if not compute_scalar_loss:
            return 0.0, 0.0, 0.0

        # Reduce scalar losses in FP64 on GPU (fast & exact)
        rgb_l = float(
            (self.d_depth_alpha[:npix, 3].to(torch.float64).sum()
             + self.ssim_loss_out[:npix].to(torch.float64).sum()).item()
        )
        geom_l = float(
            (self.d_norm_aux[:npix, 3].to(torch.float64).sum()
             + self.surf_loss_out[:npix].to(torch.float64).sum()).item()
        )
        if uniforms.scaleFlatLambda > 0.0 or uniforms.scaleMaxLambda > 0.0:
            sc = torch.exp(torch.clamp(self.scale[:n], -12.0, 2.0)).to(torch.float64)
            inv_n = 1.0 / float(max(1, n))
            if uniforms.scaleFlatLambda > 0.0:
                geom_l += float(uniforms.scaleFlatLambda) * inv_n * float(sc.min(dim=-1).values.sum().item())
            if uniforms.scaleMaxLambda > 0.0:
                over = torch.clamp(sc - float(uniforms.scaleMaxThresh), min=0.0)
                geom_l += float(uniforms.scaleMaxLambda) * inv_n * float((over * over).sum().item())
        return rgb_l + geom_l, rgb_l, geom_l

    def step_adam(self, step: int, cfg: TrainConfig):
        t = float(step)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - (beta1 ** t)
        bc2 = 1.0 - (beta2 ** t)
        frac = min(1.0, float(step - 1) / float(max(1, cfg.steps - 1)))
        lr_pos = math.exp(math.log(cfg.lr_pos_start) * (1.0 - frac) + math.log(cfg.lr_pos_end) * frac)
        n = self.num_splats
        block_1d = (256, 1, 1)

        def run_adam(param, grad, m_buf, v_buf, count: int, lr: float):
            p = AdamParams(lr=lr, beta1=beta1, beta2=beta2, eps=eps, bc1=bc1, bc2=bc2, count=count)
            self.mod.launch("adamStep", ((count + 255) // 256, 1, 1), block_1d, [param, grad, m_buf, v_buf, p])

        freeze_geom = cfg.tex_freeze_geom and self.tex_res > 0 and step >= cfg.tex_start
        if not freeze_geom:
            run_adam(self.pos, self.g_pos, self.m_pos, self.v_pos, n * 3, lr_pos)
            run_adam(self.scale, self.g_scale, self.m_scale, self.v_scale, n * 3, cfg.lr_scale)
            run_adam(self.rot, self.g_rot, self.m_rot, self.v_rot, n * 4, cfg.lr_rot)
        run_adam(self.opac, self.g_opac, self.m_opac, self.v_opac, n, cfg.lr_opac * 0.25 if freeze_geom else cfg.lr_opac)

        if self.tex_res > 0 and step >= cfg.tex_start:
            self.tex_step_count += 1
            tt = float(self.tex_step_count)
            tex_total = float(max(1, cfg.steps - cfg.tex_start))
            tex_frac = min(1.0, float(step - cfg.tex_start) / tex_total)
            lr_tex_cur = cfg.lr_tex * math.exp(math.log(0.35) * tex_frac)
            tp = TexAdamParams(
                lr=lr_tex_cur, beta1=beta1, beta2=beta2, eps=eps,
                bc1=1.0 - (beta1 ** tt), bc2=1.0 - (beta2 ** tt),
                l2Lambda=cfg.tex_l2, tvLambda=cfg.tex_tv,
                texRes=self.tex_res, numSplats=n,
            )
            total_tex = n * self.tex_res * self.tex_res * 3
            self.mod.launch("texAdamStep", ((total_tex + 255) // 256, 1, 1), block_1d, [
                self.tex, self.g_tex, self.m_tex, self.v_tex, tp,
            ])

        n_basis = 1 if freeze_geom else (cfg.sh_degree + 1) * (cfg.sh_degree + 1)
        n_coeffs = n_basis * 3
        total_sh = n * n_coeffs
        self.mod.launch("shAdamStep", ((total_sh + 255) // 256, 1, 1), block_1d, [
            self.sh, self.g_sh, self.m_sh, self.v_sh,
            ctypes.c_uint32(n), ctypes.c_uint32(n_coeffs),
            ctypes.c_float(cfg.lr_sh_dc), ctypes.c_float(cfg.lr_sh_rest),
            ctypes.c_float(beta1), ctypes.c_float(beta2), ctypes.c_float(eps),
            ctypes.c_float(bc1), ctypes.c_float(bc2),
        ])

    def reset_opacities(self, max_alpha: float = 0.25):
        n = self.num_splats
        cap = math.log(max_alpha / (1.0 - max_alpha))
        self.opac[:n].clamp_(max=cap)
        self.m_opac[:n].zero_()
        self.v_opac[:n].zero_()

    def densify_and_prune(self, cfg: TrainConfig, rng: SplitMix64) -> tuple[int, int, int]:
        torch = self.torch
        n = self.num_splats
        op = torch.sigmoid(self.opac[:n])
        sc = torch.exp(torch.clamp(self.scale[:n], -12.0, 2.0))
        max_s = sc.max(dim=-1).values
        keep_mask = (op >= 0.015) & (max_s <= 0.20) & torch.isfinite(op) & torch.isfinite(max_s)
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        pruned_count = n - int(keep_idx.numel())

        # Candidates among kept splats with sufficient average NDC screen gradient
        cnt = self.grad2d_count[:n]
        avg_grad = torch.where(cnt > 0, self.grad2d_accum[:n] / cnt.clamp(min=1).float(), torch.zeros_like(op))
        cand_mask = keep_mask & (cnt > 0) & (avg_grad >= cfg.grad_thresh)
        cand_idx = torch.nonzero(cand_mask, as_tuple=False).squeeze(-1)

        max_per_step = min(cfg.max_per_refine, max(0, cfg.max_splats - int(keep_idx.numel())))
        if int(cand_idx.numel()) > max_per_step:
            cand_grads = avg_grad[cand_idx]
            _, top_order = torch.topk(cand_grads, k=max_per_step, largest=True, sorted=True)
            cand_idx = cand_idx[top_order]

        is_split = max_s[cand_idx] > cfg.split_scale_thresh
        split_idx = cand_idx[is_split]
        clone_idx = cand_idx[~is_split]
        n_clone = int(clone_idx.numel())
        n_split = int(split_idx.numel())

        # Prepare child tensors BEFORE compacting (matching MetalE03Trainer!)
        child_pos_list, child_scl_list, child_rot_list, child_opc_list, child_sh_list = [], [], [], [], []
        if n_clone > 0:
            child_pos_list.append(self.pos[clone_idx].clone())
            child_scl_list.append(self.scale[clone_idx].clone())
            child_rot_list.append(self.rot[clone_idx].clone())
            child_opc_list.append(self.opac[clone_idx].clone())
            child_sh_list.append(self.sh[clone_idx].clone())

        if n_split > 0:
            p = self.pos[split_idx].clone()
            s_exp = sc[split_idx]
            r = self.rot[split_idx].clone()
            r_len = torch.clamp(torch.linalg.norm(r, dim=-1, keepdim=True), min=1e-7)
            q = r / r_len
            qw, qx, qy, qz = q.unbind(dim=-1)
            c0 = torch.stack([1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy + qw * qz), 2 * (qx * qz - qw * qy)], dim=-1)
            c1 = torch.stack([2 * (qx * qy - qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz + qw * qx)], dim=-1)
            c2 = torch.stack([2 * (qx * qz + qw * qy), 2 * (qy * qz - qw * qx), 1 - 2 * (qx * qx + qy * qy)], dim=-1)
            # Draw deterministic SplitMix64 gaussians matching MetalE03Trainer
            g_np = np.array([[rng.next_gaussian(), rng.next_gaussian(), rng.next_gaussian()] for _ in range(n_split)], dtype=np.float32)
            g_t = torch.from_numpy(g_np).to(self.device)
            lxyz = g_t * s_exp * 0.5
            offset = c0 * lxyz[:, 0:1] + c1 * lxyz[:, 1:2] + c2 * lxyz[:, 2:3]
            log_shrink = math.log(1.6)
            # Shrink parent in place
            self.pos[split_idx] = p - offset
            self.scale[split_idx] = self.scale[split_idx] - log_shrink
            child_pos_list.append(p + offset)
            child_scl_list.append(self.scale[split_idx].clone())
            child_rot_list.append(r)
            child_opc_list.append(self.opac[split_idx].clone())
            child_sh_list.append(self.sh[split_idx].clone())

        # Compact kept splats
        n_keep = int(keep_idx.numel())
        if pruned_count > 0:
            for buf in (
                self.pos, self.m_pos, self.v_pos,
                self.scale, self.m_scale, self.v_scale,
                self.rot, self.m_rot, self.v_rot,
                self.opac, self.m_opac, self.v_opac,
                self.sh, self.m_sh, self.v_sh,
            ):
                buf[:n_keep].copy_(buf.index_select(0, keep_idx))
            if self.tex_res > 0:
                for buf in (self.tex, self.m_tex, self.v_tex):
                    buf[:n_keep].copy_(buf.index_select(0, keep_idx))

        # Append children with fresh Adam moments and zero texture residuals
        n_children = n_clone + n_split
        if n_children > 0:
            end = n_keep + n_children
            self.pos[n_keep:end].copy_(torch.cat(child_pos_list, dim=0))
            self.scale[n_keep:end].copy_(torch.cat(child_scl_list, dim=0))
            self.rot[n_keep:end].copy_(torch.cat(child_rot_list, dim=0))
            self.opac[n_keep:end].copy_(torch.cat(child_opc_list, dim=0))
            self.sh[n_keep:end].copy_(torch.cat(child_sh_list, dim=0))
            for buf in (
                self.m_pos, self.v_pos, self.m_scale, self.v_scale,
                self.m_rot, self.v_rot, self.m_opac, self.v_opac,
                self.m_sh, self.v_sh,
            ):
                buf[n_keep:end].zero_()
            if self.tex_res > 0:
                self.tex[n_keep:end].zero_()
                self.m_tex[n_keep:end].zero_()
                self.v_tex[n_keep:end].zero_()

        self.num_splats = n_keep + n_children
        self.grad2d_accum[:self.num_splats].zero_()
        self.grad2d_count[:self.num_splats].zero_()
        return pruned_count, n_clone, n_split

    def export_ply(self, ply_path: Path, tex_path: Path | None = None) -> int:
        n = self.num_splats
        pos_np = self.pos[:n].detach().cpu().numpy()
        scl_np = np.clip(self.scale[:n].detach().cpu().numpy(), -12.0, 2.0)
        rot_np = self.rot[:n].detach().cpu().numpy()
        opc_np = self.opac[:n].detach().cpu().numpy()
        sh_np = self.sh[:n].detach().cpu().numpy()

        op_sig = 1.0 / (1.0 + np.exp(-np.clip(opc_np, -40.0, 40.0)))
        keep = (op_sig >= (1.0 / 255.0)) & np.all(np.isfinite(pos_np), axis=-1)
        kept = np.nonzero(keep)[0]
        out_n = int(len(kept))

        hdr = (
            f"ply\nformat binary_little_endian 1.0\nelement vertex {out_n}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
            + "".join(f"property float f_rest_{k}\n" for k in range(45))
            + "property float opacity\nproperty float scale_0\nproperty float scale_1\nproperty float scale_2\n"
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\nend_header\n"
        ).encode("ascii")

        body = np.zeros((out_n, 59), dtype="<f4")
        if out_n > 0:
            body[:, 0:3] = pos_np[kept]
            sh_k = sh_np[kept].reshape(out_n, 16, 3)
            body[:, 3:6] = sh_k[:, 0, :]
            # Standard 3DGS channel-major f_rest layout: channel c * 15 + k
            rest = np.transpose(sh_k[:, 1:, :], (0, 2, 1)).reshape(out_n, 45)
            body[:, 6:51] = rest
            body[:, 51] = opc_np[kept]
            body[:, 52:55] = scl_np[kept]
            q = rot_np[kept]
            ql = np.linalg.norm(q, axis=-1, keepdims=True)
            q = np.where(ql > 1e-7, q / np.maximum(ql, 1e-7), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            body[:, 55:59] = q

        ply_path.parent.mkdir(parents=True, exist_ok=True)
        ply_path.write_bytes(hdr + body.tobytes())

        if self.tex_res > 0 and tex_path is not None:
            tex_np = self.tex[:n].detach().cpu().numpy()[kept]
            q_tex = np.rint(np.clip(tex_np, -0.75, 0.75) * (127.0 / 0.75)).clip(-128, 127).astype(np.int8)
            tex_hdr = struct.pack("<4sIII", b"IRGT", 1, out_n, self.tex_res)
            tex_path.parent.mkdir(parents=True, exist_ok=True)
            tex_path.write_bytes(tex_hdr + q_tex.tobytes())
        return out_n


# ============================================================================
# High-level parity, gradcheck, and full training entrypoints on CUDA kernels
# ============================================================================
def _make_micro_parity_scene(torch, device):
    n, w, h, tr = 4, 16, 16, 4
    rng = SplitMix64(12345)
    pos0 = np.array([[-0.08, 0.04, -1.25], [0.05, -0.03, -1.62], [0.00, 0.01, -1.85], [-0.03, -0.05, -0.95]], np.float32)
    scl0 = np.array([[-0.9, -0.7, -1.3], [-0.6, -1.0, -0.8], [-0.5, -0.4, -1.1], [-1.1, -0.8, -1.4]], np.float32)
    rot0 = np.array([[0.92, 0.21, -0.18, 0.27], [0.85, -0.31, 0.25, -0.34], [0.95, 0.12, 0.22, -0.19], [0.88, -0.15, -0.33, 0.30]], np.float32)
    opc0 = np.array([0.2, 0.5, 0.9, -0.5], np.float32)
    sh0 = np.zeros((n, 48), np.float32)
    for i in range(n):
        for k in range(48):
            sh0[i, k] = (0.4 if k < 3 else 0.08) * (rng.next_float() * 2.0 - 1.0)
    tex0 = np.array([0.05 * (rng.next_float() * 2.0 - 1.0) for _ in range(n * tr * tr * 3)], np.float32).reshape(n, tr, tr, 3)

    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    re_np = np.stack([0.2 + 0.6 * xx / w, 0.3 + 0.5 * yy / h, np.full_like(xx, 0.72), np.full_like(xx, 0.75)], -1).astype(np.float32)
    d_np = (1.65 + 0.05 * (xx - w / 2.0) / w).astype(np.float32)
    m_np = np.ones((h, w), dtype=np.uint8)
    nv = np.array([0.15, -0.1, 0.98], np.float32)
    nv /= np.linalg.norm(nv)
    n_np = np.broadcast_to(np.array([nv[0], nv[1], nv[2], 1.0], np.float32), (h, w, 4)).copy()

    view = dict(
        re_t=torch.from_numpy(re_np.reshape(-1, 4)).to(device),
        d_t=torch.from_numpy(d_np.reshape(-1)).to(device),
        m_t=torch.from_numpy(m_np.reshape(-1)).to(device),
        n_t=torch.from_numpy(n_np.reshape(-1, 4)).to(device),
    )
    eye = (ctypes.c_float * 16)(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)
    u = CameraUniforms(
        view=eye, fx=24.0, fy=24.0, cx=8.0, cy=8.0,
        width=w, height=h, tilesX=1, tilesY=1, numSplats=n, shDegree=3,
        depthLambda=0.4, freeLambda=0.5, normalLambda=0.3, surfNormalLambda=0.2,
        ssimWeight=0.25, scaleFlatLambda=0.05, scaleMaxLambda=0.1, scaleMaxThresh=0.30,
        useEdgeWeight=1, normalEdgeMin=0.0, texRes=tr, texWeight=1.0, tightLambda=0.4, padTight=0.0,
    )
    return (n, w, h, tr), (pos0, scl0, rot0, opc0, sh0, tex0), view, u


def run_cuda_parity_dump(torch, out_path: Path, device_str: str = "cuda"):
    """Run exact NVRTC CUDA kernels on micro-input & emit parity.json matching MetalE03Trainer."""
    trainer = CudaSurfelTrainer(torch, device_str)
    (n, w, h, tr), (pos0, scl0, rot0, opc0, sh0, tex0), view, u = _make_micro_parity_scene(torch, trainer.device)
    trainer.allocate_splats(n, tex_res=tr)
    trainer.num_splats = n
    trainer.pos.copy_(torch.from_numpy(pos0))
    trainer.scale.copy_(torch.from_numpy(scl0))
    trainer.rot.copy_(torch.from_numpy(rot0))
    trainer.opac.copy_(torch.from_numpy(opc0))
    trainer.sh.copy_(torch.from_numpy(sh0))
    trainer.tex.copy_(torch.from_numpy(tex0))

    # Stage 1 (tex_res=0)
    u_s1 = CameraUniforms()
    ctypes.memmove(ctypes.byref(u_s1), ctypes.byref(u), ctypes.sizeof(CameraUniforms))
    u_s1.texRes = 0
    u_s1.texWeight = 0.0
    tot1, rgb1, geom1 = trainer.forward_and_backward(view, u_s1, run_backward=True)
    grads_s1 = {
        "pos": trainer.g_pos.detach().cpu().numpy().ravel().tolist(),
        "scale": trainer.g_scale.detach().cpu().numpy().ravel().tolist(),
        "rot": trainer.g_rot.detach().cpu().numpy().ravel().tolist(),
        "opac": trainer.g_opac.detach().cpu().numpy().ravel().tolist(),
        "sh": trainer.g_sh.detach().cpu().numpy().ravel().tolist(),
    }

    # Stage 2 (tex_res=4, texWeight=1)
    tot2, rgb2, geom2 = trainer.forward_and_backward(view, u, run_backward=True)
    torch.cuda.synchronize(trainer.device)

    proj_bytes = trainer.proj.detach().cpu().numpy().tobytes()
    proj_list = []
    for i in range(n):
        base = i * K_PROJECTED_STRIDE
        f = struct.unpack_from("<16f", proj_bytes, base)
        ui = struct.unpack_from("<4I", proj_bytes, base + 80)
        proj_list.append(dict(
            mean2d=[float(f[0]), float(f[1])],
            radius=float(f[2]),
            zCam=float(f[3]),
            conic=[float(f[4]), float(f[5]), float(f[6])],
            opacity=float(f[7]),
            color=[float(f[8]), float(f[9]), float(f[10])],
            normalCam=[float(f[12]), float(f[13]), float(f[14])],
            valid=int(ui[2]),
        ))

    out_ca = trainer.out_color_alpha[: w * h].detach().cpu().numpy().ravel().tolist()
    out_df = trainer.out_depth_free[: w * h].detach().cpu().numpy().ravel().tolist()
    out_nm = trainer.out_normal[: w * h].detach().cpu().numpy().ravel().tolist()
    grads_s2 = {
        "pos": trainer.g_pos.detach().cpu().numpy().ravel().tolist(),
        "scale": trainer.g_scale.detach().cpu().numpy().ravel().tolist(),
        "rot": trainer.g_rot.detach().cpu().numpy().ravel().tolist(),
        "opac": trainer.g_opac.detach().cpu().numpy().ravel().tolist(),
        "sh": trainer.g_sh.detach().cpu().numpy().ravel().tolist(),
        "tex": trainer.g_tex.detach().cpu().numpy().ravel().tolist(),
    }

    step_cfg = TrainConfig(steps=100, tex_res=tr, tex_start=1, tex_freeze_geom=False, lr_tex=0.02)
    trainer.step_adam(step=1, cfg=step_cfg)
    torch.cuda.synchronize(trainer.device)
    after_step1 = {
        "pos": trainer.pos.detach().cpu().numpy().ravel().tolist(),
        "scale": trainer.scale.detach().cpu().numpy().ravel().tolist(),
        "rot": trainer.rot.detach().cpu().numpy().ravel().tolist(),
        "opac": trainer.opac.detach().cpu().numpy().ravel().tolist(),
        "sh": trainer.sh.detach().cpu().numpy().ravel().tolist(),
        "tex": trainer.tex.detach().cpu().numpy().ravel().tolist(),
    }

    dump = dict(
        backend=f"cuda-nvrtc-{torch.cuda.get_device_name(trainer.device)}",
        w=w, h=h, n=n, tex_res=tr,
        init=dict(
            pos=pos0.ravel().tolist(), scale=scl0.ravel().tolist(), rot=rot0.ravel().tolist(),
            opac=opc0.ravel().tolist(), sh=sh0.ravel().tolist(), tex=tex0.ravel().tolist(),
        ),
        projection=proj_list,
        out_color_alpha=out_ca,
        out_depth_free=out_df,
        out_normal=out_nm,
        losses_stage1=dict(rgb=rgb1, geom=geom1, total=tot1),
        grads_stage1=grads_s1,
        losses=dict(rgb=rgb2, geom=geom2, total=tot2),
        grads=grads_s2,
        after_step1=after_step1,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dump, indent=2), encoding="utf8")
    print(f"CUDA NVRTC PARITY DUMP WRITTEN -> {out_path}", flush=True)


def run_cuda_gradcheck(torch, device_str: str = "cuda"):
    """Exact CUDA counterpart of MetalE03Trainer --mode gradcheck (58 geom + 12 tex params)."""
    trainer = CudaSurfelTrainer(torch, device_str)
    (n, w, h, tr), (pos0, scl0, rot0, opc0, sh0, tex0), view, u = _make_micro_parity_scene(torch, trainer.device)
    trainer.allocate_splats(n, tex_res=tr)
    trainer.num_splats = n
    trainer.pos.copy_(torch.from_numpy(pos0))
    trainer.scale.copy_(torch.from_numpy(scl0))
    trainer.rot.copy_(torch.from_numpy(rot0))
    trainer.opac.copy_(torch.from_numpy(opc0))
    trainer.sh.copy_(torch.from_numpy(sh0))
    trainer.tex.copy_(torch.from_numpy(tex0))

    u_s1 = CameraUniforms()
    ctypes.memmove(ctypes.byref(u_s1), ctypes.byref(u), ctypes.sizeof(CameraUniforms))
    u_s1.texRes = 0
    u_s1.texWeight = 0.0
    base = trainer.forward_and_backward(view, u_s1, run_backward=True)
    print(f"Base loss={base[0]:.6f} (rgb={base[1]:.6f} geom={base[2]:.6f})", flush=True)

    eps = 1e-3
    failures = 0
    checked = 0

    def check_group(name: str, tensor, grad_tensor, indices: list[int], uniforms):
        nonlocal failures, checked
        flat_p = tensor.view(-1)
        ana = grad_tensor.detach().cpu().numpy().ravel()
        g_max_abs = 0.0
        g_max_rel = 0.0
        g_fail = 0
        for idx in indices:
            orig = float(flat_p[idx].item())
            flat_p[idx] = orig + eps
            lp = trainer.forward_and_backward(view, uniforms, run_backward=False)[0]
            flat_p[idx] = orig - eps
            lm = trainer.forward_and_backward(view, uniforms, run_backward=False)[0]
            flat_p[idx] = orig
            num = (lp - lm) / (2.0 * eps)
            a_val = float(ana[idx])
            abs_err = abs(a_val - num)
            rel_err = abs_err / max(1e-6, max(abs(a_val), abs(num)))
            tol = 1e-5 + 1e-4 * max(abs(a_val), abs(num))
            if abs_err > tol:
                g_fail += 1
                print(f"  MISMATCH {name}[{idx}]: ana={a_val} num={num} abs={abs_err:.3e}", flush=True)
            g_max_abs = max(g_max_abs, abs_err)
            g_max_rel = max(g_max_rel, rel_err)
            checked += 1
        failures += g_fail
        print(f"gradcheck {name:8s}: checked={len(indices)} max_abs={g_max_abs:.3e} max_rel={g_max_rel:.3e} fails={g_fail}", flush=True)

    check_group("pos", trainer.pos, trainer.g_pos, list(range(n * 3)), u_s1)
    check_group("scale", trainer.scale, trainer.g_scale, list(range(n * 3)), u_s1)
    check_group("rot", trainer.rot, trainer.g_rot, list(range(n * 4)), u_s1)
    check_group("opac", trainer.opac, trainer.g_opac, list(range(n)), u_s1)
    check_group("sh", trainer.sh, trainer.g_sh, [0, 1, 2, 3, 7, 15, 31, 47, 48, 49, 50, 60, 96, 144], u_s1)
    if failures > 0:
        raise SystemExit(f"CUDA GRADCHECK FAILED: {failures}/{checked}")
    print(f"GRADCHECK PASSED ({checked}/{checked})", flush=True)

    # Texture gradient check
    trainer.forward_and_backward(view, u, run_backward=True)
    prev_failures = failures
    t_idxs = [0, 1, 2, 15, 21, 22, 23, 30, 48, 69, 96, 117]
    check_group("tex", trainer.tex, trainer.g_tex, t_idxs, u)
    if failures > prev_failures:
        raise SystemExit("CUDA TEX GRADCHECK FAILED")
    print(f"TEX GRADCHECK PASSED ({len(t_idxs)}/{len(t_idxs)})", flush=True)


def run_cuda_train(
    torch,
    dataset_dir: Path,
    out_ply: Path,
    out_tex: Path | None,
    stats_path: Path | None,
    cfg: TrainConfig,
    device_str: str = "cuda",
):
    t0 = time.perf_counter()
    trainer = CudaSurfelTrainer(torch, device_str)
    torch.cuda.reset_peak_memory_stats(trainer.device)

    metas = json.loads((dataset_dir / "views.json").read_text(encoding="utf8"))
    if not metas:
        raise ValueError("No views in views.json")

    # Keep dataset views in CPU RAM (zero 8GB VRAM blowup on 100-view + 4K crop rooms!)
    # Small datasets (< 350 MiB total) can live directly in GPU VRAM for maximum throughput.
    total_view_bytes = sum(int(m["w"]) * int(m["h"]) * (16 + 4 + 1 + 16) for m in metas)
    keep_on_gpu = total_view_bytes <= 350 * 1024 * 1024

    # Deduplicate shared depth/mask/normal binaries (e.g. 4K still crops share zero_z/m/n)
    file_cache: dict[tuple[str, str], tuple] = {}

    def _load_cached(kind: str, fname: str, dtype, shape):
        key = (kind, fname)
        if key in file_cache:
            return file_cache[key]
        arr = np.frombuffer((dataset_dir / fname).read_bytes(), dtype=dtype).reshape(shape).copy()
        if keep_on_gpu:
            t = torch.from_numpy(arr).to(trainer.device)
        else:
            t = torch.from_numpy(arr)
        file_cache[key] = (arr, t)
        return arr, t

    views = []
    for m in metas:
        re_np = np.frombuffer((dataset_dir / m["rgb_edge_file"]).read_bytes(), dtype="<f4").reshape(-1, 4).copy()
        re_t = torch.from_numpy(re_np).to(trainer.device) if keep_on_gpu else torch.from_numpy(re_np)
        d_np, d_t = _load_cached("d", m["depth_file"], "<f4", (-1,))
        m_np, m_t = _load_cached("m", m["mask_file"], np.uint8, (-1,))
        n_np, n_t = _load_cached("n", m["normal_file"], "<f4", (-1, 4))
        views.append(dict(
            meta=m,
            view_c=(ctypes.c_float * 16)(*[float(x) for x in m["view_col_major"]]),
            depth=d_np, mask=m_np, normal=n_np,
            re_t=re_t, d_t=d_t, m_t=m_t, n_t=n_t,
        ))
    file_cache.clear()

    trainer.load_point_cloud_ply(dataset_dir / "points3d.ply", cfg.init_scale, cfg.max_splats, tex_res=cfg.tex_res)
    if cfg.surfel_init:
        trainer.initialize_surfels_from_views(views, cfg.surfel_flat_ratio)

    # Free CPU numpy normal/depth references only needed for surfel init
    for v in views:
        v.pop("depth", None)
        v.pop("mask", None)
        v.pop("normal", None)

    rng = SplitMix64(cfg.seed)
    rgbd_views = [v for v in views if not v["meta"].get("is_still", False)]
    still_views = [v for v in views if v["meta"].get("is_still", False)]
    primary_views = rgbd_views if rgbd_views else views

    order_r, cursor_r = [], 0
    order_s, cursor_s = [], 0

    def draw_from(pool, order_ref, cursor_ref):
        order, cursor = order_ref[0], cursor_ref[0]
        if cursor >= len(order):
            order = list(range(len(pool)))
            for i in range(len(order) - 1, 0, -1):
                j = rng.next_int(i + 1)
                order[i], order[j] = order[j], order[i]
            cursor = 0
        v = pool[order[cursor]]
        order_ref[0] = order
        cursor_ref[0] = cursor + 1
        return v

    ord_r_ref, cur_r_ref = [order_r], [cursor_r]
    ord_s_ref, cur_s_ref = [order_s], [cursor_s]

    def next_view(step: int):
        active_still_prob = resolve_active_still_prob(cfg, step, bool(still_views))
        if still_views and active_still_prob > 0.0 and rng.next_float() < active_still_prob:
            return draw_from(still_views, ord_s_ref, cur_s_ref)
        return draw_from(primary_views, ord_r_ref, cur_r_ref)

    last_rgb_loss = 0.0
    last_geom_loss = 0.0
    stage2_still_steps = 0
    stage2_rgbd_steps = 0

    for step in range(1, cfg.steps + 1):
        view = next_view(step)
        m = view["meta"]
        is_still = bool(m.get("is_still", False))
        if cfg.tex_res > 0 and step >= cfg.tex_start:
            if is_still:
                stage2_still_steps += 1
            else:
                stage2_rgbd_steps += 1

        if cfg.sh_degree == 0:
            active_sh = 0
        elif step <= 200:
            active_sh = 0
        elif step <= 450:
            active_sh = min(1, cfg.sh_degree)
        elif step <= 750:
            active_sh = min(2, cfg.sh_degree)
        else:
            active_sh = cfg.sh_degree

        norm_ramp = 1.0 if step >= 100 else float(step) / 100.0
        tex_active = min(1.0, float(step - cfg.tex_start + 1) / 100.0) if (cfg.tex_res > 0 and step >= cfg.tex_start) else 0.0
        if cfg.depth_decay_start > 0 and step >= cfg.depth_decay_start:
            span = max(1, cfg.tex_start - cfg.depth_decay_start)
            depth_ramp = max(0.0, 1.0 - float(step - cfg.depth_decay_start) / float(span))
        else:
            depth_ramp = 1.0

        w, h = int(m["w"]), int(m["h"])
        u = CameraUniforms(
            view=view["view_c"],
            fx=float(m["fx"]), fy=float(m["fy"]), cx=float(m["cx"]), cy=float(m["cy"]),
            width=w, height=h, tilesX=(w + 15) // 16, tilesY=(h + 15) // 16,
            numSplats=trainer.num_splats, shDegree=active_sh,
            depthLambda=0.0 if is_still else cfg.depth_lambda * depth_ramp,
            freeLambda=0.0 if is_still else cfg.free_lambda,
            normalLambda=0.0 if is_still else cfg.normal_lambda * norm_ramp,
            surfNormalLambda=0.0 if is_still else cfg.surf_normal_lambda * norm_ramp,
            ssimWeight=cfg.ssim_weight,
            scaleFlatLambda=cfg.scale_flat_lambda,
            scaleMaxLambda=cfg.scale_max_lambda,
            scaleMaxThresh=cfg.scale_max_thresh,
            useEdgeWeight=cfg.use_edge_weight,
            normalEdgeMin=cfg.normal_edge_min,
            texRes=cfg.tex_res,
            texWeight=tex_active,
            tightLambda=0.0 if is_still else cfg.tight_lambda * depth_ramp,
            padTight=0.0,
        )

        want_log = (step % 50 == 0) or (step == cfg.steps) or (step == cfg.refine_start)
        _, rgb_l, geom_l = trainer.forward_and_backward(view, u, run_backward=True, compute_scalar_loss=want_log)
        if want_log:
            last_rgb_loss, last_geom_loss = rgb_l, geom_l
        trainer.step_adam(step, cfg)

        if step >= cfg.refine_start and step <= cfg.refine_stop and (step % cfg.refine_every == 0):
            pruned, cloned, split = trainer.densify_and_prune(cfg, rng)
            if want_log:
                print(
                    f"step {step:4d} | splats={trainer.num_splats:6d} "
                    f"(prune={pruned} clone={cloned} split={split}) | rgb={last_rgb_loss:.4f} geom={last_geom_loss:.4f}",
                    flush=True,
                )
        elif want_log:
            print(
                f"step {step:4d} | splats={trainer.num_splats:6d} | rgb={last_rgb_loss:.4f} geom={last_geom_loss:.4f}",
                flush=True,
            )

        if cfg.reset_opac_step > 0 and step == cfg.reset_opac_step and step < cfg.steps - 300:
            trainer.reset_opacities(max_alpha=0.25)

        if cfg.export_every > 0 and (step % cfg.export_every == 0) and step < cfg.steps:
            ck_ply = out_ply.with_name(out_ply.name.replace(".ply", f"_step{step}.ply"))
            ck_tex = out_tex.with_name(out_tex.name.replace(".itex", f"_step{step}.itex")) if out_tex else None
            trainer.export_ply(ck_ply, ck_tex)
            print(f"checkpoint step {step} exported -> {ck_ply}", flush=True)

    torch.cuda.synchronize(trainer.device)
    vis_count = trainer.export_ply(out_ply, out_tex)
    elapsed = time.perf_counter() - t0
    peak_vram_mib = float(torch.cuda.max_memory_allocated(trainer.device)) / (1024.0 * 1024.0)
    peak_rss_mib = _process_peak_rss_mib()
    gpu_name = torch.cuda.get_device_name(trainer.device)
    print(
        f"Done in {elapsed:.2f}s | splats={trainer.num_splats} (vis={vis_count}) | "
        f"peak_vram={peak_vram_mib:.1f} MiB | peak_rss={peak_rss_mib:.1f} MiB | gpu={gpu_name}",
        flush=True,
    )
    if stats_path is not None:
        stats = {
            "elapsed_sec": elapsed,
            "splats": int(trainer.num_splats),
            "visible_splats": int(vis_count),
            "peak_vram_mib": round(peak_vram_mib, 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "gpu": gpu_name,
            "views_on_gpu": keep_on_gpu,
            "final_rgb_loss": float(last_rgb_loss),
            "final_geom_loss": float(last_geom_loss),
            "steps": int(cfg.steps),
            "seed": int(cfg.seed),
            "stage2_stills_only": int(cfg.stage2_stills_only),
            "stage2_still_steps": int(stage2_still_steps),
            "stage2_rgbd_steps": int(stage2_rgbd_steps),
        }
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf8")
