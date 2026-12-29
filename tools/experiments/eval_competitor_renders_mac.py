"""One-click Mac evaluator for Windows/RTX competitor held-out renders.

Discovers every subfolder containing `shared_aligned_{0,1,2}.png` (and optional
`raw_arkit_{0,1,2}.png`), runs the exact Apple Vision OCR binary used by
`v2_step1_diag.py`, computes PSNR / SSIM / EdgeW / Sharp / Contrast / FFT /
OCR% / full CER / CER-vs-GT-photo, and saves `report.json`, `SUMMARY.md`, and
side-by-side ROI comparison PNG(s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.experiments.depth_priors import measure_edge_width_10_90, sobel_magnitude
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.score_poses import score as score_rgb
from tools.experiments.v2_ablation_mac import ROOT, _render_views_v2, build_v2_binaries
from tools.experiments.v2_step1_diag import _levenshtein_ids, score_ocr_strict
from tools.splat.ply_to_splat import convert_ply_to_splat

V1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v1_mac"
STEP1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_step1_diag"
SCANS_DIR = ROOT / "artifacts/studio/private_runs/paper_scans"

METRIC_KEYS = (
    "full_psnr", "full_ssim", "roi_psnr", "roi_ssim",
    "edge_w", "sharp", "contrast", "p5", "p95", "fft_mid", "fft_high",
    "legacy_ocr_pct", "full_cer_pct", "cer_vs_gt_photo",
)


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
    full = score_rgb(pr, gt)
    gt_roi = gt[ry0:ry1, rx0:rx1]
    pr_roi = pr[ry0:ry1, rx0:rx1]
    roim = score_rgb(pr_roi, gt_roi)
    gt_mag, _, _ = sobel_magnitude(gt_roi)
    pr_mag, _, _ = sobel_magnitude(pr_roi)
    e_mask = gt_mag >= np.percentile(gt_mag, 90)
    sharp = float(np.mean(pr_mag[e_mask]) / max(float(np.mean(gt_mag[e_mask])), 1e-6))
    ew = measure_edge_width_10_90(gt_roi, pr_roi)
    contrast = float(pr_roi.astype(np.float64).std() / max(float(gt_roi.astype(np.float64).std()), 1e-6))
    fm, fh = fft_band_ratios(gt_roi, pr_roi)
    return {
        "full_psnr": full["psnr_db"],
        "full_ssim": full["ssim"],
        "roi_psnr": roim["psnr_db"],
        "roi_ssim": roim["ssim"],
        "edge_w": float(ew["pred_width_px"]) if ew.get("pred_width_px") is not None else None,
        "sharp": sharp,
        "contrast": contrast,
        "p5": float(np.percentile(pr_roi, 5)),
        "p95": float(np.percentile(pr_roi, 95)),
        "fft_mid": fm,
        "fft_high": fh,
    }


def discover_render_dirs(root: Path, n_views: int = 3) -> list[dict[str, Any]]:
    """Find every subfolder under `root` containing `shared_aligned_{0..n-1}.png`."""
    root = root.resolve()
    found: list[dict[str, Any]] = []
    candidates = [root] + sorted(p for p in root.rglob("*") if p.is_dir())
    for d in candidates:
        sh_paths = [d / f"shared_aligned_{i}.png" for i in range(n_views)]
        if not all(p.is_file() for p in sh_paths):
            continue
        raw_paths = [d / f"raw_arkit_{i}.png" for i in range(n_views)]
        has_raw = all(p.is_file() for p in raw_paths)
        rel = d.relative_to(root).as_posix()
        name = d.name if rel == "." else rel.replace("/", "_")
        stats_p = d / "stats.json"
        stats = json.loads(stats_p.read_text(encoding="utf-8")) if stats_p.is_file() else {}
        found.append({
            "name": name,
            "dir": d,
            "shared_aligned": sh_paths,
            "raw_arkit": raw_paths if has_raw else [],
            "stats": stats,
        })
    return found


def _load_font(size: int) -> ImageFont.ImageFont:
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_comparison_grid(
    *,
    out_png: Path,
    scene: str,
    gt_imgs: list[np.ndarray],
    gt_ocr_pcts: list[float],
    columns: list[tuple[str, list[np.ndarray], list[dict[str, Any]]]],
    roi: list[int],
    rot_ccw: int = 0,
) -> Path:
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]

    def prep(arr: np.ndarray) -> Image.Image:
        im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
        if rot_ccw:
            im = im.rotate(rot_ccw, expand=True)
        return im

    sample = prep(gt_imgs[0])
    cw, ch = sample.size
    n_rows = len(gt_imgs)
    n_cols = 1 + len(columns)
    pad, hdr_h, row_h = 12, 52, 26
    canvas = Image.new(
        "RGB",
        (n_cols * cw + (n_cols + 1) * pad, hdr_h + n_rows * (ch + row_h + pad) + pad),
        (24, 24, 28),
    )
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(18)
    f_sub = _load_font(14)

    draw.text((pad + 4, 15), f"{scene} | GT Photo ROI", fill=(242, 242, 248), font=f_hdr)
    for c, (label, _, _) in enumerate(columns, start=1):
        draw.text((pad + c * (cw + pad) + 4, 15), label, fill=(242, 242, 248), font=f_hdr)

    for r in range(n_rows):
        y0 = hdr_h + r * (ch + row_h + pad)
        g_ocr = gt_ocr_pcts[r] if r < len(gt_ocr_pcts) else 0.0
        draw.text((pad + 2, y0 + 4), f"v{r} GT | OCR {g_ocr:.1f}%", fill=(210, 220, 235), font=f_sub)
        canvas.paste(prep(gt_imgs[r]), (pad, y0 + row_h))
        for c, (label, imgs, rows) in enumerate(columns, start=1):
            x = pad + c * (cw + pad)
            rv = rows[r]
            rp = f"{rv['roi_psnr']:.2f}" if isinstance(rv.get("roi_psnr"), (int, float)) else "—"
            sh = f"{rv['sharp']:.2f}" if isinstance(rv.get("sharp"), (int, float)) else "—"
            oc = f"{rv['legacy_ocr_pct']:.1f}%" if isinstance(rv.get("legacy_ocr_pct"), (int, float)) else "—"
            draw.text((x + 2, y0 + 4), f"v{r} | rP {rp} | sh {sh} | OCR {oc}", fill=(210, 220, 235), font=f_sub)
            canvas.paste(prep(imgs[r]), (x, y0 + row_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def format_summary_md(scene: str, methods: dict[str, Any]) -> str:
    lines = [
        f"# {scene} Mac 同口径评测汇总",
        "",
        "|方法（位姿）|MiB|PSNR|SSIM|ROI PSNR|ROI SSIM|EW px|Sharp|Contrast|FFT 中/高|OCR%(子串)↑|CER vs GT图↓|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    fmt = lambda v, d=2: f"{v:.{d}f}" if isinstance(v, (int, float)) else "—"
    for key, info in methods.items():
        m = info["median"]
        mib = info.get("mib")
        fft = f"{fmt(m.get('fft_mid'), 3)} / {fmt(m.get('fft_high'), 3)}"
        lines.append(
            f"|`{key}`|{fmt(mib, 1)}|{fmt(m.get('full_psnr'), 2)}|{fmt(m.get('full_ssim'), 4)}|"
            f"{fmt(m.get('roi_psnr'), 2)}|{fmt(m.get('roi_ssim'), 4)}|"
            f"{fmt(m.get('edge_w'), 2)}|{fmt(m.get('sharp'), 3)}|{fmt(m.get('contrast'), 3)}|{fft}|"
            f"{fmt(m.get('legacy_ocr_pct'), 1)}%|{fmt(m.get('cer_vs_gt_photo'), 1)}%|"
        )
    return "\n".join(lines) + "\n"


def _verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected.lower():
        raise ValueError(f"SHA-256 mismatch for {path.name}: {actual} != {expected.lower()}")


def evaluate_bundle(
    *,
    scene: str,
    input_dir: Path,
    out_dir: Path,
    include_iroom: bool = True,
    grid_name: str = "compare_shared_aligned.png",
) -> dict[str, Any]:
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)

    gt_photo_ocr = json.loads((STEP1_ROOT / scene / "gt_photo_ocr.json").read_text(encoding="utf-8"))
    shared_poses = [
        np.array(m, dtype=np.float64)
        for m in json.loads((STEP1_ROOT / scene / "shared_eval_poses.json").read_text(encoding="utf-8"))["aligned_poses"]
    ]
    actuals = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]
    eval_depths = [
        (
            np.load(V1_ROOT / scene / "eval_depths" / f"eval_{i}.npz")["z"],
            np.load(V1_ROOT / scene / "eval_depths" / f"eval_{i}.npz")["conf"],
        )
        for i in range(len(frames))
    ]

    discovered = discover_render_dirs(input_dir, n_views=len(frames))
    if not discovered:
        raise RuntimeError(f"No render directories with shared_aligned_*.png found under {input_dir}")

    _, render_bin, shader_copy, ocr_bin = build_v2_binaries(STEP1_ROOT / "bin")
    img_sets: dict[str, tuple[list[np.ndarray], float | None, str]] = {}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if include_iroom:
            for tag, folder in (("iroom_e42", "E_v2_compact_fix_42"), ("iroom_f42", "F_v2_highcap_fix_42")):
                mdir = STEP1_ROOT / scene / folder
                if not (mdir / "model_1500.ply").is_file():
                    continue
                splat2 = tmp / f"{tag}.splat"
                convert_ply_to_splat(mdir / "model_1500.ply", splat2, format_mode="irgs2")
                xyz = np.frombuffer(splat2.read_bytes(), dtype="<f4", offset=32).reshape(-1, 32)[:, :3]
                renders = _render_views_v2(
                    splat2, xyz, shared_poses, frames, eval_depths,
                    render_bin, shader_copy, mdir / "model_1500.itex", psf_flag=1,
                )
                cached = mdir / "eval_shared_psf1.json"
                mib = json.loads(cached.read_text(encoding="utf-8")).get("total_mib") if cached.is_file() else None
                img_sets[f"{tag}_shared_aligned"] = ([r[0] for r in renders], mib, "shared_aligned")

        for item in discovered:
            mib = item["stats"].get("MiB")
            for pose_tag in ("shared_aligned", "raw_arkit"):
                plist = item[pose_tag]
                if not plist:
                    continue
                arrs = []
                for p in plist:
                    with Image.open(p) as im:
                        arr = np.asarray(im.convert("RGB"))
                        if arr.shape != (H, W, 3):
                            raise ValueError(f"Expected {(H, W, 3)}, got {arr.shape} for {p}")
                        arrs.append(arr)
                img_sets[f"{item['name']}_{pose_tag}"] = (arrs, mib, pose_tag)

        ocr_paths, key_map = [], {}
        if gt_text:
            for mkey, (arrs, _, _) in img_sets.items():
                for i, arr in enumerate(arrs):
                    im = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = tmp / f"ocr_{len(ocr_paths)}.png"
                    im.save(p)
                    ocr_paths.append(str(p))
                    key_map[str(p)] = (mkey, i)
        ocr_map: dict[tuple[str, int], str] = {}
        if ocr_paths:
            res = subprocess.run([str(ocr_bin), *ocr_paths], capture_output=True, text=True, check=True)
            for item in json.loads(res.stdout):
                ocr_map[key_map[item["path"]]] = " ".join(ln["text"] for ln in item["lines"])

    methods_out: dict[str, Any] = {}
    grid_cols: list[tuple[str, list[np.ndarray], list[dict[str, Any]]]] = []
    for mkey, (arrs, mib, pose_tag) in img_sets.items():
        views = []
        for i, arr in enumerate(arrs):
            m = eval_rgb_metrics(arr, actuals[i], roi)
            txt = ocr_map.get((mkey, i), "")
            osc = score_ocr_strict(txt, gt_text) if gt_text else None
            cer_gt = None
            if i < len(gt_photo_ocr) and gt_photo_ocr[i]["norm"]:
                ref_gt = gt_photo_ocr[i]["norm"]
                ids_gt = _levenshtein_ids(ref_gt, _norm_ocr_alnum(txt))
                cer_gt = float(100.0 * ids_gt["ed"] / max(1, len(ref_gt)))
            m.update({
                "view": i,
                "ocr_text": txt,
                "legacy_ocr_pct": osc["legacy_ocr_pct"] if osc else None,
                "full_cer_pct": osc["full_cer_pct"] if osc else None,
                "sub": osc["sub"] if osc else None,
                "dele": osc["dele"] if osc else None,
                "ins": osc["ins"] if osc else None,
                "cer_vs_gt_photo": cer_gt,
            })
            views.append(m)
        med = {}
        for k in METRIC_KEYS:
            vals = [v[k] for v in views if isinstance(v.get(k), (int, float))]
            med[k] = float(median(vals)) if vals else None
        methods_out[mkey] = {"pose": pose_tag, "mib": mib, "median": med, "views": views}
        if pose_tag == "shared_aligned":
            short_lbl = mkey.replace("_shared_aligned", "")
            if isinstance(mib, (int, float)):
                short_lbl += f" ({mib:.1f}M)"
            grid_cols.append((short_lbl, arrs, views))

    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    report = {
        "scene": scene,
        "roi": roi,
        "rotate_ccw": rot_ccw,
        "gt_text": gt_text,
        "gt_photo_ocr": gt_photo_ocr,
        "methods": methods_out,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary_md = format_summary_md(scene, methods_out)
    (out_dir / "SUMMARY.md").write_text(summary_md, encoding="utf-8")

    # Save comparison grid in chunks of up to 4 competitor/iroom columns per PNG so images stay crisp.
    gt_pcts = [float(g["score"]["legacy_ocr_pct"]) for g in gt_photo_ocr if g.get("score")]
    grid_paths: list[str] = []
    if grid_cols:
        stem = Path(grid_name).stem
        for chunk_idx in range(0, len(grid_cols), 4):
            chunk = grid_cols[chunk_idx:chunk_idx + 4]
            fname = grid_name if len(grid_cols) <= 4 else f"{stem}_p{chunk_idx // 4 + 1}.png"
            gp = build_comparison_grid(
                out_png=out_dir / fname,
                scene=scene,
                gt_imgs=actuals,
                gt_ocr_pcts=gt_pcts,
                columns=chunk,
                roi=roi,
                rot_ccw=rot_ccw,
            )
            grid_paths.append(str(gp))
    report["grids"] = grid_paths
    print(summary_md, flush=True)
    for gp in grid_paths:
        print(f"[GRID] {gp}", flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", required=True, choices=["S1_bookshelf", "S2_tea_table", "S3_sideboard"])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input-dir", type=Path)
    src.add_argument("--zip", dest="zip_path", type=Path)
    ap.add_argument("--sha256", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--no-iroom", action="store_true")
    ap.add_argument("--grid-name", default="compare_shared_aligned.png")
    args = ap.parse_args(argv)

    if args.zip_path is not None:
        if args.sha256:
            _verify_sha256(args.zip_path, args.sha256)
        with tempfile.TemporaryDirectory() as td:
            extract_dir = Path(td) / "unpacked"
            with zipfile.ZipFile(args.zip_path) as zf:
                zf.extractall(extract_dir)
            evaluate_bundle(
                scene=args.scene,
                input_dir=extract_dir,
                out_dir=args.out_dir,
                include_iroom=not args.no_iroom,
                grid_name=args.grid_name,
            )
    else:
        evaluate_bundle(
            scene=args.scene,
            input_dir=args.input_dir,
            out_dir=args.out_dir,
            include_iroom=not args.no_iroom,
            grid_name=args.grid_name,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
