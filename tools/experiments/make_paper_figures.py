"""Generate publication-ready comparison figures from `paper_eval_mac.py` outputs.

Pure PIL + NumPy (no matplotlib required), producing crisp 300-DPI-ready PNGs for Overleaf:
  - fig_teaser.png: S2_tea_table + S1_bookshelf full-view + zoomed ROI comparison with metric badges
  - fig_ablation_roi.png: All scenes x 6 key methods aligned ROI crop grid
  - fig_geometry_floaters.png: RGB + Floater heatmap + Depth error heatmap (Brush vs No-LiDAR vs Ours)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        p = Path(path)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size, index=1 if bold and path.endswith(".ttc") else 0)
            except Exception:
                try:
                    return ImageFont.truetype(str(p), size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _fit_cover(im: Image.Image, tw: int, th: int) -> Image.Image:
    sw, sh = im.size
    scale = max(tw / max(1, sw), th / max(1, sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return resized.crop((x0, y0, x0 + tw, y0 + th))


def _fit_contain(im: Image.Image, tw: int, th: int, bg=(248, 249, 250)) -> Image.Image:
    sw, sh = im.size
    scale = min(tw / max(1, sw), th / max(1, sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(resized, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, bg=(18, 24, 32), fg=(255, 255, 255)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 8, 4
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=6, fill=bg)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)


def _best_seed(case_entry: dict) -> int:
    seeds = case_entry.get("seeds") or [42]
    return int(seeds[0])


def _roi_path(case_dir: Path, arm: str, seed: int, view_idx: int) -> Path:
    al = case_dir / f"{arm}_{seed}" / f"roi_aligned{view_idx}.png"
    if al.is_file():
        return al
    return case_dir / f"{arm}_{seed}" / f"roi{view_idx}.png"


def make_ablation_roi_figure(eval_root: Path, cases: list[dict], out_path: Path) -> None:
    cols = [
        ("gt", "Ground Truth"),
        ("brush_hd", "Brush 0.3.0\n(1280px RGB)"),
        ("plain_jba_eq", "Plain 3DGS\n(+JBA+4K)"),
        ("tex16_stills_raw", "Tex. Surfels\n(Raw ARKit+4K)"),
        ("tex16_rgbd_jba", "Tex. Surfels\n(JBA RGB-D)"),
        ("tex16_stills_jba", "Ours\n(IRGS v3 SH3)"),
    ]
    cw, ch = 360, 270
    pad = 14
    left_w = 170
    top_h = 68
    W = left_w + len(cols) * cw + (len(cols) + 1) * pad
    H = top_h + len(cases) * ch + (len(cases) + 1) * pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(20, bold=True)
    f_row = _load_font(20, bold=True)
    f_badge = _load_font(15, bold=True)

    for ci, (key, title) in enumerate(cols):
        x = left_w + pad + ci * (cw + pad)
        color = (0, 118, 107) if key == "tex16_stills_jba" else (25, 35, 45)
        draw.multiline_text((x + cw // 2, top_h // 2), title, fill=color, font=f_hdr, anchor="mm", align="center")

    scene_labels = {
        "S1_bookshelf": "S1: Bookshelf\n(Spines & Wall)",
        "S2_tea_table": "S2: Tea Table\n(Label & Ruler)",
        "S3_sideboard": "S3: Sideboard\n(Bottles & Plants)",
    }

    for ri, case in enumerate(cases):
        cname = case["case"]
        case_dir = eval_root / cname
        seed = _best_seed(case)
        view_idx = 1 if len(case.get("ids", [])) > 1 else 0
        y = top_h + pad + ri * (ch + pad)
        label = scene_labels.get(cname, cname)
        draw.multiline_text((left_w // 2, y + ch // 2), label, fill=(25, 35, 45), font=f_row, anchor="mm", align="center")

        for ci, (key, _) in enumerate(cols):
            x = left_w + pad + ci * (cw + pad)
            if key == "gt":
                img_p = case_dir / "reference_1920" / f"gt_roi{view_idx}.png"
            else:
                img_p = _roi_path(case_dir, key, seed, view_idx)
            if img_p.is_file():
                tile = _fit_contain(Image.open(img_p).convert("RGB"), cw, ch)
                canvas.paste(tile, (x, y))
            border = (0, 130, 118) if key == "tex16_stills_jba" else (215, 222, 228)
            width = 3 if key == "tex16_stills_jba" else 1
            draw.rectangle([x, y, x + cw - 1, y + ch - 1], outline=border, width=width)

            if key != "gt" and key in case.get("summary", {}):
                m = case["summary"][key]["metrics"]
                ocr = m.get("aligned_ocr_acc_pct", {}).get("median")
                ew = m.get("roi_edge_width_px", {}).get("median")
                parts = []
                if ocr is not None:
                    parts.append(f"OCR {ocr:.1f}%")
                if ew is not None:
                    parts.append(f"EW {ew:.1f}px")
                if parts:
                    bg = (0, 118, 107) if key == "tex16_stills_jba" else (24, 32, 42)
                    _draw_badge(draw, x + 8, y + ch - 34, "  |  ".join(parts), f_badge, bg=bg)

    canvas.save(out_path, optimize=True)


def make_geometry_floaters_figure(eval_root: Path, cases: list[dict], out_path: Path) -> None:
    arms = [
        ("brush_hd", "Brush 0.3.0 (RGB)"),
        ("e07_no_lidar", "Ours w/o LiDAR Priors"),
        ("tex16_stills_jba", "Ours (IRGS v3 SH3)"),
    ]
    tw, th = 360, 270
    pad = 12
    left_w = 165
    top_h = 56
    # Show 2 rows per scene: Floater heatmap & Depth error heatmap -> or 1 row per scene with 3 arms (floater) + 3 arms (depth)
    # Compact & super clear: rows = scenes, cols = [GT RGB, Brush Floater, No-LiDAR Floater, Ours Floater, Brush DepthErr, Ours DepthErr]
    col_specs = [
        ("gt", "view", "Held-out GT"),
        ("brush_hd", "floater", "Brush 0.3.0\nFloaters"),
        ("e07_no_lidar", "floater", "w/o LiDAR\nFloaters"),
        ("tex16_stills_jba", "floater", "Ours\nFloaters"),
        ("brush_hd", "derr", "Brush 0.3.0\nDepth Error"),
        ("tex16_stills_jba", "derr", "Ours\nDepth Error"),
    ]
    W = left_w + len(col_specs) * tw + (len(col_specs) + 1) * pad
    H = top_h + len(cases) * th + (len(cases) + 1) * pad
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(18, bold=True)
    f_row = _load_font(19, bold=True)
    f_badge = _load_font(15, bold=True)

    for ci, (arm, kind, title) in enumerate(col_specs):
        x = left_w + pad + ci * (tw + pad)
        color = (0, 118, 107) if arm == "tex16_stills_jba" else (25, 35, 45)
        draw.multiline_text((x + tw // 2, top_h // 2), title, fill=color, font=f_hdr, anchor="mm", align="center")

    for ri, case in enumerate(cases):
        cname = case["case"]
        case_dir = eval_root / cname
        seed = _best_seed(case)
        view_idx = 1 if len(case.get("ids", [])) > 1 else 0
        y = top_h + pad + ri * (th + pad)
        draw.text((left_w // 2, y + th // 2), cname.replace("_", "\n"), fill=(25, 35, 45), font=f_row, anchor="mm", align="center")

        for ci, (arm, kind, _) in enumerate(col_specs):
            x = left_w + pad + ci * (tw + pad)
            if arm == "gt":
                p = case_dir / "reference_1920" / f"gt_view{view_idx}.png"
            else:
                p = case_dir / f"{arm}_{seed}" / f"{kind}{view_idx}.png"
            if p.is_file():
                tile = _fit_cover(Image.open(p).convert("RGB"), tw, th)
                canvas.paste(tile, (x, y))
            border = (0, 130, 118) if arm == "tex16_stills_jba" else (215, 222, 228)
            draw.rectangle([x, y, x + tw - 1, y + th - 1], outline=border, width=3 if arm == "tex16_stills_jba" else 1)

            if arm != "gt" and arm in case.get("summary", {}):
                m = case["summary"][arm]["metrics"]
                if kind == "floater":
                    fl = m.get("floater_pct", {}).get("median")
                    if fl is not None:
                        _draw_badge(draw, x + 8, y + th - 34, f"Floater {fl:.2f}%", f_badge, bg=(0, 118, 107) if arm == "tex16_stills_jba" else (160, 45, 38))
                elif kind == "derr":
                    zm = m.get("depth_med_mm", {}).get("median")
                    pm = m.get("plane_gt_rms_mm", {}).get("median")
                    if zm is not None and pm is not None:
                        _draw_badge(draw, x + 8, y + th - 34, f"Z {zm:.1f}mm | Plane {pm:.1f}mm", f_badge, bg=(0, 118, 107) if arm == "tex16_stills_jba" else (24, 32, 42))

    canvas.save(out_path, optimize=True)


def make_teaser_figure(eval_root: Path, cases: list[dict], out_path: Path) -> None:
    """Teaser focusing on S2_tea_table and S1_bookshelf: Full Ours render + 4-way ROI comparison."""
    preferred = [c for c in cases if c["case"] in ("S2_tea_table", "S1_bookshelf")]
    chosen = preferred if preferred else cases[:2]
    full_w, full_h = 560, 420
    roi_w, roi_h = 270, 200
    pad = 16
    top_h = 46
    W = pad + full_w + pad + 2 * roi_w + pad + pad
    H = top_h + len(chosen) * (full_h + pad) + pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_font(20, bold=True)
    f_badge = _load_font(15, bold=True)

    draw.text((pad + full_w // 2, top_h // 2), "Ours (IRGS v3 SH3) — Held-out Render", fill=(0, 118, 107), font=f_hdr, anchor="mm")
    draw.text((pad + full_w + pad + roi_w + pad // 2, top_h // 2), "Hallucination-Free Fine-Print ROI Zoom Comparison", fill=(25, 35, 45), font=f_hdr, anchor="mm")

    quad = [
        ("gt", "Ground Truth"),
        ("brush_hd", "Brush 0.3.0"),
        ("plain_jba_eq", "Plain 3DGS + 4K"),
        ("tex16_stills_jba", "Ours (IRGS v3 SH3)"),
    ]

    for ri, case in enumerate(chosen):
        cname = case["case"]
        case_dir = eval_root / cname
        seed = _best_seed(case)
        view_idx = 1 if len(case.get("ids", [])) > 1 else 0
        y0 = top_h + ri * (full_h + pad)

        # Left: full Ours render
        ours_view = case_dir / f"tex16_stills_jba_{seed}" / f"view{view_idx}.png"
        if ours_view.is_file():
            im = _fit_cover(Image.open(ours_view).convert("RGB"), full_w, full_h)
            canvas.paste(im, (pad, y0))
        draw.rectangle([pad, y0, pad + full_w - 1, y0 + full_h - 1], outline=(0, 130, 118), width=3)
        s_ours = case["summary"].get("tex16_stills_jba", {})
        m_ours = s_ours.get("metrics", {})
        badge_parts = [cname.replace("_", " ")]
        if m_ours.get("aligned_ocr_acc_pct", {}).get("median") is not None:
            badge_parts.append(f"OCR {m_ours['aligned_ocr_acc_pct']['median']:.1f}%")
        if m_ours.get("floater_pct", {}).get("median") is not None:
            badge_parts.append(f"Floater {m_ours['floater_pct']['median']:.2f}%")
        if m_ours.get("ruler_err_mm", {}).get("median") is not None:
            badge_parts.append(f"Ruler err {m_ours['ruler_err_mm']['median']:.1f}mm")
        _draw_badge(draw, pad + 10, y0 + full_h - 36, "  ·  ".join(badge_parts), f_badge, bg=(0, 118, 107))

        # Right: 2x2 ROI grid
        qx0 = pad + full_w + pad
        for qi, (arm, title) in enumerate(quad):
            qr, qc = divmod(qi, 2)
            x = qx0 + qc * (roi_w + pad)
            y = y0 + qr * (roi_h + (full_h - 2 * roi_h))
            p = (case_dir / "reference_1920" / f"gt_roi{view_idx}.png") if arm == "gt" else _roi_path(case_dir, arm, seed, view_idx)
            if p.is_file():
                canvas.paste(_fit_contain(Image.open(p).convert("RGB"), roi_w, roi_h), (x, y))
            draw.rectangle([x, y, x + roi_w - 1, y + roi_h - 1], outline=(0, 130, 118) if arm == "tex16_stills_jba" else (200, 208, 214), width=3 if arm == "tex16_stills_jba" else 1)
            lbl = title
            if arm != "gt" and arm in case.get("summary", {}):
                ocr = case["summary"][arm]["metrics"].get("aligned_ocr_acc_pct", {}).get("median")
                if ocr is not None:
                    lbl = f"{title} ({ocr:.1f}%)"
            _draw_badge(draw, x + 6, y + 6, lbl, f_badge, bg=(0, 118, 107) if arm == "tex16_stills_jba" else (24, 32, 42))

    canvas.save(out_path, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("eval_root", type=Path, help="Output directory from paper_eval_mac.py")
    ap.add_argument("out_dir", type=Path, help="Destination directory for generated PNG figures")
    args = ap.parse_args()

    cases = json.loads((args.eval_root / "paper_results.json").read_text(encoding="utf8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    make_teaser_figure(args.eval_root, cases, args.out_dir / "fig_teaser.png")
    make_ablation_roi_figure(args.eval_root, cases, args.out_dir / "fig_ablation_roi.png")
    make_geometry_floaters_figure(args.eval_root, cases, args.out_dir / "fig_geometry_floaters.png")
    print(f"Generated 3 paper figures in {args.out_dir}")


if __name__ == "__main__":
    main()
