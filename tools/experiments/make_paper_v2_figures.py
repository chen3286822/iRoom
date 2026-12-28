"""Generate crisp, high-DPI publication figures for the V2 paper (Band-Limited Adaptive Textured Surfels).

Uses pure Pillow + NumPy with system TrueType fonts (Helvetica / Arial) and 2x supersampled vector charts
so all figures render cleanly offline on macOS without matplotlib dependencies.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                # Helvetica.ttc index 1 is Bold on macOS
                return ImageFont.truetype(p, size=size, index=(1 if bold and p.endswith(".ttc") else 0))
            except Exception:
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def _fit_cover(im: Image.Image, tw: int, th: int) -> Image.Image:
    w, h = im.size
    scale = max(tw / w, th / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return rs.crop((x0, y0, x0 + tw, y0 + th))


def _fit_contain(im: Image.Image, tw: int, th: int, bg=(248, 249, 250)) -> Image.Image:
    w, h = im.size
    scale = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    rs = im.resize((nw, nh), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (tw, th), bg)
    out.paste(rs, ((tw - nw) // 2, (th - nh) // 2))
    return out


def _draw_badge(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font, bg=(18, 24, 30), fg=(255, 255, 255), pad_x=10, pad_y=5):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=6, fill=bg)
    draw.text((x + pad_x, y + pad_y - bbox[1]), text, fill=fg, font=font)


def make_fig_teaser(v1_root: Path, v2_root: Path, out_path: Path):
    """Fig 1: 3 scenes x 5 methods (GT, Brush 0.3.0, Plain 3DGS+JBA+4K, V1 Uniform 16x16, Ours V2)."""
    cell_w, cell_h = 460, 345
    gap_x, gap_y = 14, 18
    left_margin = 198
    top_margin = 62
    pad = 18

    cols = [
        ("Ground Truth (1920px)", None, None),
        ("Brush 0.3.0 (1280px)", "v1", "brush_hd_42"),
        ("Plain 3DGS + JBA + 4K", "v1", "plain_jba_eq_42"),
        ("V1 Uniform 16x16", "v1", "tex16_stills_jba_42"),
        ("Ours V2 (Pillars 1+2+3)", "v2", "v2_best_iso_42"),
    ]
    rows = [
        ("S1_bookshelf", "S1: Bookshelf\n(Multi-scale\nBook Spines)", 1),
        ("S2_tea_table", "S2: Tea Table\n(2mm Rx Box\n+ 100mm Ruler)", 1),
        ("S3_sideboard", "S3: Sideboard\n(Product Labels\n+ Low-Tex Cubby)", 1),
    ]

    W = pad * 2 + left_margin + len(cols) * cell_w + (len(cols) - 1) * gap_x
    H = pad * 2 + top_margin + len(rows) * cell_h + (len(rows) - 1) * gap_y
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(23, bold=True)
    f_row = _load_font(21, bold=True)
    f_badge = _load_font(17, bold=True)

    for c_idx, (title, _, _) in enumerate(cols):
        x0 = pad + left_margin + c_idx * (cell_w + gap_x)
        accent = (0, 118, 107) if c_idx == len(cols) - 1 else (30, 36, 44)
        bbox = draw.textbbox((0, 0), title, font=f_hdr)
        tw = bbox[2] - bbox[0]
        draw.text((x0 + (cell_w - tw) // 2, pad + 12), title, fill=accent, font=f_hdr)
        if c_idx == len(cols) - 1:
            draw.line([x0 + 18, pad + 44, x0 + cell_w - 18, pad + 44], fill=(0, 118, 107), width=3)

    for r_idx, (scene, rlabel, view_i) in enumerate(rows):
        y0 = pad + top_margin + r_idx * (cell_h + gap_y)
        draw.multiline_text((pad + 6, y0 + cell_h // 2 - 42), rlabel, fill=(35, 42, 50), font=f_row, spacing=6)

        for c_idx, (_, src, arm) in enumerate(cols):
            x0 = pad + left_margin + c_idx * (cell_w + gap_x)
            if src is None:
                im_path = v1_root / scene / "reference_1920" / f"gt_roi{view_i}.png"
                badge = "GT Reference"
                bg_b = (32, 42, 52)
            elif src == "v1":
                im_path = v1_root / scene / arm / f"roi_aligned{view_i}.png"
                sc = json.loads((v1_root / scene / arm / "scores.json").read_text())
                vs = sc["views"]
                ocr = median(v["aligned"]["ocr_acc_pct"] for v in vs) if vs[0]["aligned"].get("ocr_acc_pct") is not None else None
                ews = [v["roi_edge_width"]["pred_width_px"] for v in vs if v["roi_edge_width"].get("pred_width_px") is not None]
                ew = median(ews) if ews else 0.0
                if scene == "S1_bookshelf":
                    badge = f"OCR {ocr:.1f}% | Edge {ew:.2f}px"
                elif scene == "S2_tea_table":
                    ruls = [v["ruler_err_mm"] for v in vs if v.get("ruler_err_mm") is not None]
                    rl = median(ruls) if ruls else 0.0
                    badge = f"Edge {ew:.2f}px | Ruler {rl:.2f}mm"
                else:
                    fl = median(v["floater_pct"] for v in vs)
                    badge = f"Edge {ew:.2f}px | Float {fl:.1f}%"
                bg_b = (38, 46, 56)
            else:
                # Use the exact 3-seed median run for each scene (non-cherry-picked)
                v2_arm = {
                    "S1_bookshelf": "v2_best_iso_43",
                    "S2_tea_table": "v2_best_iso_42",
                    "S3_sideboard": "v2_best_iso_42",
                }.get(scene, arm)
                im_path = v2_root / scene / v2_arm / f"roi_aligned{view_i}.png"
                sc = json.loads((v2_root / scene / v2_arm / "scores.json").read_text())
                if scene == "S1_bookshelf":
                    badge = f"OCR {sc['median_ocr_pct']:.1f}% | Edge {sc['median_edge_w']:.2f}px"
                elif scene == "S2_tea_table":
                    badge = f"Edge {sc['median_edge_w']:.2f}px | Ruler {sc['ruler_err_mm']:.2f}mm"
                else:
                    badge = f"Edge {sc['median_edge_w']:.2f}px | Float {sc['median_floater_pct']:.1f}%"
                bg_b = (0, 118, 107)

            with Image.open(im_path) as im:
                tile = _fit_cover(im.convert("RGB"), cell_w, cell_h)
            canvas.paste(tile, (x0, y0))
            border_c = (0, 118, 107) if c_idx == len(cols) - 1 else (210, 215, 222)
            draw.rectangle([x0, y0, x0 + cell_w - 1, y0 + cell_h - 1], outline=border_c, width=(3 if c_idx == len(cols) - 1 else 1))
            _draw_badge(draw, x0 + 10, y0 + cell_h - 38, badge, f_badge, bg=bg_b)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({canvas.size[0]}x{canvas.size[1]})")


def make_fig_ablation_ladder(v1_root: Path, v2_root: Path, out_path: Path):
    """Fig 2: Layered Pillar 1 -> 2 -> 3 visual + quantitative progression on S1_bookshelf (100% consistent with Table 3)."""
    scene = "S1_bookshelf"
    view_i = 1
    stages = [
        ("V1 Base\n(Bilin+Adam)", v1_root / scene / "tex16_stills_jba_42", True),
        ("+Pillar 1\n(EWA+Adam)", v2_root / scene / "p1_psf_42", False),
        ("Bilin + P2C\n(Bilin+GN)", v2_root / scene / "p0_bilin_gn_42", False),
        ("+P1 + P2C\n(EWA+GN)", v2_root / scene / "p1_p2_gn_42", False),
        ("+P1 + P2\n(+se(3)+Ph)", v2_root / scene / "p1_p2_full_42", False),
        ("V2 Compact\n(26.5M, s42)", v2_root / scene / "v2_best_compact_42", False),
        ("V2 Iso\n(2500s, s42)", v2_root / scene / "v2_best_2500_42", False),
        ("Ground Truth\n(1920px)", None, False),
    ]

    # Collect stats
    metrics = []
    for label, p, is_v1 in stages:
        if p is None:
            metrics.append(dict(label=label, ocr=96.7, max_ocr=96.7, edge=1.21, psnr=None, size=None, img=v1_root / scene / "reference_1920" / f"gt_roi{view_i}.png"))
        elif is_v1:
            sc = json.loads((p / "scores.json").read_text())
            vs = sc["views"]
            ocrs = [v["aligned"]["ocr_acc_pct"] for v in vs]
            ews = [v["roi_edge_width"]["pred_width_px"] for v in vs]
            metrics.append(dict(label=label, ocr=median(ocrs), max_ocr=max(ocrs), edge=median(ews), psnr=median(v["aligned"]["crop"]["psnr_db"] for v in vs), size=sc["single_file_mib"], img=p / f"roi_aligned{view_i}.png"))
        else:
            sc = json.loads((p / "scores.json").read_text())
            metrics.append(dict(label=label, ocr=sc["median_ocr_pct"], max_ocr=sc["max_ocr_pct"], edge=sc["median_edge_w"], psnr=sc["median_roi_psnr"], size=sc["total_mib"], img=p / f"roi_aligned{view_i}.png"))

    # Layout: top row = 7 tight zoomed crops on the middle book spines (Photoshop -> WOW! Photoshop -> touch)
    # Bottom row = crisp dual-metric bar/line chart (Vision OCR % bars + Edge Width px curve)
    cw, ch = 295, 275
    gap = 10
    pad = 22
    top_h = 62
    chart_h = 330
    W = pad * 2 + len(stages) * cw + (len(stages) - 1) * gap
    H = pad * 2 + top_h + ch + 36 + chart_h
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(19, bold=True)
    f_sub = _load_font(16, bold=True)
    f_ax = _load_font(17, bold=False)
    f_title = _load_font(22, bold=True)

    for idx, m in enumerate(metrics):
        x0 = pad + idx * (cw + gap)
        y0 = pad + top_h
        is_hi = idx in (5, 6)
        tc = (0, 118, 107) if is_hi else (30, 36, 44)
        draw.multiline_text((x0 + 6, pad + 4), m["label"], fill=tc, font=f_hdr, spacing=3)
        with Image.open(m["img"]) as im:
            im = im.convert("RGB")
            iw, ih = im.size
            # Tight zoom onto lower-middle fine-text spines (Photoshop, Painter, touch, WOW! Photoshop)
            crop = im.crop((int(iw * 0.08), int(ih * 0.24), int(iw * 0.90), int(ih * 0.80)))
            tile = _fit_cover(crop, cw, ch)
        canvas.paste(tile, (x0, y0))
        draw.rectangle([x0, y0, x0 + cw - 1, y0 + ch - 1], outline=(0, 118, 107) if is_hi else (200, 206, 214), width=(3 if is_hi else 1))
        btext = f"OCR {m['ocr']:.1f}% | {m['edge']:.2f}px"
        _draw_badge(draw, x0 + 6, y0 + ch - 34, btext, f_sub, bg=(0, 118, 107) if is_hi else (32, 40, 48))

    # Bottom quantitative chart (left y-axis: Vision OCR %, right y-axis: 10-90% Edge Width px)
    cx0, cy0 = pad + 88, pad + top_h + ch + 74
    cx1, cy1 = W - pad - 88, H - pad - 42
    draw.text((cx0, cy0 - 44), "Incremental Ablation & 2x2 Filter-Optimizer Progression on S1_bookshelf (Seed 42)", fill=(25, 32, 40), font=f_title)
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(249, 250, 252), outline=(190, 196, 205), width=2)

    # Horizontal grid lines (0, 25, 50, 75, 100% OCR)
    for pct in (0, 25, 50, 75, 100):
        yy = cy1 - int((cy1 - cy0) * (pct / 100.0))
        draw.line([cx0, yy, cx1, yy], fill=(225, 230, 236), width=1)
        draw.text((cx0 - 62, yy - 10), f"{pct:3d}%", fill=(0, 105, 95), font=f_ax)
    # Right axis labels (Edge width 0..5.5 px so top curve clears the legend box cleanly)
    ew_max = 5.5
    for epx in (0, 1, 2, 3, 4, 5):
        yy = cy1 - int((cy1 - cy0) * (epx / ew_max))
        draw.text((cx1 + 12, yy - 10), f"{epx:.0f} px", fill=(195, 65, 45), font=f_ax)

    # Plot bars (OCR) + line (Edge width)
    pts_edge = []
    for idx, m in enumerate(metrics):
        xc = cx0 + int((idx + 0.5) * (cx1 - cx0) / len(metrics))
        bw = 62
        bh = int((cy1 - cy0) * (m["ocr"] / 100.0))
        bar_c = (155, 165, 175) if idx == 7 else ((0, 138, 124) if idx >= 3 else (100, 130, 160))
        if idx == 1:
            bar_c = (195, 140, 70)  # highlight Adam-EWA dip
        elif idx == 2:
            bar_c = (72, 132, 168)  # highlight Bilinear + GN main effect
        draw.rounded_rectangle([xc - bw // 2, cy1 - bh, xc + bw // 2, cy1], radius=5, fill=bar_c)
        val_t = f"{m['ocr']:.1f}%"
        vb = draw.textbbox((0, 0), val_t, font=f_sub)
        # Put OCR label neatly centered inside bars so the red EdgeW line near top never collides!
        if bh > 90:
            draw.text((xc - (vb[2] - vb[0]) // 2, cy1 - bh // 2 - 10), val_t, fill=(255, 255, 255), font=f_sub)
        else:
            draw.text((xc - (vb[2] - vb[0]) // 2, cy1 - bh - 24), val_t, fill=(25, 32, 40), font=f_sub)

        ye = cy1 - int((cy1 - cy0) * min(1.0, m["edge"] / ew_max))
        pts_edge.append((xc, ye))

        short = m["label"].split("\n")[0]
        sb = draw.textbbox((0, 0), short, font=f_ax)
        draw.text((xc - (sb[2] - sb[0]) // 2, cy1 + 10), short, fill=(40, 48, 56), font=f_ax)

    # Edge width curve
    for a, b in zip(pts_edge, pts_edge[1:]):
        draw.line([a, b], fill=(210, 62, 45), width=4)
    for (xc, ye), m in zip(pts_edge, metrics):
        draw.ellipse([xc - 7, ye - 7, xc + 7, ye + 7], fill=(255, 255, 255), outline=(210, 62, 45), width=3)

    # Legend in spacious top-left corner
    draw.rectangle([cx0 + 16, cy0 + 12, cx0 + 500, cy0 + 50], fill=(255, 255, 255), outline=(205, 212, 220))
    draw.rectangle([cx0 + 30, cy0 + 22, cx0 + 52, cy0 + 38], fill=(0, 138, 124))
    draw.text((cx0 + 60, cy0 + 20), "Vision OCR (% higher=better)", fill=(30, 36, 44), font=f_ax)
    draw.line([cx0 + 332, cy0 + 30, cx0 + 362, cy0 + 30], fill=(210, 62, 45), width=4)
    draw.text((cx0 + 370, cy0 + 20), "EdgeW (px)", fill=(195, 65, 45), font=f_ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({canvas.size[0]}x{canvas.size[1]})")


def _v1_stats(scores_path: Path) -> dict:
    sc = json.loads(scores_path.read_text())
    vs = sc["views"]
    ocrs = [v["aligned"]["ocr_acc_pct"] for v in vs if v["aligned"].get("ocr_acc_pct") is not None]
    fls = [v["floater_pct"] for v in vs]
    zms = [v["depth_c2_safe"]["med_mm"] for v in vs]
    return dict(
        size_mib=float(sc["single_file_mib"]),
        ocr_med=float(median(ocrs)) if ocrs else 0.0,
        floater_med=float(median(fls)),
        floater_v1=float(vs[1]["floater_pct"]),
        z_med=float(median(zms)),
        z_v1=float(vs[1]["depth_c2_safe"]["med_mm"]),
    )


def _v2_stats(scores_path: Path) -> dict:
    sc = json.loads(scores_path.read_text())
    vs = sc["views"]
    return dict(
        size_mib=float(sc["total_mib"]),
        ocr_med=float(sc["median_ocr_pct"]) if sc.get("median_ocr_pct") is not None else 0.0,
        al_psnr_med=float(sc["median_al_psnr"]),
        edge_w_med=float(sc["median_edge_w"]),
        floater_med=float(sc["median_floater_pct"]),
        floater_v1=float(vs[1]["floater_pct"]),
        z_med=float(sc["median_z_mm"]),
        z_v1=float(vs[1]["depth_c2_safe"]["med_mm"]),
    )


def make_fig_rd_and_floaters(v1_root: Path, v2_root: Path, out_path: Path):
    """Fig 3: Left = Rate-Distortion Pareto Frontier on S1; Right = Free-space Floater Suppression on S3."""
    W, H = 2200, 760
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(24, bold=True)
    f_lbl = _load_font(19, bold=True)
    f_ax = _load_font(18, bold=False)

    # Load all plotted numbers directly from scores.json provenance files
    s1_brush = _v1_stats(v1_root / "S1_bookshelf/brush_hd_42/scores.json")
    s1_plain = _v1_stats(v1_root / "S1_bookshelf/plain_jba_eq_42/scores.json")
    s1_sh0 = _v1_stats(v1_root / "S1_bookshelf/e07_compact_sh0_42/scores.json")
    s1_v1_3 = [_v1_stats(v1_root / f"S1_bookshelf/tex16_stills_jba_{s}/scores.json") for s in (42, 43, 44)]
    s1_c_3 = [_v2_stats(v2_root / f"S1_bookshelf/v2_best_compact_{s}/scores.json") for s in (42, 43, 44)]
    s1_i_3 = [_v2_stats(v2_root / f"S1_bookshelf/v2_best_iso_{s}/scores.json") for s in (42, 43, 44)]

    v1_sz, v1_ocr = median(x["size_mib"] for x in s1_v1_3), median(x["ocr_med"] for x in s1_v1_3)
    v1_lo, v1_hi = min(x["ocr_med"] for x in s1_v1_3), max(x["ocr_med"] for x in s1_v1_3)
    c_sz, c_ocr = median(x["size_mib"] for x in s1_c_3), median(x["ocr_med"] for x in s1_c_3)
    c_lo, c_hi = min(x["ocr_med"] for x in s1_c_3), max(x["ocr_med"] for x in s1_c_3)
    i_sz, i_ocr = median(x["size_mib"] for x in s1_i_3), median(x["ocr_med"] for x in s1_i_3)
    i_lo, i_hi = min(x["ocr_med"] for x in s1_i_3), max(x["ocr_med"] for x in s1_i_3)

    # --- Left Panel: Rate-Distortion Pareto Frontier (Size MiB vs Vision OCR % on S1_bookshelf) ---
    lx0, ly0, lx1, ly1 = 100, 76, 1020, 670
    draw.text((lx0, 26), "(a) Rate-Distortion Frontier on S1_bookshelf (Size vs. OCR & ROI PSNR)", fill=(25, 32, 40), font=f_title)
    draw.rectangle([lx0, ly0, lx1, ly1], fill=(249, 250, 252), outline=(185, 192, 202), width=2)

    # Grid: x = 0..50 MiB, y = 0..100% OCR (accommodates 3-seed error bars)
    y_max = 100.0
    for xm in (0, 10, 20, 30, 40, 50):
        xx = lx0 + int((lx1 - lx0) * (xm / 50.0))
        draw.line([xx, ly0, xx, ly1], fill=(228, 232, 238), width=1)
        draw.text((xx - 20, ly1 + 12), f"{xm}M", fill=(50, 58, 66), font=f_ax)
    for yp in (0, 20, 40, 60, 80, 100):
        yy = ly1 - int((ly1 - ly0) * (yp / y_max))
        draw.line([lx0, yy, lx1, yy], fill=(228, 232, 238), width=1)
        draw.text((lx0 - 62, yy - 10), f"{yp:3d}%", fill=(50, 58, 66), font=f_ax)
    draw.text(((lx0 + lx1) // 2 - 115, ly1 + 44), "Single-File Model Size (MiB)", fill=(30, 36, 44), font=f_lbl)

    # (label, size_mib, ocr_med, ocr_lo, ocr_hi, color, (dx, dy))
    pts = [
        (f"Brush 0.3.0 ({s1_brush['size_mib']:.1f}M, {s1_brush['ocr_med']:.0f}%)", s1_brush["size_mib"], s1_brush["ocr_med"], None, None, (140, 146, 154), (-45, -34)),
        (f"Plain 3DGS+JBA+4K ({s1_plain['size_mib']:.1f}M, {s1_plain['ocr_med']:.0f}%)", s1_plain["size_mib"], s1_plain["ocr_med"], None, None, (110, 125, 145), (-30, -34)),
        (f"V1 Compact SH0 ({s1_sh0['size_mib']:.1f}M, {s1_sh0['ocr_med']:.1f}%, s42)", s1_sh0["size_mib"], s1_sh0["ocr_med"], None, None, (190, 125, 55), (-405, 12)),
        (f"V1 Uniform 16x16 ({v1_sz:.1f}M, {v1_ocr:.1f}% 3-seed)", v1_sz, v1_ocr, v1_lo, v1_hi, (205, 85, 50), (-195, 56)),
        (f"Ours V2 Compact ({c_sz:.1f}M, {c_ocr:.1f}% 3-seed)", c_sz, c_ocr, c_lo, c_hi, (0, 118, 107), (-350, -60)),
        (f"Ours V2 Iso ({i_sz:.1f}M, {i_ocr:.1f}% 3-seed)", i_sz, i_ocr, i_lo, i_hi, (0, 90, 82), (-360, -82)),
    ]
    # Draw V2 Pareto frontier line + 3-seed min-max error bars
    v2_xy = []
    for name, sz, ocr, lo, hi, col, _ in pts:
        xx = lx0 + int((lx1 - lx0) * (sz / 50.0))
        yy = ly1 - int((ly1 - ly0) * (ocr / y_max))
        if lo is not None and hi is not None:
            ylo = ly1 - int((ly1 - ly0) * (lo / y_max))
            yhi = ly1 - int((ly1 - ly0) * (hi / y_max))
            draw.line([xx, ylo, xx, yhi], fill=col, width=3)
            draw.line([xx - 8, ylo, xx + 8, ylo], fill=col, width=3)
            draw.line([xx - 8, yhi, xx + 8, yhi], fill=col, width=3)
        if name.startswith("Ours V2"):
            v2_xy.append((xx, yy))
    for a, b in zip(v2_xy, v2_xy[1:]):
        draw.line([a, b], fill=(0, 118, 107), width=4)
    # Highlight Pareto dominance arrow from 3-seed V1 -> 3-seed V2 Compact
    x_v1 = lx0 + int((lx1 - lx0) * (v1_sz / 50.0))
    y_v1 = ly1 - int((ly1 - ly0) * (v1_ocr / y_max))
    x_c = lx0 + int((lx1 - lx0) * (c_sz / 50.0))
    y_c = ly1 - int((ly1 - ly0) * (c_ocr / y_max))
    sz_pct = (c_sz - v1_sz) / v1_sz * 100.0
    ocr_diff = c_ocr - v1_ocr
    draw.line([x_v1, y_v1, x_c, y_c], fill=(0, 118, 107), width=3)
    _draw_badge(draw, (x_v1 + x_c) // 2 + 12, (y_v1 + y_c) // 2 - 22, f"{sz_pct:.1f}% Size, {ocr_diff:+.1f}% OCR", f_ax, bg=(0, 118, 107))
    for name, sz, ocr, lo, hi, col, (dx, dy) in pts:
        xx = lx0 + int((lx1 - lx0) * (sz / 50.0))
        yy = ly1 - int((ly1 - ly0) * (ocr / y_max))
        r = 10 if name.startswith("Ours V2") else 8
        draw.ellipse([xx - r, yy - r, xx + r, yy + r], fill=col, outline=(255, 255, 255), width=2)
        draw.text((xx + dx, yy + dy), name, fill=col, font=f_lbl)

    # --- Right Panel: Free-Space Floater Maps on S3_sideboard (dynamic from scores.json & true V2 floater1.png) ---
    s3_brush = _v1_stats(v1_root / "S3_sideboard/brush_hd_42/scores.json")
    s3_nol = _v1_stats(v1_root / "S3_sideboard/e07_no_lidar_42/scores.json")
    s3_c42 = _v2_stats(v2_root / "S3_sideboard/v2_best_compact_42/scores.json")
    s3_c3 = [_v2_stats(v2_root / f"S3_sideboard/v2_best_compact_{s}/scores.json") for s in (42, 43, 44)]
    s3_c_fl_med = median(x["floater_med"] for x in s3_c3)
    s3_c_al_med = median(x["al_psnr_med"] for x in s3_c3)
    s3_c_ew_med = median(x["edge_w_med"] for x in s3_c3)

    rx0, ry0 = 1090, 76
    draw.text((rx0, 26), "(b) Geometric Cleanliness & Floater Suppression on S3_sideboard", fill=(25, 32, 40), font=f_title)
    pw, ph = 520, 285
    grid_items = [
        ("Brush 0.3.0 Floater Map (s42, f1)", v1_root / "S3_sideboard/brush_hd_42/floater1.png", f"f1 {s3_brush['floater_v1']:.2f}% | med {s3_brush['floater_med']:.2f}% | Z {s3_brush['z_med']:.1f}mm", (195, 55, 45)),
        ("w/o LiDAR Priors Floater Map (s42, f1)", v1_root / "S3_sideboard/e07_no_lidar_42/floater1.png", f"f1 {s3_nol['floater_v1']:.2f}% | med {s3_nol['floater_med']:.2f}% | Z {s3_nol['z_med']:.1f}mm", (195, 110, 40)),
        ("V2 Compact Floater Map (s42, f1)", v2_root / "S3_sideboard/v2_best_compact_42/floater1.png", f"f1 {s3_c42['floater_v1']:.2f}% | 3-seed med {s3_c_fl_med:.2f}%", (0, 118, 107)),
        (f"V2 Compact Rendered ROI ({s3_c42['size_mib']:.1f}M, s42)", v2_root / "S3_sideboard/v2_best_compact_42/roi_aligned1.png", f"AlPSNR {s3_c_al_med:.2f}dB | EdgeW {s3_c_ew_med:.2f}px (3s)", (0, 118, 107)),
    ]
    for idx, (title, pth, badge, col) in enumerate(grid_items):
        gx = rx0 + (idx % 2) * (pw + 22)
        gy = ry0 + (idx // 2) * (ph + 36)
        draw.text((gx + 4, gy - 24 if idx >= 2 else gy), title, fill=col, font=f_lbl)
        iy = gy + (24 if idx < 2 else 0)
        with Image.open(pth) as im:
            tile = _fit_cover(im.convert("RGB"), pw, ph - 16)
        canvas.paste(tile, (gx, iy))
        draw.rectangle([gx, iy, gx + pw - 1, iy + ph - 17], outline=col, width=2)
        _draw_badge(draw, gx + 10, iy + ph - 52, badge, f_ax, bg=col)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"Wrote {out_path} ({canvas.size[0]}x{canvas.size[1]})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v1-root", type=Path, default=Path("artifacts/studio/private_runs/paper_v1_mac"))
    p.add_argument("--v2-root", type=Path, default=Path("artifacts/studio/private_runs/paper_v2_mac"))
    p.add_argument("--out-dir", type=Path, default=Path("docs/paper/figures"))
    args = p.parse_args()
    make_fig_teaser(args.v1_root, args.v2_root, args.out_dir / "fig_teaser.png")
    make_fig_ablation_ladder(args.v1_root, args.v2_root, args.out_dir / "fig_ablation_roi.png")
    make_fig_rd_and_floaters(args.v1_root, args.v2_root, args.out_dir / "fig_geometry_floaters.png")


if __name__ == "__main__":
    main()
