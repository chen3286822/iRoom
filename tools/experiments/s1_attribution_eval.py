"""Unified S1_bookshelf attribution evaluator, visual grid builder, and interactive HTML viewer.

Designed to run on Windows (with isolated RapidOCR PP-OCRv4 ONNX) or Mac without
fabricating missing platform capabilities:
  - Track A (Apple Vision OCR, macOS only): imported read-only from recorded Mac outputs
    (`step1_metrics.json` / documented README metrics), never faked on Windows.
  - Track B (RapidOCR PP-OCRv4 ONNX, cross-platform): deterministic non-generative visual OCR
    with identical ROI crop, zero sharpening/upscaling/post-correction, run uniformly across
    GT + all available competitor renders for both `shared_aligned` and `raw_arkit`.

All private outputs stay outside git-tracked directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.experiments.eval_competitor_renders_mac import eval_rgb_metrics
from tools.experiments.paper_eval_mac import _norm_ocr_alnum, score_ocr_text
from tools.experiments.v2_step1_diag import _levenshtein_ids


def _semi_global_ed(ref: str, pred: str) -> int:
    m, n = len(ref), len(pred)
    if m == 0:
        return 0
    if n == 0:
        return m
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        rc = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == pred[j - 1] else 1
            curr[j] = min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost)
        prev = curr
    return min(prev)


def _split_zh_en(text: str) -> tuple[str, str]:
    zh = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    en = "".join(ch.upper() for ch in text if ch.isascii() and ch.isalnum())
    return zh, en


def score_ocr_extended(
    pred_text: str,
    gt_text: str,
    gt_photo_norm: str | None = None,
) -> dict[str, Any]:
    """Compute substring OCR%, manual-phrase CER (S/D/I), GT-photo OCR CER, Zh/En recall, and phrase hits."""
    raw_phrases = [p for p in gt_text.split("|") if _norm_ocr_alnum(p)]
    phrases = [_norm_ocr_alnum(p) for p in raw_phrases]
    ref = "".join(phrases)
    pnorm = _norm_ocr_alnum(pred_text)

    legacy_pct = float(score_ocr_text(pred_text, gt_text) * 100.0) if gt_text else 0.0
    ids_manual = _levenshtein_ids(ref, pnorm) if ref else {"ed": 0, "sub": 0, "dele": 0, "ins": 0, "ref_len": 0, "pred_len": len(pnorm)}
    full_cer_pct = float(100.0 * ids_manual["ed"] / max(1, len(ref))) if ref else 0.0

    # Per-phrase semi-global substring accuracy & exact matches
    per_phrase: dict[str, float] = {}
    exact_phrases = 0
    for raw_p, np_p in zip(raw_phrases, phrases):
        ed_p = min(len(np_p), _semi_global_ed(np_p, pnorm))
        acc_p = max(0.0, 100.0 * (1.0 - ed_p / max(1, len(np_p))))
        per_phrase[raw_p] = round(acc_p, 2)
        if ed_p == 0:
            exact_phrases += 1

    # Chinese-only & English/digit-only semi-global recall against the manual phrases
    pred_zh, pred_en = _split_zh_en(pnorm)
    zh_tot = zh_ed = en_tot = en_ed = 0
    for np_p in phrases:
        p_zh, p_en = _split_zh_en(np_p)
        if p_zh:
            zh_tot += len(p_zh)
            zh_ed += min(len(p_zh), _semi_global_ed(p_zh, pred_zh))
        if p_en:
            en_tot += len(p_en)
            en_ed += min(len(p_en), _semi_global_ed(p_en, pred_en))
    zh_recall_pct = float(100.0 * max(0.0, 1.0 - zh_ed / zh_tot)) if zh_tot else None
    en_num_recall_pct = float(100.0 * max(0.0, 1.0 - en_ed / en_tot)) if en_tot else None

    # CER & Chinese overlap against same-engine GT-photo OCR
    cer_vs_gt = gt_sub = gt_dele = gt_ins = gt_ref_len = zh_gt_recall_pct = None
    if gt_photo_norm:
        gids = _levenshtein_ids(gt_photo_norm, pnorm)
        cer_vs_gt = float(100.0 * gids["ed"] / max(1, len(gt_photo_norm)))
        gt_sub, gt_dele, gt_ins, gt_ref_len = gids["sub"], gids["dele"], gids["ins"], gids["ref_len"]
        g_zh, _ = _split_zh_en(gt_photo_norm)
        if g_zh:
            # Bag/multiset overlap recall (order-insensitive, resilient to reading-order flips)
            from collections import Counter
            cg = Counter(g_zh)
            cp = Counter(pred_zh)
            hit = sum(min(cg[k], cp[k]) for k in cg)
            zh_gt_recall_pct = float(100.0 * hit / max(1, len(g_zh)))

    return {
        "legacy_ocr_pct": legacy_pct,
        "full_cer_pct": full_cer_pct,
        "sub": ids_manual["sub"],
        "dele": ids_manual["dele"],
        "ins": ids_manual["ins"],
        "ref_len": ids_manual["ref_len"],
        "pred_len": ids_manual["pred_len"],
        "extra_chars": max(0, len(pnorm) - len(ref)),
        "cer_vs_gt_photo": cer_vs_gt,
        "gt_sub": gt_sub,
        "gt_dele": gt_dele,
        "gt_ins": gt_ins,
        "gt_ref_len": gt_ref_len,
        "zh_char_recall_pct": zh_recall_pct,
        "en_num_recall_pct": en_num_recall_pct,
        "zh_gt_overlap_pct": zh_gt_recall_pct,
        "pred_zh_chars": len(pred_zh),
        "pred_en_num_chars": len(pred_en),
        "pred_total_chars": len(pnorm),
        "exact_phrases_matched": exact_phrases,
        "total_target_phrases": len(phrases),
        "per_phrase_accuracy": per_phrase,
    }


def _average_ranks(vals: list[float]) -> np.ndarray:
    n = len(vals)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Compute tie-aware Spearman rank correlation without scipy."""
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-12:
        return None
    return float(np.sum(rx * ry) / denom)


def load_cjk_font(size: int) -> ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def parse_cfg_text(txt: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "data_dir", "test_every", "max_steps", "texture_resolution", "max_tex_res",
        "upscale_stop_iter", "upscale_start_iter", "upscale_every", "upscale_grad2d",
        "upscale_abs_grad", "model_type", "init_type", "init_num_pts",
        "textured_rgb", "textured_alpha",
    ):
        m = re.search(rf"^{key}:\s*(.+?)\s*$", txt, re.M)
        if m:
            out[key] = m.group(1)
    for key in ("cap_max", "refine_start_iter", "prune_opa", "reset_every", "min_aspect_ratio"):
        m = re.search(rf"^\s*{key}:\s*(.+?)\s*$", txt, re.M)
        if m:
            out[f"strategy.{key}"] = m.group(1)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> list[str]:
    out: list[str] = []
    for para in text.splitlines():
        if not para:
            out.append("")
            continue
        cur = ""
        for ch in para:
            cand = cur + ch
            bbox = draw.textbbox((0, 0), cand, font=font)
            if bbox[2] - bbox[0] <= max_w or not cur:
                cur = cand
            else:
                out.append(cur)
                cur = ch
        if cur:
            out.append(cur)
    return out


def make_metric_card_image(
    size: tuple[int, int],
    title: str,
    subtitle: str,
    lines: list[str],
    accent: tuple[int, int, int] = (72, 160, 255),
) -> Image.Image:
    w, h = size
    im = Image.new("RGB", (w, h), (30, 34, 42))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, w - 1, h - 1], outline=accent, width=3)
    draw.rectangle([0, 0, w - 1, 8], fill=accent)
    f_t = load_cjk_font(max(18, min(28, w // 22)))
    f_s = load_cjk_font(max(13, min(18, w // 32)))
    f_b = load_cjk_font(max(13, min(18, w // 34)))
    pad = max(14, w // 30)
    y = 24
    for ln in _wrap_text(draw, title, f_t, w - 2 * pad):
        draw.text((pad, y), ln, fill=(242, 246, 252), font=f_t)
        y += int(f_t.size * 1.35)
    y += 4
    for ln in _wrap_text(draw, subtitle, f_s, w - 2 * pad):
        draw.text((pad, y), ln, fill=(255, 200, 110), font=f_s)
        y += int(f_s.size * 1.4)
    y += 10
    draw.line([(pad, y), (w - pad, y)], fill=(70, 80, 96), width=1)
    y += 14
    for raw in lines:
        for ln in _wrap_text(draw, raw, f_b, w - 2 * pad):
            if y + f_b.size + 8 > h:
                break
            draw.text((pad, y), ln, fill=(214, 224, 238), font=f_b)
            y += int(f_b.size * 1.5)
    return im


def build_labeled_roi_grid(
    *,
    out_png: Path,
    title: str,
    subtitle: str,
    row_labels: list[str],
    columns: list[dict[str, Any]],
    roi: list[int],
    col_width: int = 520,
) -> Path:
    """Build a crisp CJK-labeled grid where each column has either real RGB ROI images or a status/metric card."""
    rx0, ry0, rx1, ry1 = [int(v) for v in roi]
    rw, rh = rx1 - rx0, ry1 - ry0
    scale = col_width / max(1, rw)
    cw = col_width
    ch = int(round(rh * scale))

    n_rows = len(row_labels)
    n_cols = len(columns)
    pad = 12
    title_h = 68
    col_hdr_h = 54
    sub_h = 30
    row_lbl_w = 56
    W = row_lbl_w + n_cols * cw + (n_cols + 1) * pad
    H = title_h + col_hdr_h + n_rows * (ch + sub_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)

    f_title = load_cjk_font(24)
    f_subt = load_cjk_font(14)
    f_ch = load_cjk_font(16)
    f_cs = load_cjk_font(12)
    f_cap = load_cjk_font(12)
    f_row = load_cjk_font(18)

    draw.text((pad + 4, 12), title, fill=(245, 247, 250), font=f_title)
    draw.text((pad + 4, 44), subtitle, fill=(175, 188, 208), font=f_subt)

    for c, col in enumerate(columns):
        x = row_lbl_w + pad + c * (cw + pad)
        accent = col.get("accent", (90, 145, 230))
        draw.rectangle([x, title_h, x + cw, title_h + col_hdr_h - 4], fill=(32, 36, 44), outline=accent, width=2)
        draw.text((x + 8, title_h + 6), col["header"], fill=(244, 246, 250), font=f_ch)
        if col.get("subheader"):
            draw.text((x + 8, title_h + 29), col["subheader"], fill=(195, 208, 226), font=f_cs)

    for r, rlbl in enumerate(row_labels):
        y0 = title_h + col_hdr_h + r * (ch + sub_h + pad)
        draw.text((12, y0 + sub_h + ch // 2 - 12), rlbl, fill=(220, 228, 240), font=f_row)
        for c, col in enumerate(columns):
            x = row_lbl_w + pad + c * (cw + pad)
            cap = col["captions"][r] if r < len(col.get("captions", [])) else ""
            draw.text((x + 4, y0 + 6), cap, fill=(208, 218, 234), font=f_cap)
            imgs = col.get("images")
            if imgs is not None and imgs[r] is not None:
                arr = imgs[r]
                if arr.shape[1] >= rx1 and arr.shape[0] >= ry1:
                    crop = Image.fromarray(arr[ry0:ry1, rx0:rx1])
                else:
                    crop = Image.fromarray(arr)
                if crop.size != (cw, ch):
                    crop = crop.resize((cw, ch), Image.Resampling.LANCZOS)
                canvas.paste(crop, (x, y0 + sub_h))
            else:
                card_lines = col.get("card_lines", [])
                if r == 0:
                    card = make_metric_card_image(
                        (cw, ch),
                        col.get("card_title", col["header"]),
                        col.get("card_subtitle", "PNG 位于家用 Mac，本机无原图渲染"),
                        card_lines,
                        accent=col.get("accent", (245, 166, 35)),
                    )
                else:
                    card = make_metric_card_image(
                        (cw, ch),
                        col["header"],
                        f"视角 {rlbl} · 本机无 iRoom 渲染 PNG",
                        ["(同左: 模型与渲染图位于家用 MacBook)", "已保留 Mac Apple Vision 同口径实测指标"],
                        accent=col.get("accent", (245, 166, 35)),
                    )
                canvas.paste(card, (x, y0 + sub_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def build_detail_crop_sheet(
    *,
    out_png: Path,
    title: str,
    subtitle: str,
    regions: list[tuple[str, list[int]]],
    methods: list[tuple[str, np.ndarray]],
    zoom: int = 1,
) -> Path:
    """Build exact pixel-coordinate crop sheet with uniform nearest-neighbor zoom and zero enhancement."""
    pad = 10
    title_h = 66
    hdr_h = 40
    lbl_w = 186
    col_widths = [max(210, (b[2] - b[0]) * zoom) for _, b in regions]
    row_h = max((b[3] - b[1]) * zoom for _, b in regions)

    W = lbl_w + sum(col_widths) + (len(regions) + 1) * pad
    H = title_h + hdr_h + len(methods) * (row_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)

    f_t = load_cjk_font(24)
    f_st = load_cjk_font(14)
    f_h = load_cjk_font(14)
    f_r = load_cjk_font(15)

    draw.text((pad + 4, 12), title, fill=(245, 247, 250), font=f_t)
    draw.text((pad + 4, 42), subtitle, fill=(176, 188, 208), font=f_st)

    x_pos = []
    cx = lbl_w + pad
    for (rname, box), cw in zip(regions, col_widths):
        x_pos.append(cx)
        draw.text((cx + 2, title_h + 4), rname, fill=(240, 244, 250), font=f_h)
        draw.text((cx + 2, title_h + 22), f"[{box[0]},{box[1]},{box[2]},{box[3]}]", fill=(150, 166, 190), font=f_st)
        cx += cw + pad

    for r, (mname, full_arr) in enumerate(methods):
        y = title_h + hdr_h + r * (row_h + pad)
        draw.rectangle([pad, y, lbl_w - 2, y + row_h - 1], fill=(28, 32, 40), outline=(58, 66, 82), width=1)
        for i_ln, ln in enumerate(_wrap_text(draw, mname, f_r, lbl_w - 24)):
            draw.text((pad + 8, y + 10 + i_ln * 22), ln, fill=(238, 242, 248), font=f_r)
        for (_, box), x, cw in zip(regions, x_pos, col_widths):
            bx0, by0, bx1, by1 = box
            crop = Image.fromarray(full_arr[by0:by1, bx0:bx1])
            if zoom != 1:
                crop = crop.resize((crop.size[0] * zoom, crop.size[1] * zoom), Image.Resampling.NEAREST)
            oy = y + (row_h - crop.size[1]) // 2
            ox = x + (cw - crop.size[0]) // 2
            canvas.paste(crop, (ox, oy))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def build_interactive_html(
    *,
    out_html: Path,
    scene: str,
    roi: list[int],
    methods_payload: list[dict[str, Any]],
    mac_reference_note: list[dict[str, Any]],
    title: str = "S1_bookshelf 交互式归因对比",
) -> Path:
    """Write self-contained offline HTML viewer with split slider, synced zoom/pan, and OCR/metrics readout."""
    data_json = json.dumps(
        {
            "scene": scene,
            "roi": roi,
            "methods": methods_payload,
            "mac_reference": mac_reference_note,
        },
        ensure_ascii=False,
    ).replace("</", "<\\/")

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0f1217; --panel: #171c24; --border: #2a3342;
    --text: #e6ecf5; --muted: #9aa7bc; --accent: #4c9aff; --warn: #f5a623;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: "Microsoft YaHei", "PingFang SC", system-ui, sans-serif; background: var(--bg); color: var(--text); }}
  header {{ padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; }}
  header h1 {{ margin: 0 12px 0 0; font-size: 16px; font-weight: 600; }}
  label {{ font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 6px; }}
  select, button {{ background: #202735; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; cursor: pointer; }}
  button:hover {{ border-color: var(--accent); }}
  .layout {{ display: grid; grid-template-columns: 1fr 410px; height: calc(100vh - 58px); }}
  .stage-wrap {{ position: relative; overflow: hidden; background: #090b0f; user-select: none; touch-action: none; }}
  .viewport {{ position: absolute; inset: 0; cursor: grab; }}
  .viewport.dragging {{ cursor: grabbing; }}
  .canvas-layer {{ position: absolute; top: 0; left: 0; transform-origin: 0 0; will-change: transform; }}
  .canvas-layer img {{ display: block; image-rendering: pixelated; pointer-events: none; }}
  .right-clip {{ position: absolute; top: 0; left: 0; overflow: hidden; pointer-events: none; }}
  .divider {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #fff; box-shadow: 0 0 8px rgba(0,0,0,0.9); cursor: ew-resize; z-index: 10; }}
  .divider-knob {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%,-50%); width: 32px; height: 32px; border-radius: 50%; background: rgba(23,28,36,0.92); border: 2px solid #fff; color: #fff; display: flex; align-items: center; justify-content: center; font-size: 13px; }}
  .badge {{ position: absolute; top: 10px; z-index: 12; padding: 4px 10px; border-radius: 999px; background: rgba(15,18,23,0.82); border: 1px solid var(--border); font-size: 12px; pointer-events: none; }}
  .badge.left {{ left: 12px; }} .badge.right {{ right: 12px; }}
  .sidebar {{ background: var(--panel); border-left: 1px solid var(--border); overflow-y: auto; padding: 12px 14px; font-size: 12px; }}
  .card {{ background: #12161d; border: 1px solid var(--border); border-radius: 8px; padding: 10px; margin-bottom: 10px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 13px; color: #fff; }}
  .note {{ color: var(--warn); font-size: 11px; line-height: 1.5; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11px; }}
  th, td {{ padding: 4px 5px; border-bottom: 1px solid #222937; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; color: var(--muted); }}
  pre {{ white-space: pre-wrap; word-break: break-all; background: #0c0f14; border: 1px solid #222937; border-radius: 6px; padding: 7px; margin: 4px 0 0; font-size: 11px; line-height: 1.45; max-height: 150px; overflow-y: auto; color: #d6e2f2; }}
  @media (max-width: 1000px) {{ .layout {{ grid-template-columns: 1fr; grid-template-rows: 58vh auto; height: auto; }} }}
</style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <label>机位 <select id="selView"><option value="0">v0 (frame 138)</option><option value="1" selected>v1 (frame 139)</option><option value="2">v2 (frame 140)</option></select></label>
  <label>位姿 <select id="selPose"><option value="shared_aligned" selected>shared_aligned</option><option value="raw_arkit">raw_arkit</option></select></label>
  <label>区域 <select id="selRegion"><option value="roi" selected>文字 ROI {roi}</option><option value="full">全图 1920×1440</option></select></label>
  <label>左侧 <select id="selLeft"></select></label>
  <label>右侧 <select id="selRight"></select></label>
  <button id="btnFit" type="button">适应窗口</button>
  <button id="btn1x" type="button">1:1 像素</button>
  <button id="btn2x" type="button">2×</button>
  <button id="btn4x" type="button">4×</button>
  <span id="zoomInfo" style="font-size:12px;color:var(--muted)">100%</span>
</header>
<div class="layout">
  <div class="stage-wrap" id="stage">
    <div class="viewport" id="viewport">
      <div class="canvas-layer" id="layerL"><img id="imgL" alt="left"></div>
      <div class="right-clip" id="clipR"><div class="canvas-layer" id="layerR"><img id="imgR" alt="right"></div></div>
    </div>
    <div class="divider" id="divider" style="left:50%"><div class="divider-knob">⇄</div></div>
    <div class="badge left" id="badgeL"></div>
    <div class="badge right" id="badgeR"></div>
  </div>
  <aside class="sidebar">
    <div class="card">
      <h2>指标对比（当前机位 · Track B RapidOCR）</h2>
      <table id="metricTable"></table>
      <p class="note" style="margin:6px 0 0">提示：滚轮同步缩放，拖动画布同步平移，拖动白线调节左右分屏。Apple Vision 与 iRoom V2 PNG 仅存于家用 Mac，本页展示本机实测 PNG 与 Mac 历史参考摘要。</p>
    </div>
    <div class="card">
      <h2 id="ocrTitleL">左侧 OCR 原文</h2>
      <pre id="ocrTextL"></pre>
    </div>
    <div class="card">
      <h2 id="ocrTitleR">右侧 OCR 原文</h2>
      <pre id="ocrTextR"></pre>
    </div>
    <div class="card">
      <h2>Mac Apple Vision 参考（含 iRoom E / F / F_chroma）</h2>
      <table id="macTable"></table>
    </div>
  </aside>
</div>
<script>
const DATA = {data_json};
const state = {{ view: 1, pose: 'shared_aligned', region: 'roi', left: 0, right: 1, split: 0.5, scale: 1, tx: 0, ty: 0, imgW: 640, imgH: 544 }};
const el = id => document.getElementById(id);

function initSelectors() {{
  const sL = el('selLeft'), sR = el('selRight');
  DATA.methods.forEach((m, i) => {{
    sL.add(new Option(m.label, i));
    sR.add(new Option(m.label, i));
  }});
  state.left = 0;
  state.right = Math.min(DATA.methods.length - 1, DATA.methods.findIndex(m => m.code === 'T3') >= 0 ? DATA.methods.findIndex(m => m.code === 'T3') : 1);
  sL.value = String(state.left);
  sR.value = String(state.right);
  const macT = el('macTable');
  let mh = '<tr><th>方法</th><th>MiB</th><th>OCR%</th><th>CER/GT</th><th>来源</th></tr>';
  DATA.mac_reference.forEach(r => {{
    mh += `<tr><td>${{r.name}}</td><td>${{r.mib}}</td><td>${{r.ocr}}</td><td>${{r.cer_gt}}</td><td>${{r.scope}}</td></tr>`;
  }});
  macT.innerHTML = mh;
}}

function fmt(v, d=2, suf='') {{ return (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d) + suf; }}

function getViewEntry(m) {{
  if (m.code === 'GT') return m.poses['shared_aligned'][state.view];
  return (m.poses[state.pose] || m.poses['shared_aligned'])[state.view];
}}

function applyTransform() {{
  const tr = `translate(${{state.tx}}px, ${{state.ty}}px) scale(${{state.scale}})`;
  el('layerL').style.transform = tr;
  el('layerR').style.transform = tr;
  const sw = el('stage').clientWidth, sh = el('stage').clientHeight;
  const sx = Math.max(0, Math.min(sw, state.split * sw));
  el('divider').style.left = sx + 'px';
  el('clipR').style.left = sx + 'px';
  el('clipR').style.width = (sw - sx) + 'px';
  el('clipR').style.height = sh + 'px';
  el('layerR').style.transform = `translate(${{state.tx - sx}}px, ${{state.ty}}px) scale(${{state.scale}})`;
  el('zoomInfo').textContent = Math.round(state.scale * 100) + '%';
}}

function fitView() {{
  const sw = el('stage').clientWidth, sh = el('stage').clientHeight;
  state.scale = Math.min((sw - 20) / state.imgW, (sh - 20) / state.imgH);
  state.tx = (sw - state.imgW * state.scale) / 2;
  state.ty = (sh - state.imgH * state.scale) / 2;
  applyTransform();
}}

function setZoomCentered(z) {{
  const sw = el('stage').clientWidth, sh = el('stage').clientHeight;
  const cx = sw / 2, cy = sh / 2;
  const ix = (cx - state.tx) / state.scale, iy = (cy - state.ty) / state.scale;
  state.scale = Math.max(0.15, Math.min(12, z));
  state.tx = cx - ix * state.scale;
  state.ty = cy - iy * state.scale;
  applyTransform();
}}

function refresh(doFit=false) {{
  const mL = DATA.methods[state.left], mR = DATA.methods[state.right];
  const vL = getViewEntry(mL), vR = getViewEntry(mR);
  const srcL = state.region === 'roi' ? vL.roi_img : vL.full_img;
  const srcR = state.region === 'roi' ? vR.roi_img : vR.full_img;
  state.imgW = state.region === 'roi' ? (DATA.roi[2] - DATA.roi[0]) : 1920;
  state.imgH = state.region === 'roi' ? (DATA.roi[3] - DATA.roi[1]) : 1440;
  el('imgL').src = srcL; el('imgR').src = srcR;
  el('badgeL').textContent = '左: ' + mL.label;
  el('badgeR').textContent = '右: ' + mR.label;
  el('ocrTitleL').textContent = `左 · ${{mL.label}}（${{vL.ocr_chars}} 字）`;
  el('ocrTitleR').textContent = `右 · ${{mR.label}}（${{vR.ocr_chars}} 字）`;
  el('ocrTextL').textContent = vL.ocr_text || '(未检出文字)';
  el('ocrTextR').textContent = vR.ocr_text || '(未检出文字)';
  const rows = [
    ['模型 MiB', fmt(mL.mib, 2), fmt(mR.mib, 2)],
    ['OCR 子串% ↑', fmt(vL.legacy_ocr_pct, 1, '%'), fmt(vR.legacy_ocr_pct, 1, '%')],
    ['CER vs 人工 ↓', fmt(vL.full_cer_pct, 1, '%'), fmt(vR.full_cer_pct, 1, '%')],
    ['CER vs GT图 ↓', fmt(vL.cer_vs_gt_photo, 1, '%'), fmt(vR.cer_vs_gt_photo, 1, '%')],
    ['中文召回% ↑', fmt(vL.zh_char_recall_pct, 1, '%'), fmt(vR.zh_char_recall_pct, 1, '%')],
    ['英数召回% ↑', fmt(vL.en_num_recall_pct, 1, '%'), fmt(vR.en_num_recall_pct, 1, '%')],
    ['完整短语命中', `${{vL.exact_phrases_matched}}/${{vL.total_target_phrases}}`, `${{vR.exact_phrases_matched}}/${{vR.total_target_phrases}}`],
    ['全图 PSNR ↑', fmt(vL.full_psnr, 2), fmt(vR.full_psnr, 2)],
    ['全图 SSIM ↑', fmt(vL.full_ssim, 4), fmt(vR.full_ssim, 4)],
    ['ROI PSNR ↑', fmt(vL.roi_psnr, 2), fmt(vR.roi_psnr, 2)],
    ['ROI SSIM ↑', fmt(vL.roi_ssim, 4), fmt(vR.roi_ssim, 4)],
    ['边宽 px ↓', fmt(vL.edge_w, 2), fmt(vR.edge_w, 2)],
    ['锐度比 ↑', fmt(vL.sharp, 3), fmt(vR.sharp, 3)],
    ['对比度比', fmt(vL.contrast, 3), fmt(vR.contrast, 3)],
    ['FFT 中/高', `${{fmt(vL.fft_mid,3)}}/${{fmt(vL.fft_high,3)}}`, `${{fmt(vR.fft_mid,3)}}/${{fmt(vR.fft_high,3)}}`],
  ];
  let htmlT = '<tr><th>指标</th><th>左</th><th>右</th></tr>';
  rows.forEach(r => htmlT += `<tr><td>${{r[0]}}</td><td>${{r[1]}}</td><td>${{r[2]}}</td></tr>`);
  el('metricTable').innerHTML = htmlT;
  if (doFit) fitView(); else applyTransform();
}}

el('selView').onchange = e => {{ state.view = Number(e.target.value); refresh(false); }};
el('selPose').onchange = e => {{ state.pose = e.target.value; refresh(false); }};
el('selRegion').onchange = e => {{ state.region = e.target.value; refresh(true); }};
el('selLeft').onchange = e => {{ state.left = Number(e.target.value); refresh(false); }};
el('selRight').onchange = e => {{ state.right = Number(e.target.value); refresh(false); }};
el('btnFit').onclick = fitView;
el('btn1x').onclick = () => setZoomCentered(1);
el('btn2x').onclick = () => setZoomCentered(2);
el('btn4x').onclick = () => setZoomCentered(4);

let dragging = false, dragSplit = false, lastX = 0, lastY = 0;
el('divider').addEventListener('pointerdown', e => {{ dragSplit = true; e.stopPropagation(); el('divider').setPointerCapture(e.pointerId); }});
el('viewport').addEventListener('pointerdown', e => {{ dragging = true; lastX = e.clientX; lastY = e.clientY; el('viewport').classList.add('dragging'); el('viewport').setPointerCapture(e.pointerId); }});
window.addEventListener('pointermove', e => {{
  if (dragSplit) {{
    const rect = el('stage').getBoundingClientRect();
    state.split = Math.max(0.02, Math.min(0.98, (e.clientX - rect.left) / rect.width));
    applyTransform();
  }} else if (dragging) {{
    state.tx += e.clientX - lastX; state.ty += e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    applyTransform();
  }}
}});
window.addEventListener('pointerup', () => {{ dragging = false; dragSplit = false; el('viewport').classList.remove('dragging'); }});
el('stage').addEventListener('wheel', e => {{
  e.preventDefault();
  const rect = el('stage').getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  const ix = (mx - state.tx) / state.scale, iy = (my - state.ty) / state.scale;
  const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
  state.scale = Math.max(0.15, Math.min(12, state.scale * factor));
  state.tx = mx - ix * state.scale; state.ty = my - iy * state.scale;
  applyTransform();
}}, {{ passive: false }});
window.addEventListener('resize', applyTransform);

initSelectors();
refresh(true);
</script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    return out_html


def _run_rapidocr_batch(
    img_paths: list[str],
    ocr_engine: Any = None,
    ocr_python: Path | None = None,
) -> tuple[dict[str, Any], str]:
    """Run RapidOCR deterministically on raw cropped RGB images with zero preprocessing."""
    if ocr_python is not None:
        worker = (
            "import importlib.metadata, json, sys\n"
            "from rapidocr_onnxruntime import RapidOCR\n"
            "paths = json.loads(sys.stdin.read())\n"
            "eng = RapidOCR()\n"
            "out = {}\n"
            "for p in paths:\n"
            "    res, _ = eng(p)\n"
            "    lines = []\n"
            "    if res:\n"
            "        for item in res:\n"
            "            box, text, score = item[0], item[1], float(item[2])\n"
            "            lines.append({'text': str(text), 'confidence': round(score, 4), 'box': [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in box]})\n"
            "    lines.sort(key=lambda ln: (sum(pt[1] for pt in ln['box']) / max(1, len(ln['box'])), ln['box'][0][0]))\n"
            "    out[p] = {'lines': lines, 'text': ' '.join(ln['text'] for ln in lines)}\n"
            "ver = importlib.metadata.version('rapidocr-onnxruntime')\n"
            "sys.stdout.write(json.dumps({'version': ver, 'results': out}, ensure_ascii=False))\n"
        )
        proc = subprocess.run(
            [str(ocr_python), "-c", worker],
            input=json.dumps(img_paths, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        payload = json.loads(proc.stdout)
        return payload["results"], str(payload["version"])

    import rapidocr_onnxruntime as rmod
    from rapidocr_onnxruntime import RapidOCR

    engine = ocr_engine or RapidOCR()
    ver = getattr(rmod, "__version__", "unknown")
    out: dict[str, Any] = {}
    for p in img_paths:
        res, _ = engine(p)
        lines = []
        if res:
            for item in res:
                box, text, score = item[0], item[1], float(item[2])
                lines.append({
                    "text": str(text),
                    "confidence": round(score, 4),
                    "box": [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in box],
                })
        # Sort top-to-bottom by box center y for stable concatenation
        lines.sort(key=lambda ln: (sum(pt[1] for pt in ln["box"]) / max(1, len(ln["box"])), ln["box"][0][0]))
        out[p] = {
            "lines": lines,
            "text": " ".join(ln["text"] for ln in lines),
        }
    return out, str(ver)


def _median_of(rows: list[dict[str, Any]], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
    return float(median(vals)) if vals else None


def make_scaling_plots(
    *,
    out_png: Path,
    methods: dict[str, dict[str, Any]],
    mac_rows: list[dict[str, Any]],
) -> Path:
    """Create Fig 8: steps/resolution trade-offs, MiB vs OCR Pareto, and traditional metric decoupling."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    # Configure Chinese font in matplotlib
    for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf", "/System/Library/Fonts/PingFang.ttc"):
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            plt.rcParams["font.family"] = prop.get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=160)
    fig.patch.set_facecolor("#ffffff")

    # Panel (a): Steps & Resolution effects on RapidOCR CER vs GT-photo & PSNR
    ax = axes[0, 0]
    labels = ["TG 半\n1.5k*", "T1\nTG 半 7k", "T2\nTG 4K 1.5k", "T3\nTG 4K 7k",
              "A²TG 半\n1.5k*", "A1\nA²TG 半 7k", "A2\nA²TG 4K 1.5k", "A3\nA²TG 4K 7k"]
    codes = ["H_tg7_half_1500", "T1", "T2", "T3", "H_a2h_half_1500", "A1", "A2", "A3"]
    cers_a = [methods[c]["shared_aligned"]["median"]["cer_vs_gt_photo"] for c in codes]
    psnrs = [methods[c]["shared_aligned"]["median"]["full_psnr"] for c in codes]
    x = np.arange(len(codes))
    colors = ["#7eb6ff", "#1e6bd6", "#5fa8d3", "#0b4f9c", "#f4a261", "#e76f51", "#e9c46a", "#b54020"]
    bars = ax.bar(x, cers_a, color=colors, width=0.66, alpha=0.92, edgecolor="#222")
    ax.set_ylabel("RapidOCR CER vs GT图 (%) ↓ (越低越好)", color="#1a1a1a", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(78, 99.5)
    ax.grid(axis="y", alpha=0.25)
    for b, v in zip(bars, cers_a):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2 = ax.twinx()
    ax2.plot(x, psnrs, "ko--", markersize=5, linewidth=1.4, label="全图 PSNR (dB)")
    ax2.set_ylabel("全图 PSNR (dB)", color="#111", fontsize=10)
    ax2.set_ylim(20.2, 22.3)
    ax2.legend(loc="upper right", fontsize=8.5)
    ax.set_title("(a) 步数与静帧分辨率对 RapidOCR CER 与 PSNR 的影响（*历史 84/84）", fontsize=10.5, fontweight="bold")

    # Panel (b): Model MiB vs OCR% (Mac Apple Vision track vs iRoom E/F/F_chroma)
    ax = axes[0, 1]
    mac_offsets = {
        "iroom_E_3s": (8, -14), "iroom_E_s42": (8, 4),
        "iroom_F_3s": (8, -14), "iroom_F_s42": (8, -3), "iroom_F_chroma": (8, 7),
        "T1": (-18, 8), "T2": (8, -4), "T3": (8, 5), "A2": (-28, 7),
        "H_tg7": (8, -13), "H_a2h": (8, -5), "H_tg5": (-26, -15), "H_a2c": (8, 6), "H_str": (-44, 9),
    }
    plotted_mac = set()
    for r in mac_rows:
        if r.get("ocr_num") is None or r.get("mib_num") is None:
            continue
        if r["code"] in ("iroom_E_3s", "iroom_F_3s"):
            continue  # Keep panel (b) strictly seed-42 for single-run parity
        is_iroom = r["group"] == "iRoom"
        ax.scatter(
            r["mib_num"], r["ocr_num"],
            s=145 if is_iroom else 85,
            marker="*" if is_iroom else "o",
            color="#d62728" if is_iroom else ("#1f77b4" if r["group"] == "TG" else ("#ff7f0e" if r["group"] == "A2TG" else "#7f7f7f")),
            edgecolors="#222", linewidths=0.7, zorder=4,
        )
        dx, dy = mac_offsets.get(r["code"], (6, 4))
        ax.annotate(r["short"], (r["mib_num"], r["ocr_num"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8)
    ax.set_xlabel("模型存储体积 (MiB)", fontsize=10)
    ax.set_ylabel("Apple Vision OCR 子串% ↑ (Mac 同口径)", fontsize=10)
    ax.set_xlim(18, 128)
    ax.set_ylim(18, 90)
    ax.grid(alpha=0.25)
    ax.set_title("(b) Mac Apple Vision (seed 42)：体积 vs OCR（A1/A3 待补测）", fontsize=10.5, fontweight="bold")

    # Panel (c): RapidOCR CER vs GT-photo OCR across all available Windows methods
    ax = axes[1, 0]
    plot_codes = ["H_2dgs", "H_a2_1x1", "H_tg5_half_1500", "H_a2c_half_1500", "H_tg7_half_1500", "H_a2h_half_1500", "T1", "T2", "T3", "A1", "A2", "A3", "H_str_s1"]
    mibs_w = [methods[c]["mib"] for c in plot_codes]
    cers_w = [methods[c]["shared_aligned"]["median"]["cer_vs_gt_photo"] for c in plot_codes]
    cols_w = []
    for c in plot_codes:
        if c.startswith("T"):
            cols_w.append("#1e6bd6")
        elif c.startswith("A"):
            cols_w.append("#d95f02")
        elif "str" in c:
            cols_w.append("#7f7f7f")
        else:
            cols_w.append("#4aa3a2")
    ax.scatter(mibs_w, cers_w, s=90, c=cols_w, edgecolors="#222", linewidths=0.7, zorder=4)
    offsets_c = {
        "T1": (6, -4), "T2": (6, 4), "T3": (6, -5),
        "A1": (6, 4), "A2": (-26, 7), "A3": (-26, -12),
        "H_tg7_half_1500": (6, 5), "H_a2h_half_1500": (6, -4),
        "H_tg5_half_1500": (6, -11), "H_a2c_half_1500": (6, 5),
        "H_str_s1": (-46, 8), "H_2dgs": (6, -4), "H_a2_1x1": (6, -10),
    }
    for c, mib, cer in zip(plot_codes, mibs_w, cers_w):
        dx, dy = offsets_c.get(c, (4, 4))
        ax.annotate(c.replace("H_", "").replace("_half_1500", ""), (mib, cer), xytext=(dx, dy), textcoords="offset points", fontsize=7.6)
    ax.set_xlabel("模型存储体积 (MiB)", fontsize=10)
    ax.set_ylabel("RapidOCR CER vs GT图 OCR (%) ↓", fontsize=10)
    ax.set_xlim(5, 128)
    ax.set_ylim(85.0, 96.5)
    ax.grid(alpha=0.25)
    ax.set_title("(c) Windows RapidOCR：竞品体积 vs CER（越低越好）", fontsize=10.5, fontweight="bold")

    # Panel (d): Traditional metrics vs RapidOCR CER vs GT-photo OCR (clean separation!)
    ax = axes[1, 1]
    sc_codes = ["H_2dgs", "H_a2_1x1", "H_tg5_half_1500", "H_a2c_half_1500", "H_tg7_half_1500", "H_a2h_half_1500", "T1", "T2", "T3", "A1", "A2", "A3", "H_str_s1"]
    ssims = [methods[c]["shared_aligned"]["median"]["full_ssim"] for c in sc_codes]
    ews = [methods[c]["shared_aligned"]["median"]["edge_w"] for c in sc_codes]
    cers_s = [methods[c]["shared_aligned"]["median"]["cer_vs_gt_photo"] for c in sc_codes]
    ax.scatter(ssims, cers_s, s=[max(45, (5.5 - e) * 48) for e in ews], c=cols_w, edgecolors="#222", alpha=0.88, zorder=4)
    offsets_d = {
        "H_str_s1": (6, -4), "H_2dgs": (6, -4), "H_a2_1x1": (-30, 8),
        "A2": (-20, 8), "H_tg5_half_1500": (-24, -13), "H_a2c_half_1500": (6, 6),
        "H_a2h_half_1500": (6, 4), "T2": (6, -12), "H_tg7_half_1500": (6, 4),
        "A3": (-24, 7), "A1": (6, 5), "T3": (-24, -13), "T1": (-16, -14),
    }
    for c, s_val, y_val in zip(sc_codes, ssims, cers_s):
        dx, dy = offsets_d.get(c, (5, 4))
        ax.annotate(c.replace("H_", "").replace("_half_1500", ""), (s_val, y_val), xytext=(dx, dy), textcoords="offset points", fontsize=7.5)
    rho_ssim = spearman_rho(ssims, cers_s)
    rho_ew = spearman_rho(ews, cers_s)
    ax.set_xlabel("全图 SSIM（点越大表示 10%–90% 边宽越窄）", fontsize=10)
    ax.set_ylabel("RapidOCR CER vs GT图 (%) ↓", fontsize=10)
    ax.set_xlim(0.60, 0.76)
    ax.set_ylim(85.0, 96.5)
    ax.grid(alpha=0.25)
    ax.set_title(
        f"(d) 竞品内部 SSIM vs CER（N={len(sc_codes)}, ρ_SSIM={rho_ssim:+.2f}, ρ_EW={rho_ew:+.2f}；跨族对比见正文）",
        fontsize=10.2, fontweight="bold",
    )

    fig.suptitle("S1_bookshelf 归因分析：步数、分辨率、模型体积与指标脱钩", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
    return out_png


def run_s1_attribution(
    *,
    repo_root: Path,
    out_dir: Path,
    skip_extract: bool = False,
    ocr_python: Path | None = None,
) -> dict[str, Any]:
    comp = repo_root / "artifacts/studio/private_runs/competitors_5080"
    ctrl = comp / "controls_8a8ee17"
    eval_dir = comp / "S1/S1_bookshelf/eval_heldout"
    unpack_dir = out_dir / "unpacked"
    out_dir.mkdir(parents=True, exist_ok=True)
    unpack_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify ZIPs & unpack cleanly into isolated folders (exclude 4of6!)
    zip_specs = [
        ("vram8g_7k",   ctrl / "S1_vram8g_7k_renders.zip",   ctrl / "SHA256SUMS_7k.txt"),
        ("full4k_1500", ctrl / "S1_full4k_1500_renders.zip", ctrl / "SHA256SUMS_4k_1500.txt"),
        ("full4k_7k",   ctrl / "S1_full4k_7k_renders.zip",   ctrl / "SHA256SUMS_4k_7k.txt"),
    ]
    zip_audit = []
    for tag, zp, sp in zip_specs:
        expected = sp.read_text(encoding="utf-8").strip().split()[0].lower()
        actual = sha256_file(zp)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {zp.name}: {actual} != {expected}")
        dest = unpack_dir / tag
        if not skip_extract or not dest.exists():
            dest.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp) as zf:
                zf.extractall(dest)
        zip_audit.append({"tag": tag, "zip": zp.name, "sha256": actual, "size_bytes": zp.stat().st_size, "ok": True})

    eval_meta = json.loads((eval_dir / "eval_poses.json").read_text(encoding="utf-8"))
    roi = [int(v) for v in eval_meta["roi"]]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(eval_meta["gt_text"])
    gt_imgs = [np.asarray(Image.open(eval_dir / "gt_views" / v["image"]).convert("RGB")) for v in eval_meta["views"]]
    step1_ref = json.loads((eval_dir / "our_reference/step1_metrics.json").read_text(encoding="utf-8"))

    # 2. Method registry (6 formal controls + 5 historical + 2 extra geometry baselines)
    method_specs = [
        {"code": "T1", "name": "TG 7×7 半分辨率 7k+7k", "short": "T1 TG-半-7k", "group": "TG", "tier": "main_control",
         "res": "2016×1512", "steps": "7k+7k", "split": "83/84", "dir": unpack_dir / "vram8g_7k/tg_high_7000"},
        {"code": "T2", "name": "TG 7×7 原生4K 1.5k+1.5k", "short": "T2 TG-4K-1.5k", "group": "TG", "tier": "main_control",
         "res": "4032×3024", "steps": "1.5k+1.5k", "split": "83/84", "dir": unpack_dir / "full4k_1500/tg_high_1500"},
        {"code": "T3", "name": "TG 7×7 原生4K 7k+7k", "short": "T3 TG-4K-7k", "group": "TG", "tier": "main_control",
         "res": "4032×3024", "steps": "7k+7k", "split": "83/84", "dir": unpack_dir / "full4k_7k/tg_high_7000"},
        {"code": "A1", "name": "A²TG high 半分辨率 7k+7k", "short": "A1 A²TG-半-7k", "group": "A2TG", "tier": "main_control",
         "res": "2016×1512", "steps": "7k+7k", "split": "83/84", "dir": unpack_dir / "vram8g_7k/a2tg_high_7000"},
        {"code": "A2", "name": "A²TG high 原生4K 1.5k+1.5k", "short": "A2 A²TG-4K-1.5k", "group": "A2TG", "tier": "main_control",
         "res": "4032×3024", "steps": "1.5k+1.5k", "split": "83/84", "dir": unpack_dir / "full4k_1500/a2tg_high_1500"},
        {"code": "A3", "name": "A²TG high 原生4K 7k+7k", "short": "A3 A²TG-4K-7k", "group": "A2TG", "tier": "main_control",
         "res": "4032×3024", "steps": "7k+7k", "split": "83/84", "dir": unpack_dir / "full4k_7k/a2tg_high_7000"},
        # Historical short baselines (84/84 manual override; A²TG slender aspect=4.0)
        {"code": "H_tg7_half_1500", "name": "TG 7×7 半分辨率 1.5k+1.5k (历史)", "short": "TG7-半-1.5k*", "group": "TG_hist", "tier": "historical",
         "res": "2016×1512", "steps": "1.5k+1.5k", "split": "84/84*", "dir": comp / "TG_A_1500/high"},
        {"code": "H_a2h_half_1500", "name": "A²TG high 半分辨率 1.5k+1.5k (历史)", "short": "A²TG-h-半-1.5k*", "group": "A2TG_hist", "tier": "historical",
         "res": "2016×1512", "steps": "1.5k+1.5k", "split": "84/84*", "dir": comp / "A2_A_high"},
        {"code": "H_tg5_half_1500", "name": "TG 5×5 半分辨率 1.5k+1.5k (历史)", "short": "TG5-半-1.5k*", "group": "TG_hist", "tier": "historical",
         "res": "2016×1512", "steps": "1.5k+1.5k", "split": "84/84*", "dir": comp / "TG_A_1500/model"},
        {"code": "H_a2c_half_1500", "name": "A²TG compact 半分辨率 1.5k+1.5k (历史)", "short": "A²TG-c-半-1.5k*", "group": "A2TG_hist", "tier": "historical",
         "res": "2016×1512", "steps": "1.5k+1.5k", "split": "84/84*", "dir": comp / "A2_A_compact"},
        {"code": "H_str_s1", "name": "STRinGS S1 1k+2k (历史)", "short": "STRinGS-3k*", "group": "STRinGS_hist", "tier": "historical",
         "res": "2016×1512", "steps": "1k+2k", "split": "84/84*", "dir": comp / "STR_S1"},
        {"code": "H_2dgs", "name": "2DGS 预训练 1.5k (参考)", "short": "2DGS-1.5k*", "group": "Geom_hist", "tier": "historical_extra",
         "res": "2016×1512", "steps": "1.5k", "split": "84/84*", "dir": comp / "TG_A_1500/pre"},
        {"code": "H_a2_1x1", "name": "A²TG 1×1 半分辨率 1.5k+1.5k (参考)", "short": "A²TG-1×1*", "group": "Geom_hist", "tier": "historical_extra",
         "res": "2016×1512", "steps": "1.5k+1.5k", "split": "84/84*", "dir": comp / "A2_A_1500/model"},
    ]

    # 3. Verify PNG integrity, parity (<1e-12 PSNR/SSIM), and stage ROI PNGs for RapidOCR + HTML assets
    roi_stage = out_dir / "roi_crops"
    html_assets = out_dir / "html_assets"
    roi_stage.mkdir(parents=True, exist_ok=True)
    html_assets.mkdir(parents=True, exist_ok=True)

    ocr_paths: list[str] = []
    ocr_key_map: dict[str, tuple[str, str, int]] = {}

    gt_roi_paths = []
    for i, garr in enumerate(gt_imgs):
        rp = roi_stage / f"GT_v{i}.png"
        Image.fromarray(garr[ry0:ry1, rx0:rx1]).save(rp)
        Image.fromarray(garr[ry0:ry1, rx0:rx1]).save(html_assets / f"GT_roi_{i}.png")
        Image.fromarray(garr).save(html_assets / f"GT_full_{i}.png")
        gt_roi_paths.append(str(rp))
        ocr_paths.append(str(rp))
        ocr_key_map[str(rp)] = ("GT", "shared_aligned", i)

    loaded_imgs: dict[str, dict[str, list[np.ndarray]]] = {"GT": {"shared_aligned": gt_imgs}}
    parity_diffs: dict[str, float] = {k: 0.0 for k in ("full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "contrast", "fft_mid", "fft_high")}
    integrity_rows = []
    formal_png_count = 0

    for spec in method_specs:
        code = spec["code"]
        rdir = spec["dir"]
        sc = json.loads((rdir / "scores.json").read_text(encoding="utf-8"))
        st = json.loads((rdir / "stats.json").read_text(encoding="utf-8")) if (rdir / "stats.json").is_file() else {}
        cfg_txt = (rdir / "cfg.yml").read_text(encoding="utf-8") if (rdir / "cfg.yml").is_file() else ""
        cfg_parsed = parse_cfg_text(cfg_txt) if cfg_txt else {}
        spec["stats"] = st
        spec["cfg"] = cfg_parsed

        if spec["tier"] == "main_control":
            for req_fn in ("scores.json", "stats.json", "cfg.yml", "train.log", "render_eval.log"):
                rp = rdir / req_fn
                if not rp.is_file() or rp.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing/empty required file: {rp}")

        loaded_imgs[code] = {}
        row_diff = {k: 0.0 for k in parity_diffs}
        for pose in ("shared_aligned", "raw_arkit"):
            arrs = []
            for i in range(3):
                pp = rdir / f"{pose}_{i}.png"
                with Image.open(pp) as im:
                    if im.size != (1920, 1440) or im.mode != "RGB":
                        raise ValueError(f"Invalid PNG {pp}: {im.size} {im.mode}")
                    arr = np.asarray(im)
                arrs.append(arr)
                if spec["tier"] == "main_control":
                    formal_png_count += 1
                    got = eval_rgb_metrics(arr, gt_imgs[i], roi)
                    ref = sc[pose]["views"][i]
                    for k in parity_diffs:
                        d = abs(float(got[k]) - float(ref[k]))
                        row_diff[k] = max(row_diff[k], d)
                        parity_diffs[k] = max(parity_diffs[k], d)

                roi_p = roi_stage / f"{code}_{pose}_{i}.png"
                Image.fromarray(arr[ry0:ry1, rx0:rx1]).save(roi_p)
                Image.fromarray(arr[ry0:ry1, rx0:rx1]).save(html_assets / f"{code}_{pose}_roi_{i}.png")
                Image.fromarray(arr).save(html_assets / f"{code}_{pose}_full_{i}.png")
                ocr_paths.append(str(roi_p))
                ocr_key_map[str(roi_p)] = (code, pose, i)
            loaded_imgs[code][pose] = arrs

        integrity_rows.append({
            "code": code,
            "tier": spec["tier"],
            "mib": st.get("MiB"),
            "points": st.get("points"),
            "seconds": st.get("seconds"),
            "pre_seconds": st.get("pre_seconds"),
            "peak_MiB": st.get("peak_MiB"),
            "cfg": cfg_parsed,
            "max_abs_diff_vs_scores": row_diff if spec["tier"] == "main_control" else None,
        })

    # Assert strict < 1e-12 parity on PSNR/SSIM across all 36 formal PNGs
    for k in ("full_psnr", "full_ssim", "roi_psnr", "roi_ssim"):
        if parity_diffs[k] >= 1e-12:
            raise AssertionError(f"Parity violation for {k}: {parity_diffs[k]:.3e} >= 1e-12")

    # 4. Run deterministic RapidOCR uniformly on GT + all competitor ROIs
    print(f"[RapidOCR] Running on {len(ocr_paths)} raw ROI PNGs (no preprocessing)...", flush=True)
    ocr_raw, rapidocr_ver = _run_rapidocr_batch(ocr_paths, ocr_python=ocr_python)
    print(f"[RapidOCR] Done (rapidocr-onnxruntime {rapidocr_ver}).", flush=True)

    gt_ocr_entries = []
    for i, gp in enumerate(gt_roi_paths):
        entry = ocr_raw[gp]
        sc_gt = score_ocr_extended(entry["text"], gt_text, gt_photo_norm=_norm_ocr_alnum(entry["text"]))
        gt_ocr_entries.append({
            "view": i,
            "frame": int(eval_meta["views"][i]["frame"]),
            "text": entry["text"],
            "norm": _norm_ocr_alnum(entry["text"]),
            "lines": entry["lines"],
            "score": sc_gt,
        })

    # 5. Compute per-view metrics & medians
    methods_out: dict[str, Any] = {}
    raw_ocr_evidence: dict[str, Any] = {
        "ocr_engine": f"rapidocr-onnxruntime {rapidocr_ver} (PP-OCRv4 ONNX, default params, no enhancement)",
        "roi": roi,
        "gt_text": gt_text,
        "gt_photo_rapidocr": gt_ocr_entries,
        "gt_photo_apple_vision_mac": step1_ref.get("gt_photo_ocr", []),
        "runs": {},
    }

    metric_keys = (
        "full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "contrast", "p5", "p95", "fft_mid", "fft_high",
        "legacy_ocr_pct", "full_cer_pct", "cer_vs_gt_photo", "zh_char_recall_pct", "en_num_recall_pct", "zh_gt_overlap_pct",
        "pred_zh_chars", "pred_en_num_chars", "pred_total_chars", "exact_phrases_matched", "sub", "dele", "ins",
    )

    for spec in method_specs:
        code = spec["code"]
        st = spec["stats"]
        pre_s = float(st.get("pre_seconds") or 0.0)
        run_s = float(st.get("seconds") or 0.0)
        m_entry: dict[str, Any] = {
            "code": code,
            "name": spec["name"],
            "short": spec["short"],
            "group": spec["group"],
            "tier": spec["tier"],
            "res": spec["res"],
            "steps": spec["steps"],
            "split": spec["split"],
            "mib": st.get("MiB"),
            "points": st.get("points"),
            "pre_seconds": pre_s,
            "stage2_seconds": run_s,
            "total_seconds": pre_s + run_s if (pre_s > 0 or spec["tier"] != "main_control") else None,
            "peak_MiB": st.get("peak_MiB"),
            "source_note": st.get("source"),
            "cfg": spec["cfg"],
            "ocr_engine": f"rapidocr-onnxruntime {rapidocr_ver}",
        }
        raw_ocr_evidence["runs"][code] = {}
        for pose in ("shared_aligned", "raw_arkit"):
            views = []
            raw_views = []
            for i in range(3):
                arr = loaded_imgs[code][pose][i]
                rgb_m = eval_rgb_metrics(arr, gt_imgs[i], roi)
                rp = str(roi_stage / f"{code}_{pose}_{i}.png")
                oc = ocr_raw[rp]
                oscore = score_ocr_extended(oc["text"], gt_text, gt_photo_norm=gt_ocr_entries[i]["norm"])
                row = {
                    "view": i,
                    "frame": int(eval_meta["views"][i]["frame"]),
                    **rgb_m,
                    **oscore,
                    "ocr_text": oc["text"],
                }
                views.append(row)
                raw_views.append({
                    "view": i,
                    "frame": int(eval_meta["views"][i]["frame"]),
                    "text": oc["text"],
                    "lines": oc["lines"],
                    "score": oscore,
                })
            med = {k: _median_of(views, k) for k in metric_keys}
            m_entry[pose] = {"views": views, "median": med}
            raw_ocr_evidence["runs"][code][pose] = raw_views
        methods_out[code] = m_entry

    # 6. Recorded Mac Apple Vision Track A reference (strictly separated; never mixed with RapidOCR!)
    mac_track_a = [
        {"code": "GT", "name": "GT Photo (Mac Vision)", "short": "GT", "group": "GT", "mib_num": None, "mib": "—",
         "ocr_num": 96.7, "ocr": "96.7% (v0=60.7%)", "cer_gt": "0.0%", "scope": "Mac Vision 实测"},
        {"code": "iroom_E_3s", "name": "iRoom E_v2_compact_fix (3 seeds)", "short": "iRoom E (3s)", "group": "iRoom", "mib_num": 26.48, "mib": "26.48",
         "ocr_num": 65.6, "ocr": "65.6% [65.6,70.5]", "cer_gt": "85.6% [79.9,87.4]", "scope": "Mac 3种子中位"},
        {"code": "iroom_E_s42", "name": "iRoom E_v2_compact_fix (seed 42)", "short": "iRoom E (s42)", "group": "iRoom", "mib_num": 26.48, "mib": "26.48",
         "ocr_num": 65.6, "ocr": "65.6%", "cer_gt": "87.4%", "scope": "Mac seed 42"},
        {"code": "iroom_F_3s", "name": "iRoom F_v2_highcap_fix (3 seeds)", "short": "iRoom F (3s)", "group": "iRoom", "mib_num": 43.10, "mib": "43.10",
         "ocr_num": 75.4, "ocr": "75.4% [75.4,83.6]", "cer_gt": "81.4% [78.7,83.8]", "scope": "Mac 3种子中位"},
        {"code": "iroom_F_s42", "name": "iRoom F_v2_highcap_fix (seed 42)", "short": "iRoom F (s42)", "group": "iRoom", "mib_num": 43.10, "mib": "43.10",
         "ocr_num": 75.4, "ocr": "75.4%", "cer_gt": "83.8%", "scope": "Mac seed 42"},
        {"code": "iroom_F_chroma", "name": "iRoom F_chroma_c50_150 (seed 42)", "short": "F_chroma (s42)", "group": "iRoom", "mib_num": 43.10, "mib": "43.10",
         "ocr_num": 77.0, "ocr": "77.0%", "cer_gt": "78.1%", "scope": "Mac seed 42"},
        {"code": "T1", "name": "TG 7×7 半 7k (T1)", "short": "T1", "group": "TG", "mib_num": 42.32, "mib": "42.32",
         "ocr_num": 36.1, "ocr": "36.1%", "cer_gt": "90.4%", "scope": "Mac Vision 已测", "offset": (-14, 8)},
        {"code": "T2", "name": "TG 7×7 4K 1.5k (T2)", "short": "T2", "group": "TG", "mib_num": 42.32, "mib": "42.32",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "95.2%", "scope": "Mac Vision 已测", "offset": (6, 4)},
        {"code": "T3", "name": "TG 7×7 4K 7k (T3)", "short": "T3", "group": "TG", "mib_num": 42.32, "mib": "42.32",
         "ocr_num": 37.7, "ocr": "37.7%", "cer_gt": "92.6%", "scope": "Mac Vision 已测", "offset": (6, -4)},
        {"code": "A1", "name": "A²TG high 半 7k (A1)", "short": "A1", "group": "A2TG", "mib_num": 44.96, "mib": "44.96",
         "ocr_num": None, "ocr": "待回Mac补测", "cer_gt": "待回Mac补测", "scope": "未测(仅Win)"},
        {"code": "A2", "name": "A²TG high 4K 1.5k (A2)", "short": "A2", "group": "A2TG", "mib_num": 40.93, "mib": "40.93",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "95.9%", "scope": "Mac Vision 已测", "offset": (-26, 6)},
        {"code": "A3", "name": "A²TG high 4K 7k (A3)", "short": "A3", "group": "A2TG", "mib_num": 41.83, "mib": "41.83",
         "ocr_num": None, "ocr": "待回Mac补测", "cer_gt": "待回Mac补测", "scope": "未测(仅Win)"},
        {"code": "H_tg7", "name": "TG 7×7 半 1.5k*", "short": "TG7*", "group": "TG", "mib_num": 42.32, "mib": "42.32",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "95.5%", "scope": "历史 Mac Vision", "offset": (6, -12)},
        {"code": "H_a2h", "name": "A²TG high 半 1.5k*", "short": "A²TG-h*", "group": "A2TG", "mib_num": 43.59, "mib": "43.59",
         "ocr_num": 26.2, "ocr": "26.2%", "cer_gt": "95.2%", "scope": "历史 Mac Vision", "offset": (6, -4)},
        {"code": "H_tg5", "name": "TG 5×5 半 1.5k*", "short": "TG5*", "group": "TG", "mib_num": 26.39, "mib": "26.39",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "95.5%", "scope": "历史 Mac Vision", "offset": (-26, -12)},
        {"code": "H_a2c", "name": "A²TG compact 半 1.5k*", "short": "A²TG-c*", "group": "A2TG", "mib_num": 26.88, "mib": "26.88",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "95.8%", "scope": "历史 Mac Vision", "offset": (6, 4)},
        {"code": "H_str", "name": "STRinGS S1 3k*", "short": "STR-3k*", "group": "STR", "mib_num": 116.79, "mib": "116.79",
         "ocr_num": 29.5, "ocr": "29.5%", "cer_gt": "93.1%", "scope": "历史 Mac Vision", "offset": (-38, 8)},
    ]

    # Build iRoom reference dicts from step1_metrics.json + README.md (seed 42 vs 3-seed median kept separate)
    iroom_mac_cards = {
        "iroom_E": {
            "header": "iRoom E_v2_compact_fix",
            "subheader": "26.48 MiB · 1.5k · Mac Metal (无本机PNG)",
            "accent": (72, 199, 142),
            "card_lines": [
                "【状态】模型与 PNG 位于家用 MacBook",
                "【seed 42 · Mac Apple Vision】",
                "  OCR 子串%: 65.6%",
                "  CER vs GT图: 87.4%",
                "  PSNR 20.30 | SSIM 0.6867",
                "  ROI PSNR 18.44 | EW 4.30 px",
                "  Sharp 0.307 | 训练 ~203 s",
                "【3种子中位 [min,max]】",
                "  OCR 65.6% [65.6, 70.5]",
                "  CER/GT 85.6% [79.9, 87.4]",
                "  PSNR 20.56 | SSIM 0.6907",
                "  ROI PSNR 18.77 | ROI SSIM 0.6101",
            ],
        },
        "iroom_F": {
            "header": "iRoom F_v2_highcap_fix",
            "subheader": "43.10 MiB · 1.5k · Mac Metal (无本机PNG)",
            "accent": (72, 199, 142),
            "card_lines": [
                "【状态】模型与 PNG 位于家用 MacBook",
                "【seed 42 · Mac Apple Vision】",
                "  OCR 子串%: 75.4%",
                "  CER vs GT图: 83.8%",
                "  PSNR 20.65 | SSIM 0.6850",
                "  ROI PSNR 18.83 | ROI SSIM 0.6189",
                "  EW 4.44 px | Sharp 0.329",
                "【3种子中位 [min,max]】",
                "  OCR 75.4% [75.4, 83.6]",
                "  CER/GT 81.4% [78.7, 83.8]",
                "  PSNR 20.63 | SSIM 0.6822",
                "  ROI PSNR 18.83 | 训练 ~203 s",
            ],
        },
        "iroom_F_chroma": {
            "header": "iRoom F_chroma_c50_150",
            "subheader": "43.10 MiB · 1.5k · seed 42 (无本机PNG)",
            "accent": (46, 204, 113),
            "card_lines": [
                "【状态】模型与 PNG 位于家用 MacBook",
                "【seed 42 · Mac Apple Vision】",
                "  OCR 子串%: 77.0% (+1.6pp vs F)",
                "  CER vs GT图: 78.1% (-5.7pp vs F)",
                "  PSNR 未在README单列(待Mac导出)",
                "  SSIM 0.6924 (超 V1 0.687)",
                "  ROI PSNR 18.92 | ROI SSIM 0.6280",
                "  训练 211.3 s (Mac M3 Pro)",
                "  注: S1 有正向增益，但 S3 淡蓝字",
                "  OCR 在 seed 42 由 16.7%→0.0%",
            ],
        },
    }

    # Helper to format a competitor column for ROI grids
    def comp_col(code: str, label: str | None = None, accent=(88, 148, 240)) -> dict[str, Any]:
        m = methods_out[code]
        med = m["shared_aligned"]["median"]
        views = m["shared_aligned"]["views"]
        caps = [
            f"v{v['view']} | rP {v['roi_psnr']:.2f} | sh {v['sharp']:.2f} | OCR {v['legacy_ocr_pct']:.1f}% | GT-CER {v['cer_vs_gt_photo']:.1f}%"
            for v in views
        ]
        return {
            "header": label or m["short"],
            "subheader": f"{m['mib']:.2f} MiB · {m['steps']} · {m['res']} · OCR {med['legacy_ocr_pct']:.1f}%",
            "accent": accent,
            "images": loaded_imgs[code]["shared_aligned"],
            "captions": caps,
        }

    gt_col = {
        "header": "GT Photo (参考原图)",
        "subheader": f"1920×1440 · RapidOCR {median(g['score']['legacy_ocr_pct'] for g in gt_ocr_entries):.1f}% (Mac Vision 96.7%)",
        "accent": (220, 220, 220),
        "images": gt_imgs,
        "captions": [
            f"v{g['view']} (frame {g['frame']}) | RapidOCR {g['score']['legacy_ocr_pct']:.1f}% | {g['score']['pred_total_chars']} 字"
            for g in gt_ocr_entries
        ],
    }

    row_labels = ["v0", "v1", "v2"]

    # Fig 1: Overview (full 10-column + split p1/p2 high-res!)
    all_cols_10 = [
        gt_col,
        comp_col("T1", "T1 TG 半 7k", (48, 130, 230)),
        comp_col("T2", "T2 TG 4K 1.5k", (95, 168, 211)),
        comp_col("T3", "T3 TG 4K 7k", (18, 92, 182)),
        comp_col("A1", "A1 A²TG 半 7k", (235, 125, 52)),
        comp_col("A2", "A2 A²TG 4K 1.5k", (233, 176, 86)),
        comp_col("A3", "A3 A²TG 4K 7k", (196, 78, 36)),
        iroom_mac_cards["iroom_E"],
        iroom_mac_cards["iroom_F"],
        iroom_mac_cards["iroom_F_chroma"],
    ]
    build_labeled_roi_grid(
        out_png=out_dir / "fig1_overview_all_10col.png",
        title="图 1：S1_bookshelf 九组主对照总览（GT + 6 竞品 + 3 iRoom 指标卡）",
        subtitle="shared_aligned 三冻结视角 · 文字 ROI [512,720,1152,1264] · 竞品指标为 Windows RapidOCR，iRoom PNG 位于家用 Mac",
        row_labels=row_labels,
        columns=all_cols_10,
        roi=roi,
        col_width=400,
    )
    build_labeled_roi_grid(
        out_png=out_dir / "fig1_overview_p1_tg_a2tg.png",
        title="图 1A：GT + TG (T1–T3) + A²TG (A1–A3) 高分辨率并排",
        subtitle="shared_aligned 三冻结视角 · 无锐化无增强 · 均按 eval_poses.json 同一 ROI 裁剪",
        row_labels=row_labels,
        columns=all_cols_10[:7],
        roi=roi,
        col_width=480,
    )
    build_labeled_roi_grid(
        out_png=out_dir / "fig1_overview_p2_best_vs_iroom.png",
        title="图 1B：GT + 关键竞品 + iRoom E/F/F_chroma（Mac 实测指标卡）",
        subtitle="iRoom 模型与渲染图位于家用 MacBook，绝不使用旧稿插图冒充；右侧卡片展示 Mac Apple Vision 原口径数据",
        row_labels=row_labels,
        columns=[gt_col, comp_col("T3", "T3 TG 4K 7k", (18, 92, 182)), comp_col("A3", "A3 A²TG 4K 7k", (196, 78, 36)),
                 iroom_mac_cards["iroom_E"], iroom_mac_cards["iroom_F"], iroom_mac_cards["iroom_F_chroma"]],
        roi=roi,
        col_width=520,
    )

    # Fig 2: TG attribution
    build_labeled_roi_grid(
        out_png=out_dir / "fig2_tg_attribution.png",
        title="图 2：Textured Gaussians (TG 7×7) 步数与分辨率归因对照",
        subtitle="注意历史半分辨率 1.5k 使用 84/84 张训练图（*）；T1/T2/T3 使用 83/84 张（test_every=999999）",
        row_labels=row_labels,
        columns=[
            gt_col,
            comp_col("H_tg7_half_1500", "TG7 半 1.5k* (历史)", (126, 182, 255)),
            comp_col("T1", "T1 TG 半 7k", (48, 130, 230)),
            comp_col("T2", "T2 TG 4K 1.5k", (95, 168, 211)),
            comp_col("T3", "T3 TG 4K 7k", (18, 92, 182)),
            iroom_mac_cards["iroom_F"],
            iroom_mac_cards["iroom_F_chroma"],
        ],
        roi=roi,
        col_width=460,
    )

    # Fig 3: A²TG attribution
    build_labeled_roi_grid(
        out_png=out_dir / "fig3_a2tg_attribution.png",
        title="图 3：A²TG high (初始 6×6) 步数与分辨率归因对照",
        subtitle="注意历史半分辨率 1.5k* 为 84/84 + slender=4.0；A1/A2/A3 为 83/84 + slender=6.0 + upscale_stop_iter=1002",
        row_labels=row_labels,
        columns=[
            gt_col,
            comp_col("H_a2h_half_1500", "A²TG 半 1.5k* (历史)", (244, 162, 97)),
            comp_col("A1", "A1 A²TG 半 7k", (235, 125, 52)),
            comp_col("A2", "A2 A²TG 4K 1.5k", (233, 176, 86)),
            comp_col("A3", "A3 A²TG 4K 7k", (196, 78, 36)),
            iroom_mac_cards["iroom_F"],
            iroom_mac_cards["iroom_F_chroma"],
        ],
        roi=roi,
        col_width=460,
    )

    # Fig 4: Best TG & Best A²TG (explicit selection criterion!)
    tg_codes = ["T1", "T2", "T3"]
    a2_codes = ["A1", "A2", "A3"]
    best_tg_ocr = max(tg_codes, key=lambda c: methods_out[c]["shared_aligned"]["median"]["legacy_ocr_pct"] or -1)
    best_tg_psnr = max(tg_codes, key=lambda c: methods_out[c]["shared_aligned"]["median"]["full_psnr"] or -1)
    best_a2_ocr = max(a2_codes, key=lambda c: methods_out[c]["shared_aligned"]["median"]["legacy_ocr_pct"] or -1)
    best_a2_psnr = max(a2_codes, key=lambda c: methods_out[c]["shared_aligned"]["median"]["full_psnr"] or -1)
    fig4_cols = [gt_col, comp_col(best_tg_ocr, f"最佳TG(按OCR): {best_tg_ocr}", (18, 92, 182))]
    if best_tg_psnr != best_tg_ocr:
        fig4_cols.append(comp_col(best_tg_psnr, f"最佳TG(按PSNR): {best_tg_psnr}", (95, 168, 211)))
    fig4_cols.append(comp_col(best_a2_ocr, f"最佳A²TG(按OCR): {best_a2_ocr}", (196, 78, 36)))
    if best_a2_psnr != best_a2_ocr:
        fig4_cols.append(comp_col(best_a2_psnr, f"最佳A²TG(按PSNR): {best_a2_psnr}", (244, 162, 97)))
    fig4_cols.extend([iroom_mac_cards["iroom_E"], iroom_mac_cards["iroom_F"], iroom_mac_cards["iroom_F_chroma"]])
    build_labeled_roi_grid(
        out_png=out_dir / "fig4_best_competitors_vs_iroom.png",
        title="图 4：最强 TG / 最强 A²TG 与 iRoom E / F / F_chroma 对照",
        subtitle=f"按 RapidOCR 子串% 选出 TG={best_tg_ocr}, A²TG={best_a2_ocr}；按 PSNR 选出 TG={best_tg_psnr}, A²TG={best_a2_psnr}（若不同则同时展示）",
        row_labels=row_labels,
        columns=fig4_cols,
        roi=roi,
        col_width=460,
    )

    # Fig 5: 6 exact detail crops on shared_aligned_1.png (best frontal view!)
    detail_regions = [
        ("密集中文书脊", [600, 810, 880, 920]),
        ("细小中文笔画", [768, 1002, 1048, 1126]),
        ("WOW! Photoshop 英文", [580, 1032, 860, 1108]),
        ("木纹细节", [1065, 900, 1165, 1060]),
        ("左下角金属合页", [495, 1148, 685, 1262]),
        ("高对比度边缘/接缝", [955, 825, 1145, 985]),
    ]
    detail_methods = [
        ("GT Photo (v1)", gt_imgs[1]),
        ("T1 TG 半 7k\n(42.3 MiB)", loaded_imgs["T1"]["shared_aligned"][1]),
        ("T2 TG 4K 1.5k\n(42.3 MiB)", loaded_imgs["T2"]["shared_aligned"][1]),
        ("T3 TG 4K 7k\n(42.3 MiB)", loaded_imgs["T3"]["shared_aligned"][1]),
        ("A1 A²TG 半 7k\n(45.0 MiB)", loaded_imgs["A1"]["shared_aligned"][1]),
        ("A2 A²TG 4K 1.5k\n(40.9 MiB)", loaded_imgs["A2"]["shared_aligned"][1]),
        ("A3 A²TG 4K 7k\n(41.8 MiB)", loaded_imgs["A3"]["shared_aligned"][1]),
        ("STRinGS 3k*\n(116.8 MiB)", loaded_imgs["H_str_s1"]["shared_aligned"][1]),
    ]
    build_detail_crop_sheet(
        out_png=out_dir / "fig5_details_1to1.png",
        title="图 5A：关键细节 1:1 原始像素裁剪（shared_aligned v1 / frame 139）",
        subtitle="所有方法完全相同的裁剪坐标 · 零缩放零增强 · 注：iRoom E/F/F_chroma PNG 位于家用 Mac",
        regions=detail_regions,
        methods=detail_methods,
        zoom=1,
    )
    build_detail_crop_sheet(
        out_png=out_dir / "fig5_details_3x_nearest.png",
        title="图 5B：关键细节 3× 统一最近邻放大（shared_aligned v1 / frame 139）",
        subtitle="所有方法统一 3× Nearest-Neighbor 插值 · 无任何选择性锐化或去模糊",
        regions=detail_regions,
        methods=detail_methods,
        zoom=3,
    )

    # Fig 8: Scaling & decoupling plots
    make_scaling_plots(
        out_png=out_dir / "fig8_scaling_tradeoffs.png",
        methods=methods_out,
        mac_rows=mac_track_a,
    )

    # Fig 6: Interactive HTML viewer
    html_methods = [{
        "code": "GT",
        "label": "GT Photo (参考原图)",
        "mib": None,
        "poses": {
            "shared_aligned": [
                {
                    "roi_img": f"html_assets/GT_roi_{i}.png",
                    "full_img": f"html_assets/GT_full_{i}.png",
                    "ocr_text": gt_ocr_entries[i]["text"],
                    "ocr_chars": gt_ocr_entries[i]["score"]["pred_total_chars"],
                    **gt_ocr_entries[i]["score"],
                    "full_psnr": None, "full_ssim": 1.0, "roi_psnr": None, "roi_ssim": 1.0,
                    "edge_w": None, "sharp": 1.0, "contrast": 1.0, "fft_mid": 1.0, "fft_high": 1.0,
                }
                for i in range(3)
            ]
        },
    }]
    for spec in method_specs:
        code = spec["code"]
        m = methods_out[code]
        poses_obj = {}
        for pose in ("shared_aligned", "raw_arkit"):
            poses_obj[pose] = [
                {
                    "roi_img": f"html_assets/{code}_{pose}_roi_{i}.png",
                    "full_img": f"html_assets/{code}_{pose}_full_{i}.png",
                    "ocr_text": v["ocr_text"],
                    "ocr_chars": v["pred_total_chars"],
                    **{k: v[k] for k in (
                        "legacy_ocr_pct", "full_cer_pct", "cer_vs_gt_photo", "zh_char_recall_pct",
                        "en_num_recall_pct", "exact_phrases_matched", "total_target_phrases",
                        "full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp",
                        "contrast", "fft_mid", "fft_high",
                    )},
                }
                for i, v in enumerate(m[pose]["views"])
            ]
        html_methods.append({
            "code": code,
            "label": f"{m['short']} ({m['mib']:.1f}M)",
            "mib": m["mib"],
            "poses": poses_obj,
        })
    build_interactive_html(
        out_html=out_dir / "compare_interactive.html",
        scene="S1_bookshelf",
        roi=roi,
        methods_payload=html_methods,
        mac_reference_note=mac_track_a,
    )

    # 7. Export JSON & CSV tables
    def _flatten_row(m: dict[str, Any], pose: str) -> dict[str, Any]:
        med = m[pose]["median"]
        return {
            "code": m["code"],
            "name": m["name"],
            "tier": m["tier"],
            "pose": pose,
            "res": m["res"],
            "steps": m["steps"],
            "split": m["split"],
            "mib": round(m["mib"], 4) if isinstance(m["mib"], (int, float)) else None,
            "points": m["points"],
            "pre_seconds": round(m["pre_seconds"], 1) if m["pre_seconds"] else 0.0,
            "stage2_seconds": round(m["stage2_seconds"], 1) if m["stage2_seconds"] else 0.0,
            "peak_MiB": round(m["peak_MiB"], 1) if isinstance(m["peak_MiB"], (int, float)) else None,
            "ocr_engine": m["ocr_engine"],
            "full_psnr": round(med["full_psnr"], 4) if med["full_psnr"] is not None else None,
            "full_ssim": round(med["full_ssim"], 5) if med["full_ssim"] is not None else None,
            "roi_psnr": round(med["roi_psnr"], 4) if med["roi_psnr"] is not None else None,
            "roi_ssim": round(med["roi_ssim"], 5) if med["roi_ssim"] is not None else None,
            "edge_w": round(med["edge_w"], 3) if med["edge_w"] is not None else None,
            "sharp": round(med["sharp"], 4) if med["sharp"] is not None else None,
            "contrast": round(med["contrast"], 4) if med["contrast"] is not None else None,
            "fft_mid": round(med["fft_mid"], 4) if med["fft_mid"] is not None else None,
            "fft_high": round(med["fft_high"], 4) if med["fft_high"] is not None else None,
            "legacy_ocr_pct": round(med["legacy_ocr_pct"], 2) if med["legacy_ocr_pct"] is not None else None,
            "full_cer_pct": round(med["full_cer_pct"], 2) if med["full_cer_pct"] is not None else None,
            "cer_vs_gt_photo": round(med["cer_vs_gt_photo"], 2) if med["cer_vs_gt_photo"] is not None else None,
            "zh_char_recall_pct": round(med["zh_char_recall_pct"], 2) if med["zh_char_recall_pct"] is not None else None,
            "en_num_recall_pct": round(med["en_num_recall_pct"], 2) if med["en_num_recall_pct"] is not None else None,
            "zh_gt_overlap_pct": round(med["zh_gt_overlap_pct"], 2) if med["zh_gt_overlap_pct"] is not None else None,
            "pred_total_chars": round(med["pred_total_chars"], 1) if med["pred_total_chars"] is not None else None,
            "exact_phrases_matched": round(med["exact_phrases_matched"], 1) if med["exact_phrases_matched"] is not None else None,
            "sub": round(med["sub"], 1) if med["sub"] is not None else None,
            "dele": round(med["dele"], 1) if med["dele"] is not None else None,
            "ins": round(med["ins"], 1) if med["ins"] is not None else None,
        }

    # Master 9-group JSON/CSV (6 competitors w/ RapidOCR + Mac Vision track + 3 iRoom Mac references)
    master_9 = []
    for code in ("T1", "T2", "T3", "A1", "A2", "A3"):
        row = _flatten_row(methods_out[code], "shared_aligned")
        mac_match = next((r for r in mac_track_a if r["code"] == code), {})
        row["mac_vision_ocr_pct"] = mac_match.get("ocr")
        row["mac_vision_cer_gt_pct"] = mac_match.get("cer_gt")
        row["stats_scope"] = "single_run"
        master_9.append(row)

    # Add 3 iRoom rows (explicitly seed 42 primary + 3-seed reference note, Apple Vision only)
    iroom_master_rows = [
        {
            "code": "iroom_E", "name": "iRoom E_v2_compact_fix (seed 42)", "tier": "main_iroom", "pose": "shared_aligned",
            "res": "4032×3024 (dynamic)", "steps": "1.5k", "split": "56 RGB-D + 28 4K", "mib": 26.4841,
            "points": None, "pre_seconds": 0.0, "stage2_seconds": 200.2, "peak_MiB": None,
            "ocr_engine": "apple_vision_mac", "full_psnr": 20.3019, "full_ssim": 0.68671,
            "roi_psnr": 18.4387, "roi_ssim": 0.61005, "edge_w": 4.299, "sharp": 0.3066,
            "contrast": None, "fft_mid": None, "fft_high": None,
            "legacy_ocr_pct": None, "full_cer_pct": None, "cer_vs_gt_photo": None,
            "zh_char_recall_pct": None, "en_num_recall_pct": None, "zh_gt_overlap_pct": None,
            "pred_total_chars": None, "exact_phrases_matched": None, "sub": None, "dele": None, "ins": None,
            "mac_vision_ocr_pct": "65.6% (3s med: 65.6% [65.6, 70.5])",
            "mac_vision_cer_gt_pct": "87.4% (3s med: 85.6% [79.9, 87.4])",
            "stats_scope": "seed42_primary (3seed_in_mac_note)",
        },
        {
            "code": "iroom_F", "name": "iRoom F_v2_highcap_fix (seed 42)", "tier": "main_iroom", "pose": "shared_aligned",
            "res": "4032×3024 (dynamic)", "steps": "1.5k", "split": "56 RGB-D + 28 4K", "mib": 43.1032,
            "points": None, "pre_seconds": 0.0, "stage2_seconds": 242.0, "peak_MiB": None,
            "ocr_engine": "apple_vision_mac", "full_psnr": 20.6537, "full_ssim": 0.68501,
            "roi_psnr": 18.8276, "roi_ssim": 0.61894, "edge_w": 4.438, "sharp": 0.3290,
            "contrast": None, "fft_mid": None, "fft_high": None,
            "legacy_ocr_pct": None, "full_cer_pct": None, "cer_vs_gt_photo": None,
            "zh_char_recall_pct": None, "en_num_recall_pct": None, "zh_gt_overlap_pct": None,
            "pred_total_chars": None, "exact_phrases_matched": None, "sub": None, "dele": None, "ins": None,
            "mac_vision_ocr_pct": "75.4% (3s med: 75.4% [75.4, 83.6])",
            "mac_vision_cer_gt_pct": "83.8% (3s med: 81.4% [78.7, 83.8])",
            "stats_scope": "seed42_primary (3seed_in_mac_note)",
        },
        {
            "code": "iroom_F_chroma", "name": "iRoom F_chroma_c50_150 (seed 42)", "tier": "main_iroom", "pose": "shared_aligned",
            "res": "4032×3024 (dynamic)", "steps": "1.5k", "split": "56 RGB-D + 28 4K", "mib": 43.1,
            "points": None, "pre_seconds": 0.0, "stage2_seconds": 211.3, "peak_MiB": None,
            "ocr_engine": "apple_vision_mac", "full_psnr": None, "full_ssim": 0.6924,
            "roi_psnr": 18.92, "roi_ssim": 0.6280, "edge_w": None, "sharp": None,
            "contrast": None, "fft_mid": None, "fft_high": None,
            "legacy_ocr_pct": None, "full_cer_pct": None, "cer_vs_gt_photo": None,
            "zh_char_recall_pct": None, "en_num_recall_pct": None, "zh_gt_overlap_pct": None,
            "pred_total_chars": None, "exact_phrases_matched": None, "sub": None, "dele": None, "ins": None,
            "mac_vision_ocr_pct": "77.0%",
            "mac_vision_cer_gt_pct": "78.1%",
            "stats_scope": "seed42_single",
        },
    ]
    master_9.extend(iroom_master_rows)

    ext_rows = []
    for spec in method_specs:
        for pose in ("shared_aligned", "raw_arkit"):
            ext_rows.append(_flatten_row(methods_out[spec["code"]], pose))

    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _write_csv(out_dir / "master_table_9groups.csv", master_9)
    (out_dir / "master_table_9groups.json").write_text(json.dumps(master_9, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(out_dir / "extended_table_all_methods.csv", ext_rows)
    (out_dir / "extended_table_all_methods.json").write_text(json.dumps(ext_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "per_view_ocr_cer.json").write_text(json.dumps(methods_out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "raw_ocr_evidence.json").write_text(json.dumps(raw_ocr_evidence, indent=2, ensure_ascii=False), encoding="utf-8")

    # Spearman correlations (competitors N=13, RapidOCR, shared_aligned medians)
    all_c = [s["code"] for s in method_specs]
    y_ocr = [methods_out[c]["shared_aligned"]["median"]["legacy_ocr_pct"] for c in all_c]
    y_cer_gt = [methods_out[c]["shared_aligned"]["median"]["cer_vs_gt_photo"] for c in all_c]
    corr_summary = {}
    for mk in ("full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "contrast", "fft_mid", "fft_high"):
        xs = [methods_out[c]["shared_aligned"]["median"][mk] for c in all_c]
        corr_summary[mk] = {
            "rho_vs_ocr_pct": spearman_rho(xs, y_ocr),
            "rho_vs_cer_gt": spearman_rho(xs, y_cer_gt),
        }

    # Same correlation on main 6 controls only (N=6)
    c6 = ["T1", "T2", "T3", "A1", "A2", "A3"]
    y_ocr6 = [methods_out[c]["shared_aligned"]["median"]["legacy_ocr_pct"] for c in c6]
    y_cer6 = [methods_out[c]["shared_aligned"]["median"]["cer_vs_gt_photo"] for c in c6]
    corr_6 = {}
    for mk in ("full_psnr", "full_ssim", "roi_psnr", "roi_ssim", "edge_w", "sharp", "contrast", "fft_mid", "fft_high"):
        xs = [methods_out[c]["shared_aligned"]["median"][mk] for c in c6]
        corr_6[mk] = {
            "rho_vs_ocr_pct": spearman_rho(xs, y_ocr6),
            "rho_vs_cer_gt": spearman_rho(xs, y_cer6),
        }

    parity_obj = {
        "zips": zip_audit,
        "formal_png_count": formal_png_count,
        "all_pngs_1920x1440_rgb": True,
        "max_abs_diff_vs_windows_scores": parity_diffs,
        "rapidocr_version": rapidocr_ver,
        "best_tg_by_ocr": best_tg_ocr,
        "best_tg_by_psnr": best_tg_psnr,
        "best_a2tg_by_ocr": best_a2_ocr,
        "best_a2tg_by_psnr": best_a2_psnr,
        "spearman_n13_competitors": corr_summary,
        "spearman_n6_controls": corr_6,
        "integrity_rows": integrity_rows,
        "mac_track_a_reference": mac_track_a,
    }
    (out_dir / "parity_and_integrity.json").write_text(json.dumps(parity_obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return parity_obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--ocr-python", type=Path, default=None, help="Optional isolated Python executable with rapidocr-onnxruntime")
    args = ap.parse_args(argv)
    res = run_s1_attribution(
        repo_root=args.repo_root.resolve(),
        out_dir=args.out_dir.resolve(),
        skip_extract=args.skip_extract,
        ocr_python=args.ocr_python.resolve() if args.ocr_python else None,
    )
    print(f"[DONE] formal PNGs={res['formal_png_count']}, max PSNR diff={res['max_abs_diff_vs_windows_scores']['full_psnr']:.3e}")
    print(f"[BEST] TG OCR={res['best_tg_by_ocr']} PSNR={res['best_tg_by_psnr']} | A2TG OCR={res['best_a2tg_by_ocr']} PSNR={res['best_a2tg_by_psnr']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
