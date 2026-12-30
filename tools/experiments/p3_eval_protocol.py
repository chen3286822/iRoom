"""P3 Evaluation Protocol: extended readability metrics, paired bootstrap CI, S1 3-seed Dual-OCR, blind human kit.

Implements:
  - Exact phrase accuracy, exact token/word accuracy, S/D/I breakdown, hallucination/extra-char rate
  - Paired bootstrap 95% confidence interval across scenes/views
  - Real 3-seed (42, 43, 44) Dual-OCR evaluation on existing S1_bookshelf Mac V2 checkpoints
  - Anonymized Blind Human Transcription Kit generation + `--grade` scorer CLI
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import tempfile
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.mac_p0_dual_ocr import (
    SCANS_DIR,
    STEP1_ROOT,
    V1_ROOT,
    export_single_checkpoint,
    run_vision_ocr_batch,
)
from tools.experiments.paper_eval_mac import _default_roi, _norm_ocr_alnum
from tools.experiments.s1_attribution_eval import _run_rapidocr_batch, score_ocr_extended
from tools.experiments.v2_ablation_mac import ROOT, build_v2_binaries
from tools.experiments.v2_step1_diag import _levenshtein_ids


def compute_readability_metrics(
    pred_text: str,
    gt_text: str,
    *,
    is_full_transcript: bool = False,
) -> dict[str, Any]:
    """Extended readability metrics beyond substring OCR%.

    When `is_full_transcript=False` (partial target-phrase GT), extra characters beyond target length
    may be valid unlabeled scene text, so we report `extra_char_ratio_vs_targets_pct` and leave
    `hallucination_rate_pct` as `None`. Only set `is_full_transcript=True` for exhaustive line-by-line GT.
    """
    phrases = [_norm_ocr_alnum(p) for p in gt_text.split("|") if _norm_ocr_alnum(p)]
    ref = "".join(phrases)
    pnorm = _norm_ocr_alnum(pred_text)

    tokens: list[str] = []
    for raw_p in gt_text.split("|"):
        for tok in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+", raw_p):
            nt = _norm_ocr_alnum(tok)
            if nt:
                tokens.append(nt)
    if not tokens:
        tokens = phrases

    exact_phrases = sum(1 for p in phrases if p in pnorm)
    exact_tokens = sum(1 for t in tokens if t in pnorm)
    ids = _levenshtein_ids(ref, pnorm) if ref else {"ed": 0, "sub": 0, "dele": 0, "ins": len(pnorm), "ref_len": 0, "pred_len": len(pnorm)}
    extra_chars = max(0, len(pnorm) - len(ref))
    cer = 100.0 * ids["ed"] / max(1, len(ref)) if ref else 0.0
    extra_ratio = 100.0 * extra_chars / max(1, len(ref)) if ref else 0.0
    return {
        "exact_phrase_acc_pct": 100.0 * exact_phrases / max(1, len(phrases)),
        "exact_phrases": exact_phrases,
        "total_phrases": len(phrases),
        "exact_token_acc_pct": 100.0 * exact_tokens / max(1, len(tokens)),
        "exact_tokens": exact_tokens,
        "total_tokens": len(tokens),
        "full_cer_pct": cer,
        "sub": ids["sub"],
        "dele": ids["dele"],
        "ins": ids["ins"],
        "extra_chars": extra_chars,
        "extra_char_ratio_vs_targets_pct": extra_ratio,
        "hallucination_rate_pct": extra_ratio if is_full_transcript else None,
    }


def paired_bootstrap_ci(
    deltas: list[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap confidence interval for mean difference across scenes/samples."""
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    if n == 1:
        v = float(arr[0])
        return {"mean": v, "lo": v, "hi": v, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha * 0.5)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha * 0.5)))
    return {"mean": float(arr.mean()), "lo": lo, "hi": hi, "n": int(n)}


def evaluate_s1_three_seeds(out_root: Path, ocr_python: Path) -> dict[str, Any]:
    """Evaluate existing S1_bookshelf 3-seed (42,43,44) V2 checkpoints under Dual-OCR."""
    bins = build_v2_binaries(STEP1_ROOT / "bin")
    ocr_bin = bins[3]
    scene = "S1_bookshelf"
    spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
    ref_hd = V1_ROOT / scene / "reference_1920"
    frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
    W, H = int(frames[0]["w"]), int(frames[0]["h"])
    roi = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
    rx0, ry0, rx1, ry1 = roi
    gt_text = str(spec.get("gt_text") or "")
    rot_ccw = int(spec.get("rotate_ccw") or 0)
    gt_imgs = [np.asarray(Image.open(ref_hd / f["file_path"]).convert("RGB")) for f in frames]

    families = [
        ("V2_E_compact", "E_v2_compact_fix"),
        ("V2_F_highcap", "F_v2_highcap_fix"),
    ]
    exp_root = out_root / "s1_3seed_exports"
    results: dict[str, Any] = {"scene": scene, "seeds": [42, 43, 44], "families": {}}

    n_views = len(frames)
    with tempfile.TemporaryDirectory() as td:
        paths, kmap = [], {}
        for fam, prefix in families:
            for seed in (42, 43, 44):
                mdir = STEP1_ROOT / scene / f"{prefix}_{seed}"
                edir = exp_root / f"{prefix}_{seed}"
                if not (edir / f"shared_aligned_{n_views - 1}.png").is_file():
                    export_single_checkpoint(
                        scene=scene, name=f"{prefix}_{seed}", label=f"{fam} s{seed}",
                        model_dir=mdir, out_dir=edir, psf_eval=1, bins=bins, steps=1500, note=f"{fam} seed {seed}",
                    )
                for i in range(n_views):
                    im = Image.fromarray(np.asarray(Image.open(edir / f"shared_aligned_{i}.png").convert("RGB"))[ry0:ry1, rx0:rx1])
                    if rot_ccw:
                        im = im.rotate(rot_ccw, expand=True)
                    p = Path(td) / f"{fam}_{seed}_{i}.png"
                    im.save(p)
                    paths.append(str(p))
                    kmap[str(p)] = (fam, seed, i)
        for i in range(n_views):
            im = Image.fromarray(gt_imgs[i][ry0:ry1, rx0:rx1])
            if rot_ccw:
                im = im.rotate(rot_ccw, expand=True)
            p = Path(td) / f"GT_{i}.png"
            im.save(p)
            paths.append(str(p))
            kmap[str(p)] = ("GT", 0, i)
        vis_res = run_vision_ocr_batch(paths, ocr_bin)
        rap_res, _ = _run_rapidocr_batch(paths, ocr_python=ocr_python)

    gt_vis_n = [_norm_ocr_alnum(vis_res[next(k for k, v in kmap.items() if v == ("GT", 0, i))]["text"]) for i in range(n_views)]
    gt_rap_n = [_norm_ocr_alnum(rap_res[next(k for k, v in kmap.items() if v == ("GT", 0, i))]["text"]) for i in range(n_views)]

    md = [
        "# S1_bookshelf 3-Seed (42/43/44) Dual-OCR 稳定性报告",
        "",
        "|配置|Vision OCR% (中位 [最小–最大])|RapidOCR% (中位 [最小–最大])|RapZh% (中位 [最小–最大])|Vis 整词%|Rap 整词%|",
        "|---|---|---|---|---:|---:|",
    ]
    for fam, prefix in families:
        per_seed = []
        for seed in (42, 43, 44):
            vs, rs, rzh, vt, rt = [], [], [], [], []
            for i in range(n_views):
                sp = next(k for k, v in kmap.items() if v == (fam, seed, i))
                vtxt, rtxt = vis_res[sp]["text"], rap_res[sp]["text"]
                vsc = score_ocr_extended(vtxt, gt_text, gt_vis_n[i] or None)
                rsc = score_ocr_extended(rtxt, gt_text, gt_rap_n[i] or None)
                vs.append(vsc["legacy_ocr_pct"])
                rs.append(rsc["legacy_ocr_pct"])
                rzh.append(rsc["zh_char_recall_pct"])
                vt.append(compute_readability_metrics(vtxt, gt_text)["exact_token_acc_pct"])
                rt.append(compute_readability_metrics(rtxt, gt_text)["exact_token_acc_pct"])
            per_seed.append({
                "seed": seed,
                "vis_ocr_pct": float(median(vs)),
                "rap_ocr_pct": float(median(rs)),
                "rap_zh_pct": float(median(rzh)),
                "vis_tok_pct": float(median(vt)),
                "rap_tok_pct": float(median(rt)),
            })
        results["families"][fam] = {
            "per_seed": per_seed,
            "vis_med": float(median(x["vis_ocr_pct"] for x in per_seed)),
            "vis_min": float(min(x["vis_ocr_pct"] for x in per_seed)),
            "vis_max": float(max(x["vis_ocr_pct"] for x in per_seed)),
            "rap_med": float(median(x["rap_ocr_pct"] for x in per_seed)),
            "rap_min": float(min(x["rap_ocr_pct"] for x in per_seed)),
            "rap_max": float(max(x["rap_ocr_pct"] for x in per_seed)),
            "rzh_med": float(median(x["rap_zh_pct"] for x in per_seed)),
            "rzh_min": float(min(x["rap_zh_pct"] for x in per_seed)),
            "rzh_max": float(max(x["rap_zh_pct"] for x in per_seed)),
            "vtok_med": float(median(x["vis_tok_pct"] for x in per_seed)),
            "rtok_med": float(median(x["rap_tok_pct"] for x in per_seed)),
        }
        d = results["families"][fam]
        md.append(
            f"|`{fam}`|{d['vis_med']:.1f}% [{d['vis_min']:.1f}–{d['vis_max']:.1f}]|"
            f"{d['rap_med']:.1f}% [{d['rap_min']:.1f}–{d['rap_max']:.1f}]|"
            f"{d['rzh_med']:.1f}% [{d['rzh_min']:.1f}–{d['rzh_max']:.1f}]|"
            f"{d['vtok_med']:.1f}%|{d['rtok_med']:.1f}%|"
        )

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "s1_3seed_dual_ocr.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_root / "s1_3seed_dual_ocr.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md), flush=True)
    return results


def build_blind_human_kit(
    kit_dir: Path,
    items: list[dict[str, Any]],
    *,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Generate an anonymized blind human transcription kit from ROI crops."""
    kit_dir.mkdir(parents=True, exist_ok=True)
    img_dir = kit_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)

    answer_key: dict[str, dict[str, Any]] = {}
    csv_rows = []
    for idx, it in enumerate(shuffled, start=1):
        oid = f"ITEM_{idx:03d}"
        out_png = img_dir / f"{oid}.png"
        arr = it["crop_rgb"]
        Image.fromarray(arr).save(out_png)
        answer_key[oid] = {
            "scene": it["scene"],
            "method": it["method"],
            "view_index": int(it["view_index"]),
            "gt_text": it["gt_text"],
            "image": f"images/{oid}.png",
        }
        csv_rows.append({"item_id": oid, "image": f"images/{oid}.png", "transcribed_text": "", "readable_1_to_5": "", "notes": ""})

    with (kit_dir / "blank_transcription_sheet.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "image", "transcribed_text", "readable_1_to_5", "notes"])
        w.writeheader()
        w.writerows(csv_rows)
    (kit_dir / "answer_key_PRIVATE.json").write_text(json.dumps(answer_key, indent=2, ensure_ascii=False), encoding="utf-8")
    (kit_dir / "INSTRUCTIONS.md").write_text(
        "# 盲测人类文字抄录说明\n\n"
        "1. 打开 `blank_transcription_sheet.csv` 与 `images/ITEM_xxx.png`（请勿查看 `answer_key_PRIVATE.json`）。\n"
        "2. 仅抄录肉眼**清晰可辨**的文字，多行以 `|` 分隔，看不清的字符留空或跳过，禁止猜测补全。\n"
        "3. `readable_1_to_5` 填写整体可读性（1=完全不可读，5=像原图一样清晰）。\n"
        "4. 完成后运行：`python -m tools.experiments.p3_eval_protocol --grade <filled.csv> --answer-key answer_key_PRIVATE.json`。\n",
        encoding="utf-8",
    )
    return {"num_items": len(shuffled), "kit_dir": str(kit_dir)}


def grade_blind_human_sheet(filled_csv: Path, answer_key_json: Path) -> dict[str, Any]:
    """Score a completed blind human transcription CSV against private answer key."""
    key = json.loads(answer_key_json.read_text(encoding="utf-8"))
    by_method: dict[str, list[dict[str, Any]]] = {}
    with filled_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            oid = row["item_id"].strip()
            if oid not in key:
                continue
            meta = key[oid]
            txt = row.get("transcribed_text", "")
            m = compute_readability_metrics(txt, meta["gt_text"])
            m["rating"] = float(row["readable_1_to_5"]) if row.get("readable_1_to_5", "").strip() else None
            by_method.setdefault(meta["method"], []).append(m)
    summary = {}
    for meth, rows in by_method.items():
        summary[meth] = {
            "n": len(rows),
            "exact_phrase_acc_pct": float(median(x["exact_phrase_acc_pct"] for x in rows)),
            "exact_token_acc_pct": float(median(x["exact_token_acc_pct"] for x in rows)),
            "full_cer_pct": float(median(x["full_cer_pct"] for x in rows)),
            "extra_char_ratio_vs_targets_pct": float(median(x["extra_char_ratio_vs_targets_pct"] for x in rows)),
            "rating_med": float(median(x["rating"] for x in rows if x["rating"] is not None)) if any(x["rating"] is not None for x in rows) else None,
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, default=ROOT / "artifacts/studio/private_runs/p3_protocol_20261230")
    ap.add_argument("--p1p2-root", type=Path, default=ROOT / "artifacts/studio/private_runs/p1_p2_20261230")
    ap.add_argument("--ocr-python", type=Path, default=ROOT / "artifacts/studio/cache/rapidocr_venv/bin/python")
    ap.add_argument("--run-3seed", action="store_true")
    ap.add_argument("--build-blind-kit", action="store_true")
    ap.add_argument("--grade", type=Path, default=None)
    ap.add_argument("--answer-key", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.grade and args.answer_key:
        res = grade_blind_human_sheet(args.grade, args.answer_key)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.run_3seed:
        evaluate_s1_three_seeds(out_root, args.ocr_python.absolute())

    if args.build_blind_kit:
        items: list[dict[str, Any]] = []
        p0_root = ROOT / "artifacts/studio/private_runs/p0_hybrid_matrix_20261230"
        for scene in ("S1_bookshelf", "S2_tea_table", "S3_sideboard"):
            spec = json.loads((SCANS_DIR / f"{scene}.spec.json").read_text(encoding="utf-8"))
            ref_hd = V1_ROOT / scene / "reference_1920"
            frames = json.loads((ref_hd / "transforms.json").read_text(encoding="utf-8"))["frames"]
            W, H = int(frames[0]["w"]), int(frames[0]["h"])
            rx0, ry0, rx1, ry1 = [int(v) for v in (spec.get("roi") or _default_roi(W, H))]
            rot_ccw = int(spec.get("rotate_ccw") or 0)
            gt_text = str(spec.get("gt_text") or "")

            def _crop(p: Path) -> np.ndarray:
                arr = np.asarray(Image.open(p).convert("RGB"))[ry0:ry1, rx0:rx1]
                return np.asarray(Image.fromarray(arr).rotate(rot_ccw, expand=True)) if rot_ccw else arr

            # Include GT + 5 key arms across ALL available views
            sources = [("GT", ref_hd / frames[i]["file_path"], i) for i in range(len(frames))]
            cand_dirs = [
                ("v2_F", p0_root / scene / "arms" / "v2_F"),
                ("v2_F_e1", p0_root / scene / "arms" / "v2_F_e1"),
                ("cheap_mc_jointz_v2", args.p1p2_root / scene / "arms" / "mc_top1_jointz_v2"),
                ("mc_local_reg_graphcut", args.p1p2_root / scene / "arms" / "mc_local_reg_graphcut"),
                ("mc_local_reg_poisson", args.p1p2_root / scene / "arms" / "mc_local_reg_poisson"),
            ]
            for meth, d in cand_dirs:
                for i in range(len(frames)):
                    p = d / f"shared_aligned_{i}.png"
                    if p.is_file():
                        sources.append((meth, p, i))
            for meth, p, vi in sources:
                items.append({
                    "scene": scene, "method": meth, "view_index": vi,
                    "gt_text": gt_text, "crop_rgb": _crop(p),
                })
        info = build_blind_human_kit(out_root / "blind_human_kit", items)
        print(f"Built blind human kit: {info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
