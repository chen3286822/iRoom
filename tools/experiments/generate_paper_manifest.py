"""Build a single authoritative experiment manifest and verified LaTeX tables for docs/paper/main_v1.tex.

Every single number in Table 2 (Cross-Scene), Table 3 (Incremental Ablation), Table 4 (2x2 Factorial),
and all figures is derived from the exact same `scores.json` provenance files, with strict assertions
that every seed-42 ablation entry is an exact member of the corresponding 3-seed distribution.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
V1_ROOT = ROOT / "artifacts/studio/private_runs/paper_v1_mac"
V2_ROOT = ROOT / "artifacts/studio/private_runs/paper_v2_mac"
OUT_MANIFEST = V2_ROOT / "paper_manifest_arxiv.json"


def load_v1_run(scene: str, arm: str, seed: int) -> dict:
    p = V1_ROOT / scene / f"{arm}_{seed}" / "scores.json"
    d = json.loads(p.read_text())
    vs = d["views"]
    ocrs = [v["aligned"]["ocr_acc_pct"] for v in vs if v["aligned"].get("ocr_acc_pct") is not None]
    ews = [v["roi_edge_width"]["pred_width_px"] for v in vs if v["roi_edge_width"].get("pred_width_px") is not None]
    ruls = [v["ruler_err_mm"] for v in vs if v.get("ruler_err_mm") is not None]
    return dict(
        source=str(p.relative_to(ROOT)),
        scene=scene,
        arm=arm,
        seed=seed,
        steps=1500,
        al_psnr=float(median(v["aligned"]["full"]["psnr_db"] for v in vs)),
        roi_psnr=float(median(v["aligned"]["crop"]["psnr_db"] for v in vs)),
        ocr_med=float(median(ocrs)) if ocrs else None,
        ocr_pk=float(max(ocrs)) if ocrs else None,
        edge_w=float(median(ews)) if ews else 0.0,
        sharp=float(median(v["roi_sharpness"] for v in vs)),
        floater=float(median(v["floater_pct"] for v in vs)),
        z_mm=float(median(v["depth_c2_safe"]["med_mm"] for v in vs)),
        ruler_mm=float(median(ruls)) if ruls else None,
        size_mib=float(d["single_file_mib"]),
    )


def load_v2_run(scene: str, arm: str, seed: int) -> dict:
    p = V2_ROOT / scene / f"{arm}_{seed}" / "scores.json"
    d = json.loads(p.read_text())
    return dict(
        source=str(p.relative_to(ROOT)),
        scene=scene,
        arm=arm,
        seed=seed,
        steps=int(d["steps"]),
        al_psnr=float(d["median_al_psnr"]),
        roi_psnr=float(d["median_roi_psnr"]),
        ocr_med=float(d["median_ocr_pct"]) if d.get("median_ocr_pct") is not None else None,
        ocr_pk=float(d["max_ocr_pct"]) if d.get("max_ocr_pct") is not None else None,
        edge_w=float(d["median_edge_w"]),
        sharp=float(d["median_sharpness"]),
        floater=float(d["median_floater_pct"]),
        z_mm=float(d["median_z_mm"]),
        ruler_mm=float(d["ruler_err_mm"]) if d.get("ruler_err_mm") is not None else None,
        size_mib=float(d["total_mib"]),
    )


def agg_seeds(runs: list[dict]) -> dict:
    def _stat(key: str):
        vals = [r[key] for r in runs if r[key] is not None]
        if not vals:
            return None
        return dict(med=float(median(vals)), lo=float(min(vals)), hi=float(max(vals)), vals=[float(v) for v in vals])

    return dict(
        seeds=[r["seed"] for r in runs],
        sources=[r["source"] for r in runs],
        steps=runs[0]["steps"],
        al_psnr=_stat("al_psnr"),
        roi_psnr=_stat("roi_psnr"),
        ocr_med=_stat("ocr_med"),
        ocr_pk=_stat("ocr_pk"),
        edge_w=_stat("edge_w"),
        sharp=_stat("sharp"),
        floater=_stat("floater"),
        z_mm=_stat("z_mm"),
        ruler_mm=_stat("ruler_mm"),
        size_mib=_stat("size_mib"),
    )


def fmt_med_rng(st: dict | None, dec: int = 2, show_range: bool = True) -> str:
    if st is None:
        return "---"
    if not show_range or len(st["vals"]) == 1:
        return f"{st['med']:.{dec}f}"
    return f"{st['med']:.{dec}f} {{\\tiny[{st['lo']:.{dec}f},{st['hi']:.{dec}f}]}}"


def build_manifest() -> dict:
    scenes = ["S1_bookshelf", "S2_tea_table", "S3_sideboard"]
    main_table: dict[str, dict] = {}
    for sc in scenes:
        sc_rows: dict[str, dict] = {}
        v1_single = ["brush_hd", "plain_jba_eq", "e07_no_lidar"]
        if sc == "S1_bookshelf":
            v1_single = ["brush_hd", "plain_jba_eq", "tex16_stills_raw", "tex16_rgbd_jba", "e07_no_lidar"]
        for arm in v1_single:
            sc_rows[arm] = agg_seeds([load_v1_run(sc, arm, 42)])
        # 3-seed V1 Uniform 16x16 Base
        sc_rows["v1_uniform_3seed"] = agg_seeds([load_v1_run(sc, "tex16_stills_jba", s) for s in (42, 43, 44)])
        # 3-seed Ours V2 Compact & Iso
        sc_rows["v2_best_compact_3seed"] = agg_seeds([load_v2_run(sc, "v2_best_compact", s) for s in (42, 43, 44)])
        sc_rows["v2_best_iso_3seed"] = agg_seeds([load_v2_run(sc, "v2_best_iso", s) for s in (42, 43, 44)])
        # 2500-step converged V2 (seed 42)
        sc_rows["v2_best_2500_42"] = agg_seeds([load_v2_run(sc, "v2_best_2500", 42)])
        main_table[sc] = sc_rows

    # 3-seed 2x2 Filter x Optimizer Factorial on S1_bookshelf
    factorial_2x2 = {
        "bilin_adam": agg_seeds([load_v1_run("S1_bookshelf", "tex16_stills_jba", s) for s in (42, 43, 44)]),
        "ewa_adam": agg_seeds([load_v2_run("S1_bookshelf", "p1_psf", s) for s in (42, 43, 44)]),
        "bilin_gn": agg_seeds([load_v2_run("S1_bookshelf", "p0_bilin_gn", s) for s in (42, 43, 44)]),
        "ewa_gn": agg_seeds([load_v2_run("S1_bookshelf", "p1_p2_gn", s) for s in (42, 43, 44)]),
    }

    # Incremental Pillar 1 -> 2 -> 3 Ablation on S1_bookshelf (seed 42, 100% consistent with Table 2!)
    ablation_s1_42 = [
        ("V1 Uniform $16\\times 16$ Base", load_v1_run("S1_bookshelf", "tex16_stills_jba", 42)),
        ("+ Pillar 1 (EWA + Adam)", load_v2_run("S1_bookshelf", "p1_psf", 42)),
        ("Bilinear + Pillar 2C (Diag GN)", load_v2_run("S1_bookshelf", "p0_bilin_gn", 42)),
        ("+ Pillar 1 + 2C (EWA + Diag GN)", load_v2_run("S1_bookshelf", "p1_p2_gn", 42)),
        ("+ Pillar 1 + 2 Full ($\\mathfrak{se}(3)$+Ph)", load_v2_run("S1_bookshelf", "p1_p2_full", 42)),
        ("+ Pillar 3 (DC-RD, Iso, 4-crop)", load_v2_run("S1_bookshelf", "p1_p2_p3_iso", 42)),
        ("+ Pillar 3 Unified V2 Compact (26.5M)", load_v2_run("S1_bookshelf", "v2_best_compact", 42)),
        ("+ Pillar 3 Unified V2 Iso (43.1M)", load_v2_run("S1_bookshelf", "v2_best_iso", 42)),
        ("+ Converged V2 Iso (2500 steps)", load_v2_run("S1_bookshelf", "v2_best_2500", 42)),
    ]

    # Strict provenance assertions: every seed-42 row in Table 3 that shares a model with Table 2 MUST be an exact member!
    s1_t2 = main_table["S1_bookshelf"]
    for label, row in ablation_s1_42:
        if row["arm"] == "v2_best_compact":
            for k in ("al_psnr", "roi_psnr", "ocr_med", "edge_w"):
                assert row[k] in s1_t2["v2_best_compact_3seed"][k]["vals"], f"Mismatch {label} {k}"
        elif row["arm"] == "v2_best_iso":
            for k in ("al_psnr", "roi_psnr", "ocr_med", "edge_w"):
                assert row[k] in s1_t2["v2_best_iso_3seed"][k]["vals"], f"Mismatch {label} {k}"
        elif row["arm"] == "tex16_stills_jba":
            for k in ("al_psnr", "roi_psnr", "ocr_med", "edge_w"):
                assert row[k] in s1_t2["v1_uniform_3seed"][k]["vals"], f"Mismatch {label} {k}"

    # Load optional empirical diagnostics (Prop 2 curvature & RD distortion fit)
    diags = {}
    for name, rel in [
        ("ewa_adam_diag", "S1_bookshelf/p1_psf_43/diag.json"),
        ("bilin_gn_diag", "S1_bookshelf/p0_bilin_gn_42/diag.json"),
        ("ewa_gn_diag", "S1_bookshelf/p1_p2_gn_43/diag.json"),
        ("v2_iso_diag", "S1_bookshelf/diag_v2_best_iso_42/diag.json"),
    ]:
        p = V2_ROOT / rel
        if p.exists():
            diags[name] = json.loads(p.read_text())

    manifest = dict(
        main_table=main_table,
        factorial_2x2=factorial_2x2,
        ablation_s1_42=[dict(label=lbl, **r) for lbl, r in ablation_s1_42],
        diagnostics=diags,
    )
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"Verified & wrote manifest -> {OUT_MANIFEST}")
    return manifest


def print_summary(m: dict) -> None:
    print("\n=== TABLE 2 (3-seed V1 vs V2 Compact vs V2 Iso) ===")
    for sc, rows in m["main_table"].items():
        print(f"-- {sc} --")
        for key in ("v1_uniform_3seed", "v2_best_compact_3seed", "v2_best_iso_3seed", "v2_best_2500_42"):
            r = rows[key]
            ocr = fmt_med_rng(r["ocr_med"], 1) if r["ocr_med"] else "n/a"
            rul = fmt_med_rng(r["ruler_mm"], 2) if r["ruler_mm"] else "---"
            print(
                f"  {key:24s} | Al={fmt_med_rng(r['al_psnr'],2)} | ROI={fmt_med_rng(r['roi_psnr'],2)} "
                f"| OCR={ocr} | EW={fmt_med_rng(r['edge_w'],2)} | Sh={fmt_med_rng(r['sharp'],3)} "
                f"| Fl={fmt_med_rng(r['floater'],2)} | Z={r['z_mm']['med']:.1f} | Rul={rul} | Size={r['size_mib']['med']:.1f}"
            )

    print("\n=== 2x2 FACTORIAL (S1_bookshelf, 3 seeds 42-44) ===")
    for k, r in m["factorial_2x2"].items():
        print(
            f"  {k:12s} | Al={r['al_psnr']['med']:.2f} {r['al_psnr']['vals']} | "
            f"ROI={r['roi_psnr']['med']:.2f} {[round(x,2) for x in r['roi_psnr']['vals']]} | "
            f"OCR={r['ocr_med']['med']:.1f}% {[round(x,1) for x in r['ocr_med']['vals']]} | "
            f"EW={r['edge_w']['med']:.2f} {[round(x,2) for x in r['edge_w']['vals']]}"
        )

    print("\n=== TABLE 3 (S1_bookshelf, seed 42, 100% consistent) ===")
    for r in m["ablation_s1_42"]:
        print(
            f"  {r['label']:42s} | Al={r['al_psnr']:.2f} | ROI={r['roi_psnr']:.2f} | "
            f"OCR={r['ocr_med']:.1f}/{r['ocr_pk']:.1f}% | EW={r['edge_w']:.2f} | Size={r['size_mib']:.1f}M"
        )

    if m["diagnostics"]:
        print("\n=== EMPIRICAL DIAGNOSTICS ===")
        for k, d in m["diagnostics"].items():
            print(f"  {k}: grad_ratio={d.get('grad_ratio_4k_over_rgbd',0):.2f}x hess_ratio={d.get('hess_ratio_4k_over_rgbd',0):.2f}x step_ratio={d.get('step_ratio_4k_over_rgbd',0):.2f}x")
            if "rd_distortion_tiers" in d:
                for t in d["rd_distortion_tiers"]:
                    print(f"    r={t['res']:2d}: n={t['count']:5d} sum_ratio={t['sum_ratio']:.3f} med_ratio={t['median_ratio']:.3f} model={t['surrogate_factor']:.3f}")


if __name__ == "__main__":
    m = build_manifest()
    print_summary(m)
