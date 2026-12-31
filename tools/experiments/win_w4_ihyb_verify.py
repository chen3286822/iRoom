"""W4 Part 1: Cross-platform `.ihyb` v1 verification & cold-load benchmark on Windows.

Reads Mac-exported `iRoom-data/mac/p4_hybrid_system_20261230/*.ihyb` (read-only),
validates SHA-256, embedded IRGS v3 background, contiguous section offsets, chart PNG/JPEG
payloads, byte-level equality with Mac `p4_hybrid_system.json`, and measures 5x cold-load latency.
"""
from __future__ import annotations

import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.experiments.hybrid_container import load_hybrid_ihyb, validate_hybrid_ihyb

DATA_ROOT = Path(r"D:\GitProjects\iRoom-data")
MAC_P4_DIR = DATA_ROOT / "mac" / "p4_hybrid_system_20261230"
OUT_PATH = DATA_ROOT / "win" / "rtx3070_baseline_20261230" / "ihyb_cross_platform_verify.json"


def verify_scene(entry: dict[str, Any], runs: int = 5) -> dict[str, Any]:
    scene = str(entry["scene"])
    ihyb_file = str(entry["ihyb_file"])
    ihyb_path = MAC_P4_DIR / scene / ihyb_file
    if not ihyb_path.is_file():
        raise FileNotFoundError(f"Missing .ihyb file: {ihyb_path}")

    val = validate_hybrid_ihyb(ihyb_path)
    load_ms_runs: list[float] = []
    last_info: dict[str, Any] | None = None
    chart_summaries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as td:
        bg_out = Path(td) / f"{scene}_bg_v3.splat"
        for i in range(runs):
            t0 = time.perf_counter()
            info, charts = load_hybrid_ihyb(ihyb_path, extract_bg_splat_path=bg_out)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            load_ms_runs.append(round(wall_ms, 2))
            last_info = info
            if i == 0:
                for ch in charts:
                    chart_summaries.append({
                        "chart_id": int(ch.chart_id),
                        "rgb_shape": list(ch.rgb.shape) if ch.rgb is not None else None,
                        "mask_shape": list(ch.mask.shape) if ch.mask is not None else None,
                        "mask_nonzero": int(ch.mask.sum()) if ch.mask is not None else 0,
                    })

    assert last_info is not None
    bg_val = last_info.get("extracted_bg_validation", {})
    checks = {
        "sha256_match_mac": val["sha256"] == str(entry["sha256"]),
        "bg_count_match": int(val["bg_count"]) == int(entry["bg_count"]),
        "num_charts_match": int(val["num_charts"]) == int(entry["num_charts"]),
        "overhead_bytes_match": int(val["overhead_bytes"]) == int(entry["overhead_bytes"]),
        "bg_irgs_v3_valid": int(bg_val.get("version", -1)) == 3 and int(bg_val.get("count", -1)) == int(entry["bg_count"]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Cross-platform check failed for {scene}: {checks}")

    return {
        "scene": scene,
        "ihyb_file": ihyb_file,
        "ihyb_path_rel": f"mac/p4_hybrid_system_20261230/{scene}/{ihyb_file}",
        "file_bytes": val["file_bytes"],
        "total_mib": round(val["total_mib"], 4),
        "bg_mib": round(val["bg_mib"], 4),
        "atlas_mib": round(val["atlas_mib"], 4),
        "overhead_bytes": val["overhead_bytes"],
        "num_charts": val["num_charts"],
        "bg_count": val["bg_count"],
        "bg_has_sh3": val["bg_has_sh3"],
        "bg_tex_res": val["bg_tex_res"],
        "sha256": val["sha256"],
        "mac_sha256": str(entry["sha256"]),
        "extracted_bg_validation": bg_val,
        "charts": chart_summaries,
        "checks": checks,
        "all_passed": all(checks.values()),
        "load_ms_runs": load_ms_runs,
        "load_ms_median": round(float(statistics.median(load_ms_runs)), 2),
        "load_ms_min": round(float(min(load_ms_runs)), 2),
        "load_ms_max": round(float(max(load_ms_runs)), 2),
        "mac_load_ms": float(entry["load_ms"]),
    }


def main() -> int:
    mac_meta = json.loads((MAC_P4_DIR / "p4_hybrid_system.json").read_text(encoding="utf-8"))
    results = [verify_scene(entry, runs=5) for entry in mac_meta["ihyb"]]
    report = {
        "task": "W4_part1_ihyb_cross_platform_verify",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "source_manifest": "mac/p4_hybrid_system_20261230/p4_hybrid_system.json",
        "runs_per_scene": 5,
        "all_scenes_passed": all(r["all_passed"] for r in results),
        "scenes": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print(
            f"[IHYB OK] {r['scene']:13s} {r['total_mib']:.3f} MiB | charts={r['num_charts']} bg={r['bg_count']} "
            f"| sha256_match={r['checks']['sha256_match_mac']} "
            f"| win_load_med={r['load_ms_median']:.2f} ms (mac={r['mac_load_ms']:.2f} ms)"
        )
    print(f"Report written -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
