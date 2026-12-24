"""Read-only M2 diagnostic. ARKit poses are not independent hardware clock references."""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np

from tools.studio.check_capture import inspect_scan


SHIFTS_MS = np.arange(-80, 81)
MIN_PAIRS = 12


def gyro_path(t, rate):
    """Quaternion at each sample, integrated in device coordinates with midpoint rates."""
    delta = (rate[1:] + rate[:-1]) * np.diff(t)[:, None] / 2
    angles = np.linalg.norm(delta, axis=1)
    xyz = delta * (0.5 * np.sinc(angles / (2 * np.pi)))[:, None]
    path = np.empty((len(t), 4))
    path[0] = (1, 0, 0, 0)
    for i, (w, (x, y, z)) in enumerate(zip(np.cos(angles / 2), xyz)):
        a, b, c, d = path[i]
        path[i+1] = (a*w-b*x-c*y-d*z, a*x+b*w+c*z-d*y,
                     a*y-b*z+c*w+d*x, a*z+b*y-c*x+d*w)
    return path


def timing(times, rotations, t, rate):
    """Positive shift means comparing a frame at T to gyro at T + shift."""
    if len(times) < 2 or len(t) < 2:
        return {"status": "insufficient_data", "pairs": 0}
    rel = rotations[:-1].transpose(0, 2, 1) @ rotations[1:]
    angles = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2)-1)/2, -1, 1)))
    # Every candidate uses the same pairs. Never extrapolate or bridge a sensor gap.
    lo = np.searchsorted(t, times[:-1] + SHIFTS_MS[0]/1000, side="right")-1
    hi = np.searchsorted(t, times[1:] + SHIFTS_MS[-1]/1000)
    gaps = np.r_[0, np.cumsum(np.diff(t) > 0.04)]
    keep = (np.diff(times) > 0) & (np.diff(times) <= 0.5) & (angles >= 2)
    keep &= (lo >= 0) & (hi < len(t))
    indices = np.flatnonzero(keep)
    indices = indices[gaps[lo[indices]] == gaps[hi[indices]]]
    report = {"pairs": len(indices), "status": "insufficient_motion"}
    if len(indices) < MIN_PAIRS:
        return report
    path = gyro_path(t, rate)
    def orientation(ts):
        q = np.stack([np.interp(ts, t, component) for component in path.T], axis=-1)
        return q / np.linalg.norm(q, axis=-1, keepdims=True)
    a = orientation(times[indices, None] + SHIFTS_MS / 1000)
    b = orientation(times[indices+1, None] + SHIFTS_MS / 1000)
    gyro = np.degrees(2 * np.arccos(np.clip(abs((a*b).sum(axis=-1)), 0, 1)))
    errors = abs(gyro - angles[indices, None])
    middle = (times[0] + times[-1])/2
    early = times[indices+1] <= middle
    late = times[indices] >= middle
    zero = len(SHIFTS_MS)//2

    def fit(mask):
        result = {"pairs": int(mask.sum())}
        if result["pairs"] < MIN_PAIRS:
            return result
        curve = np.median(errors[mask], axis=0)
        best = int(curve.argmin())
        result["zero_deg"] = round(float(curve[zero]), 5)
        result["best_deg"] = round(float(curve[best]), 5)
        if best in (0, len(curve)-1) or np.ptp(curve) < 0.01:
            result["status"] = "boundary_or_flat"
        else:
            result["shift_ms"] = int(SHIFTS_MS[best])
        return result

    report.update(full=fit(np.ones(len(indices), dtype=bool)), early=fit(early), late=fit(late))
    if all("shift_ms" in report[k] for k in ("early", "late")):
        shift = report["early"]["shift_ms"]
        report["late"]["early_shift_deg"] = round(float(np.median(errors[late, zero+shift])), 5)
        report["status"] = "exploratory_only"
    else:
        report["status"] = "insufficient_split_evidence"
    return report


def analyze(source):
    # Check v2 envelope, calibration, windows and binary lengths before reading samples.
    checked = inspect_scan(source)
    with zipfile.ZipFile(source) as archive:
        rows = json.loads(archive.read("capture.json"))["frames"]
        raw = archive.read("imu/gyro.bin") if checked["gyro"]["samples"] else b""
    samples = np.frombuffer(raw, dtype=[("t", "<f8"), ("rate", "<f4", 3)])
    poses = np.array([r["pose"] for r in rows], dtype=float).reshape(-1, 4, 4).transpose(0, 2, 1)
    times = np.array([r["timestamp"] for r in rows])
    result = timing(times, poses[:, :3, :3], samples["t"], samples["rate"].astype(float))
    stills = [(r, r["still"]) for r in rows if "still" in r]
    result["frames"] = len(rows)
    result["stills"] = len(stills)
    if stills:
        # The linked RGB-D keyframe is not the instant when ARKit was asked for a still.
        delays = [(s["timestamp"]-r["timestamp"])*1000 for r, s in stills]
        result["still_minus_keyframe_ms_p50_p95"] = np.percentile(delays, [50, 95]).round(2).tolist()
        result["distinct_still_poses"] = sum(r["pose"] != s["pose"] for r, s in stills)
        result["distinct_still_intrinsics"] = sum(r["intrinsics"] != s["intrinsics"] for r, s in stills)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([analyze(p) for p in args.sources], indent=2))
