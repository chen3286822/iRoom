"""Propose private annotation views using capture metadata only, never model results."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np


def path_candidate(rows, centers):
    """Rank consecutive 30-keyframe segments; this cannot certify a smooth path."""
    times = np.array([r["timestamp"] for r in rows])
    windows = []
    for start in range(len(rows) - 29):
        end = start + 30
        if not all(all(r["imu"].values()) for r in rows[start:end]):
            continue
        dt = np.diff(times[start:end])
        steps = np.linalg.norm(np.diff(centers[start:end], axis=0), axis=1)
        if steps.sum() == 0:
            continue
        speed = steps / dt
        direct = np.linalg.norm(centers[end-1] - centers[start]) / steps.sum()
        cv = speed.std() / speed.mean()
        stats = dict(duration_s=float(dt.sum()), max_gap_s=float(dt.max()),
                     length_m=float(steps.sum()), direct_ratio=float(direct), speed_cv=float(cv))
        windows.append(((dt.max(), cv + 1 - direct, start), stats))
    if not windows:
        raise ValueError("No moving, synchronized 30-frame window")
    (_, _, start), stats = min(windows)
    return list(range(start, start + 30)), stats


def propose(rows):
    poses = np.array([r["pose"] for r in rows]).reshape(-1, 4, 4).transpose(0, 2, 1)
    centers = poses[:, :3, 3]
    path, stats = path_candidate(rows, centers)
    keep = [i for i, row in enumerate(rows) if all(row["imu"].values())
            and not path[0]-1 <= i <= path[-1]+1]
    views = []
    for section in np.array_split(keep, 12):
        for i in sorted(section.tolist(), key=lambda k: -rows[k]["sharpness"]):
            if all(abs(i-j) > 1 and np.linalg.norm(centers[i]-centers[j]) >= .03
                   for j in views + path):
                views.append(i)
                break

    held = set(views + path)
    guard = {j for i in held for j in (i-1, i+1) if 0 <= j < len(rows)} - held
    # A still is an independent exposure, not necessarily closest to its trigger.
    refs = [obs for i in sorted(held) for obs in (rows[i], rows[i].get("still")) if obs]
    ref_poses = np.array([r["pose"] for r in refs]).reshape(-1, 4, 4).transpose(0, 2, 1)
    times = np.array([r["timestamp"] for r in rows])

    def unsafe(obs):
        if not all(obs["imu"].values()):
            return True
        if int(np.argmin(abs(times - obs["timestamp"]))) in held | guard:
            return True
        pose = np.array(obs["pose"]).reshape(4, 4).T
        dist = np.linalg.norm(ref_poses[:, :3, 3] - pose[:3, 3], axis=1)
        trace = (ref_poses[:, :3, :3] * pose[:3, :3]).sum(axis=(1, 2))
        return bool(np.any((dist < .03) & (trace > 1 + 2*np.cos(np.deg2rad(3)))))

    # Keep trigger and still together even for importers that auto-include stills.
    pool = [i for i, r in enumerate(rows) if i not in held | guard and not unsafe(r)
            and ("still" not in r or not unsafe(r["still"]))]
    excluded = sorted(set(range(len(rows))) - held - set(pool))
    return dict(status="draft_not_for_training", views=views, path=path, path_stats=stats,
                guard=sorted(guard), excluded=excluded, candidate_pool=pool,
                pool_still_triggers=[i for i in pool if "still" in rows[i]])


def prepare(scan, folder):
    meta = json.loads(scan.with_suffix(".capture.json").read_bytes())
    if hashlib.sha256(scan.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError(f"Capture changed: {scan.name}")
    folder.mkdir()
    with zipfile.ZipFile(scan) as source:
        rows = json.loads(source.read("capture.json"))["frames"]
        draft = propose(rows)
        draft["scan_sha256"] = meta["sha256"]
        labels = []
        for i in draft["views"]:
            name = rows[i]["photo"] + ".jpg"
            payload = source.read("images/" + name)
            (folder / name).write_bytes(payload)
            labels.append(dict(frame=i, image=name, sha256=hashlib.sha256(payload).hexdigest(),
                               clear=None, roi_xyxy=None, rotate_ccw=None, gt_text=None,
                               negative=None, notes=""))
    for name, value in [("draft", draft), ("annotations", labels)]:
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2), encoding="utf-8")
    print(scan.stem, len(labels), len(draft["candidate_pool"]), len(draft["pool_still_triggers"]),
          draft["path"][0], {k: round(v, 3) for k, v in draft["path_stats"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for scan in sorted(args.run.glob("N[1-8]_*.iroomscan")):
        prepare(scan, args.out / scan.stem)
