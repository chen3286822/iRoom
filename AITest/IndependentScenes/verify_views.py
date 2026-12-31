"""Independently audit the private drafts, then check N4 QR on unmodified originals."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np


def observations(rows, indices):
    for i in indices:
        yield rows[i]
        if "still" in rows[i]:
            yield rows[i]["still"]


def verify(rows, draft):
    views, path, pool, excluded = (draft[k] for k in ("views", "path", "candidate_pool", "excluded"))
    if sorted(views + path + pool + excluded) != list(range(len(rows))) or not pool:
        raise ValueError("Missing, repeated or invalid frame, or empty training pool")
    if len(views) < 12 or path != list(range(path[0], path[0]+30)):
        raise ValueError("Incomplete holdout")
    if [i for i in pool if "still" in rows[i]] != draft["pool_still_triggers"]:
        raise ValueError("Wrong still list")
    held = views + path
    times = [r["timestamp"] for r in rows]
    for i in held:
        if not all(rows[i]["imu"].values()) or any(abs(i-j) <= 1 for j in pool):
            raise ValueError("Missing holdout IMU or guard")
    min_view = min(np.linalg.norm(np.subtract(rows[i]["pose"][12:15], rows[j]["pose"][12:15]))
                   for i in views for j in held if i != j)
    if min_view < .03:
        raise ValueError("View too close to another view or path")
    refs = [np.reshape(r["pose"], (4, 4), order="F") for r in observations(rows, held)]
    for sample in observations(rows, pool):
        nearest = min(range(len(rows)), key=lambda i: abs(times[i] - sample["timestamp"]))
        if not all(sample["imu"].values()) or any(abs(nearest-i) <= 1 for i in held):
            raise ValueError("Unsafe timestamp or missing IMU")
        pose = np.reshape(sample["pose"], (4, 4), order="F")
        for ref in refs:
            if np.linalg.norm(ref[:3, 3] - pose[:3, 3]) < .03:
                trace = np.trace(ref[:3, :3].T @ pose[:3, :3])
                if np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1))) < 3:
                    raise ValueError("Near-duplicate exposure")
    return float(min_view)


def audit(run, review):
    results = {}
    qr = cv2.QRCodeDetector()
    for folder in sorted(review.glob("N[1-8]_*")):
        scan = run / (folder.name + ".iroomscan")
        draft_file = folder / "draft.json"
        draft = json.loads(draft_file.read_bytes())
        capture = json.loads(scan.with_suffix(".capture.json").read_bytes())
        if capture["sha256"] != draft["scan_sha256"] or capture["sha256"] != hashlib.sha256(scan.read_bytes()).hexdigest():
            raise ValueError("Wrong source")
        labels = json.loads((folder / "annotations.json").read_bytes())
        if [entry["frame"] for entry in labels] != draft["views"]:
            raise ValueError("Annotation list differs from draft")
        with zipfile.ZipFile(scan) as source:
            rows = json.loads(source.read("capture.json"))["frames"]
            minimum = verify(rows, draft)
            result = dict(min_view_m=minimum, draft_sha256=hashlib.sha256(draft_file.read_bytes()).hexdigest(),
                          pool_rgbd=len(draft["candidate_pool"]), pool_4k=len(draft["pool_still_triggers"]),
                          path_stats=draft["path_stats"], capture=capture)
            for entry in labels:
                name = rows[entry["frame"]]["photo"] + ".jpg"
                raw = source.read("images/" + name)
                if (entry["image"] != name or raw != (folder / name).read_bytes()
                        or hashlib.sha256(raw).hexdigest() != entry["sha256"]):
                    raise ValueError("Annotation image mismatch")
                if folder.name.startswith("N4_"):
                    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    _, texts, _, _ = qr.detectAndDecodeMulti(image)
                    result.setdefault("qr_nonempty", {})[entry["frame"]] = sum(bool(s) for s in texts)
        results[folder.name] = result
        print(folder.name, round(minimum, 4), capture["gyro"]["max_gap_ms"],
              capture["accel"]["max_gap_ms"], result.get("qr_nonempty", ""))
    if [name[:2] for name in results] != [f"N{i}" for i in range(1, 9)]:
        raise ValueError("Missing or repeated scene")
    for field in ("size", "parts", "pool_rgbd", "pool_4k"):
        print(field, sum((r if field in r else r["capture"])[field] for r in results.values()))
    with (review / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(dict(opencv=cv2.__version__, scenes=results), stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("review", type=Path)
    args = parser.parse_args()
    audit(args.run, args.review)
