"""Restore N1–N8 into a new private run and verify with Studio. No training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from tools.studio.check_capture import inspect_scan


def inspect(data, out):
    manifests = sorted((data / "datasets").glob("N[1-8]_*/raw/*.iroomscan.chunks.json"))
    if [m.parents[1].name[:2] for m in manifests] != [f"N{i}" for i in range(1, 9)]:
        raise ValueError("Expected one manifest per scene, N1–N8")
    out.mkdir(parents=True, exist_ok=False)
    for manifest in manifests:
        scene = manifest.parents[1].name
        meta = json.loads(manifest.read_bytes())
        scan = out / f"{scene}.iroomscan"
        subprocess.run([sys.executable, data / "scripts/chunks.py", "reassemble",
                        manifest, scan], check=True)
        stats = inspect_scan(scan)
        with zipfile.ZipFile(scan) as source:
            rows = json.loads(source.read("capture.json"))["frames"]
        dt = np.diff([row["timestamp"] for row in rows])
        stats.update(scene=scene, sha256=meta["sha256"], parts=len(meta["parts"]),
                     manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                     size=scan.stat().st_size, duration_s=float(dt.sum()),
                     rgbd_gap_s_p50_p95_max=np.percentile(dt, [50, 95, 100]).tolist())
        (out / f"{scene}.capture.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(scene, stats["rgbd"], stats["stills"], stats["rgbd_gap_s_p50_p95_max"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    inspect(args.data.resolve(), args.out.resolve())
