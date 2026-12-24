"""Inspect a private RGB-D v2 scan locally without training or retaining its contents."""
import argparse
import json
import statistics
import struct
import tempfile
from pathlib import Path

from tools.splat.prepare_from_zip import convert_zip
from tools.studio.scan import unpack


def inspect_scan(source):
    with tempfile.TemporaryDirectory() as tmp:
        archive = source
        if source.suffix.lower() == ".iroomscan":
            archive = Path(tmp) / "frames.zip"
            unpack(source, archive)
        folder = Path(tmp) / "dataset"
        convert_zip(archive, folder)
        data = json.loads((folder / "capture.json").read_bytes())
        result = {}
        for channel, count in data["motion"].items():
            stats = result[channel] = {"samples": count}
            if count < 2:
                continue
            raw = (folder / f"imu/{channel}.bin").read_bytes()
            times = [v[0] for v in struct.iter_unpack("<dfff", raw)]
            steps = [b-a for a, b in zip(times, times[1:])]
            stats.update(median_hz=round(1/statistics.median(steps), 1),
                         max_gap_ms=round(1000*max(steps), 2), gaps_over_40ms=sum(s > 0.04 for s in steps))
        for name, rows in (("rgbd", data["frames"]),
                           ("stills", [f["still"] for f in data["frames"] if "still" in f])):
            missing = [i for i, row in enumerate(rows) if not all(row["imu"].values())]
            result[name] = dict(count=len(rows), synced=len(rows)-len(missing), missing_indices=missing,
                                resolutions=sorted({f"{r['width']}x{r['height']}" for r in rows}))
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    print(json.dumps(inspect_scan(parser.parse_args().source), indent=2))
