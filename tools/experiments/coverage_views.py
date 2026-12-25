"""E01 development selection. Only eligible training candidates enter the selector."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from tools.experiments.mac_poses import materialize, split
from tools.splat.prepare_from_zip import convert_zip
from tools.studio.scan import unpack


def surface(root, row):
    w, h = row["depthWidth"], row["depthHeight"]
    raw = (root/"depth"/(row["photo"]+".bin")).read_bytes()
    depth = np.frombuffer(raw, "<f4", w*h).reshape(h, w)
    conf = np.frombuffer(raw, "u1", w*h, 4*w*h).reshape(h, w)
    y, x = np.where((conf == 2) & (depth >= .25) & (depth <= 6.5))
    z = depth[y, x]
    u, v = (x+.5)*row["width"]/w, (y+.5)*row["height"]/h
    k = row["intrinsics"]
    rays = np.column_stack(((u-k[6])/k[0], (k[7]-v)/k[4], -np.ones(len(x))))
    pose = np.array(row["pose"]).reshape(4, 4).T
    xyz = (rays*z[:, None]) @ pose[:3, :3].T + pose[:3, 3]
    # Pack signed 8 cm cell coordinates without mixing axes.
    cells = np.floor(xyz/.08).astype(np.int64) + 2**20
    if np.any((cells < 0) | (cells >= 2**21)):
        raise ValueError("Coordinates outside experimental grid")
    keys = (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]
    ids, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    mean_depth = np.bincount(inverse.ravel(), weights=z)/counts
    return ids, np.sqrt(counts)/np.maximum(1., mean_depth)


def greedy(views, budget, initial=()):
    if len(views) < budget or len(initial) > budget or len(set(initial)) != len(initial):
        raise ValueError("Invalid budget or repeated initial view")
    keys = np.unique(np.concatenate([v[0] for v in views.values()]))
    remaining = {i: (np.searchsorted(keys, v[0]), v[1]) for i, v in sorted(views.items())}
    counts = np.zeros(len(keys), dtype=np.int32)
    rewards = np.array([1., .55, .2, 0.])
    chosen = []
    while len(chosen) < budget:
        if len(chosen) < len(initial):
            best = initial[len(chosen)]
        else:
            gain = {i: float(np.dot(rewards[np.minimum(counts[idx], 3)], weight))
                    for i, (idx, weight) in remaining.items()}
            best = max(gain, key=gain.get)
        idx, _ = remaining.pop(best)
        counts[idx] += 1
        chosen.append(best)
    return sorted(chosen)


def selection(root, rows, plan):
    pool = sorted(plan["train"] + plan["unused"])
    if set(pool).intersection(plan["evaluation"] + plan["excluded"]) or len(set(pool)) != len(pool):
        raise ValueError("Split overlap")
    baseline = sorted(plan["train"])
    k = len(baseline)
    candidates = {i: surface(root, rows[i]) for i in pool}
    start = (k-k//2)//2
    return dict(uniform=[pool[i] for i in np.linspace(0, len(pool)-1, k).round().astype(int)],
                cover=greedy(candidates, k),
                hybrid=greedy(candidates, k, baseline[start:start+k//2]))


def prepare(source, frozen, out):
    plan = json.loads((frozen/"split.json").read_text())
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != plan["sha256"]:
            raise ValueError("Different capture")
    out.mkdir(mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        archive, root = Path(tmp)/"source.zip", Path(tmp)/"raw"
        unpack(source, archive)
        data = json.loads(convert_zip(archive, root).read_bytes())
        rows = json.loads((root/"capture.json").read_bytes())["frames"]
        if any(plan[k] != v for k, v in split(data["frames"]).items()):
            raise ValueError("Expected frozen M3 split")
        chosen = selection(root, rows, plan)
        (out/"selection.json").write_text(json.dumps(chosen))
        for arm, indices in chosen.items():
            unused = sorted(set(plan["train"] + plan["unused"])-set(indices))
            selected = dict(plan, train=indices, unused=unused, arm=arm)
            materialize(root, data, rows, selected, "train", out/arm, 960)
            (out/f"{arm}.json").write_text(json.dumps(selected, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "frozen", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.frozen, args.out)
