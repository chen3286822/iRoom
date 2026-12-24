"""Offline geometry diagnostic for paired RGB-D and still images, using pycolmap 3.13."""
import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from tools.studio.check_capture import inspect_scan


def features(sift, data):
    with Image.open(io.BytesIO(data)) as image:
        w, h = image.size
        size = (1200, round(1200*h/w))
        gray = image.convert("L").resize(size, Image.Resampling.LANCZOS)
    keys, desc = sift.extract(np.asarray(gray))
    # COLMAP uses pixel centers at half-integer coordinates.
    return keys[:, :2] * ([w, h] / np.array(size)), desc


def matches(a, b):
    """Reciprocal nearest neighbors passing the ratio test in both directions."""
    if min(len(a), len(b)) < 2:
        return np.empty(0, int), np.empty(0, int)
    dist = np.maximum(0, (a*a).sum(1)[:, None] + (b*b).sum(1) - 2*(a @ b.T))

    def nearest(d):
        best = d.argmin(1)
        first, second = np.partition(d, 1, axis=1)[:, :2].T
        return best, first < 0.75**2 * second

    j, good = nearest(dist)
    back, valid = nearest(dist.T)
    i = np.flatnonzero(good & valid[j] & (back[j] == np.arange(len(j))))
    return i, j[i]


def reliable_depth(frame, raw, xy):
    w, h = frame["depthWidth"], frame["depthHeight"]
    depth = np.frombuffer(raw, "<f4", w*h).reshape(h, w)
    conf = np.frombuffer(raw, "u1", w*h, 4*w*h).reshape(h, w)
    x, y = np.floor(xy * [w/frame["width"], h/frame["height"]]).astype(int).T
    idx = np.flatnonzero((x > 0) & (y > 0) & (x < w-1) & (y < h-1))
    patch = np.lib.stride_tricks.sliding_window_view(depth, (3, 3))[y[idx]-1, x[idx]-1]
    z = patch[:, 1, 1]
    good = (conf[y[idx], x[idx]] == 2) & (z >= .25) & (z <= 6.5)
    good &= np.isfinite(patch).all((1, 2)) & (np.ptp(patch, (1, 2)) <= np.maximum(.03, .03*z))
    return idx[good], z[good]


def compare(frame, xy, target, depth):
    still = frame["still"]
    pose = np.array(frame["pose"]).reshape(4, 4).T
    other = np.array(still["pose"]).reshape(4, 4).T
    transform = np.linalg.solve(other, pose)
    k = frame["intrinsics"]
    x, y = xy.T
    points = np.column_stack(((x-k[6])/k[0], (k[7]-y)/k[4], -np.ones(len(x)))) * depth[:, None]
    moved = points @ transform[:3, :3].T + transform[:3, 3]
    visible = moved[:, 2] < -1e-6

    def residual(p):
        k = still["intrinsics"]
        u, v, z = p[visible].T
        projected = np.column_stack((k[6]-k[0]*u/z, k[7]+k[4]*v/z))
        return np.linalg.norm(projected-target[visible], axis=1)

    angle = np.degrees(np.arccos(np.clip((np.trace(transform[:3, :3])-1)/2, -1, 1)))
    baseline = np.linalg.norm(transform[:3, 3])
    result = dict(count=int(visible.sum()), motion="large" if baseline >= .02 or angle >= 2 else "small")
    if result["count"] >= 12:
        result.update(pose_px=float(np.median(residual(moved))),
                      stationary_px=float(np.median(residual(points))))
    return result


def reference(rows, index, nearest):
    if not nearest:
        return index
    stamp = rows[index]["still"]["timestamp"]
    return min(range(len(rows)), key=lambda i: abs(rows[i]["timestamp"] - stamp))


def analyze(path, nearest=False):
    import pycolmap

    inspect_scan(path)
    options = pycolmap.FeatureExtractionOptions()
    options.sift.first_octave = 0
    options.sift.max_num_features = 1500
    options.sift.max_num_orientations = 1
    sift = pycolmap.Sift(options, pycolmap.Device.cpu)
    pairs = []
    with zipfile.ZipFile(path) as z:
        rows = json.loads(z.read("capture.json"))["frames"]
        for index, frame in enumerate(rows):
            if "still" not in frame:
                continue
            ref = reference(rows, index, nearest)
            still_stem = frame["photo"]
            frame = dict(rows[ref], still=frame["still"])
            stem = frame["photo"]
            src, a = features(sift, z.read(f"images/{stem}.jpg"))
            dst, b = features(sift, z.read(f"stills/{still_stem}.jpg"))
            i, j = matches(a, b)
            idx, depth = reliable_depth(frame, z.read(f"depth/{stem}.bin"), src[i])
            result = compare(frame, src[i[idx]], dst[j[idx]], depth)
            result.update(linked_index=index, reference_index=ref)
            pairs.append(result)
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--nearest", action="store_true",
                        help="Compare against the closest RGB-D timestamp instead of the linked keyframe")
    args = parser.parse_args()
    print(json.dumps([analyze(p, args.nearest) for p in args.sources], indent=2))
