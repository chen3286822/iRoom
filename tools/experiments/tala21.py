"""Training-only native photo tile scores and byte-constrained plane/view selection.

Use an empty, private output root per dataset/configuration. No held-out input is
used by this module. Encoded options are reusable for all budget points.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .e3_multichart_atlas import (
    _ray_hits_any_closer_chart,
    extract_multichart_planes,
    load_colmap_training_data,
    save_multichart_atlas,
    PlaneChart,
)
from .p0_hybrid_ablation import _sharpness_proxy
from .p1_p2_competitors_and_seam import _project_views_onto_chart, bake_multichart_p2
from .stage_b_adaptive_budget import _resize_chart_max_dim

MIB = 1 << 20
ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "artifacts/studio/private_runs"
DIMS = (440, 700, 880, 1100, 1400, 1800, 2200, 2800)


def training_data(scene):
    pts, views = load_colmap_training_data(
        ROOT.parent / "iRoom-data/datasets" / scene / scene / "colmap_full4k"
    )
    planes = extract_multichart_planes(
        pts,
        np.stack([s["cam_c"] for s in views]),
        max_planes=6,
        dist_thresh_m=0.008,
        min_inliers=250,
        texel_mm=0.45,
        max_chart_dim=2800,
        seed=42,
    )
    return planes, views


def single_view(planes, views):
    scores = np.array([_sharpness_proxy(v["image"]) for v in views])
    weights = np.clip(scores / max(np.median(scores), 1e-6), 0.3, 3.0).tolist()
    result = copy.deepcopy(planes)
    for ch in result:
        best = _project_views_onto_chart(ch, planes, views, weights, max_views=1)
        if best:
            ch.rgb, ch.mask = best[0]["rgb"], best[0]["mask"]
        else:
            ch.rgb.fill(0)
            ch.mask.fill(False)
    return result


def bake_options(scene, root):
    planes, views = training_data(scene)
    for dim in DIMS:
        resized = [_resize_chart_max_dim(c, dim) for c in planes]
        for method in ("single", "multi"):
            folder = root / scene / f"{method}_{dim}"
            if (folder / "charts_meta.json").exists():
                continue
            baked = (
                single_view(resized, views)
                if method == "single"
                else bake_multichart_p2(resized, views, "top1")[0]
            )
            info = save_multichart_atlas(baked, folder, jpeg_quality=95)
            print(scene, method, dim, info["disk_bytes"], flush=True)


def native_detail(gray, x, y):
    """Robust native-pixel stroke response, ignoring weak sensor noise."""
    mid = gray[y, x].astype(np.float32)
    responses = []
    for dx, dy in ((1, 0), (0, 1)):
        # Adjacent gradients and two-sided contrast at 1/2/4 source pixels.
        lap = [
            np.abs(2 * mid - gray[y + dy * k, x + dx * k] - gray[y - dy * k, x - dx * k])
            for k in (1, 2, 4)
        ]
        responses.append(np.maximum(0, lap[0] + 0.6 * lap[1] + 0.25 * lap[2] - 22))
    return np.minimum(200, np.maximum(*responses))


def profile_plane(c, planes, views, gray, tile_m=0.10):
    """Sample XYZ for visibility only. All filters run on unresampled 4K stills."""
    step = max(1, round(0.0025 / c.texel_m))
    yy, xx = np.nonzero(c.mask[::step, ::step])
    u, v = (xx * step + 0.5) * c.texel_m, (yy * step + 0.5) * c.texel_m
    pts = c.origin + (u + c.u_min)[:, None] * c.u_axis + (v + c.v_min)[:, None] * c.v_axis
    ij = np.stack([u // tile_m, v // tile_m], axis=1).astype(int)
    cells, ids, counts = np.unique(ij, axis=0, return_inverse=True, return_counts=True)
    ids = ids.ravel()
    n = len(cells)
    if n == 0 or not views:
        raise ValueError("Native scoring needs occupied geometry and training views")
    weights, details, gsds = [], [], []
    for view, image in zip(views, gray, strict=True):
        xc = pts @ view["R"].T + view["t"]
        z = np.maximum(0.12, xc[:, 2])
        x = np.rint(xc[:, 0] * view["fx"] / z + view["cx"]).astype(int)
        y = np.rint(xc[:, 1] * view["fy"] / z + view["cy"]).astype(int)
        ray = view["cam_c"] - pts
        dist = np.linalg.norm(ray, axis=1)
        cosine = (ray @ c.normal) / np.maximum(dist, 1e-6)
        h, w = image.shape
        ii = np.flatnonzero(
            (z > 0.12) & (cosine > 0.35) & (x >= 4) & (x < w - 4) & (y >= 4) & (y < h - 4)
        )
        if len(ii):
            ii = ii[~_ray_hits_any_closer_chart(view["cam_c"], pts[ii], dist[ii], c.chart_id, planes)]
        bins = ids[ii]
        num = np.bincount(bins, minlength=n)
        coverage = num / counts
        gsd = 0.001 * view["fx"] * cosine[ii] / dist[ii]
        px = np.bincount(bins, weights=gsd, minlength=n) / np.maximum(1, num)
        hf = native_detail(image, x[ii], y[ii])
        details.append(np.bincount(bins, weights=hf, minlength=n) / np.maximum(1, num))
        weights.append(coverage * np.minimum(px / 4, 1) ** 2)
        gsds.append(px)
    weights, details, gsds = map(np.asarray, (weights, details, gsds))
    # Use several good views. A single glint should not dominate a tile.
    best = np.argsort(weights * details, axis=0)[-3:]
    w = np.take_along_axis(weights, best, axis=0)
    detail = (w * np.take_along_axis(details, best, axis=0)).sum(0) / np.maximum(0.01, w.sum(0))
    support = np.sqrt(weights.sum(0) / len(views))
    area = counts * (step * c.texel_m) ** 2
    value = detail**1.5 * support * area
    return [
        dict(
            i=int(i),
            j=int(j),
            detail=float(d),
            support=float(s),
            gsd=float(g),
            area=float(a),
            value=float(val),
        )
        for (i, j), d, s, g, a, val in zip(cells, detail, support, gsds.max(0), area, value)
    ]


def profile(scene, root):
    planes, views = training_data(scene)
    gray = [np.asarray(Image.fromarray(v["image"]).convert("L")) for v in views]
    tiles = [profile_plane(c, planes, views, gray) for c in planes]
    folder = root / scene
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "native.json").write_text(json.dumps(tiles))
    for c, ts in zip(planes, tiles, strict=True):
        print(
            scene,
            c.chart_id,
            len(ts),
            np.round(
                [sum(t["value"] for t in ts), max(t["value"] for t in ts), max(t["detail"] for t in ts)],
                4,
            ),
        )


def legacy_solver_check(scene, root):
    from .stage_b_adaptive_budget import (
        allocate_budget_knapsack,
        score_charts_training_utility,
        CAND_TEXEL_MM,
    )

    planes, views = training_data(scene)
    _, utilities, costs = score_charts_training_utility(planes, views, probe_texel_mm=1.2)
    groups = [
        [(c, u, k) for k, (c, u) in enumerate(zip(cs, us, strict=True))]
        for cs, us in zip(costs, utilities, strict=True)
    ]
    report = {}
    for b in (1, 2, 4, 8):
        cap = int(b * MIB * 0.96)
        ids = allocate_budget_knapsack(utilities, costs, cap)
        greedy = (
            sum(cs[k] for cs, k in zip(costs, ids)),
            sum(us[k] for us, k in zip(utilities, ids)),
            ids,
        )
        dp = choose(groups, cap)
        report[b] = {
            name: dict(bytes_est=sol[0], utility=sol[1], mm=[CAND_TEXEL_MM[i] for i in sol[2]])
            for name, sol in (("dp", dp), ("greedy", greedy))
        }
    (root / scene / "legacy_dp.json").write_text(json.dumps(report, indent=2))


def frontier(options):
    """Keep only non-dominated states (bytes, utility, selections)."""
    best = -np.inf
    for item in sorted(options, key=lambda a: (a[0], -a[1])):
        if item[1] > best:
            yield item
            best = item[1]


def choose(rows, cap, greedy=False):
    """Multiple-choice knapsack, exact Pareto DP or greedy on identical candidates."""
    groups = [list(frontier(row)) for row in rows]
    if not groups or not all(groups):
        raise ValueError("Every plane needs at least one candidate")
    if not greedy:
        states = [(0, 0.0, [])]
        for group in groups:
            states = list(
                frontier(
                    (b + c, u + v, path + [key])
                    for b, u, path in states
                    for c, v, key in group
                    if b + c <= cap
                )
            )
        if not states:
            raise ValueError("No feasible allocation")
        return states[-1]
    chosen = [row[0] for row in groups]
    used = sum(s[0] for s in chosen)
    if used > cap:
        raise ValueError("No feasible allocation")
    while True:
        moves = [
            ((v - u) / (c - b), i, (c, v, key))
            for i, (b, u, _) in enumerate(chosen)
            for c, v, key in groups[i]
            if c > b and used + c - b <= cap
        ]
        if not moves:
            return used, sum(t[1] for t in chosen), [t[2] for t in chosen]
        _, i, move = max(moves, key=lambda x: x[0])
        used += move[0] - chosen[i][0]
        chosen[i] = move


def tile_fraction(mask, texel, tiles, tile_m=0.10):
    """Visible physical area of each source tile in this encoded option."""
    integral = (
        np.pad(mask.astype(np.int32), ((1, 0), (1, 0)))
        .cumsum(0, dtype=np.int32)
        .cumsum(1, dtype=np.int32)
    )
    bounds = np.array([[t["i"], t["j"], t["i"] + 1, t["j"] + 1] for t in tiles])
    x, y, r, b = np.minimum(
        np.rint(bounds * tile_m / texel).astype(int), [mask.shape[1], mask.shape[0]] * 2
    ).T
    return (integral[b, r] - integral[b, x] - integral[y, r] + integral[y, x]) * texel**2


def read_options(folder, dims=DIMS, modes=("multi", "single")):
    tiles = json.loads((folder / "native.json").read_text())
    rows = [[] for _ in tiles]
    for dim in dims:
        for mode in modes:
            key = f"{mode}_{dim}"
            d = folder / key
            for i, m in enumerate(json.loads((d / "charts_meta.json").read_text())["charts"]):
                tile = tiles[i]
                with Image.open(d / m["mask"]) as im:
                    area = tile_fraction(np.asarray(im) > 127, m["texel_m"], tile)
                size = sum((d / m[k]).stat().st_size for k in ("jpg", "mask"))
                rows[i].append(dict(key=key, size=size, area=area, mm=m["texel_m"] * 1000, meta=m))
    return rows, tiles


def utilities(rows, tiles):
    """Pool high-frequency tiles in projected pixel area, with diminishing returns."""
    for row, tile in zip(rows, tiles, strict=True):
        gsd = np.array([t["gsd"] for t in tile])
        weight = np.array([t["value"] for t in tile]) * gsd**2
        # Upper tail protects isolated strokes on otherwise uniform planes.
        focus = np.argsort(-weight)[:8]
        w = np.zeros_like(weight)
        w[focus] = weight[focus]
        w += 0.05 * weight + 1e-9
        refs = {o["key"].split("_")[1]: o for o in row if o["key"].startswith("multi_")}
        # The two extra single-view control sizes use the largest available reference.
        largest = max(refs.values(), key=lambda o: o["size"])
        for opt in row:
            multi = refs.get(opt["key"].split("_")[1], largest)
            coverage = np.clip(opt["area"] / np.maximum(multi["area"], 1e-8), 0, 1)
            # Fraction of source bandwidth retained in this sampling grid.
            retained = np.minimum(1.0, 1 / np.maximum(0.001, opt["mm"] * gsd))
            opt["u"] = float(
                np.sum(w * coverage**2 * retained**0.55)
                * np.sqrt(opt["meta"]["inlier_count"] / (1000 * w.sum()))
            )


def plan(rows, budget, policy="joint", greedy=False):
    groups = [
        [
            (o["size"], o["u"], o["key"])
            for o in row
            if policy == "joint" or o["key"].startswith(policy + "_")
        ]
        for row in rows
    ]
    return choose(groups, budget, greedy)


def match_single(rows, target, tolerance=0.001):
    """Maximize single-view utility within 0.1% below the multi-view byte count."""
    import itertools

    groups = [[o for o in row if o["key"].startswith("single_")] for row in rows]
    candidates = (
        (sum(o["size"] for o in opts), sum(o["u"] for o in opts), [o["key"] for o in opts])
        for opts in itertools.product(*groups)
    )
    match = max(
        (s for s in candidates if target * (1 - tolerance) <= s[0] <= target),
        key=lambda s: (s[1], s[0]),
        default=None,
    )
    if match is None:
        raise ValueError(f"No single-view match for {target} bytes, extend the candidate grid")
    return match


def package(scene, paths, dest):
    from .hybrid_container import pack_hybrid_ihyb

    charts, blobs = [], []
    for i, d in enumerate(paths):
        doc = json.loads((d / "charts_meta.json").read_text())
        m = doc["charts"][i]
        if m["chart_id"] != i or doc["jpeg_quality"] != 95:
            raise ValueError("Candidate order/quality mismatch")
        charts.append(PlaneChart.from_meta(m))
        blobs.append(((d / m["jpg"]).read_bytes(), (d / m["mask"]).read_bytes()))
    ply = PRIVATE / "p0_hybrid_matrix_20261230/models" / scene / "cheap_3dgs/model_1000.ply"
    return pack_hybrid_ihyb(ply, charts, dest, encoded=blobs)


def guard_options(rows, tiles, limit):
    """Restrict swings around the largest feasible common dimension.

    Protect detail in close-up views (at least 4 source pixels/mm at the
    median tile). A plane can move at most one grid step in either direction.
    """
    feasible = [
        d
        for d in DIMS
        if sum(next(o["size"] for o in row if o["key"] == f"multi_{d}") for row in rows) <= limit
    ]
    if not feasible:
        raise ValueError("Minimum common resolution exceeds budget")
    fixed = max(feasible)
    k = DIMS.index(fixed)
    guarded = []
    for row, ts in zip(rows, tiles, strict=True):
        close = np.median([t["gsd"] for t in ts]) >= 4.0
        dims = DIMS[max(0, k - int(not close)) : k + 2]
        guarded.append([o for o in row if int(o["key"].split("_")[1]) in dims])
    return fixed, guarded


def allocate(scene, root, guarded=False):
    folder = root / scene
    rows, tiles = read_options(folder)
    utilities(rows, tiles)
    # Small single-view masks can saturate before the requested byte count.
    # Extend only the matched control grid, without changing DP candidates.
    singles = rows
    dest = folder / "guarded" if guarded else folder
    dest.mkdir(exist_ok=True)
    decisions = {}
    for b in (1, 2, 4, 8):
        # Reserve 5 kB for six plane transforms, offsets, and header.
        limit = b * MIB - 5000
        fixed, bounded = guard_options(rows, tiles, limit)
        for mode in ("multi", "joint"):
            for greedy in (False, True):
                size, u, keys = plan(bounded if guarded else rows, limit, mode, greedy)
                label = f"b{b}_{mode}_{'greedy' if greedy else 'dp'}"
                decisions[label] = dict(bytes=size, utility=u, choices=keys)
        if b > 2:
            continue
        decisions[f"b{b}_fixed"] = dict(choices=[f"multi_{fixed}"] * len(rows))
        target = decisions[f"b{b}_multi_dp"]["bytes"]
        if sum(max(o["size"] for o in row if o["key"].startswith("single")) for row in singles) < target:
            planes, views = training_data(scene)
            extra_dims = (3200, 3600)
            for dim in extra_dims:
                d = folder / f"single_{dim}"
                if not (d / "charts_meta.json").exists():
                    resized = [_resize_chart_max_dim(c, dim) for c in planes]
                    save_multichart_atlas(single_view(resized, views), d)
            extra, _ = read_options(folder, extra_dims, ("single",))
            singles = [a + b1 for a, b1 in zip(rows, extra, strict=True)]
            utilities(singles, tiles)
        size, u, keys = match_single(singles, target)
        decisions[f"b{b}_matched"] = dict(bytes=size, utility=u, choices=keys)
        for label, rec in decisions.items():
            if not label.startswith(f"b{b}_"):
                continue
            info = package(scene, [folder / k for k in rec["choices"]], dest / f"{label}.ihyb")
            if (
                info["atlas_bytes"] != rec.get("bytes", info["atlas_bytes"])
                or info["file_bytes"] - info["bg_bytes"] > b * MIB
            ):
                raise ValueError("Encoded allocation exceeds budget or differs from planned cost")
            rec.update(bytes=info["atlas_bytes"], total=info["file_bytes"], payload=info["sha256"])
    if not guarded:
        originals = {
            "single": PRIVATE
            / "stage_ab_20261230/stage_a/baselines_and_jointz"
            / scene
            / "per_plane_best_still_atlas",
            "multi": PRIVATE / "p0_hybrid_matrix_20261230" / scene / "mc_atlas_disk",
        }
        for mode, path in originals.items():
            label = "original_" + mode
            info = package(scene, [path] * len(rows), dest / f"{label}.ihyb")
            decisions[label] = dict(
                bytes=info["atlas_bytes"], total=info["file_bytes"], payload=info["sha256"]
            )
    (dest / "plans.json").write_text(json.dumps(decisions, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--phase", choices=["bake", "profile", "allocate", "legacy", "all"], default="all"
    )
    parser.add_argument("--scenes", nargs="+", default=["S2_tea_table", "S1_bookshelf"])
    args = parser.parse_args()
    for name in args.scenes:
        for phase, fn in [
            ("profile", profile),
            ("bake", bake_options),
            ("allocate", allocate),
            ("legacy", legacy_solver_check),
        ]:
            if args.phase in (phase, "all"):
                fn(name, args.root)
                if phase == "allocate":
                    allocate(name, args.root, guarded=True)
