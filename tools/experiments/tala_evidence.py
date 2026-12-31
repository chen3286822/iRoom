"""Emit only aggregate LaTeX rows; never copy camera data or transcriptions."""

from __future__ import annotations

import argparse
from pathlib import Path

from .tala_box_eval import OFFSETS, PROTOCOL, SCENES, digest, metrics, read
from .tala_mvs_rate import QUALITIES
from .tala_view_factor import ARMS, pooled_psnr


def _checked_scores(rows, scores, anchors):
    if [(r["view"], r["line"], r["ref"], r["target"]) for r in rows] != anchors:
        raise ValueError("Predictions do not match the frozen text lines")
    for k, saved in scores.items():
        if saved != metrics(rows, k):
            raise ValueError(f"Row aggregation mismatch: {k}")


def _row(*values):
    return " & ".join(map(str, values)) + r" \\"


def _mvs_rows(root, scene, anchors, ref_hash, base, offsets):
    rates = read(root / scene / "rates.json")
    recognition = read(root / scene / "recognition.json")
    if (rates["native_replay_views"] != 3 or rates["reference_sha256"] != ref_hash
            or recognition["reference_sha256"] != ref_hash):
        raise ValueError("OpenMVS replay mismatch")
    for key in offsets:
        at = recognition["offsets"][key]
        _checked_scores(at["rows"], at["scores"], anchors)
    for budget in (1, 2):
        multi = f"b{budget}_multi_dp"
        target = base["models"][multi]["atlas_bytes"]
        cells, sides, savings = [], [], []
        for quality in QUALITIES:
            name = f"b{budget}_q{quality}"
            arm = rates["arms"][name]
            fp = arm["footprint"]
            if (arm["target"] != target or arm["quality"] != quality
                    or not .99 * target <= fp["texture_bytes"] <= target
                    or fp["obj_sha256"] != rates["native"]["obj_sha256"]):
                raise ValueError("Invalid texture rate or mesh")
            scores = recognition["offsets"]["0,0"]["scores"][name]
            cells.append(f"{scores['edits']} / {scores['exact']}")
            sides.append(str(arm["side"]))
            savings.extend(recognition["offsets"][k]["scores"][name]["edits"]
                           - v["scores"][multi]["edits"] for k, v in offsets.items())
        center = base["all"]["scores"][multi]
        yield _row(scene[:2], budget, *cells, f"{center['edits']} / {center['exact']}",
                   f"${min(savings):+d}$ to ${max(savings):+d}$")
        yield _row("", "px", *sides, "", "")


def _grid_rows(root, scene, anchors, ref_hash, base, offsets):
    result = read(root / scene / "results.json")
    plan = result["plan"]
    target = base["models"]["b1_multi_dp"]
    if (result["reference_sha256"] != ref_hash or plan["target"]["sha256"] != target["payload"]
            or plan["source"]["payload"] != base["models"]["b2_multi_dp"]["payload"]
            or result["psnr"] != pooled_psnr(result["errors"])):
        raise ValueError("Grid source or photo data mismatch")
    for key in offsets:
        at = result["offsets"][key]
        _checked_scores(at["rows"], at["scores"], anchors)
    for mode, previous in (("single", "b1_matched"), ("multi", "b1_multi_dp")):
        model = plan["models"][mode]
        if (model["file_bytes"] > target["file_bytes"] or model["atlas_bytes"] > target["atlas_bytes"]
                or model["atlas_bytes"] + model["meta_bytes"] > 1048576):
            raise ValueError("Grid rate exceeds budget")
        center = result["offsets"]["0,0"]["scores"][mode]
        savings = [v["scores"][previous]["edits"] - result["offsets"][k]["scores"][mode]["edits"]
                   for k, v in offsets.items()]
        yield _row(scene[:2], mode, model["quality"], model["atlas_bytes"], model["file_bytes"],
                   base["all"]["scores"][previous]["edits"], f"{center['edits']} / {center['exact']}",
                   f"${min(savings):+d}$ to ${max(savings):+d}$")


def render_tables(root, mvs, grid):
    ref_hash = digest(root / "references.json")
    refs = read(root / "references.json")
    if refs["protocol"] != PROTOCOL:
        raise ValueError("Reference protocol mismatch")
    comparisons, factors, controls, photos, rates, grids = [], [], [], [], [], []
    for scene in SCENES:
        anchors = [(v["index"], i, line["ref"], line["target"])
                   for v in refs["scenes"][scene]["views"] for i, line in enumerate(v["lines"])]
        base = read(root / scene / "results.json")
        stress = read(root / scene / "stress.json")
        sid = scene[:2]
        if any(d["reference_sha256"] != ref_hash for d in (base, stress)):
            raise ValueError("Reference mismatch")
        central = base["all"]["scores"]
        _checked_scores(base["rows"], central, anchors)
        offsets = stress["offsets"]
        if set(offsets) != {f"{x},{y}" for x, y in OFFSETS}:
            raise ValueError("Incomplete translation sweep")
        for entry in offsets.values():
            _checked_scores(entry["rows"], entry["scores"], anchors)
        if any(central[k] != v for k, v in offsets["0,0"]["scores"].items() if k in central):
            raise ValueError("Center score mismatch")
        rates.extend(_mvs_rows(mvs, scene, anchors, ref_hash, base, offsets))
        grids.extend(_grid_rows(grid, scene, anchors, ref_hash, base, offsets))
        methods = {**central, **offsets["0,0"]["scores"]}
        controls.append(_row(sid, central["gt"]["n"], central["gt"]["chars"], *(
            f"{methods[k]['edits']} / {methods[k]['exact']}"
            for k in ("gt", "tg16", "a2tg_e1", "openmvs_textured", "openmvs_stills_only")
        )))
        for budget in (1, 2):
            prefix = f"b{budget}_"
            keys = [prefix + k for k in ("matched", "multi_dp", "dense_fixed", "joint_dp")]
            values = [central[k] for k in keys]
            gains = [d["scores"][keys[0]]["edits"] - d["scores"][keys[1]]["edits"]
                     for d in offsets.values()]
            comparisons.append(_row(sid, budget, *[f"{v['edits']} / {v['exact']}" for v in values],
                                    f"${min(gains):+d}$ to ${max(gains):+d}$"))

            folder = root / "factor" / scene / f"b{budget}"
            result, bake = read(folder / "factor.json"), read(folder / "bake.json")
            if result["reference_sha256"] != ref_hash or bake["payload"] != base["models"][keys[1]]["payload"]:
                raise ValueError("Factor data mismatch")
            if result["scores"] != result["offsets"]["0,0"]:
                raise ValueError("Factor center mismatch")
            photo = read(folder / "photo.json")
            if photo["reference_sha256"] != ref_hash or photo["psnr"] != pooled_psnr(photo["views"]):
                raise ValueError("Photo data mismatch")
            photos.append(_row(sid, budget, *[f"{photo['psnr'][k]:.2f}" for k in
                                             ("matched", "multi_dp", "dense_fixed", "joint_dp", *ARMS)]))
            changes = []
            for key in offsets:
                scores = result["offsets"][key]
                _checked_scores(result["rows"][key], scores, anchors)
                changes.append(scores["fill"]["edits"] - scores["multi"]["edits"])
            factors.append(_row(sid, budget, *[
                f"{result['scores'][k]['edits']} / {bake['atlas_bytes'][k] / 1048576:.2f}" for k in ARMS
            ], f"${min(changes):+d}$ to ${max(changes):+d}$"))

    tables = [("MatchedRows", comparisons), ("FactorRows", factors),
              ("ControlRows", controls), ("PhotoRows", photos), ("RateRows", rates),
              ("GridRows", grids)]
    return "% Generated by tools.experiments.tala_evidence\n" + "".join(
        "\\newcommand{\\" + name + "}{%\n" + "\n".join(rows) + "\n}\n" for name, rows in tables
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mvs", type=Path)
    parser.add_argument("grid", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render_tables(args.root, args.mvs, args.grid), encoding="ascii", newline="\n")
