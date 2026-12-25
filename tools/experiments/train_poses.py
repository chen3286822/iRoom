"""Run a fresh paired development pilot with fixed settings. No network or publishing."""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from tools.splat.refine import refine
from tools.studio.core import bundled_brush


def run(case, brush):
    plan = json.loads((case/"split.json").read_text())
    refine(case/"raw", case/"ba", anchored=True)
    for seed in plan["seeds"]:
        for arm in ("raw", "ba"):
            train(case, brush, plan, arm, seed)


def train(case, brush, plan, arm, seed):
    out = case/f"{arm}{seed}"
    out.mkdir(mode=0o700)
    cmd = [str(brush), str(case/arm), "--total-steps", str(plan["steps"]), "--sh-degree", "3",
           "--seed", str(seed), "--max-resolution", str(plan["width"]),
           "--export-every", str(plan["steps"]), "--export-path", str(out),
           "--export-name", "model_{iter}.ply"]
    start = time.monotonic()
    with (out/"log").open("wb") as log:
        subprocess.run(cmd, cwd=out, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                       check=True, env=dict(os.environ, RUST_LOG="brush_cli=info,brush_process=info,wgpu_hal=info"))
    (out/"elapsed.txt").write_text(str(time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    brush = bundled_brush().resolve()
    for case in sorted(args.directory.resolve().glob("*/split.json")):
        run(case.parent, brush)
