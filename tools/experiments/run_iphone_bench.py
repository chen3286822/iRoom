"""Automated Mac -> iPhone real-device IRGS v1/v2/v3 benchmark & zero-MAE verification.

Uses `xcrun devicectl` to stage models + manifest into the connected iPhone's Debug app sandbox,
launches `local.iroom.Twin` with `IROOM_BENCH_DIR`, pulls back native GPU/CPU/RAM/thermal metrics
and `1920x1440` PNG renders, compares pixel-by-pixel against Mac `BenchRoaming.swift`, optionally
runs non-generative Apple Vision OCR, and cleans up the temporary sandbox directory on the phone.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tools.experiments.run_e07_roaming import build_smooth_path
from tools.experiments.run_hd_texture import char_accuracy

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_ID = "local.iroom.Twin"


def find_connected_iphone() -> dict:
    """Return the first connected physical iPhone from `xcrun devicectl list devices`."""
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "devices.json"
        subprocess.run(
            ["xcrun", "devicectl", "list", "devices", "--json-output", str(out_json)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        data = json.loads(out_json.read_text(encoding="utf8"))
    devices = data.get("result", {}).get("devices", [])
    for d in devices:
        hw = d.get("hardwareProperties", {})
        conn = d.get("connectionProperties", {})
        if hw.get("reality") == "physical" and hw.get("platform") == "iOS":
            if conn.get("tunnelState") in ("connected", "available") or conn.get("pairingState") == "paired":
                return dict(
                    identifier=d["identifier"],
                    udid=hw.get("udid") or d["identifier"],
                    name=d.get("deviceProperties", {}).get("name", "iPhone"),
                    model=hw.get("marketingName") or hw.get("productType", "iPhone"),
                    os_version=d.get("deviceProperties", {}).get("osVersionNumber", ""),
                )
    raise RuntimeError("No connected physical iPhone found via xcrun devicectl")


def _build_eval_pose(ref_transforms: Path, view_index: int = 0) -> tuple[dict, int, int]:
    frames = json.loads(ref_transforms.read_text())["frames"]
    f = frames[min(view_index, len(frames) - 1)]
    c2w = np.array(f["transform_matrix"], dtype=np.float64)
    c2w[3, :] = [0, 0, 0, 1]
    w2c = np.linalg.inv(c2w).astype(np.float32)
    return (
        dict(
            fx=float(f["fl_x"]),
            fy=float(f["fl_y"]),
            cx=float(f["cx"]),
            cy=float(f["cy"]),
            view_col_major=[float(x) for x in w2c.T.ravel()],
        ),
        int(f["w"]),
        int(f["h"]),
    )


def build_bench_staging(
    specs: list[tuple[str, Path, Path]],
    stage_dir: Path,
    roam_frames: int = 60,
    width: int = 1320,
    height: int = 2868,
    eval_index: int = 0,
) -> list[dict]:
    """Prepare manifest.json, poses JSONs, and model copies for DeviceIRGSBenchView."""
    stage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = []
    for name, splat_path, ref_tr in specs:
        model_dst = stage_dir / f"{name}.splat"
        model_dst.write_bytes(splat_path.read_bytes())
        poses = build_smooth_path(ref_tr, roam_frames, width, height)
        poses_name = f"poses_{name}.json"
        (stage_dir / poses_name).write_text(json.dumps(poses))
        eval_pose, eval_w, eval_h = _build_eval_pose(ref_tr, view_index=eval_index)
        manifest.append(
            dict(
                name=name,
                file=model_dst.name,
                poses_file=poses_name,
                width=width,
                height=height,
                eval_pose=eval_pose,
                eval_w=eval_w,
                eval_h=eval_h,
            )
        )
    (stage_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def compare_device_vs_mac(
    bench_bin: Path,
    splat_path: Path,
    eval_pose: dict,
    eval_w: int,
    eval_h: int,
    device_png: Path,
    tmp_dir: Path,
) -> dict:
    """Render the exact same eval pose with Mac BenchRoaming.swift and compute pixel MAE / max diff."""
    pose_json = tmp_dir / "mac_eval_pose.json"
    pose_json.write_text(json.dumps([eval_pose]))
    mac_out = tmp_dir / "mac_eval_out"
    subprocess.run(
        [str(bench_bin), str(splat_path), str(pose_json), str(eval_w), str(eval_h), str(mac_out), "1"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    bgra = np.fromfile(mac_out / "f_000.bgra", dtype=np.uint8).reshape(eval_h, eval_w, 4)
    mac_rgb = bgra[:, :, 2::-1].astype(np.int32)
    with Image.open(device_png) as im:
        dev_rgb = np.asarray(im.convert("RGB"), dtype=np.int32)
    diff = np.abs(dev_rgb - mac_rgb)
    return dict(
        mae_255=float(np.mean(diff)),
        max_abs_255=int(np.max(diff)),
        pixels=int(eval_w * eval_h),
    )


def run_iphone_benchmark(
    specs: list[tuple[str, Path, Path]],
    out_dir: Path,
    device_id: str | None = None,
    roam_frames: int = 60,
    width: int = 1320,
    height: int = 2868,
    timeout_sec: int = 180,
    roi_map: dict | None = None,
) -> dict:
    out_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    dev_info = find_connected_iphone() if not device_id else dict(identifier=device_id, name=device_id)
    did = dev_info["identifier"]
    bench_name = f"iroom_bench_{int(time.time())}"

    bench_bin = out_dir / "bench_roaming"
    if not bench_bin.exists():
        subprocess.run(
            ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/BenchRoaming.swift"), "-o", str(bench_bin)],
            check=True,
        )
    ocr_bin = out_dir / "vision_ocr"
    if roi_map and not ocr_bin.exists():
        subprocess.run(
            ["xcrun", "swiftc", "-O", str(ROOT / "tools/experiments/VisionOCR.swift"), "-o", str(ocr_bin)],
            check=True,
        )

    with tempfile.TemporaryDirectory(dir=out_dir) as td:
        stage = Path(td) / bench_name
        manifest = build_bench_staging(specs, stage, roam_frames=roam_frames, width=width, height=height)
        spec_by_name = {n: p for n, p, _ in specs}

        try:
            subprocess.run(
                [
                    "xcrun", "devicectl", "device", "copy", "to",
                    "--device", did,
                    "--domain-type", "appDataContainer",
                    "--domain-identifier", BUNDLE_ID,
                    "--source", str(stage),
                    "--destination", f"Documents/{bench_name}",
                ],
                check=True,
            )
            subprocess.run(
                [
                    "xcrun", "devicectl", "device", "process", "launch",
                    "--device", did,
                    "--terminate-existing",
                    "--environment-variables", json.dumps({"IROOM_BENCH_DIR": bench_name}),
                    BUNDLE_ID,
                ],
                check=True,
            )

            pulled = out_dir / "device_out"
            pulled.mkdir(exist_ok=True)
            results_json = pulled / "results.json"
            deadline = time.monotonic() + timeout_sec
            while time.monotonic() < deadline:
                cp = subprocess.run(
                    [
                        "xcrun", "devicectl", "device", "copy", "from",
                        "--device", did,
                        "--domain-type", "appDataContainer",
                        "--domain-identifier", BUNDLE_ID,
                        "--source", f"Documents/{bench_name}/out/results.json",
                        "--destination", str(results_json),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if cp.returncode == 0 and results_json.is_file() and results_json.stat().st_size > 2:
                    break
                time.sleep(2.0)
            if not results_json.is_file():
                raise TimeoutError(f"iPhone benchmark did not finish within {timeout_sec}s")

            subprocess.run(
                [
                    "xcrun", "devicectl", "device", "copy", "from",
                    "--device", did,
                    "--domain-type", "appDataContainer",
                    "--domain-identifier", BUNDLE_ID,
                    "--source", f"Documents/{bench_name}/out",
                    "--destination", str(pulled),
                ],
                check=True,
            )
        finally:
            # Always clean temporary benchmark folder on the iPhone sandbox (never touch home data)
            subprocess.run(
                [
                    "xcrun", "devicectl", "device", "files", "remove",
                    "--device", did,
                    "--domain-type", "appDataContainer",
                    "--domain-identifier", BUNDLE_ID,
                    f"Documents/{bench_name}",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

        raw_results = json.loads(results_json.read_text(encoding="utf8"))
        enriched = []
        for entry, mitem in zip(raw_results, manifest):
            name = mitem["name"]
            dev_png = pulled / f"{name}_eval.png"
            if not dev_png.exists():
                dev_png = pulled / "out" / f"{name}_eval.png"
            if dev_png.exists():
                parity = compare_device_vs_mac(
                    bench_bin,
                    spec_by_name[name],
                    mitem["eval_pose"],
                    mitem["eval_w"],
                    mitem["eval_h"],
                    dev_png,
                    Path(td),
                )
                entry["mac_pixel_parity"] = parity
                if roi_map and name in roi_map:
                    rcfg = roi_map[name]
                    rx0, ry0, rx1, ry1 = rcfg["roi"]
                    rot = int(rcfg.get("rotate_ccw", 0))
                    gt_txt = rcfg.get("gt_text", "")
                    with Image.open(dev_png) as im:
                        crop = im.crop((rx0, ry0, rx1, ry1))
                        if rot:
                            crop = crop.rotate(rot, expand=True)
                        crop_p = out_dir / f"{name}_device_roi.png"
                        crop.save(crop_p)
                    if gt_txt:
                        ocr_out = json.loads(subprocess.check_output([str(ocr_bin), str(crop_p)], text=True))
                        txt = " ".join(line["text"] for line in ocr_out[0]["lines"]) if ocr_out else ""
                        entry["device_vision_ocr"] = dict(text=txt, acc_pct=char_accuracy(txt, gt_txt) * 100.0)
            enriched.append(entry)

    report = dict(device=dev_info, resolution=[width, height], frames=roam_frames, models=enriched)
    (out_dir / "iphone_bench_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", action="append", required=True, help="name:model.splat:ref_transforms.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--width", type=int, default=1320)
    parser.add_argument("--height", type=int, default=2868)
    parser.add_argument("--roi-json", type=Path, default=None)
    args = parser.parse_args()

    specs = []
    for item in args.model:
        name, splat_s, ref_s = item.split(":", 2)
        specs.append((name, Path(splat_s).resolve(), Path(ref_s).resolve()))
    roi_map = json.loads(args.roi_json.read_text(encoding="utf8")) if args.roi_json else None
    rep = run_iphone_benchmark(
        specs,
        args.out.resolve(),
        device_id=args.device,
        roam_frames=args.frames,
        width=args.width,
        height=args.height,
        roi_map=roi_map,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
