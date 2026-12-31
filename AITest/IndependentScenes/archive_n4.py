"""Keep the supplied board byte-for-byte, outside all image and training pools."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
import zxingcpp


def archive(source, data, run):
    original = source.suffix.lower() == ".zip"
    if original:
        with zipfile.ZipFile(source) as zf:
            member = zf.getinfo("scan_test_pattern_3456x2234.png")
            if member.file_size > 16 * 1024**2:
                raise ValueError("Unexpected board size")
            raw = zf.read(member)
    else:
        raw = source.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or not raw.startswith(b"\x89PNG\r\n\x1a\n" if original else b"\xff\xd8"):
        raise ValueError("Unexpected board image format")
    h, w = image.shape
    if original and (w, h) != (3456, 2234):
        raise ValueError("Expected full-resolution test pattern")
    scan = "N4_serial_label"
    scene = data / "datasets" / scan
    manifest = json.loads((scene / "raw" / (scan + ".iroomscan.chunks.json")).read_bytes())
    checks = json.loads((run / "n4_qr.json").read_bytes())
    if manifest["sha256"] != checks["scan_sha256"]:
        raise ValueError("Wrong N4 scan")
    name = member.filename if original else f"scan_test_pattern_{w}x{h}.jpg"
    folder = scene / "reference"
    folder.mkdir(exist_ok=True)
    target = folder / name
    if not target.exists():
        with target.open("xb") as stream:
            stream.write(raw)
    if target.read_bytes() != raw:
        raise ValueError("Existing board differs from attachment")
    sha = hashlib.sha256(raw).hexdigest()
    print(name, w, h, len(raw), sha, flush=True)
    symbols = [s for s in zxingcpp.read_barcodes(image) if s.valid and s.bytes]
    qr = {hashlib.sha256(s.bytes).hexdigest() for s in symbols if s.format == zxingcpp.BarcodeFormat.QRCode}
    result = dict(file=name, width=w, height=h, bytes=len(raw), sha256=sha,
                  scan_sha256=manifest["sha256"], source="original PNG" if original else "JPEG preview",
                  role="evaluation only; never use for training or camera alignment",
                  decoder="zxing-cpp " + version("zxing-cpp"),
                  symbol_counts=Counter(str(s.format) for s in symbols),
                  qr_payload_sha256=sorted(qr), text_ground_truth="not transcribed")
    if original:
        result["archive_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        result["symbols"] = [
            dict(format=str(s.format), sha256=hashlib.sha256(s.bytes).hexdigest(),
                 corners=[[p.x, p.y] for p in (s.position.top_left, s.position.top_right,
                                               s.position.bottom_right, s.position.bottom_left)])
            for s in symbols]
        if (folder / "board.json").exists():
            preview = json.loads((folder / "board.json").read_bytes())
            print("Shared QR values with preview", len(qr.intersection(preview["qr_payload_sha256"])))
    print("Decoded on board", result["symbol_counts"])
    ids = json.loads((run / "review" / scan / "draft.json").read_bytes())["views"]
    for group in ("stills", "images", "views"):
        samples = checks[group] if group != "views" else {i: checks["images"][str(i)] for i in ids}
        codes = [set(s["zxing"]) for s in samples.values()]
        observed = set().union(*codes)
        print(group, "distinct observed", len(observed), "shared with board", len(observed & qr),
              "frames with a board match", sum(bool(c & qr) for c in codes), "/", len(codes))
    with (folder / ("board_original.json" if original else "board.json")).open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    archive(args.source, args.data, args.run)
