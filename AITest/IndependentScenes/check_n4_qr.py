"""N4 original-image positive controls. Report decoded frames, not symbol counts."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from pyzbar.pyzbar import decode, ZBarSymbol
import zxingcpp


def read_codes(raw):
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    _, strings, _, _ = cv2.QRCodeDetector().detectAndDecodeMulti(gray)
    decoded = dict(opencv=[s.encode() for s in strings],
                   zbar=[v.data for v in decode(gray, symbols=[ZBarSymbol.QRCODE])],
                   zxing=[v.bytes for v in zxingcpp.read_barcodes(gray, formats=zxingcpp.BarcodeFormat.QRCode)])
    return {k: sorted({hashlib.sha256(b).hexdigest() for b in values if b})
            for k, values in decoded.items()}


def main(run):
    scene = "N4_serial_label"
    scan = run / f"{scene}.iroomscan"
    draft = json.loads((run / "review" / scene / "draft.json").read_bytes())
    if hashlib.sha256(scan.read_bytes()).hexdigest() != draft["scan_sha256"]:
        raise ValueError("Scan changed")
    report = dict(scan_sha256=draft["scan_sha256"], opencv=cv2.__version__,
                  zxing=version("zxing-cpp"), zbar_wrapper=version("pyzbar"))
    with zipfile.ZipFile(scan) as source:
        rows = json.loads(source.read("capture.json"))["frames"]
        for kind in ("stills", "images"):
            records = {}
            for i, r in enumerate(rows):
                if kind == "stills" and "still" not in r:
                    continue
                records[i] = read_codes(source.read(f"{kind}/{r['photo']}.jpg"))
                if len(records) % 25 == 0:
                    print(kind, len(records), flush=True)
            report[kind] = records
            if kind == "images":
                for i, count in json.loads((run / "review/audit.json").read_bytes())["scenes"][scene]["qr_nonempty"].items():
                    if bool(records[int(i)]["opencv"]) != bool(count):
                        raise ValueError("Original OpenCV result changed")
    report["summary"] = {}
    for group, ids in (("stills", report["stills"]), ("images", report["images"]), ("views", draft["views"])):
        data = report["stills" if group == "stills" else "images"]
        counts = {k: sum(bool(data[i][k]) for i in ids) for k in ("opencv", "zbar", "zxing")}
        counts["any"] = sum(any(data[i].values()) for i in ids)
        counts["total"] = len(ids)
        counts["unique_payload_support"] = sorted(Counter(
            code for i in ids for code in set().union(*data[i].values())).values(), reverse=True)
        report["summary"][group] = counts
        print(group, counts)
    with (run / "n4_qr.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
