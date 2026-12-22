"""Automated Mac Apple Silicon 3DGS training worker for iRoom.

Watches an iRoom NAS/Mac server for rooms that have a `frames.zip` capture
package but no trained `room.splat` yet, trains them using `brush_app` on
Metal GPU, converts the output `.ply` to a compact `.splat` (32 B/splat),
uploads it to `/api/media?ext=splat`, and attaches it via `POST /api/splat`.

Examples:
    # One-shot: upload an already trained .ply directly to a room
    python3 -m tools.splat.worker --url http://192.168.50.133:8765 --code YOUR_CODE \
        --upload-ply kitchen_15000.ply --room-id <ROOM_ID>

    # Poll & auto-train all pending rooms
    python3 -m tools.splat.worker --url http://192.168.50.133:8765 --code YOUR_CODE \
        --brush /path/to/brush_app --steps 15000
"""

import argparse
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from .ply_to_splat import convert_ply_to_splat
from .prepare_from_zip import convert_zip


class Client:
    def __init__(self, base_url: str, code: str):
        self.base = base_url.rstrip("/") + "/api"
        self.code = code

    def _headers(self, extra=None):
        h = {"Authorization": f"Bearer {self.code}"}
        if extra:
            h.update(extra)
        return h

    def state(self):
        req = urllib.request.Request(f"{self.base}/state", headers=self._headers())
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def download(self, media_id: str, dest: Path):
        req = urllib.request.Request(f"{self.base}/media/{media_id}", headers=self._headers())
        with urllib.request.urlopen(req, timeout=180) as r:
            dest.write_bytes(r.read())

    def upload(self, path: Path, ext: str) -> str:
        data = path.read_bytes()
        req = urllib.request.Request(
            f"{self.base}/media?ext={ext}",
            data=data,
            headers=self._headers({"Content-Length": str(len(data))}),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode("utf-8"))["id"]

    def attach_splat(self, room_id: str, splat_id: str, revision: int):
        body = json.dumps({"revision": revision, "roomId": room_id, "splat": splat_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/splat",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))


def train_and_attach(client: Client, brush: Path, room: dict, steps: int, max_splats: int):
    room_id = room["id"]
    frames_id = room["frames"]
    print(f"[worker] Training room '{room['name']}' ({room_id}) from frames={frames_id}...")
    with tempfile.TemporaryDirectory(prefix="iroom-splat-") as tmp_str:
        tmp = Path(tmp_str)
        zip_path = tmp / "capture.zip"
        dataset_dir = tmp / "dataset"
        out_dir = tmp / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        client.download(frames_id, zip_path)
        convert_zip(zip_path, dataset_dir)
        cmd = [
            str(brush),
            str(dataset_dir),
            "--total-steps", str(steps),
            "--export-every", str(steps),
            "--export-path", str(out_dir),
            "--export-name", "final.ply",
        ]
        print("[worker] Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)
        ply_path = out_dir / "final.ply"
        if not ply_path.is_file():
            candidates = sorted(out_dir.glob("*.ply"))
            if not candidates:
                raise RuntimeError("Brush did not export any .ply file")
            ply_path = candidates[-1]
        upload_ply_and_attach(client, room_id, ply_path, max_splats)


def upload_ply_and_attach(client: Client, room_id: str, ply_path: Path, max_splats: int):
    with tempfile.TemporaryDirectory(prefix="iroom-splat-pack-") as tmp_str:
        splat_path = Path(tmp_str) / "room.splat"
        src_n, out_n = convert_ply_to_splat(ply_path, splat_path, max_splats=max_splats)
        print(f"[worker] Packed {src_n} -> {out_n} splats ({splat_path.stat().st_size / 1e6:.1f} MB)")
        splat_id = client.upload(splat_path, "splat")
        st = client.state()
        client.attach_splat(room_id, splat_id, st["revision"])
        print(f"[worker] Attached splat={splat_id} to room={room_id}!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="iRoom server base URL, e.g. http://192.168.50.133:8765")
    parser.add_argument("--code", required=True, help="Pair code")
    parser.add_argument("--brush", type=Path, default=None, help="Path to brush_app binary")
    parser.add_argument("--steps", type=int, default=15000)
    parser.add_argument("--max-splats", type=int, default=350000)
    parser.add_argument("--poll", type=int, default=10, help="Seconds between polls (0 = run once)")
    parser.add_argument("--upload-ply", type=Path, default=None)
    parser.add_argument("--room-id", default=None)
    args = parser.parse_args()

    client = Client(args.url, args.code)
    if args.upload_ply:
        if not args.room_id:
            st = client.state()
            if not st["rooms"]:
                raise SystemExit("No rooms found on server")
            args.room_id = st["rooms"][-1]["id"]
            print(f"[worker] Using latest room: {st['rooms'][-1]['name']} ({args.room_id})")
        upload_ply_and_attach(client, args.room_id, args.upload_ply.expanduser().resolve(), args.max_splats)
        return

    if not args.brush or not args.brush.is_file():
        raise SystemExit("--brush path is required in training mode")

    while True:
        st = client.state()
        pending = [r for r in st.get("rooms", []) if r.get("frames") and not r.get("splat")]
        for room in pending:
            try:
                train_and_attach(client, args.brush.expanduser().resolve(), room, args.steps, args.max_splats)
            except Exception as exc:
                print(f"[worker] Error training {room['id']}: {exc}")
        if args.poll <= 0:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
