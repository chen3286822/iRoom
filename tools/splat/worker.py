"""Automated desktop 3DGS training worker for iRoom.

Watches an iRoom NAS/Mac server for rooms that have a `frames.zip` capture
package but no trained `room.splat` yet, trains them using `brush_app` on
the local GPU, converts the output `.ply` to an IRGS file (32 or 128 B/splat),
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
import sys
from contextlib import nullcontext
import json
import hashlib
import struct
import subprocess
import tempfile
import time
import urllib.request
from urllib.parse import urlsplit
from pathlib import Path

from server.ai import NoRedirect
from .ply_to_splat import convert_ply_to_splat, validate_irgs_v3
from .prepare_from_zip import convert_zip, check_training_input


class Client:
    def __init__(self, base_url: str, code: str):
        url = urlsplit(base_url)
        if (url.scheme not in ("https", "http") or not url.hostname or url.username is not None
                or url.path not in ("", "/") or url.query or url.fragment or not code):
            raise ValueError("请填写服务根地址和配对码")
        self.base = base_url.rstrip("/") + "/api"
        self.code = code
        self.open = urllib.request.build_opener(NoRedirect()).open

    def _headers(self, extra=None):
        h = {"Authorization": f"Bearer {self.code}"}
        if extra:
            h.update(extra)
        return h

    def state(self):
        req = urllib.request.Request(f"{self.base}/state", headers=self._headers())
        with self.open(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def download(self, media_id: str, dest: Path, progress=None):
        req = urllib.request.Request(f"{self.base}/media/{media_id}", headers=self._headers())
        with self.open(req, timeout=180) as r:
            size = int(r.headers.get("Content-Length", -1))
            if r.status != 200 or not 0 < size <= 1024**3:
                raise ValueError("Invalid media response or length")
            digest = hashlib.sha256()
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                part = Path(stream.name)
                try:
                    for block in iter(lambda: r.read(1024**2), b""):
                        stream.write(block)
                        digest.update(block)
                        if progress:
                            progress(stream.tell(), size)
                    if stream.tell() != size or digest.hexdigest() != r.headers.get("X-Content-SHA256"):
                        raise ValueError("Incomplete media or missing/incorrect server SHA-256")
                    stream.close()
                    part.replace(dest)
                    return digest.hexdigest()
                finally:
                    stream.close()
                    part.unlink(missing_ok=True)

    def media_ids(self) -> set[str]:
        req = urllib.request.Request(f"{self.base}/media-ids", headers=self._headers())
        with self.open(req, timeout=30) as r:
            return set(json.loads(r.read().decode("utf-8")).get("ids", []))

    def upload(self, path: Path, ext: str, media_id: str | None = None) -> str:
        query = f"ext={ext}" + (f"&id={media_id}" if media_id else "")
        with path.open("rb") as data:
            req = urllib.request.Request(
                f"{self.base}/media?{query}", data=data,
                headers=self._headers({"Content-Length": str(path.stat().st_size)}),
                method="POST",
            )
            with self.open(req, timeout=600) as r:
                return json.loads(r.read().decode("utf-8"))["id"]

    def sync(self, rooms: list, layouts: list, deleted_rooms: dict):
        body = json.dumps(
            {"rooms": rooms, "layouts": layouts, "deletedRooms": deleted_rooms},
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/sync",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        with self.open(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))

    def attach_splat(self, room_id: str, splat_id: str, revision: int):
        body = json.dumps({"revision": revision, "roomId": room_id, "splat": splat_id}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/splat",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        with self.open(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))

    def rename_room(self, room_id: str, name: str, revision: int):
        body = json.dumps({"revision": revision, "roomId": room_id, "name": name}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/rename",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
            method="POST",
        )
        with self.open(req, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))


def target(state, room_id):
    room = next((r for r in state["rooms"] if r["id"] == room_id), None)
    if not room:
        raise ValueError("Room no longer exists")
    return state["revision"], room.get("frames"), room.get("splat")


def validate_model(path, count, mode):
    if mode == "irgs3":
        info = validate_irgs_v3(Path(path))
        if info["count"] != count:
            raise ValueError("Invalid IRGS v3 splat count")
        return info["sha256"]
    size = path.stat().st_size
    if size > 256 * 1024**2:
        raise ValueError("Model exceeds 256 MiB. Set --max-splats or use --format irgs")
    with path.open("rb") as stream:
        header = stream.read(32)
        version, stride = (2, 128) if mode == "irgs2" else (1, 32)
        if (count <= 0 or size != 32 + count * stride or
                header[:12] != struct.pack("<4sII", b"IRGS", version, count)):
            raise ValueError("Invalid IRGS header, count or length")
        digest = hashlib.sha256(header)
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
        return digest.hexdigest()


def train_and_attach(client: Client, brush: Path, room: dict, steps: int, max_splats: int, refine_poses=False, format_mode="irgs", keep_runs=None):
    room_id = room["id"]
    frames_id = room["frames"]
    baseline = target(client.state(), room_id)
    if baseline[1:] != (frames_id, None):
        raise ValueError("Capture changed or room already has a model")
    print(f"[worker] Training room '{room['name']}' ({room_id}) from frames={frames_id}...")
    if keep_runs:
        keep_runs.mkdir(parents=True, exist_ok=True)
        run = nullcontext(tempfile.mkdtemp(prefix="iroom-splat-", dir=keep_runs))
    else:
        run = tempfile.TemporaryDirectory(prefix="iroom-splat-")
    with run as tmp_str:
        if keep_runs:
            print(f"[worker] Saving capture, dataset and Brush exports in {tmp_str}")
        tmp = Path(tmp_str)
        zip_path = tmp / "capture.zip"
        dataset_dir = tmp / "dataset"
        out_dir = tmp / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        client.download(frames_id, zip_path)
        manifest = convert_zip(zip_path, dataset_dir)
        check_training_input(json.loads(manifest.read_text(encoding="utf8")))
        if refine_poses:
            from .refine import refine
            refined = tmp / "refined"
            refine(dataset_dir, refined)
            dataset_dir = refined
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
        try:
            upload_ply_and_attach(client, room_id, ply_path, max_splats, format_mode, baseline)
        except Exception:
            if not keep_runs:
                recovery = Path(tempfile.mkdtemp(prefix="iroom-recovery-")) / "final.ply"
                ply_path.replace(recovery)
                print(f"[worker] Publish failed. Retained PLY at {recovery}")
            raise


def upload_ply_and_attach(client: Client, room_id: str, ply_path: Path, max_splats: int, format_mode: str, baseline):
    with tempfile.TemporaryDirectory(prefix="iroom-splat-pack-") as tmp_str:
        splat_path = Path(tmp_str) / "room.splat"
        src_n, out_n = convert_ply_to_splat(ply_path, splat_path, max_splats=max_splats, format_mode=format_mode)
        print(f"[worker] Packed {src_n} -> {out_n} splats ({splat_path.stat().st_size / 1e6:.1f} MB)")
        expected = validate_model(splat_path, out_n, format_mode)
        publish_model(client, room_id, baseline, splat_path, expected)


def publish_model(client, room_id, baseline, splat_path, expected):
    with tempfile.TemporaryDirectory(prefix="iroom-verify-") as tmp_str:
        if target(client.state(), room_id) != baseline:
            raise ValueError("Revision, capture or model changed before upload")
        splat_id = client.upload(splat_path, "splat")
        print(f"[worker] Uploaded {splat_id}, previous model={baseline[2]}", file=sys.stderr)
        if client.download(splat_id, Path(tmp_str) / "verified.splat") != expected:
            raise ValueError("Uploaded model differs from local IRGS")
        if target(client.state(), room_id) != baseline:
            raise ValueError("Room changed during upload, model left unattached")
        client.attach_splat(room_id, splat_id, baseline[0])
        print(f"[worker] Attached splat={splat_id} to room={room_id}!", file=sys.stderr)
        return splat_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True, help="iRoom server base URL, e.g. http://192.168.50.133:8765")
    parser.add_argument("--code", required=True, help="Pair code")
    parser.add_argument("--brush", type=Path, default=None, help="Path to brush_app binary")
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--max-splats", type=int, default=0)
    parser.add_argument("--keep-runs", type=Path, help="Retain private captures, datasets and PLY files here")
    parser.add_argument("--refine-poses", action="store_true")
    parser.add_argument("--format", choices=["irgs", "irgs2"], default="irgs")
    parser.add_argument("--poll", type=int, default=10, help="Seconds between polls (0 = run once)")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--upload-ply", type=Path)
    actions.add_argument("--download-frames", type=Path, help="Save the original ZIP without changing the room")
    parser.add_argument("--room-id", default=None)
    args = parser.parse_args()

    client = Client(args.url, args.code)
    if args.download_frames:
        if not args.room_id:
            parser.error("--download-frames requires --room-id")
        room = next((r for r in client.state()["rooms"] if r["id"] == args.room_id), None)
        if not room or not room.get("frames"):
            parser.error("Room or capture package not found")
        if args.download_frames.exists():
            parser.error("Choose a new destination for the ZIP")
        client.download(room["frames"], args.download_frames)
        return
    if args.upload_ply:
        if not args.room_id:
            parser.error("--upload-ply requires an explicit --room-id")
        baseline = target(client.state(), args.room_id)
        upload_ply_and_attach(client, args.room_id, args.upload_ply.expanduser().resolve(),
                              args.max_splats, args.format, baseline)
        return

    if not args.brush or not args.brush.is_file():
        raise SystemExit("--brush path is required in training mode")

    while True:
        st = client.state()
        pending = [r for r in st.get("rooms", []) if r.get("frames") and not r.get("splat")]
        if args.room_id:
            pending = [room for room in pending if room["id"] == args.room_id]
        for room in pending:
            try:
                train_and_attach(client, args.brush.expanduser().resolve(), room, args.steps, args.max_splats,
                                 args.refine_poses, args.format, args.keep_runs)
            except Exception as exc:
                if args.poll <= 0:
                    raise
                print(f"[worker] Error training {room['id']}: {exc}")
        if args.poll <= 0:
            break
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
