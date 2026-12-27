"""UI-independent application service for both Windows and macOS."""

import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from tools.studio.scan import unpack
from tools.splat.cuda_trainer import cuda_surfel_available
from tools.splat.ply_to_splat import convert_ply_to_splat, pack_irgs_v3
from tools.splat.prepare_from_zip import check_training_input, convert_zip
from tools.splat.worker import Client, publish_model, target, validate_model


def use_cuda_surfel():
    return sys.platform != "darwin" and cuda_surfel_available()


def default_training_steps():
    if sys.platform == "darwin" or use_cuda_surfel():
        return 1500
    return 30000


def data_dir():
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "iRoomStudio"
    return Path.home() / "Library/Application Support/iRoomStudio"


def bundled_brush():
    name = "brush_app.exe" if os.name == "nt" else "brush_app"
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2] / "artifacts/studio/cache"))
    return root / "brush-0.3.0" / name


def process_options():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


@contextmanager
def awake():
    helper = None
    if os.name == "nt":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    elif sys.platform == "darwin":
        helper = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if helper:
            helper.terminate()
            helper.wait()


@contextmanager
def gpu_slot(root):
    """OS releases the process lock even when Studio terminates unexpectedly."""
    with (root / ".gpu.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("已有重建任务正在运行，请等待完成") from exc
        yield


def persistent_pair_code(folder, reset=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".pair_code"
    if not reset and path.is_file():
        code = path.read_text(encoding="utf8").strip()
        if len(code) >= 6 and code.isalnum():
            return code
    code = f"{secrets.randbelow(900000) + 100000}"
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf8") as handle:
        handle.write(code + "\n")
    tmp.replace(path)
    return code


class LocalServer:
    """Only expose on the network after an explicit request."""

    def __init__(self, folder, share=False, port=8765, code=None, role="studio"):
        from server.__main__ import create_server

        self.code = code or secrets.token_hex(8)
        self.http = create_server(("0.0.0.0" if share else "127.0.0.1", port), folder, self.code, role=role)
        self.client = Client(f"http://127.0.0.1:{self.http.server_port}", self.code)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()


def _room_media_refs(room: dict) -> list[tuple[str, str]]:
    """Return `(media_id, preferred_ext)` pairs referenced by a room."""
    refs: list[tuple[str, str]] = []
    for field, ext in (
        ("raw", "json"),
        ("usdz", "usdz"),
        ("structure", "usdz"),
        ("frames", "zip"),
        ("splat", "splat"),
        ("floorAO", "png"),
        ("floorTexture", "jpg"),
    ):
        if room.get(field):
            refs.append((room[field], ext))
    for surf in room.get("surfaces", []):
        if surf.get("texture"):
            refs.append((surf["texture"], "jpg"))
    for furn in room.get("furniture", []):
        for field, ext in (
            ("model", "usdz"),
            ("generatedModel", "glb"),
            ("generatedUsdz", "usdz"),
            ("photo", "jpg"),
            ("frontTexture", "jpg"),
        ):
            if furn.get(field):
                refs.append((furn[field], ext))
        for container in furn.get("containers", []):
            for item in container.get("items", []):
                if item.get("photo"):
                    refs.append((item["photo"], "jpg"))
    seen = set()
    unique = []
    for uid, ext in refs:
        if uid not in seen:
            seen.add(uid)
            unique.append((uid, ext))
    return unique


def sync_with_peer(local_folder: Path, peer_address: str, peer_code: str, notify=lambda event: None):
    """Bidirectionally converge local Studio store with a peer (e.g., optional NAS or another Studio)."""
    from server.ai import Assistant
    from server.store import Store

    store = Store(Path(local_folder), Assistant(), role="studio")
    peer = Client(peer_address, peer_code)
    notify({"stage": "syncing", "detail": "checking"})

    local_state = store.read()
    local_media = store.media_map()
    peer_media = peer.media_ids()

    uploaded = 0
    for room in local_state["rooms"]:
        for uid, _ in _room_media_refs(room):
            if uid in peer_media:
                continue
            ext = local_media.get(uid)
            if not ext:
                continue
            path = Path(local_folder) / f"{uid}.{ext}"
            if path.is_file():
                notify({"stage": "syncing", "detail": "upload", "media": uid})
                peer.upload(path, ext, media_id=uid)
                peer_media.add(uid)
                uploaded += 1

    merged_remote = peer.sync(
        local_state["rooms"],
        local_state["layouts"],
        local_state.get("deletedRooms") or {},
    )

    downloaded = 0
    for room in merged_remote.get("rooms", []):
        for uid, preferred_ext in _room_media_refs(room):
            if uid in local_media:
                continue
            dest = Path(local_folder) / f"{uid}.{preferred_ext}"
            notify({"stage": "syncing", "detail": "download", "media": uid})
            peer.download(uid, dest)
            local_media[uid] = preferred_ext
            downloaded += 1

    merged_local = store.sync(merged_remote)
    result = {
        "stage": "synced",
        "rooms": len(merged_local["rooms"]),
        "revision": merged_local["revision"],
        "uploaded": uploaded,
        "downloaded": downloaded,
        "peer_node": merged_remote.get("nodeName") or peer_address,
        "peer_role": merged_remote.get("role") or "nas",
    }
    notify(result)
    return result


@dataclass(frozen=True)
class Source:
    archive: Path | None = None
    client: Client | None = None
    room: str = ""
    baseline: tuple | None = None
    name: str = ""

    @classmethod
    def selected(cls, client, state, room):
        baseline = target(state, room)
        if not baseline[1]:
            raise ValueError("该房间没有高清采集包")
        return cls(
            client=client,
            room=room,
            baseline=baseline,
            name=next(r["name"] for r in state["rooms"] if r["id"] == room),
        )

    @classmethod
    def for_publish(cls, client, state, room):
        baseline = target(state, room)
        return cls(
            client=client,
            room=room,
            baseline=baseline,
            name=next(r["name"] for r in state["rooms"] if r["id"] == room),
        )


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, source, root, brush=None, steps=None, notify=lambda event: None):
        if steps is None:
            steps = default_training_steps()
        if not 100 <= steps <= 100000:
            raise ValueError("训练步数应在 100 到 100000 之间")
        self.source = source
        self.brush = (brush if brush is not None else bundled_brush()).resolve()
        self.steps = steps
        self.notify = notify
        self.stop = threading.Event()
        self.running = threading.Lock()
        root.mkdir(parents=True, exist_ok=True)
        self.folder = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=root)).resolve()
        self.model = self.folder / "room.splat"
        self.info = {
            "steps": steps,
            "room": source.room,
            "name": source.archive.name if source.archive else source.name,
            "baseline": source.baseline,
            "server": source.client.base if source.client else None,
            "seed": 42,
            "sh": 3,
        }
        self.event("ready")

    @classmethod
    def reopen(cls, folder, source, notify=lambda event: None):
        info = json.loads((folder / "job.json").read_text(encoding="utf8"))
        if (
            info.get("stage") not in ("complete", "publishing")
            or not source.client
            or info["server"] != source.client.base
            or info["room"] != source.room
            or tuple(info["baseline"]) != source.baseline
        ):
            raise ValueError("任务未完成、已发布，或所选服务、家庭版本和房间与原任务不一致")
        job = cls.__new__(cls)
        job.source, job.folder, job.notify = source, folder, notify
        job.model, job.info = folder / "room.splat", info
        job.running = threading.Lock()
        job.stop = threading.Event()
        if validate_model(job.model, info["count"], info["mode"]) != info["sha256"]:
            raise ValueError("任务文件校验失败")
        job.event("complete")
        return job

    def event(self, stage, **values):
        self.info.update(stage=stage, **values)
        tmp = self.folder / "job.tmp"
        tmp.write_text(json.dumps(self.info, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(self.folder / "job.json")
        self.notify(dict(self.info))

    def check(self):
        if self.stop.is_set():
            raise Cancelled("已取消，已生成的文件保留在任务目录")

    def run(self):
        if not self.running.acquire(blocking=False):
            raise RuntimeError("该任务已经在运行")
        try:
            if self.info["stage"] != "ready":
                raise RuntimeError("请新建任务")
            with gpu_slot(self.folder.parent), awake():
                self._train()
        except Cancelled:
            self.event("cancelled")
            raise
        except Exception as error:
            self.event("failed", error=str(error))
            raise
        finally:
            self.running.release()

    def _train(self):
        self.check()
        if shutil.disk_usage(self.folder).free < 5 * 1024**3:
            raise OSError("请为训练预留至少 5 GiB 可用空间")
        if sys.platform != "darwin" and not use_cuda_surfel() and not self.brush.is_file():
            raise FileNotFoundError(f"找不到 Brush · {self.brush}")
        src = self.source
        archive = self.folder / "capture.zip"
        if src.client:
            if target(src.client.state(), src.room) != src.baseline:
                raise ValueError("家庭已变更，请刷新并重新选择房间")
            self.event("download")

            def progress(received, total):
                self.check()
                self.notify({"stage": "download", "received": received, "total": total})

            self.info["capture_sha256"] = src.client.download(src.baseline[1], archive, progress)
        else:
            if not src.archive:
                raise ValueError("请选择扫描文件")
            self.event("copy")
            unpack(src.archive, archive, self.check)
        self.check()
        self.event("prepare")
        self.notify({"stage": "prepare", "detail": "unpack", "message": "正在核对照片、深度和相机标定", "progress": 0.04})
        dataset = self.folder / "dataset"
        manifest = convert_zip(archive, dataset)
        data = json.loads(manifest.read_text(encoding="utf8"))
        check_training_input(data)
        frames = data["frames"]
        self.check()
        if sys.platform == "darwin":
            self._train_metal(dataset, len(frames))
            return
        if use_cuda_surfel():
            self._train_cuda(dataset, len(frames))
            return
        self._train_brush(dataset, len(frames))

    def _emit_prepare(self, detail, message, progress=None):
        ev = {"stage": "prepare", "detail": detail, "message": message}
        if progress is not None:
            ev["progress"] = round(max(0.0, min(1.0, float(progress))), 3)
        self.notify(ev)

    def _train_cuda(self, dataset, frame_count):
        from tools.splat.cuda_trainer import run_cuda_training

        def on_train_start(total_steps=None):
            if total_steps and total_steps != self.steps:
                self.steps = total_steps
            self.event("train", frames=frame_count, steps=self.steps, checkpoint=0, engine="cuda_surfel")

        def on_progress(step, count):
            self.event("train", iteration=step, steps=self.steps, splats=count, checkpoint=0, engine="cuda_surfel")

        ply, itex, stats = run_cuda_training(
            dataset,
            self.folder,
            steps=self.steps,
            seed=self.info["seed"],
            check_cancel=self.check,
            on_prepare=self._emit_prepare,
            on_train_start=on_train_start,
            on_progress=on_progress,
            stop_event=self.stop,
        )
        self.check()
        self.event("convert", checkpoint=self.steps, ply=str(ply.relative_to(self.folder)))
        temp = self.model.with_suffix(".tmp")
        info = pack_irgs_v3(ply, temp, itex_path=itex, has_sh3=True)
        count = info["count"]
        self.check()
        digest = validate_model(temp, count, "irgs3")
        temp.replace(self.model)
        self.event(
            "complete",
            mode="irgs3",
            count=count,
            tex_res=info["tex_res"],
            sha256=digest,
            engine="cuda_surfel",
            elapsed_sec=stats.get("elapsed_sec"),
            peak_vram_mib=stats.get("peak_vram_mib"),
            gpu=stats.get("gpu"),
        )

    def _train_metal(self, dataset, frame_count):
        from tools.splat.metal_trainer import run_metal_training

        def on_train_start(total_steps=None):
            if total_steps and total_steps != self.steps:
                self.steps = total_steps
            self.event("train", frames=frame_count, steps=self.steps, checkpoint=0, engine="metal_surfel")

        def on_progress(step, count):
            self.event("train", iteration=step, steps=self.steps, splats=count, checkpoint=0, engine="metal_surfel")

        ply, itex, stats = run_metal_training(
            dataset,
            self.folder,
            steps=self.steps,
            seed=self.info["seed"],
            check_cancel=self.check,
            on_prepare=self._emit_prepare,
            on_train_start=on_train_start,
            on_progress=on_progress,
            stop_event=self.stop,
        )
        self.check()
        self.event("convert", checkpoint=self.steps, ply=str(ply.relative_to(self.folder)))
        temp = self.model.with_suffix(".tmp")
        info = pack_irgs_v3(ply, temp, itex_path=itex, has_sh3=True)
        count = info["count"]
        self.check()
        digest = validate_model(temp, count, "irgs3")
        temp.replace(self.model)
        self.event(
            "complete",
            mode="irgs3",
            count=count,
            tex_res=info["tex_res"],
            sha256=digest,
            engine="metal_surfel",
            elapsed_sec=stats.get("elapsed_sec"),
        )

    def _train_brush(self, dataset, frame_count):
        self.event("train", frames=frame_count, checkpoint=0)
        output = self.folder / "exports"
        output.mkdir()
        every = 15000 if self.steps % 15000 == 0 else self.steps
        command = [
            str(self.brush),
            str(dataset),
            "--total-steps",
            str(self.steps),
            "--sh-degree",
            "3",
            "--seed",
            "42",
            "--export-every",
            str(every),
            "--export-path",
            str(output),
            "--export-name",
            "model_{iter}.ply",
        ]
        env = dict(os.environ, RUST_LOG="brush_cli=info,brush_process=info,wgpu_hal=info")
        log_path = self.folder / "brush.log"
        with (
            log_path.open("wb") as log,
            log_path.open("rb") as reader,
            subprocess.Popen(
                command,
                cwd=self.folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                env=env,
                **process_options(),
            ) as proc,
        ):
            try:
                while proc.poll() is None:
                    self.stop.wait(0.4)
                    self.check()
                    matches = re.findall(rb"Refine iter (\d+), (\d+) splats", reader.read())
                    if matches:
                        step, count = map(int, matches[-1])
                        checkpoints = [k for k in self._exports(output) if k < step]
                        self.event(
                            "train", iteration=step, splats=count, checkpoint=max(checkpoints, default=0)
                        )
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
        self.check()
        ply = self._exports(output).get(self.steps)
        if proc.returncode or not ply:
            raise RuntimeError(
                f"Brush 未生成最终模型（退出码 {proc.returncode}），请查看任务目录的 brush.log"
            )
        self.event("convert", checkpoint=self.steps, ply=str(ply.relative_to(self.folder)))
        mode = "irgs2"
        temp = self.model.with_suffix(".tmp")
        try:
            _, count = convert_ply_to_splat(ply, temp, 2097151, mode)
        except ValueError as exc:
            if "IRGS v2 requires" not in str(exc):
                raise
            mode = "irgs"
            _, count = convert_ply_to_splat(ply, temp, 8388607, mode)
        self.check()
        digest = validate_model(temp, count, mode)
        temp.replace(self.model)
        self.event("complete", mode=mode, count=count, sha256=digest)

    @staticmethod
    def _exports(output):
        return {
            int(m[1]): p for p in output.glob("*.ply") if (m := re.fullmatch(r"model_(\d+)\.ply", p.name))
        }

    @classmethod
    def publish_local(cls, folder, source, notify=lambda event: None, replace=False):
        """Publish any completed local run's verified room.splat to a selected server room."""
        folder = Path(folder)
        info = json.loads((folder / "job.json").read_text(encoding="utf8"))
        if info.get("stage") not in ("complete", "published") or not source.client:
            raise ValueError("只有已完成的本地重建结果可推送到房间")
        if source.baseline[2] and not replace:
            raise ValueError("替换现有模型需要再次确认")
        model = folder / "room.splat"
        digest = validate_model(model, info["count"], info["mode"])
        if digest != info["sha256"]:
            raise ValueError("本机模型校验失败，请重新训练")
        notify(dict(info, stage="publishing"))
        media = publish_model(source.client, source.room, source.baseline, model, digest)
        info.update(stage="published", media=media, published_room=source.room)
        tmp = folder / "job.tmp"
        tmp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(folder / "job.json")
        notify(dict(info))
        return media

    def publish(self, replace=False):
        src = self.source
        with self.running:
            if not src.client or self.info["stage"] != "complete":
                raise ValueError("只有已完成的服务端采集任务可发布")
            if src.baseline[2] and not replace:
                raise ValueError("替换现有模型需要再次确认")
            digest = validate_model(self.model, self.info["count"], self.info["mode"])
            if digest != self.info["sha256"]:
                raise ValueError("本机模型已变化，请重新训练")
            latest = target(src.client.state(), src.room)
            if latest[1:] != src.baseline[1:]:
                raise ValueError("该房间的扫描或实景在训练期间已更新，本地重建结果已保留，请刷新后再发布")
            self.event("publishing")
            try:
                media = publish_model(src.client, src.room, latest, self.model, digest)
            except Exception:
                self.event("complete")
                raise
            self.event("published", media=media)
