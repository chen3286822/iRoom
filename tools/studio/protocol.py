"""One request per process. UTF-8 JSON on stdin, newline-delimited JSON on stdout."""

import json
import sys
import os
import socket
import threading
import zipfile
from urllib.error import HTTPError, URLError
from pathlib import Path

from tools.studio.core import (
    Cancelled,
    Client,
    Job,
    LocalServer,
    Source,
    bundled_brush,
    data_dir,
    default_training_steps,
    persistent_pair_code,
    sync_with_peer,
)


def execute(request, emit, watch=False):
    action = request["action"]
    if action in ("usb-list", "usb-import"):
        from tools.studio.usb import documents, files, import_scan
        with documents() as (lib, afc):
            if action == "usb-list":
                emit({"stage": "usb", "files": sorted(files(lib, afc))})
            else:
                path = import_scan(lib, afc, request["name"], data_dir() / "imports")
                emit({"stage": "imported", "path": str(path)})
        return
    if action == "sync-peer":
        home = Path(request["local_home"]) if request.get("local_home") else (data_dir() / "home")
        sync_with_peer(home, request["address"], request["code"], emit)
        return
    if action == "share" and watch:
        from tools.studio.mdns import MdnsAdvertiser, lan_ipv4_addresses

        home = data_dir() / "home"
        code = persistent_pair_code(home, reset=request.get("reset_code") is True)
        try:
            server = LocalServer(home, share=True, port=8765, code=code, role="studio")
        except OSError:
            server = LocalServer(home, share=True, port=0, code=code, role="studio")
        ips = lan_ipv4_addresses()
        node_id = server.http.store.node_id
        mdns = None
        bonjour_ok = False
        if sys.platform != "darwin":
            mdns = MdnsAdvertiser(
                socket.gethostname(),
                server.http.server_port,
                ips,
                txt={"id": node_id, "role": "studio"},
            )
            bonjour_ok = mdns.start()
        try:
            emit(
                {
                    "stage": "sharing",
                    "code": server.code,
                    "port": server.http.server_port,
                    "addresses": [f"http://{ip}:{server.http.server_port}" for ip in ips],
                    "bonjour": bonjour_ok,
                    "hostname": socket.gethostname(),
                    "node_id": node_id,
                    "role": "studio",
                }
            )
            sys.stdin.buffer.readline()
        finally:
            if mdns is not None:
                mdns.stop()
            server.close()
        return
    client = None
    if request.get("address"):
        client = Client(request["address"], request["code"])
        state = client.state()
        if action == "rooms":
            emit(
                {
                    "stage": "rooms",
                    "revision": state["revision"],
                    "rooms": [
                        {k: r.get(k) for k in ("name", "id", "frames", "splat")}
                        for r in state["rooms"]
                        if r.get("frames")
                    ],
                    "all_rooms": [
                        {k: r.get(k) for k in ("name", "id", "frames", "splat")}
                        for r in state["rooms"]
                    ],
                }
            )
            return
        if action == "rename":
            new_name = str(request.get("name", "")).strip()
            if not new_name or len(new_name) > 120:
                raise ValueError("房间名称不能为空或超过 120 字")
            rev = state["revision"] if request.get("revision") is None else request["revision"]
            updated = client.rename_room(request["room"], new_name, rev)
            emit({"stage": "renamed", "name": new_name, "revision": updated["revision"]})
            return
        source = (
            Source.for_publish(client, state, request["room"])
            if action == "publish-local"
            else Source.selected(client, state, request["room"])
        )
        if request["revision"] != state["revision"]:
            raise ValueError("家庭已变更，请刷新")
    else:
        source = Source(archive=Path(request["archive"]))
    if action == "train":
        default_steps = default_training_steps()
        job = Job(source, data_dir() / "runs", bundled_brush(), request.get("steps", default_steps), emit)
        emit({"stage": "folder", "path": str(job.folder)})
        if watch:
            # The UI sends a byte to cancel. Closing its pipe also stops Brush.
            def listen():
                try:
                    os.read(sys.stdin.fileno(), 1)
                finally:
                    job.stop.set()

            threading.Thread(target=listen, daemon=True).start()
        job.run()
        if client and request.get("auto_publish") is True:
            job.publish(replace=True)
    elif action == "reopen" and client:
        Job.reopen(Path(request["folder"]), source, emit)
    elif action == "publish" and client and request.get("confirm") is True:
        job = Job.reopen(Path(request["folder"]), source, emit)
        job.publish(replace=request.get("replace") is True)
    elif action == "publish-local" and client and request.get("confirm") is True:
        Job.publish_local(Path(request["folder"]), source, emit, replace=request.get("replace") is True)
    else:
        raise ValueError("不支持的命令或未确认发布")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "--cuda-train":
        from tools.experiments.torch_e07_trainer import main as cuda_main
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        cuda_main()
        return

    def emit(event):
        print(json.dumps(event), flush=True)

    try:
        execute(json.loads(sys.stdin.buffer.readline()), emit, watch=True)
    except Cancelled:
        return
    except zipfile.BadZipFile:
        emit({"stage": "error", "message": "无法打开扫描文件。请重新导出完整的 ZIP 采集包。"})
        raise SystemExit(1)
    except HTTPError as exc:
        message = {401: "配对码不正确或已过期，请重新输入。", 409: "家庭数据有更新，请刷新房间后再试。"}
        emit({"stage": "error", "message": message.get(exc.code, f"服务请求失败（HTTP {exc.code}）")})
        raise SystemExit(1)
    except (URLError, TimeoutError):
        emit({"stage": "error", "message": "无法连接，请检查服务地址和局域网连接。"})
        raise SystemExit(1)
    except Exception as exc:
        message = str(exc)
        if isinstance(exc, (KeyError, ValueError, FileNotFoundError)) and message.isascii():
            message = "未能读取完整的扫描或任务数据，请检查文件后再试。"
        emit({"stage": "error", "message": message})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
