"""Start with python3 -m server from the project root."""
import argparse
import hmac
import hashlib
import re
from functools import lru_cache
import json
import mimetypes
import os
import secrets
import shutil
import signal
import socket
import sys
import tempfile
import threading
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .ai import Assistant
from .example import example_state
from .scene import identifier, require, search
from .store import Conflict, Store

WEB = Path(__file__).resolve().parents[1] / "web"
LIMITS = {"json": 24, "jpg": 10, "png": 24, "glb": 128, "usdz": 512, "zip": 1024, "ply": 512, "splat": 256}
mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("model/vnd.usdz+zip", ".usdz")
mimetypes.add_type("application/zip", ".zip")
mimetypes.add_type("application/octet-stream", ".ply")
mimetypes.add_type("application/octet-stream", ".splat")


@lru_cache(maxsize=512)
def media_digest(path, size, modified_ns, inode):
    # IDs are immutable. Include file identity in case a backup was restored.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        # 家庭查询可能包含私人物品名，不记录 URL。
        pass

    def headers_for(self, status, kind, length, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "connect-src 'self' blob:; img-src 'self' data: blob:; frame-ancestors 'none'; base-uri 'none'")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def respond(self, result, code=200):
        data = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        self.headers_for(code, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def file(self, path):
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with path.open("rb") as stream:
            self.headers_for(200, kind, path.stat().st_size)
            shutil.copyfileobj(stream, self.wfile)

    def media_file(self, path, head_only=False):
        stat = path.stat()
        size = stat.st_size
        digest = media_digest(path, size, stat.st_mtime_ns, stat.st_ino)
        tag = f'"{digest}"'
        headers = {"Accept-Ranges": "bytes", "ETag": tag, "X-Content-SHA256": digest}
        if head_only:
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            return self.headers_for(200, kind, size, headers)
        start, end, status = 0, size - 1, 200
        requested = self.headers.get("Range")
        if requested and self.headers.get("If-Range", tag) == tag:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested.strip())
            if match and any(match.groups()):
                left, right = match.groups()
                if left:
                    start = int(left)
                    if right:
                        end = min(end, int(right))
                else:
                    start = max(0, size - int(right))
                if start > end:
                    headers["Content-Range"] = f"bytes */{size}"
                    return self.headers_for(416, "application/octet-stream", 0, headers)
                status = 206
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        length = end - start + 1
        kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.headers_for(status, kind, length, headers)
        with path.open("rb") as stream:
            stream.seek(start)
            while length:
                block = stream.read(min(length, 1024 * 1024))
                if not block:
                    break
                self.wfile.write(block)
                length -= len(block)

    def upload(self, ext, size, requested_id=None):
        require(ext in LIMITS and 0 < size <= LIMITS[ext] * 1024**2, "文件类型或大小不符合要求")
        if requested_id is not None:
            if not isinstance(requested_id, str) or requested_id.startswith("local_") or not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", requested_id):
                # Drain small request bodies so Windows/HTTP clients cleanly receive HTTP 400 JSON instead of TCP RST.
                remaining = min(size, 4 * 1024**2)
                while remaining > 0:
                    chunk = self.rfile.read(min(remaining, 1024**2))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                raise ValueError("不能使用无效或本机临时资源 ID")
            uid = requested_id
        else:
            uid = uuid.uuid4().hex
        folder = self.server.store.folder
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                while size:
                    chunk = self.rfile.read(min(size, 1024**2))
                    require(chunk, "附件上传中断")
                    stream.write(chunk)
                    size -= len(chunk)
                stream.close()
                if ext == "usdz":
                    require(zipfile.is_zipfile(tmp), "无效的 USDZ")
                elif ext == "zip":
                    require(zipfile.is_zipfile(tmp), "无效的 ZIP 归档")
                elif ext == "ply":
                    with tmp.open("rb") as model:
                        head = model.read(5)
                    require(head in (b"ply\n", b"ply\r\n") or head.startswith(b"ply\n"), "无效的 PLY 点云/高斯文件")
                elif ext == "splat":
                    file_size = tmp.stat().st_size
                    require(file_size >= 32 and file_size % 32 == 0, "无效的 SPLAT 文件（须为 32 字节整数倍）")
                    with tmp.open("rb") as model:
                        header = model.read(32)
                    if header[:4] == b"IRGS":
                        require(len(header) == 32 and file_size >= 64, "IRGS 头长度错误")
                        version = int.from_bytes(header[4:8], "little")
                        count = int.from_bytes(header[8:12], "little")
                        if version == 3:
                            tex_res = int.from_bytes(header[12:16], "little")
                            flags = int.from_bytes(header[16:20], "little")
                            stride = 128 if (flags & 1) else 32
                            raw_len = 32 + count * stride + count * tex_res * tex_res * 3
                            expected = raw_len + ((32 - (raw_len % 32)) % 32)
                            require(
                                count > 0
                                and tex_res in (0, 4, 8, 16)
                                and (flags & ~1) == 0
                                and file_size == expected,
                                "IRGS v3 头或文件长度错误",
                            )
                        else:
                            stride = {1: 32, 2: 128}.get(version, 0)
                            require(stride and count and file_size == 32 + count * stride, "IRGS 版本或点数错误")
                elif ext == "json":
                    json.loads(tmp.read_bytes())
                elif ext == "png":
                    with tmp.open("rb") as image:
                        require(image.read(8) == b"\x89PNG\r\n\x1a\n", "请选择 PNG 图片")
                elif ext == "glb":
                    with tmp.open("rb") as model:
                        header = model.read(12)
                    file_size = tmp.stat().st_size
                    require(
                        len(header) == 12
                        and file_size >= 20
                        and header[:4] == b"glTF"
                        and int.from_bytes(header[4:8], "little") == 2
                        and int.from_bytes(header[8:12], "little") <= file_size,
                        "无效的 GLB 模型",
                    )
                else:
                    with tmp.open("rb") as image:
                        require(image.read(3) == b"\xff\xd8\xff", "请选择 JPEG 照片")
                dest = folder / f"{uid}.{ext}"
                if dest.is_file():
                    existing_stat = dest.stat()
                    new_stat = tmp.stat()
                    existing_hash = media_digest(dest, existing_stat.st_size, existing_stat.st_mtime_ns, existing_stat.st_ino)
                    new_hash = media_digest(tmp, new_stat.st_size, new_stat.st_mtime_ns, new_stat.st_ino)
                    require(existing_hash == new_hash, "资源 ID 已存在且内容不一致")
                    return {"id": uid}
                tmp.replace(dest)
            finally:
                stream.close()
                tmp.unlink(missing_ok=True)
        return {"id": uid}

    def handle_request(self):
        url = urlsplit(self.path)
        path = url.path
        params = parse_qs(url.query)
        if not path.startswith("/api/"):
            target = WEB / ("index.html" if path == "/" else path[1:])
            if self.command == "GET" and target.resolve().parent == WEB and target.is_file():
                return self.file(target)
            return self.respond({"error": "不存在"}, 404)
        auth = self.headers.get("Authorization", "")
        if not hmac.compare_digest(auth.encode(), ("Bearer " + self.server.code).encode()):
            return self.respond({"error": "配对码不正确或已过期"}, 401)
        store = self.server.store
        action = path[5:]
        if self.command == "HEAD":
            if action.startswith("media/"):
                try:
                    return self.media_file(store.media(action[6:]), head_only=True)
                except ValueError:
                    return self.headers_for(404, "application/json; charset=utf-8", 0)
            return self.headers_for(404, "application/json; charset=utf-8", 0)
        if self.command == "GET":
            if action == "state":
                return self.respond(store.read())
            if action == "media-ids":
                return self.respond({"ids": store.media_ids()})
            if action == "example":
                return self.respond(example_state())
            if action == "search":
                use_example = params.get("example", ["0"])[0] == "1"
                target_state = example_state() if use_example else store.read()
                return self.respond({"hits": search(target_state, params.get("q", [""])[0][:160])})
            if action.startswith("media/"):
                return self.media_file(store.media(action[6:]))
            return self.respond({"error": "不存在"}, 404)
        size = int(self.headers.get("Content-Length", 0))
        if action == "media":
            requested_id = params["id"][0] if "id" in params and params["id"] else None
            return self.respond(self.upload(params["ext"][0], size, requested_id=requested_id))
        require(0 < size <= 24 * 1024**2, "场景数据过大或为空")
        data = json.loads(self.rfile.read(size))
        require(isinstance(data, dict))
        self.respond(store.update(action, data))

    def do_GET(self):
        try:
            self.handle_request()
        except Conflict:
            self.respond({"error": "数据已在另一端更新，请刷新后重新编辑"}, 409)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError, json.JSONDecodeError):
            self.respond({"error": "请求字段缺失或格式不正确"}, 400)
        except ValueError as error:
            self.respond({"error": str(error)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            self.respond({"error": "服务处理失败，请检查服务日志"}, 500)
            raise

    do_POST = do_GET
    do_HEAD = do_GET


def create_server(address, folder, code, role="studio", node_name=None):
    server = ThreadingHTTPServer(address, Handler)
    server.store = Store(folder, Assistant(), role=role, node_name=node_name)
    server.code = code
    return server


def default_data_dir():
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/iRoom"
    base = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
    return base / "iRoom"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.getenv("IROOM_HOST") or "127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.getenv("IROOM_PORT") or 8765))
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--role", choices=("nas", "studio"), default=os.getenv("IROOM_ROLE") or "nas")
    parser.add_argument("--no-mdns", action="store_true", help="Disable LAN mDNS advertisement")
    args = parser.parse_args()
    require(1 <= args.port <= 65535, "端口号必须在 1 到 65535 之间")
    data_env = os.getenv("IROOM_DATA")
    data_dir = args.data or (Path(data_env) if data_env else default_data_dir())
    os.umask(0o077)
    code = os.getenv("IROOM_PAIR_CODE") or secrets.token_hex(8)
    require(len(code) >= 8 and code.isascii() and code.isalnum(), "配对码至少 8 位英文字母或数字")
    with create_server((args.host, args.port), data_dir, code, role=args.role) as http:
        mdns = None
        if args.host == "0.0.0.0" and not args.no_mdns:
            try:
                from tools.studio.mdns import MdnsAdvertiser
                mdns = MdnsAdvertiser(
                    http.store.node_name,
                    http.server_port,
                    txt={"id": http.store.node_id, "role": args.role},
                )
                mdns.start()
            except Exception:
                mdns = None

        def stop(_signum, _frame):
            threading.Thread(target=http.shutdown, daemon=True).start()

        signal.signal(signal.SIGTERM, stop)
        host = socket.gethostname().split(".")[0] + ".local" if args.host == "0.0.0.0" and sys.platform == "darwin" else args.host
        print(f"iRoom ({args.role})  http://{host}:{args.port}   配对码：{code}   节点：{http.store.node_id[:8]}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            if mdns is not None:
                mdns.stop()


if __name__ == "__main__":
    main()
