"""Loopback-only walkthrough of the bundled example. Never opens the home database."""
import logging
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from server.__main__ import Handler, WEB
from server.example import example_state
from .frames import frame, parse_view


class Preview(Handler):
    def handle_request(self):
        path = urlsplit(self.path).path
        if self.command == "GET":
            if path == "/example.json":
                return self.respond(example_state())
            if path == "/frame.jpg":
                if self.headers.get("X-iRoom-Tour") != "1":
                    return self.respond({"error": "需要漫游请求"}, 403)
                view = parse_view(urlsplit(self.path).query)
                try:
                    image = frame(self.server.server_port, view)
                except Exception:
                    logging.exception("示例漫游渲染失败")
                    return self.respond({"error": "服务端渲染不可用"}, 503)
                if image is None:
                    return self.respond({"error": "渲染繁忙"}, 429)
                self.headers_for(200, "image/jpeg", len(image))
                return self.wfile.write(image)
            if path in ("/", "/tour.js", "/render.html", "/render.js", "/remote.js"):
                return self.file(Path(__file__).with_name("tour.html" if path == "/" else path[1:]))
            file = (WEB / path[1:]).resolve()
            if file.parent == WEB and file.is_file() and file.suffix in {".js", ".css", ".glb", ".jpg", ".png", ".hdr"}:
                return self.file(file)
        self.respond({"error": "不存在"}, 404)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 3000), Preview) as server:
        server.serve_forever()
