"""Render the built-in tour in a dedicated browser when a viewer lacks WebGL 2."""
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
import shutil
from threading import BoundedSemaphore

from server.example import example_state


ROOMS = {room["id"] for room in example_state()["rooms"]}
# Playwright's synchronous API needs a single owner thread. Limit waiting
# callers so slow software rendering never produces an unbounded frame queue.
_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tour")
_slots = BoundedSemaphore(3)
_browser = None
_page = None
_driver = None


def parse_view(query):
    fields = query.split(",")
    if len(fields) != 9 or fields[0] not in ROOMS:
        raise ValueError("无效的房间或相机参数")
    x, y, z, yaw, pitch = map(float, fields[1:6])
    if not all(math.isfinite(v) and abs(v) < 1e5 for v in (x, y, z, yaw, pitch)):
        raise ValueError("无效的视角")
    w, h, fast = map(int, fields[6:])
    if not (1 <= w <= 1440 and 1 <= h <= 1080 and fast in (0, 1)):
        raise ValueError("无效的分辨率")
    return (fields[0], x, y, z, yaw, pitch, w, h, fast)


def _start(port):
    global _driver, _browser, _page
    from playwright.sync_api import sync_playwright
    if _driver is None:
        _driver = sync_playwright().start()
    if _browser:
        _browser.close()
    _browser = _driver.chromium.launch(
        executable_path=shutil.which("chromium"),
        args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
    )
    page = _browser.new_page()
    page.goto(f"http://127.0.0.1:{port}/render.html")
    page.wait_for_selector("#scene[data-ready]", state="attached", timeout=45000)
    _page = page


@lru_cache(maxsize=8)
def _draw(port, view):
    global _page
    try:
        if _page is None or _page.is_closed():
            _start(port)
        url = _page.evaluate("args => window.drawFrame(args)", view)
        if not url.startswith("data:image/jpeg;base64,"):
            raise RuntimeError("未能读取漫游画面")
        return base64.b64decode(url.split(",", 1)[1])
    except Exception:
        _page = None
        raise


def frame(port, view):
    if not _slots.acquire(blocking=False):
        return None
    future = _worker.submit(_draw, port, view)
    future.add_done_callback(lambda _: _slots.release())
    return future.result(timeout=75)
