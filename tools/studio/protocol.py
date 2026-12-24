"""One request per process. UTF-8 JSON on stdin, newline-delimited JSON on stdout."""

import json
import sys
from pathlib import Path

from tools.studio.core import Client, Job, Source, bundled_brush, data_dir


def execute(request, emit):
    action = request["action"]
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
                }
            )
            return
        source = Source.selected(client, state, request["room"])
        if request["revision"] != state["revision"]:
            raise ValueError("家庭已变更，请刷新")
    else:
        source = Source(archive=Path(request["archive"]))
    if action == "train":
        job = Job(source, data_dir() / "runs", bundled_brush(), request.get("steps", 30000), emit)
        emit({"stage": "folder", "path": str(job.folder)})
        job.run()
    elif action == "publish" and client and request.get("confirm") is True:
        job = Job.reopen(Path(request["folder"]), source, emit)
        job.publish(replace=request.get("replace") is True)
    else:
        raise ValueError("不支持的命令或未确认发布")


def main():
    def emit(event):
        print(json.dumps(event), flush=True)

    try:
        execute(json.loads(sys.stdin.buffer.readline()), emit)
    except Exception as exc:
        emit({"stage": "error", "message": str(exc)})
        raise SystemExit(1)


if __name__ == "__main__":
    main()
