"""Disposable localhost fixture for simulator and browser tests. Never opens the user's database."""
import os
import tempfile
from pathlib import Path

from server.__main__ import create_server
from .test_workflow import sample


def main():
    os.environ.pop("IROOM_AI_KEY", None)
    os.environ.pop("IROOM_AI_BASE", None)
    with tempfile.TemporaryDirectory() as folder:
        with create_server(("127.0.0.1", 18765), Path(folder), "testOnly") as app:
            study = sample()
            bedroom = sample("bedroom", "卧室")
            bedroom["group"] = study["group"]
            for point in bedroom["polygon"]:
                point["x"] += 6
            for item in bedroom["furniture"] + bedroom["surfaces"]:
                item["pose"]["x"] += 6
            bedroom["furniture"][1]["containers"] = []
            bedroom["furniture"][1]["name"] = "衣柜"
            app.store.update("rooms", {"revision": 0, "rooms": [study, bedroom]})
            print("测试库 http://127.0.0.1:18765  配对码 testOnly", flush=True)
            try:
                app.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
