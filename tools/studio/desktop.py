"""Developer launcher for the native desktop application on each platform."""
import subprocess
import sys
from pathlib import Path


def main():
    dist = Path(__file__).resolve().parents[2] / "artifacts/studio/dist/0.3.0"
    if sys.platform == "win32":
        executable = dist / "iRoom Studio/iRoom Studio.exe"
    elif sys.platform == "darwin":
        executable = dist / "iRoom Studio.app/Contents/MacOS/iRoom Studio"
    else:
        raise SystemExit("Studio 桌面端支持 macOS 与 Windows。")
    if not executable.is_file():
        raise SystemExit("请先运行 python -m tools.studio.build")
    return subprocess.call([str(executable), *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
