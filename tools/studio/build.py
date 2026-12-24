"""Build from a clean Python environment on the target platform."""

import hashlib
from importlib.metadata import distribution
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

from tools.studio.core import data_dir

ASSETS = {
    "win32": (
        "x86_64-pc-windows-msvc.zip",
        "b68e3e9cf052d51bf3ee30776fa5a364de7f2ba13b58443128ff797bb7bcfcd6",
    ),
    "darwin": (
        "aarch64-apple-darwin.tar.xz",
        "65b2631398c839be3c1d4d7160fe2326389dec87830aac0710985e6690a1048c",
    ),
}


def brush(root):
    suffix, digest = ASSETS[sys.platform]
    archive = root / ("brush.zip" if sys.platform == "win32" else "brush.tar.xz")
    if not archive.exists():
        urllib.request.urlretrieve(
            "https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/brush-app-" + suffix, archive
        )
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Brush SHA-256 不一致，请检查 {archive}")
    folder = root / "brush-0.3.0"
    folder.mkdir(exist_ok=True)
    if sys.platform == "win32":
        with zipfile.ZipFile(archive) as z:
            for name in ("brush_app.exe", "LICENSE", "README.md", "CHANGELOG.md"):
                if not (folder / name).exists() or (folder / name).read_bytes() != z.read(name):
                    z.extract(name, folder)
    else:
        with tarfile.open(archive) as z:
            for item in z:
                name = Path(item.name).name
                if item.isfile() and name in ("brush_app", "LICENSE", "README.md", "CHANGELOG.md"):
                    with z.extractfile(item) as src, (folder / name).open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        (folder / "brush_app").chmod(0o755)
    return folder


def main():
    app = data_dir()
    app.mkdir(parents=True, exist_ok=True)
    assets = brush(app)
    repo = Path(__file__).resolve().parents[2]
    build = app / "build"
    build.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--onedir",
        "--noupx",
        "--name",
        "iRoom Studio",
        "--paths",
        str(repo),
        "--distpath",
        str(app / "dist"),
        "--specpath",
        str(build),
        "--workpath",
        str(build),
        "--add-data",
        f"{repo / 'web'}:web",
        "--exclude-module",
        "pycolmap",
        "--exclude-module",
        "numpy",
        "--exclude-module",
        "playwright",
    ]
    for file in assets.iterdir():
        if file.name in ("brush_app", "brush_app.exe", "LICENSE", "README.md", "CHANGELOG.md"):
            cmd += [
                "--add-binary" if file.name.startswith("brush_app") else "--add-data",
                f"{file}:brush-0.3.0",
            ]
    subprocess.run(cmd + [str(repo / "tools/studio/desktop.py")], check=True, cwd=repo)
    if sys.platform == "win32":
        output = app / "dist" / "iRoom Studio"
        shutil.copy(repo / "tools/studio/README.md", output)
        shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", output / "Python-LICENSE.txt")
        pillow = distribution("pillow")
        license_file = next(p for p in pillow.files if str(p).endswith("/licenses/LICENSE"))
        shutil.copy(pillow.locate_file(license_file), output / "Pillow-LICENSE.txt")
        subprocess.run([sys.executable, "-m", "AITest.Integration.studio_sample", str(output / "sample.zip")],
                       cwd=repo, check=True)
        shutil.make_archive(str(app / "iRoom-Studio-Windows-x64"), "zip", output.parent, output.name)


if __name__ == "__main__":
    main()
