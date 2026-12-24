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
    repo = Path(__file__).resolve().parents[2]
    app = repo / "artifacts/studio"
    cache = app / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    assets = brush(cache)
    windows = sys.platform == "win32"
    dist = app / "dist"
    output = dist / "iRoom Studio"
    build = app / "build"
    build.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--console" if windows else "--windowed",
        "--onedir",
        "--noupx",
        "--name",
        "StudioCore" if windows else "iRoom Studio",
        "--paths",
        str(repo),
        "--distpath",
        str(output if windows else dist),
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
    entry = "protocol.py" if windows else "desktop.py"
    subprocess.run(cmd + [str(repo / "tools/studio" / entry)], check=True, cwd=repo)
    if windows:
        icon = build / "iRoom.ico"
        from PIL import Image

        with Image.open(repo / "iOS/iRoom/Assets.xcassets/AppIcon.appiconset/AppIcon.png") as image:
            image.save(icon, format="ICO", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
        subprocess.run(
            [
                "dotnet",
                "build",
                "tools/studio/windows/Studio.csproj",
                "-c",
                "Release",
                "-o",
                str(output),
                "-p:NuGetAudit=false",
                "-p:DebugType=None",
                f"-p:StudioIcon={icon}",
                "--artifacts-path",
                str(build / "dotnet"),
            ],
            cwd=repo,
            check=True,
        )
        shutil.copy(repo / "tools/studio/README.md", output)
        shutil.copy(Path(sys.base_prefix) / "LICENSE.txt", output / "Python-LICENSE.txt")
        pillow = distribution("pillow")
        license_file = next(p for p in pillow.files if str(p).endswith("/licenses/LICENSE"))
        shutil.copy(pillow.locate_file(license_file), output / "Pillow-LICENSE.txt")
        subprocess.run(
            [sys.executable, "-m", "AITest.Integration.studio_sample", str(output / "sample.zip"), "--room"],
            cwd=repo,
            check=True,
        )
        shutil.make_archive(str(dist / "iRoom-Studio-Windows-x64"), "zip", output.parent, output.name)


if __name__ == "__main__":
    main()
