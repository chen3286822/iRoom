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


def usb_libraries(cache):
    archive = cache / "ios.zip"
    if not archive.exists():
        urllib.request.urlretrieve(
            "https://api.nuget.org/v3-flatcontainer/imobiledevice-net/1.3.17/imobiledevice-net.1.3.17.nupkg",
            archive)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != "c5e56223fb5be849f9f599b26898e459a985c9db90ecfe27121ed2eaa1e47b5b":
        raise ValueError("USB library SHA-256 mismatch")
    folder = cache / "usb"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        for name in ("imobiledevice", "usbmuxd", "plist", "libssl-1_1-x64", "libcrypto-1_1-x64"):
            path = folder / (name + ".dll")
            path.write_bytes(package.read("runtimes/win-x64/native/" + path.name))
    return folder


def metal_trainer(repo, cache):
    folder = cache / "metal-trainer"
    folder.mkdir(parents=True, exist_ok=True)
    src = repo / "tools/experiments/MetalE03Trainer.swift"
    shd = repo / "tools/experiments/MetalE03Shaders.metal"
    src_hash = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    stamp = folder / "source.sha256"
    binary = folder / "iroom_metal_trainer"
    if not binary.is_file() or not stamp.is_file() or stamp.read_text().strip() != src_hash:
        subprocess.run(["xcrun", "swiftc", "-O", str(src), "-o", str(binary)], check=True)
        binary.chmod(0o755)
        stamp.write_text(src_hash)
    shutil.copy2(shd, folder / "MetalE03Shaders.metal")
    return folder


def main():
    repo = Path(__file__).resolve().parents[2]
    app = repo / "artifacts/studio"
    cache = app / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    windows = sys.platform == "win32"
    has_cuda_torch = False
    if windows:
        try:
            import torch
            has_cuda_torch = bool(torch.cuda.is_available() or getattr(torch.version, "cuda", None))
        except Exception:
            has_cuda_torch = False
    assets = None
    if not windows:
        assets = metal_trainer(repo, cache)
    else:
        try:
            assets = brush(cache)
        except Exception:
            if not has_cuda_torch:
                raise
            assets = None
    dist = app / "dist" / "0.3.0"
    output = dist / "iRoom Studio"
    build = app / "build"
    build.mkdir(exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--console",
        "--onedir",
        "--noupx",
        "--name",
        "StudioCore",
        "--paths",
        str(repo),
        "--distpath",
        str(output if windows else build / "core"),
        "--specpath",
        str(build),
        "--workpath",
        str(build),
        "--add-data",
        f"{repo / 'web'}:web",
        "--exclude-module",
        "playwright",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "matplotlib",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "IPython",
    ]
    if windows:
        if has_cuda_torch:
            cmd += [
                "--add-data", f"{repo / 'tools/experiments/CudaE07Shaders.cu'}:cuda-trainer",
                "--hidden-import", "tools.experiments.torch_e07_trainer",
                "--hidden-import", "tools.experiments.cuda_e07_backend",
                "--hidden-import", "tools.splat.cuda_trainer",
                "--hidden-import", "tools.splat.metal_trainer",
                "--hidden-import", "tools.studio.mdns",
                "--collect-binaries", "pycolmap",
                "--collect-binaries", "numpy",
            ]
        else:
            cmd += ["--exclude-module", "pycolmap", "--exclude-module", "numpy", "--hidden-import", "tools.studio.mdns"]
        if assets is not None:
            for file in assets.iterdir():
                if file.name in ("brush_app", "brush_app.exe", "LICENSE", "README.md", "CHANGELOG.md"):
                    cmd += [
                        "--add-binary" if file.name.startswith("brush_app") else "--add-data",
                        f"{file}:brush-0.3.0",
                    ]
        try:
            cmd += ["--add-data", f"{usb_libraries(cache)}:usb"]
        except Exception:
            if not has_cuda_torch:
                raise
    else:
        cmd += [
            "--add-binary", f"{assets / 'iroom_metal_trainer'}:metal-trainer",
            "--add-data", f"{assets / 'MetalE03Shaders.metal'}:metal-trainer",
            "--hidden-import", "tools.splat.metal_trainer",
            "--hidden-import", "tools.studio.mdns",
            "--collect-binaries", "pycolmap",
            "--collect-binaries", "numpy",
        ]
    entry = "protocol.py"
    subprocess.run(cmd + [str(repo / "tools/studio" / entry)], check=True, cwd=repo)
    if not windows:
        from tools.studio.mac.build import package
        package(repo, build, dist)
    else:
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
            [sys.executable, "-m", "AITest.Integration.studio_sample", str(build / "sample.zip"), "--room"],
            cwd=repo,
            check=True,
        )
        from tools.studio.scan import pack
        pack(build / "sample.zip", output / "sample.iroomscan")
        if "--zip" in sys.argv or not has_cuda_torch:
            shutil.make_archive(str(dist / "iRoom-Studio-Windows-x64"), "zip", output.parent, output.name)
        print(f"Windows iRoom Studio ready: {output / 'iRoom Studio.exe'}")


if __name__ == "__main__":
    main()
