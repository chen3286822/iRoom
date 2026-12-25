"""Package the SwiftUI frontend and private StudioCore CLI (Apple Silicon)."""
import plistlib
import shutil
import subprocess
import sys
from importlib.metadata import distribution

from tools.studio.scan import pack


def package(repo, build, dist):
    app = build / "native" / "iRoom Studio.app"
    if app.exists():
        shutil.rmtree(app)
    contents = app / "Contents"
    resources = contents / "Resources"
    binary = contents / "MacOS" / "iRoom Studio"
    binary.parent.mkdir(parents=True)
    resources.mkdir()
    shutil.copytree(build / "core" / "StudioCore", resources / "StudioCore", symlinks=True)
    swift = sorted((repo / "tools/studio/mac").glob("*.swift"))
    subprocess.run([
        "xcrun", "swiftc", "-O", "-parse-as-library", "-target", "arm64-apple-macos14.0",
        *swift, repo / "iOS/iRoom/SplatView.swift", "-o", binary,
    ], check=True)
    info = {
        "CFBundleExecutable": binary.name,
        "CFBundleIdentifier": "local.iroom.Studio",
        "CFBundleName": binary.name,
        "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": dist.name,
        "CFBundleVersion": "2",
        "CFBundleIconFile": "AppIcon",
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "NSLocalNetworkUsageDescription": "连接你选择的家庭服务，或在开启共享时接收 iPhone 扫描。",
        "NSBonjourServices": ["_iroom._tcp"],
        "CFBundleDocumentTypes": [{
            "CFBundleTypeName": "iRoom Scan", "CFBundleTypeExtensions": ["iroomscan"],
            "CFBundleTypeRole": "Viewer", "LSHandlerRank": "Owner",
        }],
    }
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    from PIL import Image
    with Image.open(repo / "iOS/iRoom/Assets.xcassets/AppIcon.appiconset/AppIcon.png") as img:
        img.save(resources / "AppIcon.icns")
    subprocess.run([sys.executable, "-m", "AITest.Integration.studio_sample",
                    str(build / "sample.zip"), "--room"], cwd=repo, check=True)
    pack(build / "sample.zip", resources / "sample.iroomscan")
    pillow = distribution("pillow")
    license_file = next(p for p in pillow.files if str(p).endswith("/licenses/LICENSE"))
    shutil.copy(pillow.locate_file(license_file), resources / "Pillow-LICENSE.txt")
    shutil.copy(repo / "tools/studio/README.md", resources)
    subprocess.run(["codesign", "--force", "--sign", "-", str(app)], check=True)
    subprocess.run(["codesign", "--verify", "--deep", "--strict", str(app)], check=True)
    dist.mkdir(exist_ok=True, parents=True)
    destination = dist / app.name
    if destination.exists():
        previous = build / "previous" / app.name
        if previous.exists():
            shutil.rmtree(previous)
        previous.parent.mkdir(exist_ok=True)
        destination.rename(previous)
    app.rename(destination)
    print("SwiftUI Studio:", destination)
