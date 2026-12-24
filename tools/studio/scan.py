"""iRoom Scan v1. A 48-byte little-endian envelope around the NAS capture."""
import hashlib
import os
import struct
import tempfile
import zipfile
from pathlib import Path

MAGIC = b"IRSCAN\x01\n"
HEADER = struct.Struct("<8sQ32s")
LIMIT = 1024**3


def read_header(stream):
    raw = stream.read(HEADER.size)
    if len(raw) != HEADER.size:
        raise ValueError("扫描文件不完整，请重新导出。")
    magic, size, digest = HEADER.unpack(raw)
    if magic != MAGIC:
        raise ValueError("无法识别扫描版本，请从 iRoom 重新导出。")
    if not 0 < size <= LIMIT or os.fstat(stream.fileno()).st_size != size + HEADER.size:
        raise ValueError("扫描文件大小不符，请重新传输。")
    return digest


def transfer(src, dst, check=lambda: None):
    digest = hashlib.sha256()
    while block := src.read(1024**2):
        check()
        digest.update(block)
        dst.write(block)
    return digest.digest()


def pack(source: Path, target: Path):
    if target.suffix.lower() != ".iroomscan" or not 0 < source.stat().st_size <= LIMIT:
        raise ValueError("请选择有效的采集包和 .iroomscan 输出文件。")
    with zipfile.ZipFile(source) as archive:
        if not set(archive.namelist()).intersection({"frames.json", "transforms.json"}):
            raise ValueError("缺少 iRoom 扫描数据。")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / "scan"
        with source.open("rb") as src, temp.open("wb") as dst:
            dst.write(bytes(HEADER.size))
            digest = transfer(src, dst)
            length = dst.tell() - HEADER.size
            dst.seek(0)
            dst.write(HEADER.pack(MAGIC, length, digest))
        temp.replace(target)


def unpack(source: Path, target: Path, check=lambda: None):
    if source.suffix.lower() != ".iroomscan":
        raise ValueError("请选择 .iroomscan 扫描文件。")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / "payload"
        with source.open("rb") as src, temp.open("xb") as dst:
            expected = read_header(src)
            if transfer(src, dst, check) != expected:
                raise ValueError("扫描文件校验失败，请重新传输。")
        temp.replace(target)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="转换旧版 iRoom 采集包")
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    output = args.archive.with_suffix(".iroomscan")
    if output.exists():
        parser.error("目标文件已经存在")
    pack(args.archive, output)
