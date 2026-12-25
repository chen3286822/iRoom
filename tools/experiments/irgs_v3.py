"""Single-file atomic IRGS v3 container (geometry + optional per-splat quantized int8 texture).

Header (32 bytes, little-endian, 32-byte aligned):
  0..3   : magic   = b"IRGS"
  4..7   : version = 3 (uint32)
  8..11  : count   = number of splats (uint32)
  12..15 : tex_res = per-splat texture side T (uint32; 0 = untextured, e.g. 16 -> 16x16x3 int8)
  16..19 : flags   = bit 0: has_sh3 (0 -> 32 B/splat SH0, 1 -> 128 B/splat SH3)
  20..31 : reserved (12 zero bytes)

Payload:
  - count * (128 if has_sh3 else 32) bytes : exact IRGS v1/v2 splat records
  - count * tex_res * tex_res * 3 bytes    : int8 quantized texture residuals in [-0.75, +0.75]
  - optional zero padding to 32-byte total size multiple
"""

import argparse
import hashlib
import struct
import tempfile
from pathlib import Path

from tools.splat.ply_to_splat import convert_ply_to_splat

IRGS_V3_HEADER = struct.Struct("<4sIIII12x")
FLAG_HAS_SH3 = 1


def expected_v3_size(count: int, tex_res: int, has_sh3: bool) -> int:
    stride = 128 if has_sh3 else 32
    raw = 32 + count * stride + count * tex_res * tex_res * 3
    rem = raw % 32
    return raw if rem == 0 else raw + (32 - rem)


def pack_irgs_v3(ply_path: Path, out_path: Path, itex_path: Path | None = None, has_sh3: bool = True) -> dict:
    """Pack a 3DGS PLY + optional IRGT v1 .itex into a single atomic IRGS v3 file."""
    with tempfile.TemporaryDirectory(dir=out_path.parent) as td:
        tmp_splat = Path(td) / "geom.splat"
        # Always convert via irgs2 first so the visibility threshold (alpha >= 1/255) matches MetalE03Trainer .itex 1-to-1.
        _, count = convert_ply_to_splat(ply_path, tmp_splat, max_splats=0, format_mode="irgs2")
        geom_raw = tmp_splat.read_bytes()[32:]
        if len(geom_raw) != count * 128:
            raise ValueError("Unexpected IRGS2 geometry payload length")
        if has_sh3:
            geom_payload = geom_raw
        else:
            # Slice first 32B (IRGSSplat SH0) from each 128B record, preserving 1-to-1 index match with .itex
            geom_payload = b"".join(geom_raw[i * 128 : i * 128 + 32] for i in range(count))

        tex_res = 0
        tex_payload = b""
        if itex_path is not None:
            t_raw = itex_path.read_bytes()
            if len(t_raw) < 16 or t_raw[:4] != b"IRGT":
                raise ValueError(f"Invalid IRGT magic in {itex_path}")
            t_ver, t_cnt, t_res = struct.unpack_from("<III", t_raw, 4)
            if t_ver != 1 or t_cnt != count:
                raise ValueError(f"IRGT count mismatch: itex={t_cnt} vs splats={count}")
            tex_res = int(t_res)
            tex_payload = t_raw[16:]
            if len(tex_payload) != count * tex_res * tex_res * 3:
                raise ValueError("Truncated IRGT texture payload")

        flags = FLAG_HAS_SH3 if has_sh3 else 0
        header = IRGS_V3_HEADER.pack(b"IRGS", 3, count, tex_res, flags)
        raw_len = len(header) + len(geom_payload) + len(tex_payload)
        pad = b"\x00" * ((32 - (raw_len % 32)) % 32)

        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tmp_out.open("wb") as f:
            f.write(header)
            f.write(geom_payload)
            f.write(tex_payload)
            if pad:
                f.write(pad)
        tmp_out.replace(out_path)

    info = validate_irgs_v3(out_path)
    return info


def validate_irgs_v3(path: Path) -> dict:
    """Validate single-file IRGS v3 header, exact byte length, alignment, and SHA-256."""
    size = path.stat().st_size
    if size < 64 or size > 256 * 1024**2 or (size % 32) != 0:
        raise ValueError(f"Invalid IRGS v3 file size: {size}")
    with path.open("rb") as f:
        hdr = f.read(32)
        magic, version, count, tex_res, flags = IRGS_V3_HEADER.unpack(hdr)
        if magic != b"IRGS" or version != 3 or count <= 0:
            raise ValueError(f"Invalid IRGS v3 header: magic={magic} ver={version} count={count}")
        if (flags & ~FLAG_HAS_SH3) != 0:
            raise ValueError(f"Unsupported IRGS v3 flags: {flags}")
        has_sh3 = bool(flags & FLAG_HAS_SH3)
        exp = expected_v3_size(count, tex_res, has_sh3)
        if size != exp:
            raise ValueError(f"IRGS v3 length mismatch: got {size}, expected {exp}")
        h = hashlib.sha256(hdr)
        for blk in iter(lambda: f.read(1024**2), b""):
            h.update(blk)
    return dict(
        version=3,
        count=int(count),
        tex_res=int(tex_res),
        has_sh3=has_sh3,
        size_bytes=size,
        size_mib=size / (1024.0 * 1024.0),
        sha256=h.hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ply", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--itex", type=Path, default=None)
    p.add_argument("--sh0", action="store_true", help="Pack compact SH0 (32 B/splat) instead of SH3 (128 B/splat)")
    args = p.parse_args()
    info = pack_irgs_v3(args.ply, args.out, itex_path=args.itex, has_sh3=not args.sh0)
    print(f"Packed IRGS v3: count={info['count']} tex={info['tex_res']} sh3={info['has_sh3']} "
          f"size={info['size_mib']:.2f} MiB sha256={info['sha256'][:12]}")


if __name__ == "__main__":
    main()
