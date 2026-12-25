"""Convert a standard 3DGS binary little-endian `.ply` (e.g. from Brush) into a compact `.splat` file.

Each `.splat` entry is 32 bytes (antimatter15 standard format supported by MetalSplatter
and WebGL 3DGS viewers):
  - float32 x, y, z  (12 bytes)
  - float32 scale_x, scale_y, scale_z  (12 bytes, exp-activated)
  - uint8 r, g, b, a  (4 bytes, SH0 -> sRGB, sigmoid opacity)
  - uint8 qw, qx, qy, qz  (4 bytes, quantized normalized quaternion)

Also sorts splats by importance (volume * opacity, descending) for progressive streaming!

Usage:
    python3 -m tools.splat.ply_to_splat input.ply output.splat [--max-splats 350000]
"""

import argparse
import hashlib
import math
import struct
import tempfile
from pathlib import Path

SH_C0 = 0.28209479177387814
IRGS_V3_HEADER = struct.Struct("<4sIIII12x")
FLAG_HAS_SH3 = 1
VALID_V3_TEX_RES = (0, 4, 8, 16)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp_u8(v: float) -> int:
    return 0 if v <= 0.0 else 255 if v >= 255.0 else int(v + 0.5)


def convert_ply_to_splat(ply_path: Path, out_path: Path, max_splats: int = 0, format_mode: str = "irgs") -> tuple[int, int]:
    """Convert a standard binary 3DGS PLY.

    - `irgs` (default): 32-byte header ("IRGS", version=1, count) + 32 B/splat with
      float32 pos + float16 scale[3] + float16 alpha + float16 rot[4] + uint8 rgb[4].
    - `irgs2`: 128 B/splat, appending 16 half-precision SH RGB triples.
    - `splat`: legacy antimatter15 format (uint8 alpha & rotation).
    """
    with ply_path.open("rb") as f:
        props = []
        vertex_count = 0
        while True:
            raw_line = f.readline()
            if not raw_line:
                raise ValueError("Unexpected EOF while reading PLY header")
            line = raw_line.decode("ascii").strip()
            if line.startswith("element vertex "):
                vertex_count = int(line.split()[-1])
            elif line.startswith("property "):
                parts = line.split()
                props.append((parts[1], parts[2]))
            elif line == "end_header":
                break
        if vertex_count <= 0:
            raise ValueError("PLY has no vertices")

        fmt_map = {"float": "f", "double": "d", "uchar": "B", "uint": "I", "int": "i", "short": "h", "ushort": "H"}
        row_fmt = "<" + "".join(fmt_map[t] for t, _ in props)
        stride = struct.calcsize(row_fmt)
        names = [n for _, n in props]
        idx = {n: i for i, n in enumerate(names)}
        required = ("x", "y", "z", "scale_0", "scale_1", "scale_2", "opacity",
                    "f_dc_0", "f_dc_1", "f_dc_2", "rot_0", "rot_1", "rot_2", "rot_3")
        for r in required:
            if r not in idx:
                raise ValueError(f"PLY missing required 3DGS property: {r}")

        v2 = format_mode == "irgs2"
        if v2:
            n_rest = sum(name.startswith("f_rest_") for name in names)
            if n_rest not in (9, 24, 45):
                raise ValueError("IRGS v2 requires a PLY with SH1, SH2 or SH3 coefficients")
            per_channel = n_rest // 3
            # Standard 3DGS PLY stores channels separately. Pack RGB triples by basis.
            sh_indices = [idx[f"f_dc_{c}"] for c in range(3)] + [
                idx[f"f_rest_{c * per_channel + k}"] for k in range(per_channel) for c in range(3)]
            sh_pack = struct.Struct(f"<{len(sh_indices)}e{96 - len(sh_indices)*2}x")
        ix, iy, iz = idx["x"], idx["y"], idx["z"]
        is0, is1, is2 = idx["scale_0"], idx["scale_1"], idx["scale_2"]
        iop = idx["opacity"]
        ic0, ic1, ic2 = idx["f_dc_0"], idx["f_dc_1"], idx["f_dc_2"]
        ir0, ir1, ir2, ir3 = idx["rot_0"], idx["rot_1"], idx["rot_2"], idx["rot_3"]

        # Only rank by opacity and scale when the caller requests a cap.
        raw = f.read()
        expected = vertex_count * stride
        if len(raw) < expected:
            raise ValueError(f"PLY payload truncated: got {len(raw)}, expected {expected}")

        entries = []
        unpack_from = struct.unpack_from
        exp = math.exp
        sqrt = math.sqrt
        pack = struct.pack
        for i in range(vertex_count):
            row = unpack_from(row_fmt, raw, i * stride)
            alpha = _sigmoid(row[iop])
            if alpha < (1 / 255 if v2 else 0.008):
                continue
            sx = exp(max(-15.0, min(5.0, row[is0])))
            sy = exp(max(-15.0, min(5.0, row[is1])))
            sz = exp(max(-15.0, min(5.0, row[is2])))
            x, y, z = row[ix], row[iy], row[iz]
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                continue
            r = _clamp_u8((0.5 + SH_C0 * row[ic0]) * 255.0)
            g = _clamp_u8((0.5 + SH_C0 * row[ic1]) * 255.0)
            b = _clamp_u8((0.5 + SH_C0 * row[ic2]) * 255.0)
            a = _clamp_u8(alpha * 255.0)

            qw, qx, qy, qz = row[ir0], row[ir1], row[ir2], row[ir3]
            qlen = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if qlen < 1e-8:
                qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
            else:
                inv = 1.0 / qlen
                qw *= inv; qx *= inv; qy *= inv; qz *= inv

            if format_mode in ("irgs", "irgs2"):
                blob = pack(
                    "<fffeeeeeeeeBBBB",
                    x, y, z,
                    sx, sy, sz, alpha,
                    qw, qx, qy, qz,
                    r, g, b, a,
                )
            else:
                blob = pack(
                    "<ffffffBBBBBBBB",
                    x, y, z, sx, sy, sz,
                    r, g, b, a,
                    _clamp_u8(qw * 128.0 + 128.0),
                    _clamp_u8(qx * 128.0 + 128.0),
                    _clamp_u8(qy * 128.0 + 128.0),
                    _clamp_u8(qz * 128.0 + 128.0),
                )
            if v2:
                blob += sh_pack.pack(*(row[j] for j in sh_indices))
            # Prioritize high-opacity, fine-detail splats; penalize huge blurry background clouds.
            max_s = max(sx, sy, sz)
            sharp_penalty = 1.0 if max_s <= 0.16 else (0.16 / max_s)
            score = alpha * sharp_penalty
            entries.append((score, blob))

    if max_splats > 0 and len(entries) > max_splats:
        entries.sort(key=lambda pair: -pair[0])
        entries = entries[:max_splats]

    if not entries:
        raise ValueError("No visible splats remain")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as out:
        if format_mode in ("irgs", "irgs2"):
            # 32-byte header (keeps total file size divisible by 32 bytes!)
            out.write(pack("<4sII20x", b"IRGS", 2 if v2 else 1, len(entries)))
        for _, blob in entries:
            out.write(blob)

    return vertex_count, len(entries)


def expected_v3_size(count: int, tex_res: int, has_sh3: bool) -> int:
    stride = 128 if has_sh3 else 32
    raw = 32 + count * stride + count * tex_res * tex_res * 3
    rem = raw % 32
    return raw if rem == 0 else raw + (32 - rem)


def validate_irgs_v3(path: Path) -> dict:
    """Validate single-file IRGS v3 header, exact 32B-aligned byte length, and SHA-256."""
    size = path.stat().st_size
    if size < 64 or size > 256 * 1024**2 or (size % 32) != 0:
        raise ValueError(f"Invalid IRGS v3 file size: {size}")
    with path.open("rb") as f:
        hdr = f.read(32)
        magic, version, count, tex_res, flags = IRGS_V3_HEADER.unpack(hdr)
        if magic != b"IRGS" or version != 3 or count <= 0:
            raise ValueError(f"Invalid IRGS v3 header: magic={magic} ver={version} count={count}")
        if tex_res not in VALID_V3_TEX_RES:
            raise ValueError(f"Unsupported IRGS v3 tex_res: {tex_res}")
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


def pack_irgs_v3(ply_path: Path, out_path: Path, itex_path: Path | None = None, has_sh3: bool = True) -> dict:
    """Pack a 3DGS PLY + optional IRGT v1 .itex into a single atomic IRGS v3 file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as td:
        tmp_splat = Path(td) / "geom.splat"
        # Convert via irgs2 so the visibility threshold (alpha >= 1/255) matches Metal trainer .itex 1-to-1.
        _, count = convert_ply_to_splat(ply_path, tmp_splat, max_splats=0, format_mode="irgs2")
        geom_raw = tmp_splat.read_bytes()[32:]
        if len(geom_raw) != count * 128:
            raise ValueError("Unexpected IRGS2 geometry payload length")
        if has_sh3:
            geom_payload = geom_raw
        else:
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
            if tex_res not in VALID_V3_TEX_RES:
                raise ValueError(f"Unsupported IRGT tex_res: {tex_res}")
            tex_payload = t_raw[16:]
            if len(tex_payload) != count * tex_res * tex_res * 3:
                raise ValueError("Truncated IRGT texture payload")

        flags = FLAG_HAS_SH3 if has_sh3 else 0
        header = IRGS_V3_HEADER.pack(b"IRGS", 3, count, tex_res, flags)
        raw_len = len(header) + len(geom_payload) + len(tex_payload)
        pad = b"\x00" * ((32 - (raw_len % 32)) % 32)

        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_out.open("wb") as f:
            f.write(header)
            f.write(geom_payload)
            f.write(tex_payload)
            if pad:
                f.write(pad)
        tmp_out.replace(out_path)

    return validate_irgs_v3(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ply", type=Path)
    parser.add_argument("splat", type=Path)
    parser.add_argument("--max-splats", type=int, default=0, help="Optional cap on output splat count")
    parser.add_argument("--format", choices=("irgs", "irgs2", "splat"), default="irgs")
    args = parser.parse_args()
    src_n, out_n = convert_ply_to_splat(
        args.ply.expanduser().resolve(),
        args.splat.expanduser().resolve(),
        args.max_splats,
        format_mode=args.format,
    )
    src_mb = args.ply.stat().st_size / (1024 * 1024)
    out_mb = args.splat.stat().st_size / (1024 * 1024)
    print(f"Converted {src_n} -> {out_n} splats ({src_mb:.1f} MB -> {out_mb:.1f} MB): {args.splat}")


if __name__ == "__main__":
    main()
