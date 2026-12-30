"""Unified single-file hybrid container (`.ihyb` v1) packing IRGS v3 + MultiChart Atlas.

Binary layout (little-endian, 32-byte aligned header):
  Header (96 bytes):
    - magic:             8s  b"IHYB01\\x00\\x00"
    - version:           I   1
    - flags:             I   bit 0 = bg_has_sh3, bit 1 = has_itex
    - bg_offset:         Q   byte offset of embedded IRGS v3 payload
    - bg_size:           Q   byte length of embedded IRGS v3 payload
    - meta_offset:       Q   byte offset of UTF-8 JSON metadata (plane charts + blob offsets)
    - meta_size:         Q   byte length of JSON metadata
    - atlas_blob_offset: Q   byte offset of concatenated chart JPEG-95 + PNG-mask blobs
    - atlas_blob_size:   Q   byte length of concatenated chart blobs
    - payload_sha256:    32s SHA-256 over bytes [96 .. EOF] (bg + meta + atlas blobs)
  Followed immediately by:
    - bg bytes (`IRGS v3` single file, zero external deps)
    - meta JSON bytes (`charts` array with plane geometry + relative blob offset/size)
    - atlas_blob bytes (concatenated JPEG-95 RGB + lossless PNG 1-bit/8-bit mask per chart)
"""

from __future__ import annotations

import hashlib
import io
import json
import struct
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from tools.experiments.e3_multichart_atlas import PlaneChart
from tools.splat.ply_to_splat import pack_irgs_v3, validate_irgs_v3

IHYB_MAGIC = b"IHYB01\x00\x00"
IHYB_VERSION = 1
IHYB_HEADER = struct.Struct("<8sIIQQQQQQ32s")  # 8 + 4 + 4 + 6*8 + 32 = 96 bytes (multiple of 32)
FLAG_BG_SH3 = 1
FLAG_BG_ITEX = 2


def _sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _encode_chart_blobs(charts: list[PlaneChart], jpeg_quality: int = 95, *,
                        encoded: list[tuple[bytes, bytes]] | None = None) -> tuple[list[dict[str, Any]], bytes]:
    meta_charts: list[dict[str, Any]] = []
    chunks: list[bytes] = []
    cursor = 0
    if encoded is not None and len(encoded) != len(charts):
        raise ValueError("Each chart needs one JPEG/PNG pair")
    for index, ch in enumerate(charts):
        if encoded is None:
            assert ch.rgb is not None and ch.mask is not None
            jb, mb = io.BytesIO(), io.BytesIO()
            Image.fromarray(ch.rgb).save(jb, format="JPEG", quality=jpeg_quality, subsampling=0)
            Image.fromarray(ch.mask.astype(np.uint8) * 255).save(mb, format="PNG")
            jpg_bytes, msk_bytes = jb.getvalue(), mb.getvalue()
        else:
            # Preserve measured bytes without another lossy JPEG generation.
            jpg_bytes, msk_bytes = encoded[index]
            for blob, fmt in ((jpg_bytes, "JPEG"), (msk_bytes, "PNG")):
                with Image.open(io.BytesIO(blob)) as im:
                    if im.size != (ch.width, ch.height) or im.format != fmt:
                        raise ValueError("Encoded chart dimensions or format mismatch")
                    im.load()

        mc = ch.to_meta()
        mc["jpg_offset"] = cursor
        mc["jpg_size"] = len(jpg_bytes)
        cursor += len(jpg_bytes)
        mc["mask_offset"] = cursor
        mc["mask_size"] = len(msk_bytes)
        cursor += len(msk_bytes)
        meta_charts.append(mc)
        chunks.append(jpg_bytes)
        chunks.append(msk_bytes)
    return meta_charts, b"".join(chunks)


def pack_hybrid_ihyb(
    ply_path: Path,
    charts: list[PlaneChart],
    out_path: Path,
    *,
    itex_path: Path | None = None,
    has_sh3: bool = False,
    jpeg_quality: int = 95,
    extra_meta: dict[str, Any] | None = None,
    encoded: list[tuple[bytes, bytes]] | None = None,
) -> dict[str, Any]:
    """Pack background PLY (+ optional .itex) as IRGS v3 + MultiChart atlas into a single atomic `.ihyb` file."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(dir=out_path.parent) as td:
        bg_splat = Path(td) / "bg_v3.splat"
        bg_info = pack_irgs_v3(Path(ply_path), bg_splat, itex_path=itex_path, has_sh3=has_sh3)
        bg_bytes = bg_splat.read_bytes()

    meta_charts, atlas_bytes = _encode_chart_blobs(charts, jpeg_quality=jpeg_quality, encoded=encoded)
    meta_doc: dict[str, Any] = {
        "format": "IHYB_v1",
        "jpeg_quality": int(jpeg_quality),
        "bg": {
            "irgs_version": bg_info["version"],
            "count": bg_info["count"],
            "tex_res": bg_info["tex_res"],
            "has_sh3": bg_info["has_sh3"],
            "sha256": bg_info["sha256"],
        },
        "charts": meta_charts,
    }
    if extra_meta:
        meta_doc["extra"] = extra_meta
    meta_bytes = json.dumps(meta_doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    flags = (FLAG_BG_SH3 if bg_info["has_sh3"] else 0) | (FLAG_BG_ITEX if bg_info["tex_res"] > 0 else 0)
    bg_offset = IHYB_HEADER.size
    bg_size = len(bg_bytes)
    meta_offset = bg_offset + bg_size
    meta_size = len(meta_bytes)
    atlas_offset = meta_offset + meta_size
    atlas_size = len(atlas_bytes)

    h = hashlib.sha256()
    h.update(bg_bytes)
    h.update(meta_bytes)
    h.update(atlas_bytes)
    payload_sha = h.digest()

    header = IHYB_HEADER.pack(
        IHYB_MAGIC, IHYB_VERSION, flags,
        bg_offset, bg_size,
        meta_offset, meta_size,
        atlas_offset, atlas_size,
        payload_sha,
    )
    tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_out.open("wb") as f:
        f.write(header)
        f.write(bg_bytes)
        f.write(meta_bytes)
        f.write(atlas_bytes)
    tmp_out.replace(out_path)

    pack_ms = (time.perf_counter() - t0) * 1000.0
    info = validate_hybrid_ihyb(out_path)
    info["pack_ms"] = round(pack_ms, 2)
    return info


def validate_hybrid_ihyb(ihyb_path: Path) -> dict[str, Any]:
    """Validate `.ihyb` header bounds, payload SHA-256, and report exact byte breakdown."""
    ihyb_path = Path(ihyb_path)
    file_size = ihyb_path.stat().st_size
    if file_size < IHYB_HEADER.size:
        raise ValueError(f"IHYB file too small: {file_size}")
    with ihyb_path.open("rb") as f:
        hdr = f.read(IHYB_HEADER.size)
        magic, ver, flags, bg_off, bg_sz, meta_off, meta_sz, at_off, at_sz, sha_expected = IHYB_HEADER.unpack(hdr)
        if magic != IHYB_MAGIC or ver != IHYB_VERSION:
            raise ValueError(f"Invalid IHYB header: magic={magic!r} version={ver}")
        if bg_off != IHYB_HEADER.size or meta_off != bg_off + bg_sz or at_off != meta_off + meta_sz:
            raise ValueError("IHYB section offsets are not contiguous")
        if at_off + at_sz != file_size:
            raise ValueError(f"IHYB length mismatch: sections end at {at_off + at_sz}, file is {file_size}")
        h = hashlib.sha256()
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
        if h.digest() != sha_expected:
            raise ValueError("IHYB payload SHA-256 mismatch (corrupted container)")
        f.seek(meta_off)
        meta_doc = json.loads(f.read(meta_sz).decode("utf-8"))

    # Verify embedded IRGS v3 magic & size minimally
    with ihyb_path.open("rb") as f:
        f.seek(bg_off)
        bg_magic = f.read(4)
        if bg_magic != b"IRGS":
            raise ValueError(f"Embedded background is not IRGS: {bg_magic!r}")

    overhead_bytes = IHYB_HEADER.size + meta_sz
    return {
        "format": "IHYB_v1",
        "version": int(ver),
        "flags": int(flags),
        "file_bytes": int(file_size),
        "total_mib": float(file_size / (1024.0 * 1024.0)),
        "bg_bytes": int(bg_sz),
        "bg_mib": float(bg_sz / (1024.0 * 1024.0)),
        "atlas_bytes": int(at_sz),
        "atlas_mib": float(at_sz / (1024.0 * 1024.0)),
        "meta_bytes": int(meta_sz),
        "overhead_bytes": int(overhead_bytes),
        "num_charts": len(meta_doc.get("charts", [])),
        "bg_count": int(meta_doc.get("bg", {}).get("count", 0)),
        "bg_tex_res": int(meta_doc.get("bg", {}).get("tex_res", 0)),
        "bg_has_sh3": bool(meta_doc.get("bg", {}).get("has_sh3", False)),
        "sha256": sha_expected.hex(),
    }


def load_hybrid_ihyb(
    ihyb_path: Path,
    *,
    extract_bg_splat_path: Path | None = None,
) -> tuple[dict[str, Any], list[PlaneChart]]:
    """Validate and cold-reload `.ihyb` container into PlaneCharts (+ optional extracted IRGS v3 file)."""
    t0 = time.perf_counter()
    ihyb_path = Path(ihyb_path)
    info = validate_hybrid_ihyb(ihyb_path)

    with ihyb_path.open("rb") as f:
        hdr = f.read(IHYB_HEADER.size)
        _, _, _, bg_off, bg_sz, meta_off, meta_sz, at_off, at_sz, _ = IHYB_HEADER.unpack(hdr)
        if extract_bg_splat_path is not None:
            extract_bg_splat_path = Path(extract_bg_splat_path)
            extract_bg_splat_path.parent.mkdir(parents=True, exist_ok=True)
            f.seek(bg_off)
            extract_bg_splat_path.write_bytes(f.read(bg_sz))
            bg_val = validate_irgs_v3(extract_bg_splat_path)
            info["extracted_bg_validation"] = bg_val
        f.seek(meta_off)
        meta_doc = json.loads(f.read(meta_sz).decode("utf-8"))
        f.seek(at_off)
        atlas_bytes = f.read(at_sz)

    charts: list[PlaneChart] = []
    for mc in meta_doc["charts"]:
        ch = PlaneChart.from_meta(mc)
        jo, js = int(mc["jpg_offset"]), int(mc["jpg_size"])
        mo, ms = int(mc["mask_offset"]), int(mc["mask_size"])
        if jo < 0 or js < 0 or jo + js > len(atlas_bytes) or mo < 0 or ms < 0 or mo + ms > len(atlas_bytes):
            raise ValueError(f"Chart {ch.chart_id} blob range out of bounds")
        with Image.open(io.BytesIO(atlas_bytes[jo:jo + js])) as im:
            ch.rgb = np.asarray(im.convert("RGB"))
        with Image.open(io.BytesIO(atlas_bytes[mo:mo + ms])) as im:
            ch.mask = np.asarray(im.convert("L")) > 127
        charts.append(ch)

    info["load_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    info["meta"] = meta_doc
    return info, charts
