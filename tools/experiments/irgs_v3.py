"""Single-file atomic IRGS v3 container CLI (canonical implementation in tools.splat.ply_to_splat)."""

import argparse
from pathlib import Path

from tools.splat.ply_to_splat import (
    FLAG_HAS_SH3,
    IRGS_V3_HEADER,
    expected_v3_size,
    pack_irgs_v3,
    validate_irgs_v3,
)

__all__ = ["FLAG_HAS_SH3", "IRGS_V3_HEADER", "expected_v3_size", "pack_irgs_v3", "validate_irgs_v3"]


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
