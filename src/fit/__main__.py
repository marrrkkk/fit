"""Command-line entry point for Fit."""
import argparse
from decimal import Decimal
from pathlib import Path
import re
import sys
from PIL import Image
from .files import convert, SUPPORTED
from . import Encoder


def size(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(b|kb|mb|kib|mib)?", value.strip().lower())
    if not match:
        raise argparse.ArgumentTypeError("Use bytes, 500KB, 1.5MB, 512KiB or 2MiB")
    units = {"b": 1, "kb": 1000, "mb": 1000000, "kib": 1024, "mib": 1048576}
    limit = int(Decimal(match[1]) * units[match[2] or "b"])
    if not 0 < limit < 2**63:
        raise argparse.ArgumentTypeError("Choose a positive byte limit below 2^63")
    return limit


def main():
    p = argparse.ArgumentParser(description="Create a JPEG within a byte limit. May resize and strip metadata.")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path, nargs="?", help="New JPEG path or destination folder for batch mode")
    p.add_argument("--max", "--bytes", dest="limit", type=size, required=True, metavar="SIZE")
    p.add_argument("--min-quality", type=int, default=1, help="JPEG quality floor (1-95). May reduce dimensions further.")
    p.add_argument("--models", type=Path, help="Override bundled model directory")
    p.add_argument("--mode", choices=["smart", "swift", "adaptive", "guided", "balanced", "fast", "binary"], default="smart")
    p.add_argument("--background", choices=["white", "black"], help="Flatten transparency explicitly")
    args = p.parse_args()
    try:
        encoder = Encoder(args.mode, args.models, min_quality=args.min_quality)
        batch = args.input.is_dir()
        if batch:
            dest = args.output or args.input / "fit-output"
            if dest.resolve() == args.input.resolve():
                p.error("Choose a separate destination folder")
            sources = sorted(x for x in args.input.iterdir()
                             if x.is_file() and x.suffix.lower() in SUPPORTED)
            if not sources:
                p.error("No supported images in that folder")
            dest.mkdir(parents=True, exist_ok=True)
            jobs = [(x, dest / (x.name + ".jpg")) for x in sources]
        else:
            jobs = [(args.input, args.output or args.input.with_name(args.input.stem + "-fit.jpg"))]
    except (OSError, ValueError) as exc:
        p.error(str(exc))
    failed = 0
    for source, out in jobs:
        try:
            count = convert(source, out, encoder, args.limit, args.background)
            print(f"{out} ({count:,} of {args.limit:,} bytes)")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            print(f"{source}: {exc}", file=sys.stderr)
            failed += 1
    if batch:
        print(f"{len(jobs) - failed} saved, {failed} failed")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
