"""Command-line entry point for Fit."""
import argparse
from decimal import Decimal
from pathlib import Path
import re
from PIL import Image, ImageOps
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
    p.add_argument("output", type=Path, nargs="?", help="Default is NAME-fit.jpg beside the input")
    p.add_argument("--max", "--bytes", dest="limit", type=size, required=True, metavar="SIZE")
    p.add_argument("--min-quality", type=int, default=1, help="JPEG quality floor (1-95). May reduce dimensions further.")
    p.add_argument("--models", type=Path, help="Override bundled model directory")
    p.add_argument("--mode", choices=["guided", "balanced", "fast", "binary"], default="guided")
    p.add_argument("--background", choices=["white", "black"], help="Flatten transparency explicitly")
    args = p.parse_args()
    out = args.output or args.input.with_name(args.input.stem + "-fit.jpg")
    if out.suffix.lower() not in (".jpg", ".jpeg"):
        p.error("Use a .jpg or .jpeg output filename")
    try:
        if out.exists():
            p.error(f"{out} exists. Choose a new filename")
        with Image.open(args.input) as src:
            if getattr(src, "n_frames", 1) > 1:
                p.error("Select one frame before encoding")
            im = ImageOps.exif_transpose(src)
            if "A" in im.getbands() or "transparency" in im.info:
                if not args.background:
                    p.error("Choose --background white or --background black for transparency")
                rgba = im.convert("RGBA")
                im = Image.new("RGB", rgba.size, args.background)
                im.paste(rgba, mask=rgba.getchannel("A"))
            im = im.convert("RGB")
            data = Encoder(args.mode, args.models, min_quality=args.min_quality).encode(im, args.limit)
        if len(data) > args.limit:
            p.error("Encoder exceeded budget. Output was not written")
        with out.open("xb") as f:
            f.write(data)
        print(f"{out} ({len(data):,} of {args.limit:,} bytes)")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
