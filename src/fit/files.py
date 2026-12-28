"""Shared image loading and exclusive output for the CLI and local UI."""
from pathlib import Path
from PIL import Image, ImageOps

SUPPORTED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp", ".avif"}


def read_image(source, background=None, *, max_pixels=None):
    with Image.open(source, formats=("JPEG","PNG","TIFF","BMP","WEBP","AVIF")
                    if "AVIF" in Image.registered_extensions().values()
                    else ("JPEG","PNG","TIFF","BMP","WEBP")) as src:
        if max_pixels and src.width * src.height > max_pixels:
            raise ValueError("Image exceeds the preview limit. Use the CLI.")
        if getattr(src, "n_frames", 1) > 1:
            raise ValueError("Select one frame before encoding")
        im = ImageOps.exif_transpose(src)
        if "A" in im.getbands() or "transparency" in im.info:
            if not background:
                raise ValueError("Choose a white or black background for transparency")
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, background)
            im.paste(rgba, mask=rgba.getchannel("A"))
        return im.convert("RGB")


def convert(src, dest, encoder, limit, background):
    dest = Path(dest)
    if dest.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("Use a .jpg or .jpeg output filename")
    if dest.exists():
        raise FileExistsError(f"{dest} exists. Choose a new filename")
    data = encoder.encode(read_image(src, background), limit)
    if len(data) > limit:
        raise ValueError("Encoder exceeded budget")
    with dest.open("xb") as f:
        try:
            f.write(data)
            f.flush()
        except OSError:
            f.close()
            dest.unlink(missing_ok=True)
            raise
    return len(data)
