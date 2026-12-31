"""Opens an uploaded photo safely and drops its metadata, including location."""

import hashlib
import io

from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 40_000_000
FORMATS = ("JPEG", "PNG", "WEBP")


class BadPhoto(ValueError):
    """The upload is not a photo ADRIAN accepts."""


def clean_photo(data: bytes) -> tuple[Image.Image, bytes, str]:
    """Return the image, a metadata-free JPEG and a hash of its pixels."""
    if not data or len(data) > MAX_BYTES:
        raise BadPhoto("photo is empty or larger than 10 MB")
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as raw:
            if raw.width * raw.height > MAX_PIXELS:
                raise BadPhoto("photo has too many pixels")
            upright = ImageOps.exif_transpose(raw).convert("RGB")
    except BadPhoto:
        raise
    except Exception as error:
        raise BadPhoto("file is not a readable JPEG, PNG or WebP photo") from error
    clean = Image.new("RGB", upright.size)
    clean.paste(upright)
    out = io.BytesIO()
    clean.save(out, format="JPEG", quality=90)
    digest = hashlib.sha256(f"{clean.size}".encode() + clean.tobytes()).hexdigest()
    return clean, out.getvalue(), digest
