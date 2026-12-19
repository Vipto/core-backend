"""Image preprocessing: EXIF rotation fix and Lanczos upscaling with light unsharp."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageOps


@dataclass(slots=True)
class PreprocessedImage:
    """Output of the preprocessing step."""

    image_bytes: bytes
    width: int
    height: int
    original_width: int
    original_height: int
    image_hash: str
    was_upscaled: bool


def compute_image_hash(image_bytes: bytes) -> str:
    """Return stable SHA-256 hex digest for image bytes."""
    return hashlib.sha256(image_bytes).hexdigest()


def preprocess_image(
    image_bytes: bytes,
    target_long_side: int = 1024,
    max_long_side: int = 2048,
) -> PreprocessedImage:
    """Fix EXIF orientation, normalize to RGB, and upscale low-res inputs (~1024px long side)."""
    with Image.open(io.BytesIO(image_bytes)) as raw:
        oriented = ImageOps.exif_transpose(raw)
        if oriented.mode in ("RGBA", "LA") or (
            oriented.mode == "P" and "transparency" in oriented.info
        ):
            rgba = oriented.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = oriented.convert("RGB")

        orig_w, orig_h = rgb.size
        long_side = max(orig_w, orig_h)
        was_upscaled = False

        if long_side < target_long_side:
            scale = target_long_side / float(long_side)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            # Light unsharp mask to recover crisp label edges after upscaling
            rgb = rgb.filter(ImageFilter.UnsharpMask(radius=1.0, percent=80, threshold=3))
            was_upscaled = True
        elif long_side > max_long_side:
            scale = max_long_side / float(long_side)
            new_w = max(1, int(round(orig_w * scale)))
            new_h = max(1, int(round(orig_h * scale)))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        out_bytes = buf.getvalue()

        return PreprocessedImage(
            image_bytes=out_bytes,
            width=rgb.size[0],
            height=rgb.size[1],
            original_width=orig_w,
            original_height=orig_h,
            image_hash=compute_image_hash(out_bytes),
            was_upscaled=was_upscaled,
        )

