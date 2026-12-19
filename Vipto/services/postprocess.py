"""Post-processing enhancement, multi-resolution exports, and before/after comparison."""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass(slots=True)
class MultiResOutputs:
    """Exported image byte variants and optional comparison image."""

    thumbnail: bytes
    standard: bytes
    high_res: bytes
    comparison: bytes


def _bounded_white_balance(rgb: np.ndarray) -> np.ndarray:
    """Gentle gray-world white balance with clamped channel gains [0.92, 1.08]."""
    img_f = rgb.astype(np.float32)
    means = np.mean(img_f, axis=(0, 1))
    gray_mean = float(np.mean(means))
    if gray_mean < 1.0:
        return rgb
    gains = np.clip(gray_mean / np.maximum(means, 1.0), 0.92, 1.08)
    balanced = np.clip(img_f * gains, 0, 255).astype(np.uint8)
    return balanced


def _clahe_luminance(rgb: np.ndarray, clip_limit: float = 1.4) -> np.ndarray:
    """Apply subtle CLAHE only on the LAB luminance channel to keep hues true."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    merged = cv2.merge([l_enhanced, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _subtle_vignette(rgb: np.ndarray, strength: float = 0.06) -> np.ndarray:
    """Add a gentle studio edge vignette to focus attention on the center product."""
    h, w = rgb.shape[:2]
    y, x = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    dist_sq = ((x - cx) / max(1.0, cx)) ** 2 + ((y - cy) / max(1.0, cy)) ** 2
    mask = 1.0 - strength * np.clip(dist_sq / 2.0, 0.0, 1.0)
    out = np.clip(rgb.astype(np.float32) * mask[:, :, None], 0, 255).astype(np.uint8)
    return out


def enhance_final_image(image_bytes: bytes) -> bytes:
    """Apply white balance, LAB CLAHE contrast, unsharp mask, and subtle studio depth."""
    with Image.open(io.BytesIO(image_bytes)) as im:
        rgb = np.array(im.convert("RGB"))

    balanced = _bounded_white_balance(rgb)
    contrasted = _clahe_luminance(balanced, clip_limit=1.4)
    vignetted = _subtle_vignette(contrasted, strength=0.05)

    pil_out = Image.fromarray(vignetted, mode="RGB")
    pil_out = pil_out.filter(ImageFilter.UnsharpMask(radius=1.0, percent=55, threshold=3))

    buf = io.BytesIO()
    pil_out.save(buf, format="PNG")
    return buf.getvalue()


def _resize_to_square_or_fit(img: Image.Image, target_size: int) -> bytes:
    w, h = img.size
    if w == target_size and h == target_size:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    scale = target_size / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    if target_size >= 2048:
        resized = resized.filter(ImageFilter.UnsharpMask(radius=0.8, percent=40, threshold=3))

    buf = io.BytesIO()
    resized.save(buf, format="PNG")
    return buf.getvalue()


def build_before_after_comparison(
    original_bytes: bytes,
    enhanced_bytes: bytes,
    panel_size: int = 512,
) -> bytes:
    """Create a side-by-side before/after comparison image (no watermarks)."""
    with Image.open(io.BytesIO(original_bytes)) as orig_im:
        orig_rgb = orig_im.convert("RGB")
    with Image.open(io.BytesIO(enhanced_bytes)) as enh_im:
        enh_rgb = enh_im.convert("RGB")

    def _fit_panel(im: Image.Image) -> Image.Image:
        canvas = Image.new("RGB", (panel_size, panel_size), (245, 245, 245))
        copy = im.copy()
        copy.thumbnail((panel_size, panel_size), Image.Resampling.LANCZOS)
        ox = (panel_size - copy.size[0]) // 2
        oy = (panel_size - copy.size[1]) // 2
        canvas.paste(copy, (ox, oy))
        return canvas

    left = _fit_panel(orig_rgb)
    right = _fit_panel(enh_rgb)

    divider = 8
    combined = Image.new("RGB", (panel_size * 2 + divider, panel_size), (225, 225, 225))
    combined.paste(left, (0, 0))
    combined.paste(right, (panel_size + divider, 0))

    # Minimal clean label tags at top-left of each half
    draw = ImageDraw.Draw(combined)
    draw.rectangle([10, 10, 82, 32], fill=(20, 20, 20))
    draw.text((18, 15), "BEFORE", fill=(255, 255, 255))
    draw.rectangle([panel_size + divider + 10, 10, panel_size + divider + 78, 32], fill=(20, 20, 20))
    draw.text((panel_size + divider + 18, 15), "AFTER", fill=(255, 255, 255))

    buf = io.BytesIO()
    combined.save(buf, format="PNG")
    return buf.getvalue()


def export_multi_resolutions(
    original_bytes: bytes,
    enhanced_bytes: bytes,
) -> MultiResOutputs:
    """Generate thumbnail (320px), standard (1024px), high-res (2048px), and comparison."""
    with Image.open(io.BytesIO(enhanced_bytes)) as im:
        rgb = im.convert("RGB")
        thumb = _resize_to_square_or_fit(rgb, 320)
        standard = _resize_to_square_or_fit(rgb, 1024)
        high_res = _resize_to_square_or_fit(rgb, 2048)

    comparison = build_before_after_comparison(original_bytes, standard)
    return MultiResOutputs(
        thumbnail=thumb,
        standard=standard,
        high_res=high_res,
        comparison=comparison,
    )

