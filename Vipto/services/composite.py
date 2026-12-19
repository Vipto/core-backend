"""Composite fallback pipeline: cutout extraction, shadow, colour match, placement."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config.settings import Settings, get_settings


class CutoutExtractor(Protocol):
    """Protocol for extracting an RGBA product cutout from an input image."""

    def extract_rgba(self, image_bytes: bytes) -> bytes:
        """Return PNG bytes in RGBA mode with background transparency."""


class RembgCutoutExtractor:
    """Background removal via rembg (isnet-general-use or birefnet-general), with CV fallback."""

    def __init__(self, model_name: str | None = None) -> None:
        self._model_name = model_name or get_settings().rembg_model
        self._session = None

    def extract_rgba(self, image_bytes: bytes) -> bytes:
        try:
            from rembg import new_session, remove

            if self._session is None:
                self._session = new_session(self._model_name)
            return remove(image_bytes, session=self._session)
        except ImportError:
            return GrabCutExtractor().extract_rgba(image_bytes)


class GrabCutExtractor:
    """Fast local OpenCV GrabCut + border-difference cutout fallback (no external weights)."""

    def extract_rgba(self, image_bytes: bytes) -> bytes:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image for cutout extraction")

        h, w = bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        margin_x = max(2, int(w * 0.06))
        margin_y = max(2, int(h * 0.06))
        rect = (margin_x, margin_y, max(1, w - 2 * margin_x), max(1, h - 2 * margin_y))

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_RECT)
            fg = np.where((mask == 2) | (mask == 0), 0, 255).astype(np.uint8)
        except cv2.error:
            fg = np.full((h, w), 255, dtype=np.uint8)

        # Fallback if GrabCut collapsed the foreground
        if np.count_nonzero(fg) < 0.03 * h * w:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
            bg_val = float(np.median(border))
            fg = (np.abs(gray.astype(np.float32) - bg_val) > 15).astype(np.uint8) * 255

        # Trim 2px outer border bleed + near-white/bg fringe pixels along contour edges
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_eroded = cv2.erode(fg, kernel, iterations=2)
        if np.count_nonzero(fg_eroded) >= 0.02 * h * w:
            fg = fg_eroded

        # Strip remaining low-contrast background halo in the outer 10px perimeter band
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        border_lab = np.median(
            np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]], axis=0),
            axis=0,
        )
        outer_ring = cv2.subtract(fg, cv2.erode(fg, kernel, iterations=6)) > 0
        bg_close = np.linalg.norm(lab - border_lab[None, None, :], axis=2) < 42.0
        # Also remove neutral bright grey/white drop-shadow halo when background is bright
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        bright_neutral = (border_lab[0] > 215) & (hsv[:, :, 2] > 195) & (hsv[:, :, 1] < 40)
        fg[outer_ring & (bg_close | bright_neutral)] = 0

        # Keep only the largest connected foreground component so stray speckles disappear
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if num_labels > 1:
            largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            fg = np.where(labels == largest_label, 255, 0).astype(np.uint8)

        # Subtle 3px feather for clean anti-aliased integration
        fg_blur = cv2.GaussianBlur(fg, (3, 3), 0)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgba = np.dstack([rgb, fg_blur])
        out = Image.fromarray(rgba, mode="RGBA")
        buf = io.BytesIO()
        out.save(buf, format="PNG")
        return buf.getvalue()


def build_cutout_extractor(settings: Settings | None = None) -> CutoutExtractor:
    """Return rembg extractor (falls back cleanly to GrabCut if rembg not installed)."""
    cfg = settings or get_settings()
    return RembgCutoutExtractor(model_name=cfg.rembg_model)


@dataclass(slots=True)
class CompositeResult:
    """Output of compositing the real product cutout onto a generated scene."""

    image_bytes: bytes
    cutout_reference_bytes: bytes
    product_bbox: tuple[int, int, int, int]  # (x, y, w, h) on final canvas


def _trim_to_alpha(rgba_img: Image.Image, alpha_threshold: int = 12) -> Image.Image:
    alpha = np.array(rgba_img.getchannel("A"))
    ys, xs = np.where(alpha > alpha_threshold)
    if len(xs) == 0 or len(ys) == 0:
        return rgba_img
    return rgba_img.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _harmonize_lighting(cutout: Image.Image, scene: Image.Image) -> Image.Image:
    """Subtly match ambient warmth/luminance to the scene without altering label clarity."""
    scene_rgb = np.array(scene.convert("RGB"))
    h, w = scene_rgb.shape[:2]
    # Sample lower-middle surface region where the product rests
    surface_patch = scene_rgb[int(h * 0.65) : int(h * 0.92), int(w * 0.2) : int(w * 0.8)]
    if surface_patch.size == 0:
        return cutout

    scene_lab = cv2.cvtColor(surface_patch, cv2.COLOR_RGB2LAB).astype(np.float32)
    scene_mean_a = float(np.mean(scene_lab[:, :, 1]))
    scene_mean_b = float(np.mean(scene_lab[:, :, 2]))

    rgba_arr = np.array(cutout.convert("RGBA"))
    rgb = rgba_arr[:, :, :3]
    alpha = rgba_arr[:, :, 3]

    prod_lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fg_mask = alpha > 20
    if not np.any(fg_mask):
        return cutout

    prod_mean_a = float(np.mean(prod_lab[:, :, 1][fg_mask]))
    prod_mean_b = float(np.mean(prod_lab[:, :, 2][fg_mask]))

    # Gentle 12% colour-temperature blend, strictly bounded to preserve brand colours
    shift_a = np.clip((scene_mean_a - prod_mean_a) * 0.12, -5.0, 5.0)
    shift_b = np.clip((scene_mean_b - prod_mean_b) * 0.12, -5.0, 5.0)
    prod_lab[:, :, 1] = np.clip(prod_lab[:, :, 1] + shift_a, 0, 255)
    prod_lab[:, :, 2] = np.clip(prod_lab[:, :, 2] + shift_b, 0, 255)

    harmonized_rgb = cv2.cvtColor(prod_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    out = np.dstack([harmonized_rgb, alpha])
    return Image.fromarray(out, mode="RGBA")


def _create_contact_shadow(
    canvas_size: tuple[int, int],
    bbox: tuple[int, int, int, int],
) -> Image.Image:
    """Create a two-layer soft contact shadow + ambient occlusion base strip."""
    cw, ch = canvas_size
    x, y, pw, ph = bbox
    shadow = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    draw = ImageDraw.Draw(shadow)

    # Tuck contact shadow slightly behind the bottom edge so angled/pouch bases don't float
    base_y = y + ph - max(2, int(ph * 0.025))
    cx = x + pw // 2

    # Broad soft drop shadow on the surface
    rx_wide = max(10, int(pw * 0.52))
    ry_wide = max(8, int(ph * 0.11))
    draw.ellipse(
        [cx - rx_wide, base_y - ry_wide // 2, cx + rx_wide, base_y + ry_wide],
        fill=(15, 12, 10, 90),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(6, int(pw * 0.045))))

    # Tight ambient occlusion right under product contact edge
    ao = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    ao_draw = ImageDraw.Draw(ao)
    rx_tight = max(8, int(pw * 0.42))
    ry_tight = max(4, int(ph * 0.04))
    ao_draw.ellipse(
        [cx - rx_tight, base_y - ry_tight // 2, cx + rx_tight, base_y + ry_tight],
        fill=(8, 6, 5, 135),
    )
    ao = ao.filter(ImageFilter.GaussianBlur(radius=max(3, int(pw * 0.015))))

    return Image.alpha_composite(shadow, ao)


def composite_product_on_scene(
    product_bytes: bytes,
    scene_bytes: bytes,
    *,
    extractor: CutoutExtractor | None = None,
    product_type: str = "rigid",
    max_width_ratio: float = 0.65,
    max_height_ratio: float = 0.72,
) -> CompositeResult:
    """Cut out the real product and composite it onto an empty generated scene."""
    cutout_extractor = extractor or build_cutout_extractor()
    rgba_bytes = cutout_extractor.extract_rgba(product_bytes)

    with Image.open(io.BytesIO(scene_bytes)) as sc_raw:
        scene = sc_raw.convert("RGBA")
    with Image.open(io.BytesIO(rgba_bytes)) as cut_raw:
        cutout = _trim_to_alpha(cut_raw.convert("RGBA"))

    cw, ch = scene.size
    pw, ph = cutout.size

    # Scale product cleanly to hero size while preserving exact aspect ratio
    target_max_w = cw * max_width_ratio
    target_max_h = ch * max_height_ratio
    scale = min(target_max_w / float(max(1, pw)), target_max_h / float(max(1, ph)))
    new_w = max(1, int(round(pw * scale)))
    new_h = max(1, int(round(ph * scale)))
    resized_cutout = cutout.resize((new_w, new_h), Image.Resampling.LANCZOS)

    harmonized = _harmonize_lighting(resized_cutout, scene)

    # Anchor lower-center on the scene surface (apparel sits slightly higher)
    bottom_anchor = 0.86 if product_type in ("rigid", "pouch") else 0.82
    paste_x = (cw - new_w) // 2
    paste_y = max(int(ch * 0.06), int(ch * bottom_anchor) - new_h)
    bbox = (paste_x, paste_y, new_w, new_h)

    shadow_layer = _create_contact_shadow((cw, ch), bbox)
    composed = Image.alpha_composite(scene, shadow_layer)
    composed.paste(harmonized, (paste_x, paste_y), harmonized)

    out_buf = io.BytesIO()
    composed.convert("RGB").save(out_buf, format="PNG")

    ref_buf = io.BytesIO()
    resized_cutout.convert("RGB").save(ref_buf, format="PNG")

    return CompositeResult(
        image_bytes=out_buf.getvalue(),
        cutout_reference_bytes=ref_buf.getvalue(),
        product_bbox=bbox,
    )

