"""Tests for Phase 2 (preprocessing, cache, prompts) and Phase 3 (OCR & visual gate)."""

from __future__ import annotations

import io

import fakeredis
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.settings import Settings
from services.cache import GenerationCache
from services.ocr_gate import TextFidelityGate
from services.preprocessing import preprocess_image
from utils.prompt_templates import build_edit_prompt, build_scene_prompt


def _draw_pack_image(
    lines: list[str],
    size: tuple[int, int] = (700, 900),
    bg_color=(245, 245, 245),
    pack_color=(250, 210, 20),
    pack_box=(140, 120, 560, 780),
) -> bytes:
    img = Image.new("RGB", size, bg_color)
    draw = ImageDraw.Draw(img)
    draw.rectangle(pack_box, fill=pack_color, outline=(180, 20, 20), width=6)

    font = ImageFont.load_default(size=28)
    y = pack_box[1] + 50
    for line in lines:
        draw.text((pack_box[0] + 30, y), line, fill=(20, 20, 20), font=font)
        y += 55

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestPreprocessingAndPrompts:
    def test_upscales_low_res_to_1024_and_fixes_exif(self):
        # Create 400x200 image with EXIF Orientation=6 (90 deg CW -> after transpose 200x400)
        raw = Image.new("RGB", (400, 200), (240, 200, 20))
        exif = raw.getexif()
        exif[0x0112] = 6
        buf = io.BytesIO()
        raw.save(buf, format="JPEG", exif=exif)

        pre = preprocess_image(buf.getvalue(), target_long_side=1024)
        assert pre.was_upscaled is True
        assert max(pre.width, pre.height) == 1024
        assert pre.height > pre.width  # Orientation fixed!

    def test_edit_and_scene_prompts_loaded_from_yaml(self):
        edit_prompt, profile = build_edit_prompt("snacks_and_instant_food", style="lifestyle")
        assert "Keep the product exactly as in the input image" in edit_prompt
        assert "Do not add, remove, translate or rewrite any text." in edit_prompt
        assert "generic only, no other brand names" in edit_prompt
        assert profile.strict_text is True

        scene_prompt, neg, fallback_prof = build_scene_prompt("unknown_xyz", style="minimal")
        assert "Empty " in scene_prompt
        assert "no products" in scene_prompt
        assert fallback_prof.key == "neutral_studio"
        assert "brand names" in neg


class TestCaching:
    def test_result_and_scene_cache_roundtrip(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        cache = GenerationCache(redis_client=fake_r)

        r_key = cache.build_result_key(
            category="snacks_and_instant_food",
            style="professional",
            mode="edit",
            prompt="some prompt",
            size="1024x1024",
            seed=42,
            input_image_hash="abc123",
        )
        assert cache.get_result(r_key) is None
        cache.set_result(r_key, {"mode": "edit", "standard_url": "/tmp/a.png"})
        assert cache.get_result(r_key)["mode"] == "edit"

        s_key = cache.build_scene_key(
            category="snacks_and_instant_food",
            style="professional",
            prompt="empty counter",
            size="1024x1024",
            seed=11,
        )
        cache.set_scene(s_key, b"scene-bytes")
        assert cache.get_scene(s_key) == b"scene-bytes"


class TestTextFidelityGate:
    def test_passes_identical_pack_on_new_background(self):
        orig = _draw_pack_image(
            ["MAGGI", "2-Minute Noodles", "Net Wt 70g", "MRP Rs 14"],
            bg_color=(210, 210, 210),
        )
        # Same pack & text, cleaner studio background
        edited = _draw_pack_image(
            ["MAGGI", "2-Minute Noodles", "Net Wt 70g", "MRP Rs 14"],
            bg_color=(250, 248, 242),
        )
        gate = TextFidelityGate(settings=Settings())
        report = gate.evaluate(orig, edited, strict_text=True)
        assert report.passed is True, f"Unexpected failure reasons: {report.reasons}"
        assert report.line_match_ratio >= 0.80

    def test_rejects_duplicated_word_and_new_number(self):
        orig = _draw_pack_image(["MAGGI", "Masala Noodles", "with Iron", "Net Wt 70g"])
        corrupted = _draw_pack_image(["MAGGI", "Masala Noodles", "with with Iron", "Net Wt 95g"])

        gate = TextFidelityGate(settings=Settings())
        report = gate.evaluate(orig, corrupted, strict_text=True)
        assert report.passed is False
        assert any("duplicated text" in r for r in report.reasons)
        assert any("new or altered numbers" in r for r in report.reasons)

    def test_rejects_aspect_ratio_and_color_drift(self):
        orig = _draw_pack_image(
            ["MAGGI", "70g"],
            pack_color=(250, 210, 20),
            pack_box=(200, 120, 500, 780),
        )
        # Stretched wide and turned bright blue
        drifted = _draw_pack_image(
            ["MAGGI", "70g"],
            pack_color=(20, 80, 240),
            pack_box=(40, 320, 660, 520),
        )
        gate = TextFidelityGate(settings=Settings())
        report = gate.evaluate(orig, drifted, strict_text=True)
        assert report.passed is False
        assert any("aspect ratio drift" in r for r in report.reasons)
        assert any("colour histogram distance" in r for r in report.reasons)

