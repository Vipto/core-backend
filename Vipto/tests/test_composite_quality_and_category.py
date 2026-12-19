"""Tests for Phase 4 (composite), Phase 5 (postprocess + quality), Phase 6 (classifier + pipeline)."""

from __future__ import annotations

import io

import fakeredis
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config.settings import Settings
from providers.base import GenerationResult, ImageProvider, QuotaInfo
from services.cache import GenerationCache
from services.category_classifier import CategoryClassifier
from services.composite import GrabCutExtractor, composite_product_on_scene
from services.ocr_gate import TextFidelityGate
from services.pipeline import EnhancementPipeline
from services.postprocess import enhance_final_image, export_multi_resolutions
from services.quality import assess_quality


def _make_pack(lines: list[str], bg=(220, 220, 220)) -> bytes:
    img = Image.new("RGB", (700, 900), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((180, 140, 520, 760), fill=(250, 210, 20), outline=(180, 20, 20), width=5)
    font = ImageFont.load_default(size=26)
    y = 190
    for line in lines:
        draw.text((205, y), line, fill=(20, 20, 20), font=font)
        y += 55
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_scene(color=(235, 225, 210)) -> bytes:
    img = Image.new("RGB", (1024, 1024), color)
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 650, 1024, 1024), fill=(210, 195, 175))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class StubProvider(ImageProvider):
    """Deterministic stub provider to exercise edit-pass, edit-fail-then-composite, and cache."""

    def __init__(self, edit_bytes: bytes, scene_bytes: bytes) -> None:
        self._edit_bytes = edit_bytes
        self._scene_bytes = scene_bytes
        self.edit_calls = 0
        self.scene_calls = 0

    @property
    def name(self) -> str:
        return "stub"

    def edit_image(self, image_bytes, prompt, seed=None, width=1024, height=1024):
        self.edit_calls += 1
        return GenerationResult(
            image_bytes=self._edit_bytes,
            model="@cf/black-forest-labs/flux-2-klein-4b",
            neurons_used=109.57,
            seed=seed,
        )

    def generate_scene(self, prompt, negative_prompt="", width=1024, height=1024, seed=None):
        self.scene_calls += 1
        return GenerationResult(
            image_bytes=self._scene_bytes,
            model="@cf/black-forest-labs/flux-1-schnell",
            neurons_used=172.8,
            seed=seed,
        )

    def quota_info(self) -> QuotaInfo:
        return QuotaInfo("stub", 10000.0, 0.0, 10000.0, "2026-11-30T00:00:00Z")

    def estimate_neurons(self, operation, model=None, width=1024, height=1024, **kwargs):
        return 110.0


class TestCompositeAndQuality:
    def test_composite_places_product_and_preserves_ssim(self):
        pack = _make_pack(["MAGGI", "70g", "MRP 14"])
        scene = _make_scene()
        comp = composite_product_on_scene(
            pack,
            scene,
            extractor=GrabCutExtractor(),
            product_type="pouch",
        )
        with Image.open(io.BytesIO(comp.image_bytes)) as im:
            assert im.size == (1024, 1024)

        quality = assess_quality(
            comp.image_bytes,
            mode="composite",
            cutout_reference_bytes=comp.cutout_reference_bytes,
            product_bbox=comp.product_bbox,
        )
        assert quality.product_ssim is not None
        assert quality.product_ssim >= 0.85
        assert quality.overall_score > 60.0

    def test_postprocess_and_multi_res_exports(self):
        pack = _make_pack(["MAGGI", "70g"])
        polished = enhance_final_image(pack)
        exports = export_multi_resolutions(pack, polished)
        with Image.open(io.BytesIO(exports.thumbnail)) as t:
            assert max(t.size) == 320
        with Image.open(io.BytesIO(exports.standard)) as s:
            assert max(s.size) == 1024
        with Image.open(io.BytesIO(exports.high_res)) as h:
            assert max(h.size) == 2048
        with Image.open(io.BytesIO(exports.comparison)) as c:
            assert c.size[0] > c.size[1]


class TestCategoryClassifier:
    def test_metadata_first_then_clip_then_neutral(self):
        clf = CategoryClassifier(clip_fn=lambda img, cands: ("beverages", 0.82))

        p1 = clf.classify(category="otc_health")
        assert p1.category == "otc_health"
        assert p1.source == "metadata_exact"
        assert "no claims" in p1.profile.negative_prompts or "medical claims" in p1.profile.negative_prompts

        p2 = clf.classify(product_name="Maggi Masala 2-Minute Noodles")
        assert p2.category == "snacks_and_instant_food"
        assert p2.source == "metadata_keywords"

        p3 = clf.classify(image_bytes=b"fake-img")
        assert p3.category == "beverages"
        assert p3.source == "clip_zero_shot"

        clf_no_clip = CategoryClassifier(clip_fn=None, settings=Settings(ENABLE_CLIP_FALLBACK=False))
        p4 = clf_no_clip.classify(image_bytes=b"fake-img", category="unknown_widget")
        assert p4.category == "neutral_studio"
        assert p4.source == "fallback"


class TestPipelineEndToEnd:
    def test_edit_gate_pass_and_cache_hit(self):
        orig = _make_pack(["MAGGI", "Masala Noodles", "70g", "MRP 14"], bg=(215, 215, 215))
        good_edit = _make_pack(["MAGGI", "Masala Noodles", "70g", "MRP 14"], bg=(248, 245, 238))
        scene = _make_scene()

        provider = StubProvider(edit_bytes=good_edit, scene_bytes=scene)
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        cache = GenerationCache(redis_client=fake_r)
        pipeline = EnhancementPipeline(
            provider=provider,
            gate=TextFidelityGate(settings=Settings()),
            cache=cache,
            cutout_extractor=GrabCutExtractor(),
            settings=Settings(),
        )

        res1 = pipeline.run(orig, category="snacks_and_instant_food", seed=42)
        assert res1.mode_used == "edit"
        assert res1.gate_passed is True
        assert res1.cache_hit is False
        assert provider.edit_calls == 1
        assert provider.scene_calls == 0

        # Second identical request hits Redis cache with 0 neurons spent
        res2 = pipeline.run(orig, category="snacks_and_instant_food", seed=42)
        assert res2.cache_hit is True
        assert res2.neurons_used == 0.0
        assert provider.edit_calls == 1

    def test_edit_gate_fails_twice_falls_back_to_composite_and_caches_scene(self):
        orig = _make_pack(["MAGGI", "Masala Noodles", "with Iron", "70g"], bg=(215, 215, 215))
        bad_edit = _make_pack(["MAGGI", "Masala Noodles", "with with Iron", "99g"], bg=(245, 245, 245))
        scene = _make_scene()

        provider = StubProvider(edit_bytes=bad_edit, scene_bytes=scene)
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        cache = GenerationCache(redis_client=fake_r)
        pipeline = EnhancementPipeline(
            provider=provider,
            gate=TextFidelityGate(settings=Settings()),
            cache=cache,
            cutout_extractor=GrabCutExtractor(),
            settings=Settings(GATE_MAX_EDIT_RETRIES=1),
        )

        res = pipeline.run(orig, category="snacks_and_instant_food", seed=77)
        assert provider.edit_calls == 2  # initial + 1 retry
        assert provider.scene_calls == 1
        assert res.mode_used == "composite"
        assert res.gate_passed is False
        assert res.quality_report["product_ssim"] is not None
        assert res.quality_report["product_ssim"] >= 0.80

        # Second product in same category & style reuses cached empty scene!
        orig2 = _make_pack(["MAGGI", "Atta Noodles", "with Fiber", "72g"], bg=(215, 215, 215))
        res2 = pipeline.run(orig2, category="snacks_and_instant_food", seed=77)
        assert res2.mode_used == "composite"
        assert res2.scene_cache_hit is True
        assert provider.scene_calls == 1  # No extra scene generation call!

