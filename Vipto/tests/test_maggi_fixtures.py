"""Tests verifying the Maggi fixtures (original.jpg vs enhanced_ai.jpg) and live smoke test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from config.settings import Settings
from providers.cloudflare import CloudflareWorkersAIProvider
from services.ocr_gate import TextFidelityGate

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class TestMaggiFixtures:
    def test_gate_rejects_enhanced_ai_fixture(self):
        orig_bytes = (FIXTURES_DIR / "original.jpg").read_bytes()
        ai_bytes = (FIXTURES_DIR / "enhanced_ai.jpg").read_bytes()

        gate = TextFidelityGate(settings=Settings())
        report = gate.evaluate(orig_bytes, ai_bytes, strict_text=True)

        assert report.passed is False
        assert any("duplicated text" in r for r in report.reasons)
        assert any("with with" in p for p in report.duplicated_phrases)
        assert len(report.new_numbers) > 0


@pytest.mark.live
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason="Opt-in live Cloudflare test requires RUN_LIVE_TESTS=1 and real credentials",
)
def test_live_cloudflare_edit_smoke():
    """Opt-in live smoke test against Cloudflare Workers AI (FLUX.2 Klein 4B)."""
    orig_bytes = (FIXTURES_DIR / "original.jpg").read_bytes()
    provider = CloudflareWorkersAIProvider()
    result = provider.edit_image(
        orig_bytes,
        prompt=(
            "Keep the product exactly as in the input image. "
            "Place it on a clean light-oak kitchen counter, soft daylight."
        ),
        seed=42,
    )
    assert len(result.image_bytes) > 1000
    assert result.neurons_used > 0

