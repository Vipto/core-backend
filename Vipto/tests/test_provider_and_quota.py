"""Unit tests for Phase 1: ImageProvider, CloudflareWorkersAIProvider, and QuotaTracker."""

from __future__ import annotations

import base64
import io
from datetime import datetime, timezone

import fakeredis
import httpx
import pytest
from PIL import Image

from config.settings import Settings
from providers.base import (
    ProviderAuthError,
    ProviderTransientError,
    QuotaExhaustedError,
)
from providers.cloudflare import CloudflareWorkersAIProvider
from services.quota_tracker import QuotaTracker, next_utc_midnight_iso


def _make_png_bytes(width: int = 800, height: int = 600, color=(255, 200, 0)) -> bytes:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _settings(**overrides) -> Settings:
    defaults = {
        "CLOUDFLARE_ACCOUNT_ID": "acct-test-123",
        "CLOUDFLARE_API_TOKEN": "tok-test-xyz",
        "CF_DAILY_NEURON_QUOTA": 10000.0,
        "CF_QUOTA_RESERVE_BUFFER": 50.0,
        "CF_MAX_RETRIES": 2,
    }
    defaults.update(overrides)
    return Settings(**defaults)


class TestQuotaTracker:
    def test_tracks_usage_and_resets_at_utc_midnight(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        now = datetime(2026, 11, 29, 14, 30, 0, tzinfo=timezone.utc)
        tracker = QuotaTracker(
            redis_client=fake_r,
            daily_limit=1000.0,
            reserve_buffer=50.0,
            now_fn=lambda: now,
        )
        assert tracker.get_used() == 0.0
        assert tracker.get_remaining() == 1000.0

        tracker.record_usage(110.0)
        assert tracker.get_used() == 110.0
        assert tracker.get_remaining() == 890.0

        info = tracker.get_quota_info()
        assert info.resets_at == "2026-11-30T00:00:00Z"
        assert info.remaining == 890.0

    def test_exhausted_raises_with_reset_timestamp(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        now = datetime(2026, 11, 29, 23, 0, 0, tzinfo=timezone.utc)
        tracker = QuotaTracker(
            redis_client=fake_r,
            daily_limit=200.0,
            reserve_buffer=50.0,
            now_fn=lambda: now,
        )
        tracker.check_available(100.0)
        tracker.record_usage(100.0)

        with pytest.raises(QuotaExhaustedError) as exc_info:
            tracker.check_available(100.0)
        assert "quota exhausted, resets at 2026-11-30T00:00:00Z" in str(exc_info.value)

    def test_utc_rollover_uses_new_key(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        current = [datetime(2026, 11, 29, 23, 59, 0, tzinfo=timezone.utc)]
        tracker = QuotaTracker(
            redis_client=fake_r,
            daily_limit=500.0,
            reserve_buffer=0.0,
            now_fn=lambda: current[0],
        )
        tracker.record_usage(400.0)
        assert tracker.get_used() == 400.0

        current[0] = datetime(2026, 11, 30, 0, 0, 5, tzinfo=timezone.utc)
        assert tracker.get_used() == 0.0
        assert tracker.get_remaining() == 500.0
        assert next_utc_midnight_iso(current[0]) == "2026-12-01T00:00:00Z"


class TestCloudflareProvider:
    def test_edit_image_resizes_input_below_512_and_sends_multipart(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        tracker = QuotaTracker(redis_client=fake_r, daily_limit=10000.0, reserve_buffer=50.0)
        out_png = _make_png_bytes(1024, 1024, (10, 20, 30))
        out_b64 = base64.b64encode(out_png).decode("ascii")

        captured = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["content_type"] = request.headers.get("Content-Type", "")
            captured["body"] = request.content
            return httpx.Response(
                200,
                json={"result": {"image": out_b64}, "success": True, "errors": []},
            )

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudflareWorkersAIProvider(
            quota_tracker=tracker,
            http_client=client,
            settings=_settings(),
            sleep_fn=lambda _: None,
        )

        # Input larger than 512x512 must be resized strictly < 512
        src_bytes = _make_png_bytes(1200, 900)
        res = provider.edit_image(src_bytes, prompt="Place on marble counter", seed=42)

        assert res.model == "@cf/black-forest-labs/flux-2-klein-4b"
        assert res.seed == 42
        assert res.neurons_used == pytest.approx(109.57, abs=1.0)
        assert "multipart/form-data" in captured["content_type"]
        assert b"input_image_0" in captured["body"]
        assert captured["auth"] == "Bearer tok-test-xyz"
        assert res.metadata["input_size"][0] <= 511
        assert res.metadata["input_size"][1] <= 511
        assert tracker.get_used() == pytest.approx(res.neurons_used, abs=0.01)

    def test_generate_scene_flux_schnell_and_sdxl_binary(self):
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        tracker = QuotaTracker(redis_client=fake_r, daily_limit=10000.0, reserve_buffer=50.0)
        scene_png = _make_png_bytes(1024, 1024, (240, 240, 240))
        scene_b64 = base64.b64encode(scene_png).decode("ascii")

        def handler(request: httpx.Request) -> httpx.Response:
            if "sdxl" in str(request.url):
                return httpx.Response(
                    200,
                    content=scene_png,
                    headers={"Content-Type": "image/png"},
                )
            return httpx.Response(200, json={"result": {"image": scene_b64}, "success": True})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudflareWorkersAIProvider(
            quota_tracker=tracker,
            http_client=client,
            settings=_settings(),
            sleep_fn=lambda _: None,
        )

        res1 = provider.generate_scene("Clean sunlit kitchen counter", width=1024, height=1024, seed=7)
        assert res1.model == "@cf/black-forest-labs/flux-1-schnell"
        assert res1.neurons_used == pytest.approx(172.8, abs=0.5)

        res2 = provider.generate_scene(
            "Studio table",
            negative_prompt="clutter",
            width=768,
            height=768,
            model="@cf/bytedance/stable-diffusion-xl-lightning",
        )
        assert len(res2.image_bytes) > 0
        with Image.open(io.BytesIO(res2.image_bytes)) as im:
            assert im.size == (768, 768)

    def test_auth_failure_raises_immediately_without_retry(self):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, json={"success": False, "errors": [{"message": "Invalid token"}]})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudflareWorkersAIProvider(
            http_client=client,
            settings=_settings(CF_MAX_RETRIES=3),
            sleep_fn=lambda _: None,
        )

        with pytest.raises(ProviderAuthError):
            provider.generate_scene("kitchen counter")
        assert calls["n"] == 1

    def test_retries_on_5xx_and_timeouts(self):
        calls = {"n": 0}
        sleeps = []
        scene_b64 = base64.b64encode(_make_png_bytes(512, 512)).decode("ascii")

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                raise httpx.ReadTimeout("timeout")
            if calls["n"] == 2:
                return httpx.Response(503, text="Service Unavailable")
            return httpx.Response(200, json={"result": {"image": scene_b64}, "success": True})

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudflareWorkersAIProvider(
            http_client=client,
            settings=_settings(CF_MAX_RETRIES=2),
            sleep_fn=lambda s: sleeps.append(s),
        )

        res = provider.generate_scene("studio surface", width=512, height=512)
        assert calls["n"] == 3
        assert len(sleeps) == 2
        assert len(res.image_bytes) > 0

    def test_exhausted_retries_raises_transient_error(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(502, text="Bad Gateway")

        client = httpx.Client(transport=httpx.MockTransport(handler))
        provider = CloudflareWorkersAIProvider(
            http_client=client,
            settings=_settings(CF_MAX_RETRIES=1),
            sleep_fn=lambda _: None,
        )
        with pytest.raises(ProviderTransientError):
            provider.generate_scene("studio surface")

