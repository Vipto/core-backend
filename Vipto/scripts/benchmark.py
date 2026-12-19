"""Benchmark script logging latency, neurons/image, and verified-edit vs composite rates."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import fakeredis
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import Settings
from providers.base import GenerationResult, ImageProvider, QuotaInfo
from services.cache import GenerationCache
from services.composite import GrabCutExtractor
from services.ocr_gate import TextFidelityGate
from services.pipeline import EnhancementPipeline
from services.quota_tracker import QuotaTracker


def _make_sample_scene() -> bytes:
    img = Image.new("RGB", (1024, 1024), (242, 238, 230))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 680, 1024, 1024), fill=(224, 218, 206))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pack_variant(label: str, *, corrupt: bool = False, bg=(215, 215, 215)) -> bytes:
    img = Image.new("RGB", (900, 1100), bg)
    d = ImageDraw.Draw(img)
    d.rectangle((180, 160, 720, 940), fill=(252, 208, 16), outline=(190, 24, 24), width=8)
    font = ImageFont.load_default(size=32)
    d.text((250, 250), label, fill=(20, 20, 20), font=font)
    d.text((250, 320), "Made with with Iron" if corrupt else "Made with Iron", fill=(20, 20, 20), font=font)
    d.text((250, 390), "Net Wt 99g" if corrupt else "Net Wt 70g", fill=(20, 20, 20), font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class BenchmarkMockProvider(ImageProvider):
    """Simulates realistic mix of clean edits and text-corrupting edits."""

    def __init__(self, quota_tracker: QuotaTracker) -> None:
        self._quota = quota_tracker
        self._scene = _make_sample_scene()
        self._call_idx = 0

    @property
    def name(self) -> str:
        return "cloudflare-mock"

    def edit_image(self, image_bytes, prompt, seed=None, width=1024, height=1024):
        self._call_idx += 1
        cost = 109.57
        self._quota.check_available(cost)
        self._quota.record_usage(cost)
        # Every 3rd sample simulates label corruption across attempts to trigger composite fallback
        corrupt = (seed or 0) % 3 == 0
        out = _make_pack_variant(f"SKU-{seed}", corrupt=corrupt, bg=(248, 245, 238))
        return GenerationResult(
            image_bytes=out,
            model="@cf/black-forest-labs/flux-2-klein-4b",
            neurons_used=cost,
            seed=seed,
        )

    def generate_scene(self, prompt, negative_prompt="", width=1024, height=1024, seed=None):
        cost = 172.80
        self._quota.check_available(cost)
        self._quota.record_usage(cost)
        return GenerationResult(
            image_bytes=self._scene,
            model="@cf/black-forest-labs/flux-1-schnell",
            neurons_used=cost,
            seed=seed,
        )

    def quota_info(self) -> QuotaInfo:
        return self._quota.get_quota_info(self.name)

    def estimate_neurons(self, operation, model=None, width=1024, height=1024, **kwargs):
        return 109.57 if operation == "edit" else 172.80


def run_benchmark(iterations: int = 6) -> dict:
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    settings = Settings()
    quota = QuotaTracker(redis_client=fake_r, settings=settings)
    cache = GenerationCache(redis_client=fake_r, settings=settings)
    provider = BenchmarkMockProvider(quota)
    pipeline = EnhancementPipeline(
        provider=provider,
        gate=TextFidelityGate(settings=settings),
        cache=cache,
        cutout_extractor=GrabCutExtractor(),
        settings=settings,
    )

    records = []
    for i in range(1, iterations + 1):
        img_bytes = _make_pack_variant(f"SKU-{i}", corrupt=False)
        t0 = time.perf_counter()
        res = pipeline.run(
            img_bytes,
            category="snacks_and_instant_food",
            style="lifestyle",
            seed=i,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        records.append(
            {
                "index": i,
                "mode_used": res.mode_used,
                "gate_passed": res.gate_passed,
                "neurons_used": res.neurons_used,
                "latency_ms": latency_ms,
                "scene_cache_hit": res.scene_cache_hit,
                "quality_score": res.quality_score,
            }
        )

    edit_count = sum(1 for r in records if r["mode_used"] == "edit")
    comp_count = sum(1 for r in records if r["mode_used"] == "composite")
    total_neurons = round(sum(r["neurons_used"] for r in records), 2)
    avg_latency = round(sum(r["latency_ms"] for r in records) / max(1, len(records)), 2)

    summary = {
        "iterations": iterations,
        "verified_edit_count": edit_count,
        "composite_fallback_count": comp_count,
        "verified_edit_rate": round(edit_count / max(1, iterations), 4),
        "composite_fallback_rate": round(comp_count / max(1, iterations), 4),
        "total_neurons_used": total_neurons,
        "avg_neurons_per_image": round(total_neurons / max(1, iterations), 2),
        "avg_latency_ms": avg_latency,
        "remaining_daily_quota": quota.get_remaining(),
        "runs": records,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Vipto image enhancement pipeline.")
    parser.add_argument("--iterations", type=int, default=6, help="Number of benchmark images")
    args = parser.parse_args()

    result = run_benchmark(iterations=args.iterations)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

