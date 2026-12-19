"""Endpoint, PostgreSQL persistence, quota exhaustion, and batch pause/resume tests."""

from __future__ import annotations

import base64
import io
from datetime import datetime, timezone

import fakeredis
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from api.main import create_app
from api.routes.generation import AppContainer
from config.settings import Settings
from models.database import get_db, get_session_factory
from providers.base import GenerationResult, ImageProvider, QuotaInfo
from services.cache import GenerationCache
from services.composite import GrabCutExtractor
from services.ocr_gate import TextFidelityGate
from services.pipeline import EnhancementPipeline
from services.quota_tracker import QuotaTracker
from services.storage import LocalStorageBackend


def _make_pack(lines: list[str], bg=(215, 215, 215)) -> bytes:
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


def _make_scene() -> bytes:
    img = Image.new("RGB", (1024, 1024), (242, 238, 230))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class QuotaAwareStubProvider(ImageProvider):
    """Stub provider hooked up to real QuotaTracker to test 429 & batch pause/resume."""

    def __init__(self, quota_tracker: QuotaTracker, scene_bytes: bytes) -> None:
        self._quota = quota_tracker
        self._scene_bytes = scene_bytes

    @property
    def name(self) -> str:
        return "cloudflare"

    def edit_image(self, image_bytes, prompt, seed=None, width=1024, height=1024):
        cost = 110.0
        self._quota.check_available(cost)
        self._quota.record_usage(cost)
        # Preserve the product pack while replacing the outer studio border cleanly
        with Image.open(io.BytesIO(image_bytes)) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            studio = Image.new("RGB", (w, h), (248, 245, 238))
            inner_box = (int(w * 0.22), int(h * 0.13), int(w * 0.78), int(h * 0.87))
            studio.paste(rgb.crop(inner_box), (inner_box[0], inner_box[1]))
            buf = io.BytesIO()
            studio.save(buf, format="PNG")
            out_bytes = buf.getvalue()
        return GenerationResult(
            image_bytes=out_bytes,
            model="@cf/black-forest-labs/flux-2-klein-4b",
            neurons_used=cost,
            seed=seed,
        )

    def generate_scene(self, prompt, negative_prompt="", width=1024, height=1024, seed=None):
        cost = 172.8
        self._quota.check_available(cost)
        self._quota.record_usage(cost)
        return GenerationResult(
            image_bytes=self._scene_bytes,
            model="@cf/black-forest-labs/flux-1-schnell",
            neurons_used=cost,
            seed=seed,
        )

    def quota_info(self) -> QuotaInfo:
        return self._quota.get_quota_info("cloudflare")

    def estimate_neurons(self, operation, model=None, width=1024, height=1024, **kwargs):
        return 110.0


def _build_test_client(tmp_path, daily_limit: float = 10000.0):
    now = [datetime(2026, 11, 29, 12, 0, 0, tzinfo=timezone.utc)]
    fake_r = fakeredis.FakeRedis(decode_responses=True)
    settings = Settings(
        LOCAL_STORAGE_DIR=str(tmp_path / "storage"),
        CF_DAILY_NEURON_QUOTA=daily_limit,
        CF_QUOTA_RESERVE_BUFFER=0.0,
    )
    quota = QuotaTracker(
        redis_client=fake_r,
        daily_limit=daily_limit,
        reserve_buffer=0.0,
        now_fn=lambda: now[0],
        settings=settings,
    )
    cache = GenerationCache(redis_client=fake_r, settings=settings)
    orig = _make_pack(["MAGGI", "Masala", "70g", "MRP 14"], bg=(215, 215, 215))
    provider = QuotaAwareStubProvider(quota, scene_bytes=_make_scene())
    pipeline = EnhancementPipeline(
        provider=provider,
        gate=TextFidelityGate(settings=settings),
        cache=cache,
        cutout_extractor=GrabCutExtractor(),
        settings=settings,
    )
    storage = LocalStorageBackend(tmp_path / "storage")

    db_url = f"sqlite:///{tmp_path / 'test.db'}"
    session_factory = get_session_factory(db_url)

    app = create_app()
    app.state.container = AppContainer(
        settings=settings,
        quota_tracker=quota,
        cache=cache,
        pipeline=pipeline,
        storage=storage,
    )

    def override_get_db():
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    return TestClient(app), orig, quota, now


class TestAPIEndpoints:
    def test_single_generate_history_status_and_delete(self, tmp_path):
        client, orig_bytes, _, _ = _build_test_client(tmp_path)

        # Health & Quota
        assert client.get("/health").status_code == 200
        q_resp = client.get("/api/v1/quota")
        assert q_resp.status_code == 200
        assert q_resp.json()["remaining"] == 10000.0

        # Multipart upload single product image
        resp = client.post(
            "/api/v1/generate/product-image",
            data={
                "product_id": "prod-maggi-1",
                "category": "snacks_and_instant_food",
                "style": "lifestyle",
                "seed": "42",
            },
            files={"file": ("maggi.png", orig_bytes, "image/png")},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["ai_enhanced"] is True
        assert body["urls"]["original_url"].endswith("original.png")
        assert body["urls"]["standard_url"].endswith("standard.png")
        assert body["urls"]["comparison_url"].endswith("comparison.png")
        assert body["verification_report"]["mode_used"] == "edit"
        assert body["verification_report"]["gate_passed"] is True

        gen_id = body["generation_id"]
        job_id = body["job_id"]

        # Status & History
        st = client.get(f"/api/v1/generation-status/{job_id}")
        assert st.status_code == 200
        assert st.json()["status"] == "completed"

        hist = client.get("/api/v1/generation-history/prod-maggi-1")
        assert hist.status_code == 200
        assert len(hist.json()) == 1
        assert hist.json()[0]["generation_id"] == gen_id

        # Quota decreased
        assert client.get("/api/v1/quota").json()["used_today"] == 110.0

        # Delete generation
        del_resp = client.delete(f"/api/v1/generation/{gen_id}")
        assert del_resp.status_code == 200
        assert client.get("/api/v1/generation-history/prod-maggi-1").json() == []

    def test_variations_and_quota_exhaustion_429(self, tmp_path):
        # Budget enough for 1 generation (110 neurons), second triggers 429
        client, orig_bytes, _, _ = _build_test_client(tmp_path, daily_limit=150.0)
        b64 = base64.b64encode(orig_bytes).decode("ascii")

        # 2 styles -> first uses 110, second exhausts 150 budget -> 429
        resp = client.post(
            "/api/v1/generate/variations",
            json={
                "product_id": "prod-var-1",
                "image_base64": b64,
                "category": "snacks_and_instant_food",
                "styles": ["professional", "minimal"],
                "seed": 10,
            },
        )
        assert resp.status_code == 429
        assert "quota exhausted, resets at 2026-11-30T00:00:00Z" in resp.json()["detail"]

    def test_batch_pauses_on_quota_exhaustion_and_resumes_after_reset(self, tmp_path):
        # Budget 150 -> first item succeeds (110), second item pauses batch!
        client, orig_bytes, _, now = _build_test_client(tmp_path, daily_limit=150.0)
        item1_b64 = base64.b64encode(orig_bytes).decode("ascii")
        # Slightly different second image so cache doesn't bypass quota
        orig2 = _make_pack(["MAGGI", "Atta", "72g", "MRP 20"], bg=(215, 215, 215))
        item2_b64 = base64.b64encode(orig2).decode("ascii")

        resp = client.post(
            "/api/v1/generate/batch",
            json={
                "items": [
                    {"product_id": "p1", "image_base64": item1_b64, "seed": 1},
                    {"product_id": "p2", "image_base64": item2_b64, "seed": 2},
                ],
                "run_inline": True,
            },
        )
        assert resp.status_code == 200
        job = resp.json()
        assert job["status"] == "paused_quota"
        assert job["completed_items"] == 1
        assert job["paused_until"] == "2026-11-30T00:00:00Z"

        # Advance UTC clock past midnight reset and resume batch
        now[0] = datetime(2026, 11, 30, 0, 1, 0, tzinfo=timezone.utc)
        from services.generation_service import process_batch_job

        container = client.app.state.container
        db_gen = client.app.dependency_overrides[get_db]()
        db = next(db_gen)
        try:
            resumed = process_batch_job(db, container.pipeline, container.storage, job["job_id"])
            assert resumed.status == "completed"
            assert resumed.completed_items == 2
            assert len(resumed.generation_ids) == 2
        finally:
            db.close()


class TestStorageAndCeleryTasks:
    def test_storage_backends_mocked(self, tmp_path, monkeypatch):
        from services.storage import CloudinaryStorageBackend, S3StorageBackend, build_storage_backend

        local = build_storage_backend(Settings(STORAGE_BACKEND="local", LOCAL_STORAGE_DIR=str(tmp_path)))
        url = local.save_bytes("a/b.png", b"hello")
        assert url == "/storage/a/b.png"
        local.delete_key(url)

        # Mock Cloudinary uploader
        uploads = []
        destroys = []
        import cloudinary.uploader

        monkeypatch.setattr(
            cloudinary.uploader,
            "upload",
            lambda buf, **kw: (uploads.append(kw["public_id"]) or {"secure_url": "https://cdn.example/x.png"}),
        )
        monkeypatch.setattr(cloudinary.uploader, "destroy", lambda pid, **kw: destroys.append(pid))

        cld = CloudinaryStorageBackend("cloudinary://key:sec@cloud")
        assert cld.save_bytes("gen/1/std.png", b"data") == "https://cdn.example/x.png"
        cld.delete_key("gen/1/std.png")
        assert uploads == ["gen/1/std"]
        assert destroys == ["gen/1/std"]

        # Mock S3 client
        import boto3

        s3_calls = []

        class FakeS3:
            def put_object(self, **kw):
                s3_calls.append(("put", kw["Key"]))

            def delete_object(self, **kw):
                s3_calls.append(("del", kw["Key"]))

        monkeypatch.setattr(boto3, "client", lambda *a, **kw: FakeS3())
        s3 = S3StorageBackend(bucket="vipto-bucket", region="ap-south-1")
        s3_url = s3.save_bytes("gen/1/std.png", b"data")
        assert s3_url == "https://vipto-bucket.s3.ap-south-1.amazonaws.com/gen/1/std.png"
        s3.delete_key(s3_url)
        assert s3_calls == [("put", "gen/1/std.png"), ("del", "gen/1/std.png")]

    def test_celery_single_and_batch_tasks_with_runtime_mock(self, tmp_path, monkeypatch):
        from models.database import BatchJobRecord
        from tasks import generation_tasks

        _, orig_bytes, quota, _ = _build_test_client(tmp_path, daily_limit=150.0)
        db_url = f"sqlite:///{tmp_path / 'celery_test.db'}"
        session_factory = get_session_factory(db_url)
        fake_r = fakeredis.FakeRedis(decode_responses=True)
        settings = Settings(LOCAL_STORAGE_DIR=str(tmp_path / "cstorage"))
        cache = GenerationCache(redis_client=fake_r, settings=settings)
        provider = QuotaAwareStubProvider(quota, scene_bytes=_make_scene())
        pipeline = EnhancementPipeline(
            provider=provider,
            gate=TextFidelityGate(settings=settings),
            cache=cache,
            cutout_extractor=GrabCutExtractor(),
            settings=settings,
        )
        storage = LocalStorageBackend(tmp_path / "cstorage")

        monkeypatch.setattr(
            generation_tasks,
            "_build_runtime",
            lambda: (session_factory, pipeline, storage, quota),
        )

        # 1. Single task
        db = session_factory()
        db.add(BatchJobRecord(job_id="job-single-1", job_type="single", status="queued", total_items=1))
        db.commit()
        db.close()

        res = generation_tasks.run_single_generation_task(
            "job-single-1",
            {
                "product_id": "p-celery-1",
                "image_base64": base64.b64encode(orig_bytes).decode("ascii"),
                "category": "snacks_and_instant_food",
                "seed": 5,
            },
        )
        assert res["status"] == "completed"

        # 2. Batch task triggers self.retry when quota exhausts (110 used out of 150)
        orig2 = _make_pack(["MAGGI", "Oats", "80g", "MRP 25"], bg=(215, 215, 215))
        db = session_factory()
        db.add(
            BatchJobRecord(
                job_id="job-batch-1",
                job_type="batch",
                status="queued",
                total_items=1,
                pending_payloads=[
                    {
                        "product_id": "p-celery-2",
                        "image_base64": base64.b64encode(orig2).decode("ascii"),
                        "seed": 6,
                    }
                ],
            )
        )
        db.commit()
        db.close()

        retry_calls = []

        def fake_retry(countdown=0):
            retry_calls.append(countdown)
            raise RuntimeError(f"scheduled_retry:{countdown}")

        monkeypatch.setattr(generation_tasks.run_batch_generation_task, "retry", fake_retry)

        import pytest

        with pytest.raises(RuntimeError, match="scheduled_retry:"):
            generation_tasks.run_batch_generation_task("job-batch-1")
        assert len(retry_calls) == 1
        assert retry_calls[0] > 0

    def test_json_single_endpoint_and_async_queue(self, tmp_path, monkeypatch):
        client, orig_bytes, _, _ = _build_test_client(tmp_path)
        b64 = base64.b64encode(orig_bytes).decode("ascii")

        resp = client.post(
            "/api/v1/generate/product-image",
            json={
                "product_id": "prod-json-1",
                "image_base64": b64,
                "category": "beverages",
                "style": "clean",
                "seed": 9,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["category"] == "beverages"

        # Test async_mode=True dispatches Celery .delay()
        dispatched = []
        from tasks import generation_tasks

        monkeypatch.setattr(
            generation_tasks.run_single_generation_task,
            "delay",
            lambda jid, payload: dispatched.append(jid),
        )
        async_resp = client.post(
            "/api/v1/generate/product-image",
            json={
                "product_id": "prod-async-1",
                "image_base64": b64,
                "async_mode": True,
            },
        )
        assert async_resp.status_code == 200
        assert async_resp.json()["status"] == "queued"
        assert len(dispatched) == 1
