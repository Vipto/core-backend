"""Celery background tasks with quota-exhaustion pause and post-reset resume."""

from __future__ import annotations

import base64
import logging

import redis

from config.settings import get_settings
from models.database import BatchJobRecord, get_session_factory
from providers.cloudflare import CloudflareWorkersAIProvider
from services.cache import GenerationCache
from services.generation_service import process_batch_job, run_single_generation
from services.pipeline import EnhancementPipeline
from services.quota_tracker import QuotaTracker
from services.storage import build_storage_backend
from tasks.celery_app import celery_app

logger = logging.getLogger(__name__)


def _build_runtime():
    settings = get_settings()
    r_client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
    quota = QuotaTracker(redis_client=r_client, settings=settings)
    cache = GenerationCache(redis_client=r_client, settings=settings)
    provider = CloudflareWorkersAIProvider(quota_tracker=quota, settings=settings)
    pipeline = EnhancementPipeline(provider=provider, cache=cache, settings=settings)
    storage = build_storage_backend(settings)
    session_factory = get_session_factory()
    return session_factory, pipeline, storage, quota


@celery_app.task(bind=True, name="tasks.run_single_generation_task", max_retries=3)
def run_single_generation_task(self, job_id: str, payload: dict) -> dict:
    """Async single-image enhancement task."""
    session_factory, pipeline, storage, _ = _build_runtime()
    db = session_factory()
    try:
        job = db.get(BatchJobRecord, job_id)
        if job:
            job.status = "processing"
            db.commit()

        img_bytes = base64.b64decode(payload["image_base64"])
        rec = run_single_generation(
            db,
            pipeline,
            storage,
            job_id=job_id,
            product_id=payload["product_id"],
            image_bytes=img_bytes,
            category=payload.get("category"),
            product_name=payload.get("product_name"),
            metadata_text=payload.get("metadata_text"),
            style=payload.get("style", "professional"),
            width=payload.get("width", 1024),
            height=payload.get("height", 1024),
            seed=payload.get("seed"),
        )
        if job:
            job.status = "completed"
            job.completed_items = 1
            job.generation_ids = [rec.id]
            db.commit()
        return {"job_id": job_id, "generation_id": rec.id, "status": "completed"}
    except Exception as exc:
        if job := db.get(BatchJobRecord, job_id):
            job.status = "failed"
            job.failed_items = 1
            job.error_message = str(exc)
            db.commit()
        raise
    finally:
        db.close()


@celery_app.task(bind=True, name="tasks.run_batch_generation_task", max_retries=10)
def run_batch_generation_task(self, job_id: str) -> dict:
    """Async batch task that pauses on QuotaExhaustedError and resumes after 00:00 UTC reset."""
    session_factory, pipeline, storage, quota = _build_runtime()
    db = session_factory()
    try:
        job = process_batch_job(db, pipeline, storage, job_id)
        if job.status == "paused_quota":
            delay = quota.seconds_until_reset() + 5
            logger.info(
                "Batch job %s paused due to quota exhaustion; resuming in %ds (at %s)",
                job_id,
                delay,
                job.paused_until,
            )
            raise self.retry(countdown=delay)
        return {
            "job_id": job.job_id,
            "status": job.status,
            "completed_items": job.completed_items,
            "failed_items": job.failed_items,
            "generation_ids": job.generation_ids,
        }
    finally:
        db.close()

