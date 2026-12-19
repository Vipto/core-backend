"""Persistence and orchestration service connecting EnhancementPipeline, Storage, and PostgreSQL."""

from __future__ import annotations

import base64
import uuid
from typing import Any

from sqlalchemy.orm import Session

from models.database import BatchJobRecord, GenerationRecord
from models.schemas import (
    GenerationImageURLs,
    GenerationResponse,
    VerificationReportSchema,
)
from providers.base import QuotaExhaustedError
from services.pipeline import EnhancementPipeline, PipelineOutput
from services.storage import StorageBackend


def _persist_pipeline_output(
    db: Session,
    storage: StorageBackend,
    *,
    job_id: str,
    product_id: str,
    original_bytes: bytes,
    result: PipelineOutput,
) -> GenerationRecord:
    gen_id = str(uuid.uuid4())
    prefix = f"generations/{product_id}/{gen_id}"

    original_url = storage.save_bytes(f"{prefix}/original.png", original_bytes)
    thumbnail_url = storage.save_bytes(f"{prefix}/thumbnail.png", result.outputs.thumbnail)
    standard_url = storage.save_bytes(f"{prefix}/standard.png", result.outputs.standard)
    high_res_url = storage.save_bytes(f"{prefix}/high_res.png", result.outputs.high_res)
    comparison_url = storage.save_bytes(f"{prefix}/comparison.png", result.outputs.comparison)

    verification_report: dict[str, Any] = {
        "mode_used": result.mode_used,
        "gate_passed": result.gate_passed,
        "gate_reasons": result.gate_reasons,
        "provider": result.provider,
        "model": result.model,
        "neurons_used": result.neurons_used,
        "seed": result.seed,
        "cache_hit": result.cache_hit,
        "scene_cache_hit": result.scene_cache_hit,
        "attempts": result.attempts,
        "gate_details": result.gate_report,
    }

    record = GenerationRecord(
        id=gen_id,
        job_id=job_id,
        product_id=product_id,
        category=result.category,
        category_source=result.category_source,
        style=result.style,
        mode_used=result.mode_used,
        status="completed",
        ai_enhanced=True,
        original_url=original_url,
        thumbnail_url=thumbnail_url,
        standard_url=standard_url,
        high_res_url=high_res_url,
        comparison_url=comparison_url,
        provider=result.provider,
        model=result.model,
        seed=result.seed,
        neurons_used=result.neurons_used,
        cache_hit=result.cache_hit,
        gate_passed=result.gate_passed,
        gate_reasons=result.gate_reasons,
        verification_report=verification_report,
        quality_score=result.quality_score,
        quality_report=result.quality_report,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


def record_to_response(record: GenerationRecord) -> GenerationResponse:
    vr = record.verification_report or {}
    return GenerationResponse(
        generation_id=record.id,
        job_id=record.job_id,
        product_id=record.product_id,
        category=record.category,
        category_source=record.category_source,
        style=record.style,
        status=record.status,
        ai_enhanced=record.ai_enhanced,
        urls=GenerationImageURLs(
            original_url=record.original_url,
            thumbnail_url=record.thumbnail_url,
            standard_url=record.standard_url,
            high_res_url=record.high_res_url,
            comparison_url=record.comparison_url,
        ),
        verification_report=VerificationReportSchema(
            mode_used=record.mode_used,
            gate_passed=record.gate_passed,
            gate_reasons=record.gate_reasons or [],
            provider=record.provider,
            model=record.model,
            neurons_used=record.neurons_used,
            seed=record.seed,
            cache_hit=record.cache_hit,
            details=vr.get("gate_details", {}),
        ),
        quality_score=record.quality_score,
        quality_report=record.quality_report or {},
        created_at=record.created_at,
    )


def run_single_generation(
    db: Session,
    pipeline: EnhancementPipeline,
    storage: StorageBackend,
    *,
    job_id: str,
    product_id: str,
    image_bytes: bytes,
    category: str | None = None,
    product_name: str | None = None,
    metadata_text: str | None = None,
    style: str = "professional",
    width: int = 1024,
    height: int = 1024,
    seed: int | None = None,
) -> GenerationRecord:
    """Run pipeline for a single product image and persist its DB + storage record."""
    result = pipeline.run(
        image_bytes,
        category=category,
        product_name=product_name,
        metadata_text=metadata_text,
        style=style,
        width=width,
        height=height,
        seed=seed,
    )
    return _persist_pipeline_output(
        db,
        storage,
        job_id=job_id,
        product_id=product_id,
        original_bytes=image_bytes,
        result=result,
    )


def process_batch_job(
    db: Session,
    pipeline: EnhancementPipeline,
    storage: StorageBackend,
    job_id: str,
) -> BatchJobRecord:
    """Process pending items in a BatchJobRecord; pauses cleanly if daily quota exhausts."""
    job = db.get(BatchJobRecord, job_id)
    if job is None:
        raise ValueError(f"BatchJobRecord {job_id} not found")

    job.status = "processing"
    job.paused_until = None
    db.commit()

    pending = list(job.pending_payloads or [])
    gen_ids = list(job.generation_ids or [])

    while pending:
        item = pending[0]
        try:
            img_bytes = base64.b64decode(item["image_base64"])
            rec = run_single_generation(
                db,
                pipeline,
                storage,
                job_id=job_id,
                product_id=item["product_id"],
                image_bytes=img_bytes,
                category=item.get("category"),
                product_name=item.get("product_name"),
                metadata_text=item.get("metadata_text"),
                style=item.get("style", "professional"),
                width=item.get("width", 1024),
                height=item.get("height", 1024),
                seed=item.get("seed"),
            )
            gen_ids.append(rec.id)
            pending.pop(0)
            job.completed_items += 1
            job.generation_ids = gen_ids
            job.pending_payloads = pending
            db.commit()
        except QuotaExhaustedError as exc:
            # Pause without failing! Remaining items stay in pending_payloads for resume.
            job.status = "paused_quota"
            job.paused_until = exc.resets_at
            job.generation_ids = gen_ids
            job.pending_payloads = pending
            db.commit()
            db.refresh(job)
            return job
        except Exception as exc:
            pending.pop(0)
            job.failed_items += 1
            job.pending_payloads = pending
            job.error_message = str(exc)
            db.commit()

    job.status = "completed" if job.failed_items < job.total_items else "failed"
    job.paused_until = None
    db.commit()
    db.refresh(job)
    return job

