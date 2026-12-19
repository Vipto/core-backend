"""FastAPI routes for AI product image enhancement, batch jobs, history, and quota."""

from __future__ import annotations

import base64
import uuid
from dataclasses import dataclass

import redis
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from config.settings import Settings, get_settings
from models.database import BatchJobRecord, GenerationRecord, get_db
from models.schemas import (
    BatchGenerateRequest,
    GenerateProductImageRequest,
    GenerationResponse,
    JobStatusResponse,
    QuotaStatusResponse,
    VariationsRequest,
)
from providers.base import ProviderAuthError, ProviderError, QuotaExhaustedError
from providers.cloudflare import CloudflareWorkersAIProvider
from services.cache import GenerationCache
from services.generation_service import (
    process_batch_job,
    record_to_response,
    run_single_generation,
)
from services.pipeline import EnhancementPipeline
from services.quota_tracker import QuotaTracker
from services.storage import StorageBackend, build_storage_backend

router = APIRouter(prefix="/api/v1", tags=["image-enhancement"])


@dataclass
class AppContainer:
    settings: Settings
    quota_tracker: QuotaTracker
    cache: GenerationCache
    pipeline: EnhancementPipeline
    storage: StorageBackend


def build_default_container(settings: Settings | None = None) -> AppContainer:
    cfg = settings or get_settings()
    r_client = redis.Redis.from_url(cfg.redis_url, decode_responses=True)
    quota = QuotaTracker(redis_client=r_client, settings=cfg)
    cache = GenerationCache(redis_client=r_client, settings=cfg)
    provider = CloudflareWorkersAIProvider(quota_tracker=quota, settings=cfg)
    pipeline = EnhancementPipeline(provider=provider, cache=cache, settings=cfg)
    storage = build_storage_backend(cfg)
    return AppContainer(
        settings=cfg,
        quota_tracker=quota,
        cache=cache,
        pipeline=pipeline,
        storage=storage,
    )


def get_container(request: Request) -> AppContainer:
    container = getattr(request.app.state, "container", None)
    if container is None:
        container = build_default_container()
        request.app.state.container = container
    return container


def _decode_base64_image(raw: str) -> bytes:
    payload = raw.split(",", 1)[1] if raw.startswith("data:") and "," in raw else raw
    try:
        return base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid base64 image payload: {exc}",
        ) from exc


@router.get("/quota", response_model=QuotaStatusResponse)
def get_quota_status(container: AppContainer = Depends(get_container)) -> QuotaStatusResponse:
    """Return current UTC daily neuron quota usage, remaining balance, and reset timestamp."""
    info = container.quota_tracker.get_quota_info()
    return QuotaStatusResponse(
        provider=info.provider,
        daily_limit=info.daily_limit,
        used_today=info.used_today,
        remaining=info.remaining,
        resets_at=info.resets_at,
    )


@router.post("/generate/product-image")
async def generate_product_image(
    request: Request,
    file: UploadFile | None = File(default=None),
    product_id: str | None = Form(default=None),
    category: str | None = Form(default=None),
    product_name: str | None = Form(default=None),
    metadata_text: str | None = Form(default=None),
    style: str = Form(default="professional"),
    width: int = Form(default=1024),
    height: int = Form(default=1024),
    seed: int | None = Form(default=None),
    async_mode: bool = Form(default=False),
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
):
    """Enhance a single product image (accepts JSON body or multipart/form-data file upload)."""
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = GenerateProductImageRequest.model_validate(await request.json())
        if not body.image_base64:
            raise HTTPException(status_code=400, detail="image_base64 is required for JSON requests")
        img_bytes = _decode_base64_image(body.image_base64)
        p_id = body.product_id
        cat = body.category
        p_name = body.product_name
        meta = body.metadata_text
        req_style = body.style
        req_w = body.width
        req_h = body.height
        req_seed = body.seed
        is_async = body.async_mode
    else:
        if file is None or not product_id:
            raise HTTPException(
                status_code=400,
                detail="Multipart requests require 'file' and 'product_id'",
            )
        img_bytes = await file.read()
        p_id = product_id
        cat = category
        p_name = product_name
        meta = metadata_text
        req_style = style
        req_w = width
        req_h = height
        req_seed = seed
        is_async = async_mode

    job_id = str(uuid.uuid4())
    if is_async:
        from tasks.generation_tasks import run_single_generation_task

        job = BatchJobRecord(
            job_id=job_id,
            job_type="single",
            status="queued",
            total_items=1,
        )
        db.add(job)
        db.commit()
        payload = {
            "product_id": p_id,
            "image_base64": base64.b64encode(img_bytes).decode("ascii"),
            "category": cat,
            "product_name": p_name,
            "metadata_text": meta,
            "style": req_style,
            "width": req_w,
            "height": req_h,
            "seed": req_seed,
        }
        run_single_generation_task.delay(job_id, payload)
        return JobStatusResponse(
            job_id=job_id,
            job_type="single",
            status="queued",
            total_items=1,
            completed_items=0,
            failed_items=0,
        )

    try:
        record = run_single_generation(
            db,
            container.pipeline,
            container.storage,
            job_id=job_id,
            product_id=p_id,
            image_bytes=img_bytes,
            category=cat,
            product_name=p_name,
            metadata_text=meta,
            style=req_style,
            width=req_w,
            height=req_h,
            seed=req_seed,
        )
        return record_to_response(record)
    except QuotaExhaustedError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"quota exhausted, resets at {exc.resets_at}",
        ) from exc
    except ProviderAuthError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/generate/batch", response_model=JobStatusResponse)
def generate_batch(
    body: BatchGenerateRequest,
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> JobStatusResponse:
    """Queue a batch enhancement job (pauses and resumes on daily quota reset)."""
    job_id = str(uuid.uuid4())
    pending_payloads = [
        {
            "product_id": item.product_id,
            "image_base64": item.image_base64,
            "category": item.category,
            "product_name": item.product_name,
            "metadata_text": item.metadata_text,
            "style": item.style,
            "width": body.width,
            "height": body.height,
            "seed": item.seed,
        }
        for item in body.items
    ]
    job = BatchJobRecord(
        job_id=job_id,
        job_type="batch",
        status="queued",
        total_items=len(pending_payloads),
        pending_payloads=pending_payloads,
    )
    db.add(job)
    db.commit()

    if body.run_inline:
        job = process_batch_job(db, container.pipeline, container.storage, job_id)
    else:
        from tasks.generation_tasks import run_batch_generation_task

        run_batch_generation_task.delay(job_id)

    return JobStatusResponse(
        job_id=job.job_id,
        job_type=job.job_type,
        status=job.status,
        total_items=job.total_items,
        completed_items=job.completed_items,
        failed_items=job.failed_items,
        paused_until=job.paused_until,
        generation_ids=job.generation_ids or [],
        error_message=job.error_message,
    )


@router.post("/generate/variations", response_model=list[GenerationResponse])
def generate_variations(
    body: VariationsRequest,
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> list[GenerationResponse]:
    """Generate multiple style variations for a single product image."""
    img_bytes = _decode_base64_image(body.image_base64)
    job_id = str(uuid.uuid4())
    responses: list[GenerationResponse] = []

    try:
        for idx, style in enumerate(body.styles):
            var_seed = (body.seed + idx) if body.seed is not None else None
            rec = run_single_generation(
                db,
                container.pipeline,
                container.storage,
                job_id=job_id,
                product_id=body.product_id,
                image_bytes=img_bytes,
                category=body.category,
                product_name=body.product_name,
                style=style,
                width=body.width,
                height=body.height,
                seed=var_seed,
            )
            responses.append(record_to_response(rec))
    except QuotaExhaustedError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"quota exhausted, resets at {exc.resets_at}",
        ) from exc

    return responses


@router.get("/generation-status/{job_id}", response_model=JobStatusResponse)
def get_generation_status(job_id: str, db: Session = Depends(get_db)) -> JobStatusResponse:
    """Return status and progress for an async or batch generation job."""
    job = db.get(BatchJobRecord, job_id)
    if job is not None:
        return JobStatusResponse(
            job_id=job.job_id,
            job_type=job.job_type,
            status=job.status,
            total_items=job.total_items,
            completed_items=job.completed_items,
            failed_items=job.failed_items,
            paused_until=job.paused_until,
            generation_ids=job.generation_ids or [],
            error_message=job.error_message,
        )

    records = db.scalars(
        select(GenerationRecord).where(GenerationRecord.job_id == job_id)
    ).all()
    if not records:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    return JobStatusResponse(
        job_id=job_id,
        job_type="single",
        status="completed",
        total_items=len(records),
        completed_items=len(records),
        failed_items=0,
        generation_ids=[r.id for r in records],
    )


@router.get("/generation-history/{product_id}", response_model=list[GenerationResponse])
def get_generation_history(
    product_id: str,
    db: Session = Depends(get_db),
) -> list[GenerationResponse]:
    """List generation records and verification reports for a product."""
    records = db.scalars(
        select(GenerationRecord)
        .where(GenerationRecord.product_id == product_id)
        .order_by(GenerationRecord.created_at.desc())
    ).all()
    return [record_to_response(r) for r in records]


@router.delete("/generation/{generation_id}", status_code=status.HTTP_200_OK)
def delete_generation(
    generation_id: str,
    db: Session = Depends(get_db),
    container: AppContainer = Depends(get_container),
) -> dict[str, str]:
    """Delete a generation record and its stored image variants."""
    record = db.get(GenerationRecord, generation_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Generation {generation_id} not found")

    for url in (
        record.original_url,
        record.thumbnail_url,
        record.standard_url,
        record.high_res_url,
        record.comparison_url,
    ):
        if url:
            container.storage.delete_key(url)

    db.delete(record)
    db.commit()
    return {"deleted": generation_id}

