"""Pydantic request and response schemas for the Vipto image enhancement API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


StyleType = Literal["professional", "lifestyle", "minimal", "artistic", "clean"]


class GenerateProductImageRequest(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)
    image_base64: str | None = Field(default=None, description="Base64-encoded product image")
    category: str | None = Field(default=None, description="Seller-provided category")
    product_name: str | None = Field(default=None, description="Seller product title")
    metadata_text: str | None = Field(default=None, description="Extra seller metadata/tags")
    style: StyleType = Field(default="professional")
    width: int = Field(default=1024, ge=256, le=1920)
    height: int = Field(default=1024, ge=256, le=1920)
    seed: int | None = Field(default=None)
    async_mode: bool = Field(default=False, description="Run via Celery worker instead of inline")


class BatchItemInput(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)
    image_base64: str
    category: str | None = None
    product_name: str | None = None
    metadata_text: str | None = None
    style: StyleType = "professional"
    seed: int | None = None


class BatchGenerateRequest(BaseModel):
    items: list[BatchItemInput] = Field(..., min_length=1, max_length=100)
    width: int = Field(default=1024, ge=256, le=1920)
    height: int = Field(default=1024, ge=256, le=1920)
    run_inline: bool = Field(
        default=False,
        description="Execute inline instead of dispatching to Celery (useful in dev/tests)",
    )


class VariationsRequest(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)
    image_base64: str
    category: str | None = None
    product_name: str | None = None
    styles: list[StyleType] = Field(
        default_factory=lambda: ["professional", "lifestyle", "minimal"],
        min_length=1,
        max_length=5,
    )
    width: int = Field(default=1024, ge=256, le=1920)
    height: int = Field(default=1024, ge=256, le=1920)
    seed: int | None = None


class GenerationImageURLs(BaseModel):
    original_url: str
    thumbnail_url: str
    standard_url: str
    high_res_url: str
    comparison_url: str


class VerificationReportSchema(BaseModel):
    mode_used: str
    gate_passed: bool
    gate_reasons: list[str]
    provider: str
    model: str
    neurons_used: float
    seed: int | None
    cache_hit: bool
    details: dict[str, Any] = Field(default_factory=dict)


class GenerationResponse(BaseModel):
    generation_id: str
    job_id: str
    product_id: str
    category: str
    category_source: str
    style: str
    status: str
    ai_enhanced: bool
    urls: GenerationImageURLs
    verification_report: VerificationReportSchema
    quality_score: float
    quality_report: dict[str, Any]
    created_at: datetime | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    job_type: str
    status: str
    total_items: int
    completed_items: int
    failed_items: int
    paused_until: str | None = None
    generation_ids: list[str] = Field(default_factory=list)
    error_message: str | None = None


class QuotaStatusResponse(BaseModel):
    provider: str
    daily_limit: float
    used_today: float
    remaining: float
    resets_at: str

