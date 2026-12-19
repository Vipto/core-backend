"""SQLAlchemy models and session management for generation history and verification reports."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from config.settings import get_settings


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class."""


class GenerationRecord(Base):
    """Stores each generated product image, URLs, verification report, and quality score."""

    __tablename__ = "generations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    job_id: Mapped[str] = mapped_column(String(64), index=True)
    product_id: Mapped[str] = mapped_column(String(128), index=True)
    category: Mapped[str] = mapped_column(String(64), default="neutral_studio")
    category_source: Mapped[str] = mapped_column(String(32), default="fallback")
    style: Mapped[str] = mapped_column(String(32), default="professional")
    mode_used: Mapped[str] = mapped_column(String(16), default="edit")
    status: Mapped[str] = mapped_column(String(32), default="completed", index=True)
    ai_enhanced: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    original_url: Mapped[str] = mapped_column(Text, default="")
    thumbnail_url: Mapped[str] = mapped_column(Text, default="")
    standard_url: Mapped[str] = mapped_column(Text, default="")
    high_res_url: Mapped[str] = mapped_column(Text, default="")
    comparison_url: Mapped[str] = mapped_column(Text, default="")

    provider: Mapped[str] = mapped_column(String(32), default="cloudflare")
    model: Mapped[str] = mapped_column(String(128), default="")
    seed: Mapped[int | None] = mapped_column(Integer, nullable=True)
    neurons_used: Mapped[float] = mapped_column(Float, default=0.0)
    cache_hit: Mapped[bool] = mapped_column(Boolean, default=False)

    gate_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    gate_reasons: Mapped[list[str]] = mapped_column(JSON, default=list)
    verification_report: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    quality_score: Mapped[float] = mapped_column(Float, default=0.0)
    quality_report: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
    )


class BatchJobRecord(Base):
    """Tracks async single/batch/variation jobs including quota pause-and-resume state."""

    __tablename__ = "batch_jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    job_type: Mapped[str] = mapped_column(String(32), default="single")
    status: Mapped[str] = mapped_column(String(32), default="queued", index=True)
    total_items: Mapped[int] = mapped_column(Integer, default=1)
    completed_items: Mapped[int] = mapped_column(Integer, default=0)
    failed_items: Mapped[int] = mapped_column(Integer, default=0)
    paused_until: Mapped[str | None] = mapped_column(String(64), nullable=True)
    generation_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    pending_payloads: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
    )


def create_db_engine(database_url: str | None = None):
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(url, connect_args=connect_args, pool_pre_ping=True)


_engine = None
_SessionLocal = None


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    global _engine, _SessionLocal
    if database_url is not None:
        eng = create_db_engine(database_url)
        Base.metadata.create_all(bind=eng)
        return sessionmaker(autocommit=False, autoflush=False, bind=eng)
    if _engine is None:
        _engine = create_db_engine()
        Base.metadata.create_all(bind=_engine)
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_engine)
    return _SessionLocal


def init_db(database_url: str | None = None) -> None:
    eng = create_db_engine(database_url)
    Base.metadata.create_all(bind=eng)


def get_db() -> Generator[Session, None, None]:
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    finally:
        db.close()

