"""Celery application configured from environment variables."""

from celery import Celery

from config.settings import get_settings

settings = get_settings()

celery_app = Celery(
    "vipto_image_enhancement",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["tasks.generation_tasks"],
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
)

