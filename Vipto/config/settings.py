"""Application configuration loaded strictly from environment variables."""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for the Vipto product image enhancement module."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Cloudflare Workers AI
    cloudflare_account_id: str = Field(default="", alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: str = Field(default="", alias="CLOUDFLARE_API_TOKEN")
    cf_edit_model: str = Field(
        default="@cf/black-forest-labs/flux-2-klein-4b",
        alias="CF_EDIT_MODEL",
    )
    cf_edit_model_hq: str = Field(
        default="@cf/black-forest-labs/flux-2-klein-9b",
        alias="CF_EDIT_MODEL_HQ",
    )
    cf_scene_model: str = Field(
        default="@cf/black-forest-labs/flux-1-schnell",
        alias="CF_SCENE_MODEL",
    )
    cf_scene_model_alt: str = Field(
        default="@cf/bytedance/stable-diffusion-xl-lightning",
        alias="CF_SCENE_MODEL_ALT",
    )
    cf_daily_neuron_quota: float = Field(default=10000.0, alias="CF_DAILY_NEURON_QUOTA")
    cf_quota_reserve_buffer: float = Field(default=50.0, alias="CF_QUOTA_RESERVE_BUFFER")
    cf_request_timeout_seconds: float = Field(default=60.0, alias="CF_REQUEST_TIMEOUT_SECONDS")
    cf_max_retries: int = Field(default=3, alias="CF_MAX_RETRIES")

    # Infrastructure
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    celery_broker_url: str = Field(
        default="redis://localhost:6379/1",
        alias="CELERY_BROKER_URL",
    )
    celery_result_backend: str = Field(
        default="redis://localhost:6379/2",
        alias="CELERY_RESULT_BACKEND",
    )
    database_url: str = Field(
        default="sqlite:///./vipto_dev.db",
        alias="DATABASE_URL",
    )

    # Storage
    storage_backend: str = Field(default="local", alias="STORAGE_BACKEND")
    local_storage_dir: str = Field(default="./storage", alias="LOCAL_STORAGE_DIR")
    cloudinary_url: str = Field(default="", alias="CLOUDINARY_URL")
    s3_bucket: str = Field(default="", alias="S3_BUCKET")
    s3_region: str = Field(default="ap-south-1", alias="S3_REGION")

    # Text-Fidelity & Visual Gate Thresholds
    ocr_backend: str = Field(default="tesseract", alias="OCR_BACKEND")
    gate_min_line_match_ratio: float = Field(default=0.80, alias="GATE_MIN_LINE_MATCH_RATIO")
    gate_min_fuzzy_score: int = Field(default=72, alias="GATE_MIN_FUZZY_SCORE")
    gate_max_missing_line_ratio: float = Field(default=0.25, alias="GATE_MAX_MISSING_LINE_RATIO")
    gate_allow_new_numbers: bool = Field(default=False, alias="GATE_ALLOW_NEW_NUMBERS")
    gate_max_aspect_drift: float = Field(default=0.15, alias="GATE_MAX_ASPECT_DRIFT")
    gate_max_color_hist_distance: float = Field(default=0.35, alias="GATE_MAX_COLOR_HIST_DISTANCE")
    gate_max_edit_retries: int = Field(default=1, alias="GATE_MAX_EDIT_RETRIES")

    # Composite, Classification & Caching
    rembg_model: str = Field(default="isnet-general-use", alias="REMBG_MODEL")
    category_profiles_path: str = Field(
        default="config/category_profiles.yaml",
        alias="CATEGORY_PROFILES_PATH",
    )
    enable_clip_fallback: bool = Field(default=False, alias="ENABLE_CLIP_FALLBACK")
    cache_ttl_seconds: int = Field(default=86400, alias="CACHE_TTL_SECONDS")
    scene_cache_ttl_seconds: int = Field(default=604800, alias="SCENE_CACHE_TTL_SECONDS")

    # App
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()

