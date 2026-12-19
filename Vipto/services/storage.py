"""Object storage abstraction supporting Local disk, Cloudinary, and AWS S3."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Protocol

from config.settings import Settings, get_settings


class StorageBackend(Protocol):
    """Protocol for uploading and deleting product image variants."""

    def save_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        """Persist bytes under `key` and return a public/accessible URL."""

    def delete_key(self, key_or_url: str) -> None:
        """Delete an object by key or URL."""


class LocalStorageBackend:
    """Local filesystem storage for development and testing."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self._base_dir = Path(base_dir or get_settings().local_storage_dir).resolve()
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        target = (self._base_dir / key.lstrip("/")).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return f"/storage/{key.lstrip('/')}"

    def delete_key(self, key_or_url: str) -> None:
        rel = key_or_url.removeprefix("/storage/").lstrip("/")
        target = (self._base_dir / rel).resolve()
        if target.exists() and target.is_file():
            target.unlink()


class CloudinaryStorageBackend:
    """Cloudinary storage using CLOUDINARY_URL."""

    def __init__(self, cloudinary_url: str | None = None) -> None:
        url = cloudinary_url or get_settings().cloudinary_url
        if url:
            os.environ.setdefault("CLOUDINARY_URL", url)
        import cloudinary
        import cloudinary.uploader

        self._cloudinary = cloudinary
        self._uploader = cloudinary.uploader

    def save_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        public_id = key.rsplit(".", 1)[0].lstrip("/")
        res = self._uploader.upload(
            io.BytesIO(data),
            public_id=public_id,
            overwrite=True,
            resource_type="image",
        )
        return str(res["secure_url"])

    def delete_key(self, key_or_url: str) -> None:
        public_id = key_or_url.rsplit(".", 1)[0].lstrip("/")
        self._uploader.destroy(public_id, resource_type="image")


class S3StorageBackend:
    """Amazon S3 storage using boto3."""

    def __init__(
        self,
        bucket: str | None = None,
        region: str | None = None,
    ) -> None:
        cfg = get_settings()
        self._bucket = bucket or cfg.s3_bucket
        self._region = region or cfg.s3_region
        import boto3

        self._client = boto3.client("s3", region_name=self._region)

    def save_bytes(self, key: str, data: bytes, content_type: str = "image/png") -> str:
        clean_key = key.lstrip("/")
        self._client.put_object(
            Bucket=self._bucket,
            Key=clean_key,
            Body=data,
            ContentType=content_type,
        )
        return f"https://{self._bucket}.s3.{self._region}.amazonaws.com/{clean_key}"

    def delete_key(self, key_or_url: str) -> None:
        clean_key = key_or_url.split(".amazonaws.com/")[-1].lstrip("/")
        self._client.delete_object(Bucket=self._bucket, Key=clean_key)


def build_storage_backend(settings: Settings | None = None) -> StorageBackend:
    """Instantiate configured storage backend (local | cloudinary | s3)."""
    cfg = settings or get_settings()
    backend = cfg.storage_backend.lower()
    if backend == "cloudinary" and cfg.cloudinary_url:
        return CloudinaryStorageBackend(cfg.cloudinary_url)
    if backend == "s3" and cfg.s3_bucket:
        return S3StorageBackend(cfg.s3_bucket, cfg.s3_region)
    return LocalStorageBackend(cfg.local_storage_dir)

