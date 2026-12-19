"""Abstract provider interface and shared types for AI image generation/editing."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderError(Exception):
    """Base error raised by an image provider."""


class ProviderAuthError(ProviderError):
    """Raised when provider credentials are missing or rejected (401/403)."""


class ProviderTransientError(ProviderError):
    """Raised when a transient error (5xx, timeout, rate limit) persists after retries."""


class QuotaExhaustedError(ProviderError):
    """Raised when daily neuron/credit quota is exhausted."""

    def __init__(self, resets_at: str, message: str | None = None) -> None:
        self.resets_at = resets_at
        super().__init__(message or f"quota exhausted, resets at {resets_at}")


@dataclass(slots=True)
class QuotaInfo:
    """Snapshot of provider quota usage for the current UTC day."""

    provider: str
    daily_limit: float
    used_today: float
    remaining: float
    resets_at: str


@dataclass(slots=True)
class GenerationResult:
    """Result returned by an ImageProvider operation."""

    image_bytes: bytes
    model: str
    neurons_used: float
    seed: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ImageProvider(ABC):
    """Minimal provider interface so additional backends can be plugged in later."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable provider identifier."""

    @abstractmethod
    def generate_scene(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
    ) -> GenerationResult:
        """Generate an empty background scene without any product."""

    @abstractmethod
    def edit_image(
        self,
        image_bytes: bytes,
        prompt: str,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
    ) -> GenerationResult:
        """Edit an existing product image while preserving product identity."""

    @abstractmethod
    def quota_info(self) -> QuotaInfo:
        """Return current daily quota status for this provider."""

    @abstractmethod
    def estimate_neurons(
        self,
        operation: str,
        model: str | None = None,
        width: int = 1024,
        height: int = 1024,
        input_width: int | None = None,
        input_height: int | None = None,
    ) -> float:
        """Estimate neuron/credit cost before making an API call."""

