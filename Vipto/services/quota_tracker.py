"""Redis-backed daily neuron quota tracker resetting at 00:00 UTC."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable

import redis

from config.settings import Settings, get_settings
from providers.base import QuotaExhaustedError, QuotaInfo


def next_utc_midnight(now: datetime | None = None) -> datetime:
    """Return the next 00:00:00 UTC datetime after `now`."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    return (current + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def next_utc_midnight_iso(now: datetime | None = None) -> str:
    """Return ISO-8601 UTC timestamp for the next 00:00 UTC quota reset."""
    return next_utc_midnight(now).strftime("%Y-%m-%dT%H:%M:%SZ")


class QuotaTracker:
    """Tracks daily neuron consumption in Redis with automatic UTC-day rollover."""

    KEY_PREFIX = "vipto:quota:neurons"

    def __init__(
        self,
        redis_client: redis.Redis | None = None,
        daily_limit: float | None = None,
        reserve_buffer: float | None = None,
        now_fn: Callable[[], datetime] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._redis = redis_client or redis.Redis.from_url(
            self._settings.redis_url,
            decode_responses=True,
        )
        self._daily_limit = (
            daily_limit if daily_limit is not None else self._settings.cf_daily_neuron_quota
        )
        self._reserve_buffer = (
            reserve_buffer
            if reserve_buffer is not None
            else self._settings.cf_quota_reserve_buffer
        )
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))

    def _today_key(self, now: datetime | None = None) -> str:
        current = now or self._now_fn()
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        else:
            current = current.astimezone(timezone.utc)
        return f"{self.KEY_PREFIX}:{current.strftime('%Y-%m-%d')}"

    def get_used(self) -> float:
        """Return total neurons used on the current UTC date."""
        raw = self._redis.get(self._today_key())
        if raw is None:
            return 0.0
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    def get_remaining(self) -> float:
        """Return remaining neurons available before hitting the daily limit."""
        return max(0.0, round(self._daily_limit - self.get_used(), 2))

    def seconds_until_reset(self) -> int:
        """Return seconds remaining until the next 00:00 UTC reset."""
        now = self._now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        reset_at = next_utc_midnight(now)
        return max(1, int((reset_at - now).total_seconds()))

    def check_available(self, estimated_neurons: float) -> None:
        """Raise QuotaExhaustedError if spending `estimated_neurons` exceeds safe budget."""
        now = self._now_fn()
        used = self.get_used()
        usable_limit = max(0.0, self._daily_limit - self._reserve_buffer)
        if used + estimated_neurons > usable_limit:
            resets_at = next_utc_midnight_iso(now)
            raise QuotaExhaustedError(resets_at=resets_at)

    def record_usage(self, neurons: float) -> float:
        """Atomically increment today's neuron counter and ensure TTL past reset."""
        now = self._now_fn()
        key = self._today_key(now)
        new_total = float(self._redis.incrbyfloat(key, float(neurons)))
        # Keep key for 36 hours so it cleanly survives until well past UTC midnight
        if self._redis.ttl(key) in (-1, -2):
            self._redis.expire(key, 36 * 3600)
        return round(new_total, 2)

    def get_quota_info(self, provider: str = "cloudflare") -> QuotaInfo:
        """Return structured quota status for API responses."""
        now = self._now_fn()
        used = round(self.get_used(), 2)
        remaining = max(0.0, round(self._daily_limit - used, 2))
        return QuotaInfo(
            provider=provider,
            daily_limit=self._daily_limit,
            used_today=used,
            remaining=remaining,
            resets_at=next_utc_midnight_iso(now),
        )

