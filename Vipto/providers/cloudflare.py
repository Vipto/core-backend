"""Cloudflare Workers AI REST provider implementation.

Confirmed API contract from Cloudflare Workers AI docs:
- Endpoint: https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}
- FLUX.2 Klein (@cf/black-forest-labs/flux-2-klein-4b, flux-2-klein-9b):
  * Requires multipart/form-data with prompt, width (256..1920), height (256..1920),
    optional seed, and optional input_image_0..input_image_3.
  * Reference input images MUST be smaller than 512x512 pixels.
  * Fixed 4-step distilled inference (no steps parameter).
  * Returns JSON {"result": {"image": "<base64>"}, "success": true}.
  * Pricing:
    - flux-2-klein-4b: 5.37 neurons/input 512x512 tile + 26.05 neurons/output 512x512 tile
      (~109.6 neurons for 1024x1024 edit with 1 input tile).
    - flux-2-klein-9b: 1363.64 neurons first output MP + 181.82/subsequent MP + 181.82/input MP.
- FLUX.1 Schnell (@cf/black-forest-labs/flux-1-schnell):
  * Accepts JSON {"prompt": str (<=2048 chars), "steps": int (<=8), optional "seed": int}.
  * Does NOT support width, height, or negative_prompt.
  * Returns JSON {"result": {"image": "<base64 JPEG>"}, "success": true}.
  * Pricing: 4.80 neurons/512x512 tile + 9.60 neurons/step per tile
    (~172.8 neurons for 1024x1024 at 4 steps).
- SDXL Lightning (@cf/bytedance/stable-diffusion-xl-lightning):
  * Accepts JSON {"prompt", "negative_prompt", "width", "height", "num_steps", "seed"}.
  * Returns raw binary PNG bytes (or JSON fallback).
"""

from __future__ import annotations

import base64
import io
import logging
import math
import random
import time
from typing import TYPE_CHECKING, Any

import httpx
from PIL import Image

from config.settings import Settings, get_settings
from providers.base import (
    GenerationResult,
    ImageProvider,
    ProviderAuthError,
    ProviderError,
    ProviderTransientError,
    QuotaInfo,
)

if TYPE_CHECKING:
    from services.quota_tracker import QuotaTracker

logger = logging.getLogger(__name__)

CLOUDFLARE_API_BASE = "https://api.cloudflare.com/client/v4"
KLEIN_MAX_INPUT_DIM = 511  # Docs state input images must be smaller than 512x512


class CloudflareWorkersAIProvider(ImageProvider):
    """Cloudflare Workers AI REST client implementing ImageProvider."""

    def __init__(
        self,
        account_id: str | None = None,
        api_token: str | None = None,
        edit_model: str | None = None,
        scene_model: str | None = None,
        quota_tracker: QuotaTracker | None = None,
        http_client: httpx.Client | None = None,
        settings: Settings | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._account_id = (
            account_id if account_id is not None else self._settings.cloudflare_account_id
        )
        self._api_token = (
            api_token if api_token is not None else self._settings.cloudflare_api_token
        )
        self._edit_model = edit_model or self._settings.cf_edit_model
        self._scene_model = scene_model or self._settings.cf_scene_model
        self._quota_tracker = quota_tracker
        self._client = http_client
        self._sleep = sleep_fn

    @property
    def name(self) -> str:
        return "cloudflare"

    @property
    def edit_model(self) -> str:
        return self._edit_model

    @property
    def scene_model(self) -> str:
        return self._scene_model

    def _validate_credentials(self) -> None:
        if not self._account_id or not self._api_token:
            raise ProviderAuthError(
                "Missing CLOUDFLARE_ACCOUNT_ID or CLOUDFLARE_API_TOKEN environment variables."
            )

    def _endpoint(self, model: str) -> str:
        return f"{CLOUDFLARE_API_BASE}/accounts/{self._account_id}/ai/run/{model}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_token}"}

    @staticmethod
    def _prepare_klein_input(image_bytes: bytes) -> tuple[bytes, int, int]:
        """Resize reference image so both dimensions are strictly < 512px for FLUX.2 Klein."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > KLEIN_MAX_INPUT_DIM:
                scale = KLEIN_MAX_INPUT_DIM / float(max(w, h))
                new_w = max(1, int(round(w * scale)))
                new_h = max(1, int(round(h * scale)))
                rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            return buf.getvalue(), rgb.size[0], rgb.size[1]

    def estimate_neurons(
        self,
        operation: str,
        model: str | None = None,
        width: int = 1024,
        height: int = 1024,
        input_width: int | None = None,
        input_height: int | None = None,
        steps: int = 4,
    ) -> float:
        """Estimate neuron cost based on Cloudflare Workers AI pricing docs."""
        target_model = model or (
            self._edit_model if operation == "edit" else self._scene_model
        )
        out_tiles = math.ceil(width / 512) * math.ceil(height / 512)
        out_mp = max(1.0, (width * height) / (1024 * 1024))

        if "flux-2-klein-4b" in target_model:
            in_tiles = 0
            if operation == "edit":
                iw = input_width or KLEIN_MAX_INPUT_DIM
                ih = input_height or KLEIN_MAX_INPUT_DIM
                in_tiles = math.ceil(iw / 512) * math.ceil(ih / 512)
            return round(in_tiles * 5.37 + out_tiles * 26.05, 2)

        if "flux-2-klein-9b" in target_model:
            cost = 1363.64 + max(0.0, out_mp - 1.0) * 181.82
            if operation == "edit":
                iw = input_width or KLEIN_MAX_INPUT_DIM
                ih = input_height or KLEIN_MAX_INPUT_DIM
                in_mp = max(0.25, (iw * ih) / (1024 * 1024))
                cost += in_mp * 181.82
            return round(cost, 2)

        if "flux-1-schnell" in target_model:
            # 4.80 per 512x512 tile + 9.60 per step per tile
            return round(out_tiles * 4.80 + (out_tiles * steps) * 9.60, 2)

        if "stable-diffusion-xl-lightning" in target_model:
            return round(out_tiles * 27.5, 2)

        return round(out_tiles * 30.0, 2)

    def _request_with_retry(
        self,
        url: str,
        *,
        json_payload: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Execute POST with exponential backoff on 429, 5xx, and timeouts."""
        self._validate_credentials()
        max_retries = max(0, self._settings.cf_max_retries)
        timeout = self._settings.cf_request_timeout_seconds

        own_client = self._client is None
        client = self._client or httpx.Client(timeout=timeout)
        last_exc: Exception | None = None

        try:
            for attempt in range(max_retries + 1):
                try:
                    response = client.post(
                        url,
                        headers=self._headers(),
                        json=json_payload,
                        data=data,
                        files=files,
                    )
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc = exc
                    if attempt >= max_retries:
                        raise ProviderTransientError(
                            f"Cloudflare request failed after {attempt + 1} attempts: {exc}"
                        ) from exc
                    delay = (2**attempt) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "Cloudflare transport error (attempt %d/%d): %s; retrying in %.2fs",
                        attempt + 1,
                        max_retries + 1,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue

                if response.status_code in (401, 403):
                    raise ProviderAuthError(
                        f"Cloudflare authentication failed (HTTP {response.status_code}): "
                        f"{response.text[:300]}"
                    )

                if response.status_code == 429 or response.status_code >= 500:
                    if attempt >= max_retries:
                        raise ProviderTransientError(
                            f"Cloudflare transient HTTP {response.status_code} after "
                            f"{attempt + 1} attempts: {response.text[:300]}"
                        )
                    delay = (2**attempt) + random.uniform(0.0, 0.25)
                    logger.warning(
                        "Cloudflare HTTP %d (attempt %d/%d); retrying in %.2fs",
                        response.status_code,
                        attempt + 1,
                        max_retries + 1,
                        delay,
                    )
                    self._sleep(delay)
                    continue

                if response.status_code >= 400:
                    raise ProviderError(
                        f"Cloudflare API error HTTP {response.status_code}: {response.text[:400]}"
                    )

                return response

            raise ProviderTransientError(f"Cloudflare request failed: {last_exc}")
        finally:
            if own_client:
                client.close()

    @staticmethod
    def _extract_image_bytes(response: httpx.Response) -> bytes:
        """Decode either raw binary image stream or JSON base64 response."""
        content_type = response.headers.get("content-type", "").lower()
        if content_type.startswith("image/") or "octet-stream" in content_type:
            if not response.content:
                raise ProviderError("Cloudflare returned an empty binary image response.")
            return response.content

        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError(
                f"Unexpected non-JSON Cloudflare response ({content_type}): {response.text[:200]}"
            ) from exc

        if payload.get("success") is False:
            errors = payload.get("errors") or payload
            raise ProviderError(f"Cloudflare returned error payload: {errors}")

        image_b64: str | None = None
        if isinstance(payload.get("result"), dict):
            image_b64 = payload["result"].get("image")
        if not image_b64:
            image_b64 = payload.get("image")

        if not image_b64 or not isinstance(image_b64, str):
            raise ProviderError(f"Cloudflare response missing base64 image field: {payload}")

        if image_b64.startswith("data:") and "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]

        try:
            return base64.b64decode(image_b64)
        except Exception as exc:
            raise ProviderError(f"Failed to decode Cloudflare base64 image: {exc}") from exc

    def edit_image(
        self,
        image_bytes: bytes,
        prompt: str,
        seed: int | None = None,
        width: int = 1024,
        height: int = 1024,
        model: str | None = None,
    ) -> GenerationResult:
        """Run image-to-image editing via FLUX.2 Klein multipart REST endpoint."""
        target_model = model or self._edit_model
        clamped_w = max(256, min(1920, width))
        clamped_h = max(256, min(1920, height))

        klein_bytes, in_w, in_h = self._prepare_klein_input(image_bytes)
        estimated = self.estimate_neurons(
            operation="edit",
            model=target_model,
            width=clamped_w,
            height=clamped_h,
            input_width=in_w,
            input_height=in_h,
        )

        if self._quota_tracker is not None:
            self._quota_tracker.check_available(estimated)

        form_data: dict[str, Any] = {
            "prompt": prompt,
            "width": str(clamped_w),
            "height": str(clamped_h),
        }
        if seed is not None:
            form_data["seed"] = str(seed)

        files = {
            "input_image_0": ("input.png", klein_bytes, "image/png"),
        }

        response = self._request_with_retry(
            self._endpoint(target_model),
            data=form_data,
            files=files,
        )
        out_bytes = self._extract_image_bytes(response)

        if self._quota_tracker is not None:
            self._quota_tracker.record_usage(estimated)

        return GenerationResult(
            image_bytes=out_bytes,
            model=target_model,
            neurons_used=estimated,
            seed=seed,
            metadata={"width": clamped_w, "height": clamped_h, "input_size": (in_w, in_h)},
        )

    def generate_scene(
        self,
        prompt: str,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        model: str | None = None,
        steps: int = 4,
    ) -> GenerationResult:
        """Generate an empty background scene via FLUX.1 Schnell or SDXL Lightning."""
        target_model = model or self._scene_model
        estimated = self.estimate_neurons(
            operation="scene",
            model=target_model,
            width=width,
            height=height,
            steps=steps,
        )

        if self._quota_tracker is not None:
            self._quota_tracker.check_available(estimated)

        if "flux-2-klein" in target_model:
            form_data: dict[str, Any] = {
                "prompt": prompt,
                "width": str(max(256, min(1920, width))),
                "height": str(max(256, min(1920, height))),
            }
            if seed is not None:
                form_data["seed"] = str(seed)
            response = self._request_with_retry(self._endpoint(target_model), data=form_data)
        elif "stable-diffusion-xl-lightning" in target_model:
            payload: dict[str, Any] = {
                "prompt": prompt,
                "width": max(256, min(2048, width)),
                "height": max(256, min(2048, height)),
                "num_steps": max(1, min(20, steps)),
            }
            if negative_prompt:
                payload["negative_prompt"] = negative_prompt
            if seed is not None:
                payload["seed"] = seed
            response = self._request_with_retry(self._endpoint(target_model), json_payload=payload)
        else:
            # @cf/black-forest-labs/flux-1-schnell schema allows ONLY prompt (<=2048) & steps (<=8)
            payload = {
                "prompt": prompt[:2048],
                "steps": max(1, min(8, steps)),
            }
            response = self._request_with_retry(self._endpoint(target_model), json_payload=payload)

        out_bytes = self._extract_image_bytes(response)
        out_bytes = self._ensure_dimensions(out_bytes, width, height)

        if self._quota_tracker is not None:
            self._quota_tracker.record_usage(estimated)

        return GenerationResult(
            image_bytes=out_bytes,
            model=target_model,
            neurons_used=estimated,
            seed=seed,
            metadata={"width": width, "height": height, "steps": steps},
        )

    @staticmethod
    def _ensure_dimensions(image_bytes: bytes, width: int, height: int) -> bytes:
        """Resize generated scene if model ignores width/height (e.g. flux-1-schnell)."""
        with Image.open(io.BytesIO(image_bytes)) as img:
            if img.size == (width, height):
                return image_bytes
            resized = img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="PNG")
            return buf.getvalue()

    def quota_info(self) -> QuotaInfo:
        if self._quota_tracker is None:
            daily = self._settings.cf_daily_neuron_quota
            from services.quota_tracker import next_utc_midnight_iso

            return QuotaInfo(
                provider=self.name,
                daily_limit=daily,
                used_today=0.0,
                remaining=daily,
                resets_at=next_utc_midnight_iso(),
            )
        return self._quota_tracker.get_quota_info(provider=self.name)

