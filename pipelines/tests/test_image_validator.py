# tests/test_image_validator.py
"""
Tests for the image quality guardrail module.

Covers:
  • validate_product_image() – direct function calls
  • FastAPI /validate endpoint – via Starlette TestClient
  • < 50 ms timing SLA
"""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from pipelines.image_validator import app, validate_product_image

client = TestClient(app)

MAX_LATENCY_MS = 50  # SLA from the issue spec


# ---------------------------------------------------------------------------
# Helpers to build synthetic test images
# ---------------------------------------------------------------------------
def _encode_jpg(image: np.ndarray) -> bytes:
    """Encode an OpenCV ndarray to JPEG bytes."""
    return cv2.imencode(".jpg", image)[1].tobytes()


def make_good_image() -> np.ndarray:
    """Mid-grey image with sharp edges – passes all three quality gates."""
    image = np.full((800, 800, 3), 180, dtype=np.uint8)
    cv2.rectangle(image, (200, 200), (600, 600), (20, 20, 20), 8)
    cv2.putText(
        image, "PRODUCT", (250, 420),
        cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 5,
    )
    return image


def make_blurry_image() -> np.ndarray:
    return cv2.GaussianBlur(make_good_image(), (51, 51), 0)


def make_dark_image() -> np.ndarray:
    """Sharp-but-dark image – passes blur gate (sharpness ~912), fails low_light gate (brightness ~33)."""
    image = np.full((800, 800, 3), 20, dtype=np.uint8)
    # High-contrast bright edges on a dark background give plenty of Laplacian variance.
    cv2.rectangle(image, (50, 50), (750, 750), (200, 200, 200), 12)
    cv2.putText(image, "DARK", (220, 420), cv2.FONT_HERSHEY_SIMPLEX, 4, (200, 200, 200), 10)
    return image


def make_glared_image() -> np.ndarray:
    image = make_good_image()
    image[100:500, 100:500] = 255   # large blown-out region
    return image


# ===========================================================================
# Tests – validate_product_image() (direct function)
# ===========================================================================
class TestValidateProductImageFunction:

    def test_good_image_is_valid(self):
        result = validate_product_image(_encode_jpg(make_good_image()))
        assert result["is_valid"] is True

    def test_blurry_image_is_rejected(self):
        result = validate_product_image(_encode_jpg(make_blurry_image()))
        assert result["is_valid"] is False
        assert result["reason"] == "blur_detected"
        assert "sharpness_score" in result
        assert "steady your camera" in result["user_message"]

    def test_dark_image_is_rejected(self):
        result = validate_product_image(_encode_jpg(make_dark_image()))
        assert result["is_valid"] is False
        assert result["reason"] == "low_light_detected"
        assert "mean_brightness" in result
        assert "better lighting" in result["user_message"]

    def test_glared_image_is_rejected(self):
        result = validate_product_image(_encode_jpg(make_glared_image()))
        assert result["is_valid"] is False
        assert result["reason"] == "glare_detected"
        assert "glare_ratio" in result
        assert "direct light" in result["user_message"]

    def test_accepts_pil_image(self):
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(
            cv2.cvtColor(make_good_image(), cv2.COLOR_BGR2RGB)
        )
        result = validate_product_image(pil_img)
        assert result["is_valid"] is True

    def test_invalid_bytes_returns_invalid_image(self):
        result = validate_product_image(b"not-an-image")
        assert result["is_valid"] is False
        assert result["reason"] == "invalid_image"


# ===========================================================================
# Tests – FastAPI /validate endpoint
# ===========================================================================
class TestValidateEndpoint:

    def _post(self, image: np.ndarray, content_type: str = "image/jpeg"):
        return client.post(
            "/validate",
            files={"file": ("photo.jpg", _encode_jpg(image), content_type)},
        )

    def test_good_image_returns_200_valid(self):
        resp = self._post(make_good_image())
        assert resp.status_code == 200
        assert resp.json()["is_valid"] is True

    def test_blurry_image_returns_200_invalid(self):
        resp = self._post(make_blurry_image())
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_valid"] is False
        assert body["reason"] == "blur_detected"
        assert body["user_message"]

    def test_dark_image_returns_200_invalid(self):
        resp = self._post(make_dark_image())
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_valid"] is False
        assert body["reason"] == "low_light_detected"

    def test_glared_image_returns_200_invalid(self):
        resp = self._post(make_glared_image())
        assert resp.status_code == 200
        body = resp.json()
        assert body["is_valid"] is False
        assert body["reason"] == "glare_detected"

    def test_non_image_file_returns_400(self):
        resp = client.post(
            "/validate",
            files={"file": ("data.txt", b"hello", "text/plain")},
        )
        assert resp.status_code == 400

    def test_empty_file_returns_400(self):
        resp = client.post(
            "/validate",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert resp.status_code == 400

    def test_health_endpoint(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "healthy"


# ===========================================================================
# Performance – SLA < 50 ms
# ===========================================================================
class TestPerformanceSLA:

    @pytest.mark.parametrize(
        "label, image_fn",
        [
            ("good", make_good_image),
            ("blurry", make_blurry_image),
            ("dark", make_dark_image),
            ("glared", make_glared_image),
        ],
    )
    def test_latency_under_50ms(self, label, image_fn):
        image_bytes = _encode_jpg(image_fn())
        start = time.perf_counter()
        validate_product_image(image_bytes)
        elapsed_ms = (time.perf_counter() - start) * 1000
        assert elapsed_ms < MAX_LATENCY_MS, (
            f"[{label}] validation took {elapsed_ms:.1f} ms – exceeds {MAX_LATENCY_MS} ms SLA"
        )