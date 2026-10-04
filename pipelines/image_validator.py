# pipelines/image_validator.py
"""
Photo-quality guardrail module.

Exposes:
  • FastAPI ``app``  – standalone deployment via
      ``uvicorn pipelines.image_validator:app --port 8001``
  • ``validate_product_image(image_input)`` – importable sync function for
      inline use inside other FastAPI services (e.g. api_service.py).

Quality gates (CPU-only, target < 50 ms):
  1. Motion / Focus Blur  – Laplacian variance
  2. Low Light            – mean grayscale luminance
  3. Flash Glare          – blown-out highlight pixel ratio
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from PIL import Image
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vipto-image-validator")

# ---------------------------------------------------------------------------
# Tunable thresholds  (tune against your real seller-photo test set)
# ---------------------------------------------------------------------------
BLUR_THRESHOLD: float = 60.0        # Laplacian variance  – below  → blurry
LOW_LIGHT_THRESHOLD: float = 45.0   # Mean grey value     – below  → too dark
GLARE_PIXEL_THRESHOLD: int = 250    # Grey ceiling for "blown-out" pixel
GLARE_RATIO_THRESHOLD: float = 0.01 # Fraction of blown-out pixels → glare

# ---------------------------------------------------------------------------
# Type alias
# ---------------------------------------------------------------------------
ImageInput = Union[str, Path, bytes, Image.Image]

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Vipto Image Quality Validator",
    version="1.0.0",
    description=(
        "Pre-inference photo-quality guardrail service. "
        "Checks for blur, low light, and glare in < 50 ms before "
        "invoking the vision LLM pipeline."
    ),
)


# ---------------------------------------------------------------------------
# Pydantic response schema
# ---------------------------------------------------------------------------
class ValidationResult(BaseModel):
    """Structured response returned by every validation attempt."""
    is_valid: bool
    reason: str | None = None
    user_message: str | None = None
    # Diagnostic metrics – only present when is_valid=False
    sharpness_score: float | None = None
    mean_brightness: float | None = None
    glare_ratio: float | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _load_image(image_input: ImageInput) -> np.ndarray:
    """Convert any supported input type into an OpenCV BGR ndarray."""
    if isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image_input, (bytes, bytearray)):
        pil_image = Image.open(BytesIO(image_input)).convert("RGB")
        rgb = np.asarray(pil_image)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image_input, (str, Path)):
        image = cv2.imread(str(image_input))
        if image is None:
            raise ValueError(f"Unable to read image: {image_input}")
        return image

    raise TypeError("image_input must be a file path, bytes, or PIL.Image.Image")


def _fail(reason: str, message: str, **metrics) -> dict:
    """Build a failed-validation payload."""
    return {
        "is_valid": False,
        "reason": reason,
        "user_message": message,
        **metrics,
    }


# ---------------------------------------------------------------------------
# Core validation logic  (sync, CPU-only, < 50 ms)
# ---------------------------------------------------------------------------
def validate_product_image(image_input: ImageInput) -> dict:
    """
    Validate a product image before expensive vision-LLM inference.

    Parameters
    ----------
    image_input : str | Path | bytes | PIL.Image.Image

    Returns
    -------
    dict
        ``{"is_valid": True}``
        or
        ``{"is_valid": False, "reason": "...", "user_message": "...", ...metrics}``
    """
    try:
        image = _load_image(image_input)
    except Exception as exc:
        logger.warning("Image load failed: %s", exc)
        return _fail(
            "invalid_image",
            "The photo could not be processed. Please retake the photo.",
        )

    if image.size == 0:
        return _fail(
            "invalid_image",
            "The photo could not be processed. Please retake the photo.",
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # --- 1. Focus / motion blur ------------------------------------------
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    logger.debug("Sharpness score: %.2f  (threshold: %.2f)", sharpness, BLUR_THRESHOLD)

    if sharpness < BLUR_THRESHOLD:
        return _fail(
            "blur_detected",
            "Photo is blurry. Please steady your camera and retake.",
            sharpness_score=round(sharpness, 2),
        )

    # --- 2. Low light / underexposure ------------------------------------
    mean_brightness = float(np.mean(gray))
    logger.debug("Mean brightness: %.2f  (threshold: %.2f)", mean_brightness, LOW_LIGHT_THRESHOLD)

    if mean_brightness < LOW_LIGHT_THRESHOLD:
        return _fail(
            "low_light_detected",
            "Photo is too dark. Please take the photo in better lighting.",
            mean_brightness=round(mean_brightness, 2),
        )

    # --- 3. Flash glare / overexposure -----------------------------------
    blown_out = gray >= GLARE_PIXEL_THRESHOLD
    glare_ratio = float(np.mean(blown_out))
    logger.debug("Glare ratio: %.4f  (threshold: %.4f)", glare_ratio, GLARE_RATIO_THRESHOLD)

    if glare_ratio > GLARE_RATIO_THRESHOLD:
        return _fail(
            "glare_detected",
            "Photo has too much glare or bright reflection. "
            "Move away from direct light and retake the photo.",
            glare_ratio=round(glare_ratio, 4),
        )

    return {"is_valid": True}


# ---------------------------------------------------------------------------
# FastAPI endpoints
# ---------------------------------------------------------------------------
@app.get("/health", status_code=status.HTTP_200_OK, summary="Liveness check")
async def health_check():
    """Returns service liveness. No external dependencies required."""
    return {"status": "healthy", "service": "image-validator"}


@app.post(
    "/validate",
    response_model=ValidationResult,
    status_code=status.HTTP_200_OK,
    summary="Validate a product photo for quality",
    responses={
        200: {"description": "Validation completed (inspect `is_valid` field)"},
        400: {"description": "No file provided or file is not an image"},
    },
)
async def validate_endpoint(
    file: UploadFile = File(..., description="Product photo (JPEG / PNG / WebP)"),
) -> ValidationResult:
    """
    Run the three-gate quality check on an uploaded image and return a
    structured ``ValidationResult``.

    * **200 is_valid=true**  – photo passes all quality gates.
    * **200 is_valid=false** – photo fails a gate; ``reason`` and
      ``user_message`` describe what the seller should fix.

    > **Integration note:** ``api_service.py`` calls ``validate_product_image()``
    > *directly* (imported sync function) and raises **HTTP 400** on failure,
    > short-circuiting before Ollama inference. This endpoint exists for
    > standalone testing and as a future microservice boundary.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be an image (JPEG, PNG, or WebP).",
        )

    raw_bytes: bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    result = validate_product_image(raw_bytes)
    return ValidationResult(**result)


# ---------------------------------------------------------------------------
# Entry point for `python pipelines/image_validator.py`
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("pipelines.image_validator:app", host="0.0.0.0", port=8001, reload=True)