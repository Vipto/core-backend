import io
import json
import logging
import base64
import binascii
import re
import sys
import os
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field, ValidationError
from PIL import Image, ImageOps
import ollama

# ---------------------------------------------------------------------------
# Make the repo root importable so `pipelines` package resolves correctly
# when this file is run from product-processing-system-integration/
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipelines.image_validator import validate_product_image  # noqa: E402

# ------------------------------------------------------------------------------
# Configuration & Logging Setup
# ------------------------------------------------------------------------------
OLLAMA_MODEL = "gemma3:4b"
MAX_IMAGE_EDGE = 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vipto-vision-service")

app = FastAPI(
    title="Vipto Product Vision API",
    version="1.0.0",
    description="Local microservice for extracting catalog metadata and Danbooru-style background prompts."
)

# ------------------------------------------------------------------------------
# Response Schemas & Prompts
# ------------------------------------------------------------------------------
class ProductVisionResponse(BaseModel):
    name: str = Field(..., description="Full product title including brand name and model/flavor")
    category: str = Field(..., description="E-commerce category classification")
    color: str = Field(..., description="Actual physical product color")
    tags: List[str] = Field(..., description="Search keywords for catalog")
    description: str = Field(..., description="Clean 1-2 sentence marketing description")
    booru_tags: List[str] = Field(..., description="Visual style keywords describing the product")
    background_prompt: str = Field(
        ...,
        description="Comma-separated Danbooru-style visual tags describing ONLY the empty staging environment"
    )

SYSTEM_PROMPT = """Analyze this product photograph in detail.
Extract complete e-commerce product catalog metadata.

Guidelines:
- Read any visible text, brand names, or model names on the product/packaging.
- Determine the actual physical color of the product (e.g. Pink, White, Black, Navy).
- Provide clean e-commerce search tags.
- Provide 'booru_tags' (list of visual style keywords for the main product).
- Provide 'background_prompt' as a single string of comma-separated Danbooru-style visual tags.

CRITICAL INSTRUCTION FOR 'background_prompt':
- Write ONLY comma-separated visual tags describing the empty staging environment, surface, backdrop, and lighting setup.
- Example format: "empty background, product display, marble podium, studio lighting, soft contact shadow, clean surface, depth of field, photorealistic, 8k"
- ABSOLUTE RULE: Never mention, name, or describe the product itself inside 'background_prompt'. Describe strictly the backdrop and environment.

Respond ONLY with a valid JSON object matching this schema:
{
  "name": "Full product title including brand name and model/flavor",
  "category": "E-commerce category (e.g. Beverages, Footwear, Apparel, Electronics)",
  "color": "Actual physical product color",
  "tags": ["search", "keywords", "for", "catalog"],
  "description": "Clean 1-2 sentence marketing description for customers",
  "booru_tags": ["visual", "style", "keywords"],
  "background_prompt": "comma-separated Danbooru tags describing ONLY the background, surface, and lighting"
}"""

# ------------------------------------------------------------------------------
# Preprocessing Helper
# ------------------------------------------------------------------------------
def preprocess_image_bytes(raw_bytes: bytes, max_edge: int = MAX_IMAGE_EDGE) -> bytes:
    """Resizes high-res images down to max_edge while preserving aspect ratio."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")

            if max(img.size) > max_edge:
                img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)

            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=90)
            return buffer.getvalue()
    except Exception as e:
        logger.error(f"Image preprocessing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image format or corrupted file payload."
        )

# ------------------------------------------------------------------------------
# Service Endpoints
# ------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root():
    return RedirectResponse(url="/docs")

@app.get("/health", status_code=status.HTTP_200_OK)
async def health_check():
    """Verify service status and local Ollama daemon reachability."""
    try:
        client = ollama.AsyncClient()
        models_response = await client.list()
        models_list = [m.model for m in models_response.models]
        return {
            "status": "healthy",
            "ollama_connected": True,
            "models_available": models_list
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "status": "unhealthy",
                "ollama_connected": False,
                "diagnostic": f"Cannot reach Ollama on localhost:11434. Ensure Ollama is running (`ollama serve`). Error: {str(e)}"
            }
        )

@app.post("/api/v1/analyze-product", response_model=ProductVisionResponse)
async def analyze_product(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    model_name: str = Form(OLLAMA_MODEL)
):
    """
    Accepts multipart file upload or raw base64 string.
    Processes image via Pillow and runs vision extraction via local Ollama.
    """
    if not file and not image_base64:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing payload: provide either an image file or an image_base64 string."
        )

    # Read payload
    if file:
        raw_bytes = await file.read()
    else:
        if not image_base64:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Either a file or image_base64 is required.",
            )

        try:
            raw_bytes = base64.b64decode(image_base64, validate=True)
        except (ValueError, binascii.Error):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid base64 encoding string.",
            )
    # # Read payload
    # if file:
    #     raw_bytes = await file.read()
    # else:
    #     try:
    #         raw_bytes = base64.b64decode(image_base64)
    #     except Exception:
    #         raise HTTPException(
    #             status_code=status.HTTP_400_BAD_REQUEST,
    #             detail="Invalid base64 encoding string."
    #         )

    # ------------------------------------------------------------------
    # Pre-inference quality guardrail  (CPU-only, < 50 ms)
    # Rejects blurry / dark / glared photos before touching the GPU.
    # ------------------------------------------------------------------
    quality_check = validate_product_image(raw_bytes)
    if not quality_check["is_valid"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": quality_check["reason"],
                "user_message": quality_check["user_message"],
                **{k: v for k, v in quality_check.items()
                   if k not in ("is_valid", "reason", "user_message")},
            },
        )

    # Resize image to save VRAM and reduce latency
    optimized_bytes = preprocess_image_bytes(raw_bytes, max_edge=MAX_IMAGE_EDGE)

    # Async vision inference call
    try:
        client = ollama.AsyncClient()
        response = await client.chat(
            model=model_name,
            messages=[
                {
                    "role": "user",
                    "content": SYSTEM_PROMPT,
                    "images": [optimized_bytes],
                }
            ],
            format="json",
            options={"temperature": 0}
        )

        content = (response.message.content or "").strip()

        # Clean markdown code blocks if Ollama wraps the JSON
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\n?", "", content)
            content = re.sub(r"\n?```$", "", content)

        parsed_json = json.loads(content)
        return ProductVisionResponse(**parsed_json)

    except json.JSONDecodeError as err:
        logger.error(f"JSON decode failed: {err}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model response was not valid JSON: {str(err)}"
        )
    except ValidationError as val_err:
        logger.error(f"Pydantic Validation Error: {val_err}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model response failed schema validation: {val_err.errors()}"
        )
    except Exception as e:
        logger.error(f"Ollama execution error: {type(e).__name__}: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vision inference failed [{type(e).__name__}]: {str(e)}"
        )