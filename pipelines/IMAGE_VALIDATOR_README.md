# Image Quality Guardrails — `pipelines/image_validator.py`

> **GitHub Issue #4** — Pre-inference photo quality validation (blur, glare, low-light)

---

## Architecture Flow

```mermaid
flowchart TD
    A([Seller uploads photo]) --> B[POST /api/v1/analyze-product]
    B --> C{validate_product_image\npipelines/image_validator.py\nCPU-only · < 50 ms}

    C -->|blur_detected| D[HTTP 400 — blur]
    C -->|low_light_detected| E[HTTP 400 — dark]
    C -->|glare_detected| F[HTTP 400 — glare]
    C -->|is_valid = true| G[preprocess_image_bytes\nResize to 1024px]

    G --> H[ollama.AsyncClient.chat\ngemma3:4b vision LLM\nGPU]
    H --> I[ProductVisionResponse JSON]
    I --> J([200 OK — catalog metadata])

    D --> K([400 Bad Request — seller guidance])
    E --> K
    F --> K
```

---

## Quality Gates

| # | Gate | Method | Threshold | Reason |
|---|------|---------|-----------|--------|
| 1 | **Motion / Focus Blur** | Laplacian variance | `< 60.0` | `blur_detected` |
| 2 | **Low Light** | Mean grayscale luminance | `< 45.0` | `low_light_detected` |
| 3 | **Flash Glare** | Fraction of pixels >= 250 | `> 1%` | `glare_detected` |

---

## Response Schema

Valid:
```json
{ "is_valid": true }
```

Invalid (blur example):
```json
{
  "is_valid": false,
  "reason": "blur_detected",
  "user_message": "Photo is blurry. Please steady your camera and retake.",
  "sharpness_score": 12.47
}
```

---

## Integration with api_service.py

validate_product_image() is called synchronously before Ollama inference:

```python
quality_check = validate_product_image(raw_bytes)
if not quality_check["is_valid"]:
    raise HTTPException(status_code=400, detail={
        "error": quality_check["reason"],
        "user_message": quality_check["user_message"],
    })
# Only reaches here if photo is clean
optimized_bytes = preprocess_image_bytes(raw_bytes)
```

---

## Standalone Deployment

```bash
uvicorn pipelines.image_validator:app --host 0.0.0.0 --port 8001 --reload
```

Endpoints: GET /health | POST /validate
Swagger UI: http://localhost:8001/docs

---

## Test Results

```
17 passed in 0.61s
TestValidateProductImageFunction  - 6 tests (function interface)
TestValidateEndpoint              - 7 tests (HTTP endpoint)
TestPerformanceSLA                - 4 tests (< 50ms SLA, all image types)
```

All 17 tests pass. All image types validate in < 50ms. 

---

## File Map

```
core-backend/
├── conftest.py
├── requirements.txt
├── IMAGE_VALIDATOR_README.md
├── pipelines/
│   ├── __init__.py
│   ├── image_validator.py       <- FastAPI app + validate_product_image()
│   └── tests/
│       └── test_image_validator.py  <- 17 tests
└── product-processing-system-integration/
    └── api_service.py           <- imports validator, gates Ollama with 400
```
