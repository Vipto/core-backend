# Vipto — AI Product Image Enhancement Module

FastAPI + Celery backend module that turns messy seller phone photos of everyday essential goods (packaged food, staples, beverages, dairy, personal care, cosmetics, household cleaning, baby care, stationery, OTC health, small electronics, apparel) into compliant studio/lifestyle ad shots using **Cloudflare Workers AI** (free tier: 10,000 neurons/day, no card required).

## Key Guarantees & Targets

- **Zero label corruption**: Every AI-edited image passes through a local **OCR Text-Fidelity & Visual Gate** (line-by-line fuzzy match, duplicate-word detection, number diffing, silhouette aspect-ratio and colour-histogram checks). If two edit attempts fail, the pipeline automatically falls back to **Composite Mode**, preserving the original product cutout pixels.
- **Stay within the 10,000 neurons/day free tier**: Redis tracks UTC-day neuron usage (`resets 00:00 UTC`), single requests return HTTP 429 (`"quota exhausted, resets at <time>"`) when nearly spent, and batch jobs pause and auto-resume after reset.
- **Aggressive two-level caching**: Caches full generation results (0 neurons on repeat requests) and caches empty scene backgrounds separately so one scene can be reused across many products in a category.
- **Honesty & Compliance**: No watermarks are ever added, `original_url` is always stored alongside enhanced URLs, `ai_enhanced=true` is recorded in PostgreSQL, and other brands' names are never injected into prompts or props.

---

## Project Structure

```
├── api/
│   ├── main.py                  # FastAPI app entrypoint & /health
│   └── routes/generation.py     # Generation, status, history, delete & quota endpoints
├── config/
│   ├── settings.py              # Env-only pydantic-settings configuration
│   └── category_profiles.yaml   # 12 product categories + neutral_studio fallback
├── models/
│   ├── database.py              # SQLAlchemy GenerationRecord & BatchJobRecord
│   └── schemas.py               # Pydantic request/response schemas
├── providers/
│   ├── base.py                  # Minimal ImageProvider interface & typed errors
│   └── cloudflare.py            # Cloudflare Workers AI REST client (Klein 4B/9B, Schnell, SDXL)
├── services/
│   ├── cache.py                 # Redis generation + reusable scene cache
│   ├── category_classifier.py   # Metadata-first + local zero-shot CLIP fallback
│   ├── composite.py             # Cutout (rembg / GrabCut) + shadow + colour match
│   ├── generation_service.py    # Persistence & batch pause/resume logic
│   ├── ocr_gate.py              # Local OCR + duplicate/number + visual drift gate
│   ├── pipeline.py              # End-to-end orchestration
│   ├── postprocess.py           # White balance, CLAHE, unsharp, multi-res + comparison
│   ├── preprocessing.py         # EXIF rotation fix + Lanczos ~1024px upscale
│   ├── quality.py               # Laplacian sharpness, exposure, halo check, SSIM
│   ├── quota_tracker.py         # Redis UTC-day neuron tracker
│   └── storage.py               # Local / Cloudinary / S3 storage backend
├── tasks/
│   ├── celery_app.py            # Celery configuration
│   └── generation_tasks.py      # Async single & auto-resuming batch tasks
├── utils/
│   └── prompt_templates.py      # Loads category_profiles.yaml & builds EDIT/SCENE prompts
├── scripts/
│   └── benchmark.py             # Latency, neurons/image & gate pass-rate benchmark
└── tests/
    └── fixtures/                # original.jpg & enhanced_ai.jpg Maggi test fixtures
```

---

## Setup

### 1. Prerequisites
- Python **3.11+**
- **Tesseract OCR** (`brew install tesseract` on macOS, `apt-get install tesseract-ocr` on Ubuntu/Debian)
- Docker (for Redis & PostgreSQL)

### 2. Start Redis & PostgreSQL
```bash
docker compose up -d
```

### 3. Install Python Dependencies
```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
# Optional ML extras for rembg (isnet-general-use / birefnet), EasyOCR, and CLIP fallback:
# uv pip install --python .venv/bin/python -e ".[dev,ml]"
```

### 4. Configure Environment
```bash
cp .env.example .env
# Fill in CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN
```

### 5. Getting Cloudflare Workers AI Credentials (Free Tier)
1. Sign up or log in at https://dash.cloudflare.com (no credit card required for the 10,000 neurons/day free tier).
2. In the left sidebar, go to **Workers & Pages** (or **AI -> Workers AI**) and copy your **Account ID** from the URL or right-hand Account Details panel (`CLOUDFLARE_ACCOUNT_ID`).
3. Go to **My Profile -> API Tokens -> Create Token -> Custom Token**.
4. Grant permission: **Account** -> **Workers AI** -> **Read** and **Edit** (or use the **"Workers AI"** template).
5. Copy the generated Bearer token into `CLOUDFLARE_API_TOKEN`.

### 6. Run API Server & Celery Worker
```bash
# Terminal 1: FastAPI
.venv/bin/uvicorn api.main:app --reload --port 8000

# Terminal 2: Celery Worker
.venv/bin/celery -A tasks.celery_app worker --loglevel=info
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/v1/quota` | Current UTC-day neuron usage, remaining quota, and reset timestamp |
| `POST` | `/api/v1/generate/product-image` | Enhance a single product image (`multipart/form-data` or JSON `image_base64`; supports `async_mode=true`) |
| `POST` | `/api/v1/generate/batch` | Queue a batch of products (pauses & resumes automatically after `00:00 UTC` if quota runs out) |
| `POST` | `/api/v1/generate/variations` | Generate multiple style variations (`professional`, `lifestyle`, `minimal`, `artistic`, `clean`) |
| `GET` | `/api/v1/generation-status/{job_id}` | Poll async/batch job progress & `paused_until` |
| `GET` | `/api/v1/generation-history/{product_id}` | List past generations, image URLs, and verification reports for a product |
| `DELETE` | `/api/v1/generation/{generation_id}` | Delete a generation record and its stored images |

### Example Request (`POST /api/v1/generate/product-image`)
```bash
curl -X POST http://localhost:8000/api/v1/generate/product-image \
  -F "product_id=maggi-70g-001" \
  -F "category=snacks_and_instant_food" \
  -F "style=lifestyle" \
  -F "file=@tests/fixtures/original.jpg"
```

---

## Running Tests & Benchmark

```bash
# Unit & endpoint tests (all Cloudflare HTTP calls mocked, no network needed)
.venv/bin/pytest --cov --cov-report=term-missing

# Opt-in live smoke test against Cloudflare Workers AI (uses ~110 neurons)
RUN_LIVE_TESTS=1 .venv/bin/pytest -m live tests/test_maggi_fixtures.py

# Benchmark latency, neuron cost, and edit gate pass rate vs composite fallback rate
.venv/bin/python scripts/benchmark.py --iterations 10
```

