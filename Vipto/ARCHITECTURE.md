# Architecture & Design Rationale

This document explains **why** each component in the Vipto image enhancement module was designed the way it is, in plain language.

---

## 1. Provider Interface (`providers/base.py`, `providers/cloudflare.py`)

**Why an abstraction?**
Image generation APIs change quickly (we already migrated from FAL.ai to Cloudflare Workers AI). Keeping a minimal 4-method `ImageProvider` interface (`generate_scene`, `edit_image`, `name`, `quota_info`) isolates the rest of the pipeline from vendor-specific HTTP payloads, authentication headers, and response schemas. Adding another provider later (e.g., Together, Replicate, or self-hosted ComfyUI) requires implementing one class with zero changes to the pipeline, gate, or API routes.

**Cloudflare Workers AI Implementation Details (Verified Against Docs):**
- **Edit model (`@cf/black-forest-labs/flux-2-klein-4b`, optional `flux-2-klein-9b`)**:
  - Uses `multipart/form-data` (not JSON) with `prompt`, `width`, `height`, optional `seed`, and `input_image_0`.
  - **Constraint:** Reference input images (`input_image_0`) must be **smaller than 512x512**. Our provider automatically scales down the API payload image to `<= 511px` while keeping the full 1024px preprocessed image locally for OCR verification and composite fallback.
  - **Cost:** ~110 neurons per 1024x1024 edit on `flux-2-klein-4b` (5.37/input 512-tile + 26.05/output 512-tile), versus ~1,545 neurons on `flux-2-klein-9b` (megapixel pricing).
- **Scene model (`@cf/black-forest-labs/flux-1-schnell`, optional `sdxl-lightning`)**:
  - Uses JSON with `prompt` and `steps` (<= 8; does not accept `width`, `height`, or `negative_prompt` on Workers AI, so we resize the returned output cleanly if non-1024 dimensions are requested).
  - **Cost:** ~172.8 neurons for 1024x1024 at 4 steps (4.80/tile + 9.60/step/tile).
- **Resilience:** Auth failures (`401`/`403`) fail fast without retrying; `429`, `5xx`, and network timeouts retry with exponential backoff + jitter.

---

## 2. Quota Tracking & Two-Level Caching (`services/quota_tracker.py`, `services/cache.py`)

**Why track neurons in Redis?**
Cloudflare's free tier gives **10,000 neurons/day** resetting at **00:00 UTC**. Without local accounting, a busy seller batch would burn through the budget mid-job and fail unpredictably.
- `QuotaTracker` estimates cost *before* every API call and stores daily spend under `vipto:quota:neurons:YYYY-MM-DD`.
- **Single requests** fail cleanly with HTTP `429`: `"quota exhausted, resets at <UTC timestamp>"`.
- **Batch jobs** persist their remaining `pending_payloads` in PostgreSQL, mark status `paused_quota`, and schedule Celery `self.retry(countdown=seconds_until_reset + 5)` so work resumes automatically after 00:00 UTC instead of failing.

**Why two separate Redis caches?**
1. **Full result cache** keyed on `(category, style, mode, prompt_hash, size, seed, input_image_hash)`: Repeated requests or retries cost **0 neurons**.
2. **Empty scene background cache** keyed on `(category, style, prompt_hash, size, seed)`: When the pipeline falls back to Composite Mode, one generated empty kitchen counter or marble plinth can be reused across dozens of SKUs in the same category for **0 extra neurons**.

---

## 3. Why Edit Models Corrupt Label Text

Flow/diffusion image-editing models (`flux-2-klein-4b`) encode the entire image—including packaging typography—into compressed spatial latents and denoise the output image back into pixels. Even when prompted *"do not change any text"*, the decoder has no hard pixel-lock on small regions:
- Thin fine print (ingredients, nutrition tables, expiry dates) gets treated as high-frequency texture and turned into gibberish (`"Ingr3dients"`).
- Common short words get duplicated (`"with with"`).
- Numbers like net weight (`70g` -> `75g`) or MRP (`14` -> `19`) silently drift.

For regulated FMCG, food, baby care, and OTC health listings, **a single altered number or ingredient is a compliance failure**.

---

## 4. How the OCR Gate & Composite Fallback Protect Compliance

1. **Pre-processing (`services/preprocessing.py`)**: Fixes EXIF phone rotation and upscales low-res photos to ~1024px with Lanczos + mild unsharp masking so OCR can read small label lines.
2. **Mode EDIT first**: Runs `flux-2-klein-4b` with a strict preservation prompt.
3. **Text-Fidelity & Visual Gate (`services/ocr_gate.py`)**:
   - Extracts lines from both original and edited images using local Tesseract OCR (on upscaled RGB so yellow/coloured packs on light backgrounds retain contrast, with LAB CLAHE fallback for dim photos).
   - Fails if:
     - Line-by-line fuzzy match ratio falls below threshold (`0.80`) or too many lines go missing.
     - Any consecutive word is duplicated (`"with with"`) or whole lines duplicate.
     - Any new or altered number appears (`70` -> `75`).
     - GrabCut foreground silhouette aspect ratio or inner-pack HSV colour histogram drifts past thresholds.
   - If attempt 1 fails, retries **once** with a different seed.
4. **Mode COMPOSITE fallback (`services/composite.py`)**:
   - If both edit attempts fail the gate, generates (or pulls from cache) an **empty** scene with zero product in the prompt.
   - Cuts out the real product (`rembg isnet-general-use`, with OpenCV GrabCut fallback), matches ambient surface warmth gently in LAB space, adds a two-layer contact shadow + ambient occlusion strip, and pastes the real product pixels onto the scene.
   - Quality scoring verifies pixel preservation via **SSIM** on the product bounding box.

### The Core Trade-off: Verified Edit vs. Composite

| Dimension | Mode EDIT (Gate-Verified) | Mode COMPOSITE (Fallback) |
|---|---|---|
| **Visual Realism** | Glossier, seamless global relighting, natural reflections | Studio-clean, relies on synthetic contact shadow & subtle LAB colour match |
| **Label Pixel Guarantee** | High (verified by OCR + visual drift gate) | **Exact** (real original product pixels preserved, verified by SSIM) |
| **Neuron Cost** | ~110 neurons (1 attempt) or ~220 (with 1 retry) | ~173 neurons once per scene, then **0 neurons** on scene cache hits |

---

## 5. Category Profiles & Zero-Cost Quality Scoring

- **Category Profiles (`config/category_profiles.yaml`)**: 12 essential retail categories plus `neutral_studio` fallback. `otc_health` explicitly forbids medical claims or depicted effects in `negative_prompts`, and `strict_text: true` enforces label verification on all packaged goods.
- **Category Classifier (`services/category_classifier.py`)**: Checks seller metadata (exact match -> keyword match) before falling back to local zero-shot CLIP, and finally `neutral_studio`.
- **Quality Scoring (`services/quality.py`)**: Uses purely local CV—Laplacian variance (sharpness), luminance/clipping (exposure), outer-band vs edge Laplacian ratio (cutout/diffusion halos), and SSIM (composite pixel preservation)—with zero paid external scorer APIs.

