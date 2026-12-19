"""Category resolution: seller metadata first, local zero-shot CLIP fallback."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Callable

from PIL import Image

from config.settings import Settings, get_settings
from utils.prompt_templates import CategoryProfile, ProfileCatalog, load_profile_catalog

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CategoryPrediction:
    """Resolved category key, profile, source, and confidence."""

    category: str
    profile: CategoryProfile
    source: str  # "metadata_exact" | "metadata_keywords" | "clip_zero_shot" | "fallback"
    confidence: float


class OpenCLIPZeroShotAdapter:
    """Lazy-loaded local OpenCLIP zero-shot classifier over category descriptions."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k") -> None:
        self._model_name = model_name
        self._pretrained = pretrained
        self._model = None
        self._preprocess = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            self._model_name,
            pretrained=self._pretrained,
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self._model_name)

    def predict(
        self,
        image_bytes: bytes,
        candidates: list[tuple[str, str]],
    ) -> tuple[str, float] | None:
        """Return (best_category_key, probability) or None if unavailable."""
        try:
            import torch

            self._ensure_loaded()
        except Exception as exc:
            logger.debug("Zero-shot CLIP unavailable: %s", exc)
            return None

        with Image.open(io.BytesIO(image_bytes)) as im:
            image_input = self._preprocess(im.convert("RGB")).unsqueeze(0)

        labels = [f"a product photo of {desc}" for _, desc in candidates]
        text_tokens = self._tokenizer(labels)

        with torch.no_grad():
            image_features = self._model.encode_image(image_input)
            text_features = self._model.encode_text(text_tokens)
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)
            probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)[0]
            best_idx = int(probs.argmax().item())
            return candidates[best_idx][0], float(probs[best_idx].item())


class CategoryClassifier:
    """Resolves product category from seller metadata first, then CLIP zero-shot."""

    def __init__(
        self,
        catalog: ProfileCatalog | None = None,
        clip_fn: Callable[[bytes, list[tuple[str, str]]], tuple[str, float] | None] | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._catalog = catalog or load_profile_catalog()
        self._clip_fn = clip_fn
        self._default_clip: OpenCLIPZeroShotAdapter | None = None

    def classify(
        self,
        *,
        image_bytes: bytes | None = None,
        category: str | None = None,
        product_name: str | None = None,
        metadata_text: str | None = None,
    ) -> CategoryPrediction:
        """Resolve category profile via metadata first, then zero-shot CLIP, then neutral_studio."""
        # 1. Exact/alias match on seller's explicit category field
        if category and category.strip():
            norm = (
                category.strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
                .replace("&", "and")
            )
            if norm in self._catalog.profiles:
                prof = self._catalog.profiles[norm]
                return CategoryPrediction(
                    category=prof.key,
                    profile=prof,
                    source="metadata_exact",
                    confidence=1.0,
                )
            for key, prof in self._catalog.profiles.items():
                if key == self._catalog.default_profile:
                    continue
                if norm == prof.display_name.lower().replace(" ", "_").replace("&", "and") or (
                    norm in key or key in norm
                ):
                    return CategoryPrediction(
                        category=prof.key,
                        profile=prof,
                        source="metadata_exact",
                        confidence=0.95,
                    )

        # 2. Keyword match across seller metadata (category + product_name + description)
        combined = " ".join(
            part for part in (category, product_name, metadata_text) if part
        ).lower()
        if combined.strip():
            best_key = None
            best_hits = 0
            for key, prof in self._catalog.profiles.items():
                if key == self._catalog.default_profile:
                    continue
                hits = sum(1 for kw in prof.keywords if kw.lower() in combined)
                if hits > best_hits:
                    best_hits = hits
                    best_key = key
            if best_key and best_hits > 0:
                prof = self._catalog.profiles[best_key]
                return CategoryPrediction(
                    category=prof.key,
                    profile=prof,
                    source="metadata_keywords",
                    confidence=min(0.95, 0.70 + 0.1 * best_hits),
                )

        # 3. Local zero-shot CLIP fallback on product image
        if image_bytes and (self._clip_fn is not None or self._settings.enable_clip_fallback):
            candidates = [
                (key, f"{prof.display_name} ({', '.join(prof.keywords[:4])})")
                for key, prof in self._catalog.profiles.items()
                if key != self._catalog.default_profile
            ]
            predictor = self._clip_fn
            if predictor is None:
                if self._default_clip is None:
                    self._default_clip = OpenCLIPZeroShotAdapter()
                predictor = self._default_clip.predict

            result = predictor(image_bytes, candidates)
            if result is not None:
                pred_key, conf = result
                if pred_key in self._catalog.profiles and conf >= 0.18:
                    prof = self._catalog.profiles[pred_key]
                    return CategoryPrediction(
                        category=prof.key,
                        profile=prof,
                        source="clip_zero_shot",
                        confidence=round(conf, 4),
                    )

        # 4. Neutral studio fallback
        fallback_prof = self._catalog.profiles[self._catalog.default_profile]
        return CategoryPrediction(
            category=fallback_prof.key,
            profile=fallback_prof,
            source="fallback",
            confidence=1.0,
        )

