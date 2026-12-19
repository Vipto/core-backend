"""End-to-end product image enhancement pipeline.

Pipeline steps:
1. Pre-process: EXIF orientation fix, upscale low-res inputs to ~1024px long side.
2. Category resolution: seller metadata first, CLIP fallback, else neutral_studio.
3. Cache lookup: hit returns immediately with 0 neurons spent.
4. Mode EDIT (default): FLUX.2 Klein with strict text-preserving prompt; verify via
   TextFidelityGate; retry once with a new seed if gate fails.
5. Mode COMPOSITE (fallback): generate (or reuse cached) EMPTY scene via FLUX.1 Schnell,
   remove background on real product, add contact shadow + lighting match + composite.
6. Post-process: white balance, CLAHE, unsharp, multi-resolution exports + comparison.
7. Quality assessment: Laplacian sharpness, exposure, halo check, SSIM (composite).
"""

from __future__ import annotations

import base64
import logging
import random
from dataclasses import dataclass, field
from typing import Any

from config.settings import Settings, get_settings
from providers.base import ImageProvider, ProviderAuthError, ProviderError, QuotaExhaustedError
from services.cache import GenerationCache
from services.category_classifier import CategoryClassifier
from services.composite import CutoutExtractor, composite_product_on_scene
from services.ocr_gate import GateReport, TextFidelityGate
from services.postprocess import MultiResOutputs, enhance_final_image, export_multi_resolutions
from services.preprocessing import preprocess_image
from services.quality import QualityReport, assess_quality
from utils.prompt_templates import build_edit_prompt, build_scene_prompt

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PipelineOutput:
    """Complete result of enhancing a single product image."""

    mode_used: str  # "edit" | "composite"
    category: str
    category_source: str
    style: str
    provider: str
    model: str
    seed: int
    neurons_used: float
    cache_hit: bool
    scene_cache_hit: bool
    gate_passed: bool
    gate_reasons: list[str]
    gate_report: dict[str, Any]
    quality_report: dict[str, Any]
    quality_score: float
    prompt_used: str
    outputs: MultiResOutputs
    preprocessed_original_bytes: bytes
    attempts: int = 1
    ai_enhanced: bool = True
    warnings: list[str] = field(default_factory=list)


class EnhancementPipeline:
    """Orchestrates preprocessing, edit+gate, composite fallback, postprocess, and scoring."""

    def __init__(
        self,
        provider: ImageProvider,
        *,
        gate: TextFidelityGate | None = None,
        cache: GenerationCache | None = None,
        classifier: CategoryClassifier | None = None,
        cutout_extractor: CutoutExtractor | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._provider = provider
        self._gate = gate or TextFidelityGate(settings=self._settings)
        self._cache = cache
        self._classifier = classifier or CategoryClassifier(settings=self._settings)
        self._cutout_extractor = cutout_extractor

    def run(
        self,
        image_bytes: bytes,
        *,
        category: str | None = None,
        product_name: str | None = None,
        metadata_text: str | None = None,
        style: str = "professional",
        width: int = 1024,
        height: int = 1024,
        seed: int | None = None,
        force_mode: str | None = None,
    ) -> PipelineOutput:
        """Execute the full enhancement pipeline for one image."""
        pre = preprocess_image(image_bytes, target_long_side=max(width, height))
        cat_pred = self._classifier.classify(
            image_bytes=pre.image_bytes,
            category=category,
            product_name=product_name,
            metadata_text=metadata_text,
        )
        edit_prompt, profile = build_edit_prompt(cat_pred.category, style=style)
        size_str = f"{width}x{height}"
        base_seed = seed if seed is not None else random.randint(1, 2_147_483_647)

        # 1. Check full result cache before spending any neurons
        cache_mode = force_mode or "auto"
        result_cache_key = None
        if self._cache is not None:
            result_cache_key = self._cache.build_result_key(
                category=profile.key,
                style=style,
                mode=cache_mode,
                prompt=edit_prompt,
                size=size_str,
                seed=seed,
                input_image_hash=pre.image_hash,
            )
            cached = self._cache.get_result(result_cache_key)
            if cached is not None:
                logger.info("Cache hit for %s (%s)", result_cache_key, cached.get("mode_used"))
                outputs = MultiResOutputs(
                    thumbnail=base64.b64decode(cached["thumbnail_b64"]),
                    standard=base64.b64decode(cached["standard_b64"]),
                    high_res=base64.b64decode(cached["high_res_b64"]),
                    comparison=base64.b64decode(cached["comparison_b64"]),
                )
                return PipelineOutput(
                    mode_used=cached["mode_used"],
                    category=cached["category"],
                    category_source=cached["category_source"],
                    style=style,
                    provider=cached["provider"],
                    model=cached["model"],
                    seed=cached["seed"],
                    neurons_used=0.0,
                    cache_hit=True,
                    scene_cache_hit=False,
                    gate_passed=cached["gate_passed"],
                    gate_reasons=cached["gate_reasons"],
                    gate_report=cached["gate_report"],
                    quality_report=cached["quality_report"],
                    quality_score=cached["quality_score"],
                    prompt_used=cached["prompt_used"],
                    outputs=outputs,
                    preprocessed_original_bytes=pre.image_bytes,
                    attempts=cached.get("attempts", 1),
                    ai_enhanced=True,
                )

        total_neurons = 0.0
        attempts = 0
        last_gate: GateReport | None = None
        chosen_bytes: bytes | None = None
        chosen_model: str = ""
        chosen_seed: int = base_seed
        mode_used = "edit"
        scene_cache_hit = False
        cutout_ref_bytes: bytes | None = None
        product_bbox: tuple[int, int, int, int] | None = None
        prompt_used = edit_prompt

        # 2. Mode EDIT (default first attempt, retry once with different seed if gate fails)
        if force_mode != "composite":
            max_edit_attempts = 1 + max(0, self._settings.gate_max_edit_retries)
            for idx in range(max_edit_attempts):
                attempts += 1
                attempt_seed = base_seed if idx == 0 else base_seed + 1009 * idx
                try:
                    edit_res = self._provider.edit_image(
                        pre.image_bytes,
                        edit_prompt,
                        seed=attempt_seed,
                        width=width,
                        height=height,
                    )
                except (ProviderAuthError, QuotaExhaustedError):
                    raise
                except ProviderError as exc:
                    logger.warning(
                        "Edit provider call failed (attempt %d/%d, seed=%d): %s",
                        attempts,
                        max_edit_attempts,
                        attempt_seed,
                        exc,
                    )
                    last_gate = GateReport(
                        passed=False,
                        reasons=[f"edit_provider_error: {exc}"],
                    )
                    continue

                total_neurons += edit_res.neurons_used
                chosen_model = edit_res.model
                chosen_seed = attempt_seed

                gate_report = self._gate.evaluate(
                    pre.image_bytes,
                    edit_res.image_bytes,
                    strict_text=profile.strict_text,
                )
                last_gate = gate_report

                if gate_report.passed:
                    chosen_bytes = edit_res.image_bytes
                    mode_used = "edit"
                    break

                logger.warning(
                    "Text-fidelity gate FAILED (attempt %d/%d, seed=%d): %s",
                    attempts,
                    max_edit_attempts,
                    attempt_seed,
                    gate_report.reasons,
                )

        # 3. Mode COMPOSITE fallback if edit gate failed twice (or force_mode=="composite")
        if chosen_bytes is None:
            mode_used = "composite"
            scene_prompt, scene_neg, _ = build_scene_prompt(cat_pred.category, style=style)
            prompt_used = scene_prompt

            scene_bytes: bytes | None = None
            scene_cache_key = None
            if self._cache is not None:
                scene_cache_key = self._cache.build_scene_key(
                    category=profile.key,
                    style=style,
                    prompt=scene_prompt,
                    size=size_str,
                    seed=seed,
                )
                scene_bytes = self._cache.get_scene(scene_cache_key)
                if scene_bytes is not None:
                    scene_cache_hit = True

            if scene_bytes is None:
                scene_res = self._provider.generate_scene(
                    prompt=scene_prompt,
                    negative_prompt=scene_neg,
                    width=width,
                    height=height,
                    seed=base_seed,
                )
                scene_bytes = scene_res.image_bytes
                total_neurons += scene_res.neurons_used
                chosen_model = scene_res.model
                chosen_seed = base_seed
                if self._cache is not None and scene_cache_key is not None:
                    self._cache.set_scene(scene_cache_key, scene_bytes)
            else:
                chosen_model = getattr(self._provider, "scene_model", "cached_scene")
                chosen_seed = base_seed

            comp = composite_product_on_scene(
                pre.image_bytes,
                scene_bytes,
                extractor=self._cutout_extractor,
                product_type=profile.product_type,
            )
            chosen_bytes = comp.image_bytes
            cutout_ref_bytes = comp.cutout_reference_bytes
            product_bbox = comp.product_bbox

        # 4. Post-processing & multi-res exports
        polished = enhance_final_image(chosen_bytes)
        outputs = export_multi_resolutions(pre.image_bytes, polished)

        # 5. Quality assessment
        q_report: QualityReport = assess_quality(
            outputs.standard,
            mode=mode_used,
            cutout_reference_bytes=cutout_ref_bytes,
            product_bbox=product_bbox,
        )

        gate_passed = last_gate.passed if (mode_used == "edit" and last_gate) else False
        gate_reasons = (
            list(last_gate.reasons)
            if last_gate is not None
            else ["forced composite fallback"]
        )
        gate_dict = {
            "passed": gate_passed,
            "reasons": gate_reasons,
            "line_match_ratio": last_gate.line_match_ratio if last_gate else None,
            "missing_lines": last_gate.missing_lines if last_gate else [],
            "new_numbers": last_gate.new_numbers if last_gate else [],
            "duplicated_phrases": last_gate.duplicated_phrases if last_gate else [],
            "aspect_ratio_drift": last_gate.aspect_ratio_drift if last_gate else None,
            "color_hist_distance": last_gate.color_hist_distance if last_gate else None,
            "fallback_preserves_original_pixels": mode_used == "composite",
        }
        quality_dict = {
            "overall_score": q_report.overall_score,
            "sharpness_score": q_report.sharpness_score,
            "exposure_score": q_report.exposure_score,
            "halo_artifact_score": q_report.halo_artifact_score,
            "product_ssim": q_report.product_ssim,
            "laplacian_variance": q_report.laplacian_variance,
            "mean_luminance": q_report.mean_luminance,
            "clipped_fraction": q_report.clipped_fraction,
            "issues": q_report.issues,
        }

        if self._cache is not None and result_cache_key is not None:
            self._cache.set_result(
                result_cache_key,
                {
                    "mode_used": mode_used,
                    "category": profile.key,
                    "category_source": cat_pred.source,
                    "provider": self._provider.name,
                    "model": chosen_model,
                    "seed": chosen_seed,
                    "gate_passed": gate_passed,
                    "gate_reasons": gate_reasons,
                    "gate_report": gate_dict,
                    "quality_report": quality_dict,
                    "quality_score": q_report.overall_score,
                    "prompt_used": prompt_used,
                    "attempts": attempts,
                    "thumbnail_b64": base64.b64encode(outputs.thumbnail).decode("ascii"),
                    "standard_b64": base64.b64encode(outputs.standard).decode("ascii"),
                    "high_res_b64": base64.b64encode(outputs.high_res).decode("ascii"),
                    "comparison_b64": base64.b64encode(outputs.comparison).decode("ascii"),
                },
            )

        return PipelineOutput(
            mode_used=mode_used,
            category=profile.key,
            category_source=cat_pred.source,
            style=style,
            provider=self._provider.name,
            model=chosen_model,
            seed=chosen_seed,
            neurons_used=round(total_neurons, 2),
            cache_hit=False,
            scene_cache_hit=scene_cache_hit,
            gate_passed=gate_passed,
            gate_reasons=gate_reasons,
            gate_report=gate_dict,
            quality_report=quality_dict,
            quality_score=q_report.overall_score,
            prompt_used=prompt_used,
            outputs=outputs,
            preprocessed_original_bytes=pre.image_bytes,
            attempts=attempts,
            ai_enhanced=True,
        )

