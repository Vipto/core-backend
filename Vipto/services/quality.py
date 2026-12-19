"""Local computer-vision quality assessment (no paid AI scorer)."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim


@dataclass(slots=True)
class QualityReport:
    """Deterministic CV quality metrics for an enhanced product image."""

    overall_score: float
    sharpness_score: float
    exposure_score: float
    halo_artifact_score: float
    product_ssim: float | None = None
    laplacian_variance: float = 0.0
    mean_luminance: float = 0.0
    clipped_fraction: float = 0.0
    issues: list[str] = field(default_factory=list)


def assess_quality(
    enhanced_bytes: bytes,
    *,
    mode: str = "edit",
    cutout_reference_bytes: bytes | None = None,
    product_bbox: tuple[int, int, int, int] | None = None,
) -> QualityReport:
    """Score sharpness, exposure, edge-halo artifacts, and (for COMPOSITE) product SSIM."""
    with Image.open(io.BytesIO(enhanced_bytes)) as im:
        rgb = np.array(im.convert("RGB"))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    issues: list[str] = []

    # 1. Sharpness via Laplacian variance
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Map lap_var smoothly to 0..100 (typical crisp studio shot ~120..800+)
    sharpness_score = float(np.clip((lap_var / 250.0) * 100.0, 10.0, 100.0))
    if lap_var < 45.0:
        issues.append(f"low sharpness (laplacian_var={lap_var:.1f})")

    # 2. Exposure (mean luminance + clipped highlights/crushed shadows)
    mean_lum = float(np.mean(gray))
    clipped_high = float(np.mean(gray >= 252))
    crushed_low = float(np.mean(gray <= 4))
    clipped_fraction = clipped_high + crushed_low

    # Ideal studio mean luminance sits around 110..190
    lum_penalty = max(0.0, abs(mean_lum - 145.0) - 40.0) * 0.8
    clip_penalty = clipped_fraction * 120.0
    exposure_score = float(np.clip(100.0 - lum_penalty - clip_penalty, 0.0, 100.0))
    if clipped_fraction > 0.20:
        issues.append(f"exposure clipping detected ({clipped_fraction:.1%})")

    # 3. Edge-halo / ringing check: compare secondary outer-ring oscillation against primary edge energy
    edges = cv2.Canny(gray, 80, 180)
    inner_edge = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    outer_dilated = cv2.dilate(edges, np.ones((9, 9), np.uint8), iterations=1)
    outer_ring = cv2.subtract(outer_dilated, inner_edge)
    lap_abs = np.abs(cv2.Laplacian(gray, cv2.CV_32F))

    if np.count_nonzero(edges) > 0 and np.count_nonzero(outer_ring) > 0:
        edge_energy = float(np.mean(lap_abs[edges > 0])) + 1e-5
        outer_energy = float(np.mean(lap_abs[outer_ring > 0]))
        halo_ratio = outer_energy / edge_energy
    else:
        halo_ratio = 0.0

    # Clean studio/cutout edges have outer/edge ratio < 0.25; halos/ringing > 0.35
    halo_penalty = max(0.0, (halo_ratio - 0.28) * 220.0)
    halo_artifact_score = float(np.clip(100.0 - halo_penalty, 0.0, 100.0))
    if halo_ratio > 0.38:
        issues.append(f"edge halo ringing detected (ratio={halo_ratio:.2f})")

    # 4. COMPOSITE pixel-preservation check via SSIM on the product region
    product_ssim: float | None = None
    if mode == "composite" and cutout_reference_bytes and product_bbox:
        x, y, pw, ph = product_bbox
        h, w = rgb.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + pw), min(h, y + ph)
        if x2 > x1 + 8 and y2 > y1 + 8:
            comp_crop = rgb[y1:y2, x1:x2]
            with Image.open(io.BytesIO(cutout_reference_bytes)) as ref_im:
                ref_rgb = np.array(
                    ref_im.convert("RGB").resize(
                        (comp_crop.shape[1], comp_crop.shape[0]),
                        Image.Resampling.LANCZOS,
                    )
                )
            score_val = float(ssim(ref_rgb, comp_crop, channel_axis=2, data_range=255))
            product_ssim = round(score_val, 4)
            if product_ssim < 0.70:
                issues.append(f"composite product SSIM below expected ({product_ssim:.3f})")

    weights = [0.40 * sharpness_score, 0.35 * exposure_score, 0.25 * halo_artifact_score]
    overall = sum(weights)
    if product_ssim is not None:
        overall = 0.75 * overall + 0.25 * (product_ssim * 100.0)

    return QualityReport(
        overall_score=round(float(np.clip(overall, 0.0, 100.0)), 2),
        sharpness_score=round(sharpness_score, 2),
        exposure_score=round(exposure_score, 2),
        halo_artifact_score=round(halo_artifact_score, 2),
        product_ssim=product_ssim,
        laplacian_variance=round(lap_var, 2),
        mean_luminance=round(mean_lum, 2),
        clipped_fraction=round(clipped_fraction, 4),
        issues=issues,
    )
