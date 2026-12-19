"""Text-fidelity and visual consistency gate for AI-edited product images.

Detects text corruption (missing/changed/duplicated lines, repeated words like
"with with", hallucinated or altered numbers such as weights/MRP/dates) as well
as product silhouette aspect-ratio drift and dominant-colour histogram drift.
"""

from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz

from config.settings import Settings, get_settings


class OCRBackend(Protocol):
    """Protocol for pluggable local OCR engines (Tesseract, EasyOCR, PaddleOCR)."""

    def extract_lines(self, image_bytes: bytes) -> list[str]:
        """Extract ordered text lines from an image."""


class TesseractOCRBackend:
    """Local Tesseract OCR backend using pytesseract with confidence-filtered line extraction."""

    def __init__(self, lang: str = "eng", min_confidence: float = 40.0) -> None:
        self._lang = lang
        self._min_confidence = min_confidence

    def _extract_confident_lines(self, image_rgb: np.ndarray, psm: int) -> list[str]:
        import pytesseract

        data = pytesseract.image_to_data(
            image_rgb,
            lang=self._lang,
            config=f"--oem 3 --psm {psm}",
            output_type=pytesseract.Output.DICT,
        )
        grouped: dict[tuple[int, int, int], list[str]] = {}
        n = len(data["text"])
        for i in range(n):
            word = (data["text"][i] or "").strip()
            if not word:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < self._min_confidence:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            grouped.setdefault(key, []).append(word)

        raw_lines = [" ".join(words) for _, words in sorted(grouped.items())]
        return _clean_ocr_lines(raw_lines)

    def extract_lines(self, image_bytes: bytes) -> list[str]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return []

        # Upscale moderately if small so fine print on packaging is readable
        h, w = bgr.shape[:2]
        if max(h, w) < 1200:
            scale = 1200.0 / float(max(h, w))
            bgr = cv2.resize(
                bgr,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_CUBIC,
            )

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Primary pass on upscaled RGB preserves colour-channel contrast (e.g. yellow pack on white)
        lines = self._extract_confident_lines(rgb, psm=6)
        if len(lines) >= 2:
            return lines

        # Fallback pass with LAB L-channel CLAHE for dimly lit or low-contrast phone photos
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_ch)
        enhanced_rgb = cv2.cvtColor(cv2.merge([l_clahe, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
        fallback_lines = self._extract_confident_lines(enhanced_rgb, psm=11)
        if len(fallback_lines) > len(lines):
            return fallback_lines

        # Also check 90-degree rotations when product photo was uploaded sideways
        if not lines:
            for rot_code in (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
                rot_lines = self._extract_confident_lines(cv2.rotate(rgb, rot_code), psm=11)
                if len(rot_lines) > len(lines):
                    lines = rot_lines
        return lines


class EasyOCRBackend:
    """Optional EasyOCR backend (lazy-loaded)."""

    def __init__(self, languages: list[str] | None = None) -> None:
        self._languages = languages or ["en"]
        self._reader = None

    def _get_reader(self):
        if self._reader is None:
            import easyocr

            self._reader = easyocr.Reader(self._languages, gpu=False)
        return self._reader

    def extract_lines(self, image_bytes: bytes) -> list[str]:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return []
        results = self._get_reader().readtext(bgr, detail=0, paragraph=False)
        return _clean_ocr_lines([str(r) for r in results])


def build_ocr_backend(name: str | None = None) -> OCRBackend:
    """Instantiate configured local OCR backend."""
    backend = (name or get_settings().ocr_backend).lower()
    if backend == "easyocr":
        return EasyOCRBackend()
    return TesseractOCRBackend()


def _clean_ocr_lines(lines: list[str]) -> list[str]:
    """Normalize OCR lines and strip isolated single-char punctuation noise."""
    cleaned: list[str] = []
    for line in lines:
        norm = re.sub(r"\s+", " ", line).strip()
        if not norm:
            continue
        # Keep any line containing at least 2 alphanumeric chars or a single digit
        alnum = re.findall(r"[A-Za-z0-9]", norm)
        if len(alnum) >= 2 or (len(alnum) == 1 and alnum[0].isdigit()):
            cleaned.append(norm)
    return cleaned


def _normalize_for_match(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


def _extract_numbers(lines: list[str]) -> Counter[str]:
    """Extract numeric tokens (weights, MRP, counts, dates) for strict comparison."""
    nums: Counter[str] = Counter()
    for line in lines:
        for match in re.findall(r"\d+(?:[.,]\d+)?", line):
            nums[match.replace(",", ".")] += 1
    return nums


def _find_consecutive_duplicate_words(lines: list[str]) -> list[str]:
    """Detect consecutive repeated words like 'with with' or 'free free'."""
    duplicates: list[str] = []
    pattern = re.compile(r"\b([A-Za-z0-9]{2,})\s+\1\b", re.IGNORECASE)
    for line in lines:
        for m in pattern.finditer(line):
            duplicates.append(m.group(0).lower())
    return duplicates


def _estimate_foreground_bbox(rgb: np.ndarray) -> tuple[int, int, int, int]:
    """Estimate foreground product bounding box using LAB colour-difference + GrabCut."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 320.0 / float(max(h, w)))
    sw = max(32, int(round(w * scale)))
    sh = max(32, int(round(h * scale)))
    small_rgb = cv2.resize(rgb, (sw, sh))
    small_bgr = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2BGR)
    small_lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    # Border median in LAB captures background colour even when luminance matches product
    border_pixels = np.concatenate(
        [small_lab[0, :, :], small_lab[-1, :, :], small_lab[:, 0, :], small_lab[:, -1, :]],
        axis=0,
    )
    bg_lab = np.median(border_pixels, axis=0)
    delta_e = np.linalg.norm(small_lab - bg_lab[None, None, :], axis=2)

    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    bw_margin = max(2, int(sw * 0.05))
    bh_margin = max(2, int(sh * 0.05))
    mask[:bh_margin, :] = cv2.GC_BGD
    mask[-bh_margin:, :] = cv2.GC_BGD
    mask[:, :bw_margin] = cv2.GC_BGD
    mask[:, -bw_margin:] = cv2.GC_BGD

    # Pixels far in LAB from border inside central 76% are strong foreground seeds
    cx1, cy1 = int(sw * 0.12), int(sh * 0.12)
    cx2, cy2 = int(sw * 0.88), int(sh * 0.88)
    center_slice = delta_e[cy1:cy2, cx1:cx2] > 18.0
    mask[cy1:cy2, cx1:cx2][center_slice] = cv2.GC_PR_FGD
    # Inner core with strong LAB contrast is definite foreground
    icx1, icy1 = int(sw * 0.30), int(sh * 0.30)
    icx2, icy2 = int(sw * 0.70), int(sh * 0.70)
    inner_slice = delta_e[icy1:icy2, icx1:icx2] > 22.0
    mask[icy1:icy2, icx1:icx2][inner_slice] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(small_bgr, mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
        fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        fg = (delta_e > 18.0).astype(np.uint8) * 255

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return (int(w * 0.15), int(h * 0.15), int(w * 0.70), int(h * 0.70))

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 0.03 * sw * sh:
        return (int(w * 0.15), int(h * 0.15), int(w * 0.70), int(h * 0.70))

    x, y, bw, bh = cv2.boundingRect(largest)
    inv = 1.0 / scale
    return (
        max(0, int(round(x * inv))),
        max(0, int(round(y * inv))),
        min(w, max(1, int(round(bw * inv)))),
        min(h, max(1, int(round(bh * inv)))),
    )


def compute_visual_drift(
    original_bytes: bytes,
    edited_bytes: bytes,
) -> tuple[float, float]:
    """Return (aspect_ratio_drift, color_hist_bhattacharyya_distance)."""
    with Image.open(io.BytesIO(original_bytes)) as im_orig:
        orig_rgb = np.array(im_orig.convert("RGB"))
    with Image.open(io.BytesIO(edited_bytes)) as im_edit:
        edit_rgb = np.array(im_edit.convert("RGB"))

    ox, oy, ow, oh = _estimate_foreground_bbox(orig_rgb)
    ex, ey, ew, eh = _estimate_foreground_bbox(edit_rgb)

    orig_ar = ow / float(max(1, oh))
    edit_ar = ew / float(max(1, eh))
    aspect_drift = abs(edit_ar - orig_ar) / max(1e-6, orig_ar)

    # Crop inner product regions (10% inset avoids background margin bleed) for colour comparison
    def _inner_crop(arr: np.ndarray, x: int, y: int, bw: int, bh: int) -> np.ndarray:
        mx = int(bw * 0.10)
        my = int(bh * 0.10)
        x1, y1 = max(0, x + mx), max(0, y + my)
        x2, y2 = min(arr.shape[1], x + bw - mx), min(arr.shape[0], y + bh - my)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            return arr[y : y + bh, x : x + bw]
        return arr[y1:y2, x1:x2]

    orig_crop = _inner_crop(orig_rgb, ox, oy, ow, oh)
    edit_crop = _inner_crop(edit_rgb, ex, ey, ew, eh)

    orig_hsv = cv2.cvtColor(orig_crop, cv2.COLOR_RGB2HSV)
    edit_hsv = cv2.cvtColor(edit_crop, cv2.COLOR_RGB2HSV)

    hist_orig = cv2.calcHist([orig_hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])
    hist_edit = cv2.calcHist([edit_hsv], [0, 1], None, [12, 8], [0, 180, 0, 256])

    # Bhattacharyya distance requires L1-normalized probability distributions
    cv2.normalize(hist_orig, hist_orig, 1.0, 0.0, cv2.NORM_L1)
    cv2.normalize(hist_edit, hist_edit, 1.0, 0.0, cv2.NORM_L1)

    # Bhattacharyya distance in [0, 1]: 0 = identical, 1 = completely different
    color_dist = float(cv2.compareHist(hist_orig, hist_edit, cv2.HISTCMP_BHATTACHARYYA))
    return round(aspect_drift, 4), round(color_dist, 4)


@dataclass(slots=True)
class GateReport:
    """Detailed verification report from the text-fidelity & visual gate."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    ocr_original_lines: list[str] = field(default_factory=list)
    ocr_edited_lines: list[str] = field(default_factory=list)
    line_match_ratio: float = 1.0
    missing_lines: list[str] = field(default_factory=list)
    new_numbers: list[str] = field(default_factory=list)
    duplicated_phrases: list[str] = field(default_factory=list)
    aspect_ratio_drift: float = 0.0
    color_hist_distance: float = 0.0


class TextFidelityGate:
    """Verifies that an AI-edited image preserves packaging text, numbers, shape, and colours."""

    def __init__(
        self,
        ocr_backend: OCRBackend | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._ocr = ocr_backend or build_ocr_backend(self._settings.ocr_backend)

    def evaluate(
        self,
        original_bytes: bytes,
        edited_bytes: bytes,
        *,
        strict_text: bool = True,
    ) -> GateReport:
        """Run OCR line comparison, duplicate/number checks, and visual drift checks."""
        orig_lines = self._ocr.extract_lines(original_bytes)
        edit_lines = self._ocr.extract_lines(edited_bytes)

        reasons: list[str] = []
        missing_lines: list[str] = []
        matched_count = 0

        norm_edit_lines = [_normalize_for_match(l) for l in edit_lines]
        meaningful_orig = [l for l in orig_lines if len(_normalize_for_match(l)) >= 2]

        for orig_line in meaningful_orig:
            norm_o = _normalize_for_match(orig_line)
            best_score = 0.0
            for norm_e in norm_edit_lines:
                if not norm_e:
                    continue
                score = max(
                    fuzz.token_sort_ratio(norm_o, norm_e),
                    fuzz.ratio(norm_o, norm_e),
                )
                if score > best_score:
                    best_score = score

            if best_score >= self._settings.gate_min_fuzzy_score:
                matched_count += 1
            else:
                missing_lines.append(orig_line)

        if meaningful_orig:
            line_match_ratio = round(matched_count / float(len(meaningful_orig)), 4)
            missing_ratio = len(missing_lines) / float(len(meaningful_orig))
        else:
            line_match_ratio = 1.0
            missing_ratio = 0.0

        # 1. Missing or altered lines
        if strict_text and meaningful_orig:
            if line_match_ratio < self._settings.gate_min_line_match_ratio:
                reasons.append(
                    f"text line match ratio {line_match_ratio:.2f} below threshold "
                    f"{self._settings.gate_min_line_match_ratio:.2f}"
                )
            if missing_ratio > self._settings.gate_max_missing_line_ratio:
                reasons.append(
                    f"{len(missing_lines)}/{len(meaningful_orig)} original text lines "
                    f"missing or corrupted: {missing_lines[:3]}"
                )

        # 2. Duplicated words inside lines (e.g. "with with") or newly duplicated whole lines
        orig_dups = Counter(_find_consecutive_duplicate_words(orig_lines))
        edit_dups = Counter(_find_consecutive_duplicate_words(edit_lines))
        new_word_dups = [
            phrase for phrase, count in edit_dups.items() if count > orig_dups.get(phrase, 0)
        ]

        orig_line_counts = Counter(_normalize_for_match(l) for l in meaningful_orig)
        edit_line_counts = Counter(
            _normalize_for_match(l) for l in edit_lines if len(_normalize_for_match(l)) >= 4
        )
        new_line_dups = [
            line
            for line, count in edit_line_counts.items()
            if count > max(1, orig_line_counts.get(line, 0))
        ]
        duplicated_phrases = new_word_dups + new_line_dups
        if duplicated_phrases:
            reasons.append(f"duplicated text detected: {duplicated_phrases[:3]}")

        # 3. New / hallucinated numbers (weights, MRP, dates)
        orig_nums = _extract_numbers(orig_lines)
        edit_nums = _extract_numbers(edit_lines)
        new_numbers: list[str] = []
        for num, count in edit_nums.items():
            if count > orig_nums.get(num, 0):
                new_numbers.append(num)
        if not self._settings.gate_allow_new_numbers and new_numbers:
            reasons.append(f"new or altered numbers detected: {new_numbers[:5]}")

        # 4. Visual silhouette aspect ratio & dominant colour histogram drift
        aspect_drift, color_dist = compute_visual_drift(original_bytes, edited_bytes)
        if aspect_drift > self._settings.gate_max_aspect_drift:
            reasons.append(
                f"product silhouette aspect ratio drift {aspect_drift:.2f} exceeds "
                f"{self._settings.gate_max_aspect_drift:.2f}"
            )
        if color_dist > self._settings.gate_max_color_hist_distance:
            reasons.append(
                f"dominant colour histogram distance {color_dist:.2f} exceeds "
                f"{self._settings.gate_max_color_hist_distance:.2f}"
            )

        return GateReport(
            passed=len(reasons) == 0,
            reasons=reasons,
            ocr_original_lines=orig_lines,
            ocr_edited_lines=edit_lines,
            line_match_ratio=line_match_ratio,
            missing_lines=missing_lines,
            new_numbers=new_numbers,
            duplicated_phrases=duplicated_phrases,
            aspect_ratio_drift=aspect_drift,
            color_hist_distance=color_dist,
        )
