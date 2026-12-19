"""Loads category profiles from YAML and builds EDIT & empty-SCENE prompts."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from config.settings import get_settings

EDIT_PROMPT_TEMPLATE = (
    "Keep the product exactly as in the input image: same shape, proportions, colours, "
    "and every logo, word, number and symbol unchanged and in the same position. "
    "Do not add, remove, translate or rewrite any text. "
    "Change only the background, surface, lighting, soft contact shadow and depth of field. "
    "Place it on {surface} in {scene}, {lighting}, {camera}. "
    "Props: {props}, generic only, no other brand names."
)

SCENE_PROMPT_TEMPLATE = (
    "Empty {surface} in {scene}, {lighting}, {camera}. "
    "Clean open center foreground space ready for product placement, soft natural depth of field. "
    "Props placed neatly off to the side: {props}. "
    "Photorealistic commercial product photography backdrop, no products, no bottles, no boxes, "
    "no packages, no text, no logos, no brand names."
)

VALID_STYLES = ("professional", "lifestyle", "minimal", "artistic", "clean")


@dataclass(frozen=True, slots=True)
class CategoryProfile:
    """Structured scene profile loaded from config/category_profiles.yaml."""

    key: str
    display_name: str
    surface: str
    scene: str
    lighting: str
    camera: str
    allowed_props: tuple[str, ...] = field(default_factory=tuple)
    negative_prompts: str = ""
    product_type: str = "rigid"
    strict_text: bool = True
    keywords: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class ProfileCatalog:
    """In-memory representation of category_profiles.yaml."""

    default_profile: str
    style_modifiers: dict[str, dict[str, str]]
    profiles: dict[str, CategoryProfile]

    def get_profile(self, category: str | None) -> CategoryProfile:
        if category:
            norm = category.strip().lower().replace(" ", "_").replace("-", "_").replace("&", "and")
            if norm in self.profiles:
                return self.profiles[norm]
            # Try fuzzy alias match against profile keys/display names
            for key, prof in self.profiles.items():
                if norm == key or norm in key or key in norm:
                    return prof
        return self.profiles[self.default_profile]


def _resolve_profiles_path(path: str | Path | None = None) -> Path:
    candidate = Path(path or get_settings().category_profiles_path)
    if candidate.is_absolute():
        return candidate
    if candidate.exists():
        return candidate
    project_root = Path(__file__).resolve().parent.parent
    return project_root / candidate


@lru_cache
def load_profile_catalog(path: str | None = None) -> ProfileCatalog:
    """Load and parse category_profiles.yaml."""
    resolved = _resolve_profiles_path(path)
    with resolved.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh)

    default_key = raw.get("default_profile", "neutral_studio")
    style_modifiers = raw.get("style_modifiers", {})
    profiles: dict[str, CategoryProfile] = {}

    for key, data in raw.get("profiles", {}).items():
        profiles[key] = CategoryProfile(
            key=key,
            display_name=data.get("display_name", key),
            surface=data["surface"],
            scene=data["scene"],
            lighting=data["lighting"],
            camera=data["camera"],
            allowed_props=tuple(data.get("allowed_props") or []),
            negative_prompts=data.get("negative_prompts", ""),
            product_type=data.get("product_type", "rigid"),
            strict_text=bool(data.get("strict_text", True)),
            keywords=tuple(data.get("keywords") or []),
        )

    return ProfileCatalog(
        default_profile=default_key,
        style_modifiers=style_modifiers,
        profiles=profiles,
    )


def _apply_style(
    profile: CategoryProfile,
    style: str,
    catalog: ProfileCatalog,
) -> tuple[str, str, str]:
    style_key = style.lower() if style and style.lower() in catalog.style_modifiers else "professional"
    mod = catalog.style_modifiers.get(style_key, {})

    lighting = profile.lighting
    if mod.get("lighting_suffix"):
        lighting = f"{lighting}, {mod['lighting_suffix']}"

    camera = profile.camera
    if mod.get("camera_suffix"):
        camera = f"{camera}, {mod['camera_suffix']}"

    props_mode = mod.get("props_mode", "minimal")
    if props_mode == "none" or not profile.allowed_props:
        props_text = "none"
    elif props_mode == "minimal":
        props_text = profile.allowed_props[0]
    else:
        props_text = ", ".join(profile.allowed_props)

    return lighting, camera, props_text


def build_edit_prompt(
    category: str | None,
    style: str = "professional",
    catalog: ProfileCatalog | None = None,
) -> tuple[str, CategoryProfile]:
    """Build the strict product-preserving EDIT prompt from category profile + style."""
    cat = catalog or load_profile_catalog()
    profile = cat.get_profile(category)
    lighting, camera, props_text = _apply_style(profile, style, cat)
    prompt = EDIT_PROMPT_TEMPLATE.format(
        surface=profile.surface,
        scene=profile.scene,
        lighting=lighting,
        camera=camera,
        props=props_text,
    )
    return prompt, profile


def build_scene_prompt(
    category: str | None,
    style: str = "professional",
    catalog: ProfileCatalog | None = None,
) -> tuple[str, str, CategoryProfile]:
    """Build the empty-background SCENE prompt and negative prompt for COMPOSITE fallback."""
    cat = catalog or load_profile_catalog()
    profile = cat.get_profile(category)
    lighting, camera, props_text = _apply_style(profile, style, cat)
    prompt = SCENE_PROMPT_TEMPLATE.format(
        surface=profile.surface,
        scene=profile.scene,
        lighting=lighting,
        camera=camera,
        props=props_text,
    )
    neg = profile.negative_prompts
    return prompt, neg, profile

