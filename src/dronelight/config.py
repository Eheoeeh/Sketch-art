"""Typed configuration models and YAML preset loading for DroneLight."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Literal, get_args, get_origin

import yaml

Orientation = Literal["landscape", "portrait"]
LayoutMode = Literal["grid", "stipple"]
TextGridMode = Literal["same", "finer"]
FadeOrder = Literal["sweep", "radial", "random"]


def parse_hex_color(value: str) -> tuple[int, int, int]:
    """Parse a `#RRGGBB` or `RRGGBB` hex color string into `(r, g, b)` 0..255."""
    cleaned = value.strip().lstrip("#")
    if len(cleaned) == 3:
        cleaned = "".join(ch * 2 for ch in cleaned)
    if len(cleaned) != 6:
        raise ValueError(f"Invalid hex color '{value}'; expected #RRGGBB.")
    try:
        r = int(cleaned[0:2], 16)
        g = int(cleaned[2:4], 16)
        b = int(cleaned[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color '{value}'.") from exc
    return r, g, b


@dataclass(slots=True)
class CanvasConfig:
    """Output dimensions and preview scaling settings."""

    orientation: Orientation = "landscape"
    width: int | None = None
    height: int | None = None
    preview: bool = False
    preview_scale: float = 0.25

    def resolved_size(self) -> tuple[int, int]:
        """Return target `(width, height)` in pixels after preview scaling."""
        if self.width is not None and self.height is not None:
            base_w, base_h = self.width, self.height
        elif self.orientation == "portrait":
            base_w, base_h = 2160, 3840
        elif self.orientation == "landscape":
            base_w, base_h = 3840, 2160
        else:
            raise ValueError(f"Unsupported orientation: {self.orientation!r}")

        scale = self.preview_scale if self.preview else 1.0
        if scale <= 0:
            raise ValueError(f"preview_scale must be positive, got {scale}")
        w = max(64, int(round(base_w * scale)))
        h = max(64, int(round(base_h * scale)))
        return w, h

    def effective_scale(self) -> float:
        """Return scale factor relative to 4K long-edge (3840px)."""
        w, h = self.resolved_size()
        return max(w, h) / 3840.0


@dataclass(slots=True)
class CropConfig:
    """EXIF handling, MediaPipe face cropping, and background segmentation."""

    auto_orient: bool = True
    rotate: int | None = None
    trim_letterbox: bool = True
    crop_top_pad: float = 0.72
    crop_bottom_pad: float = 1.15
    crop_side_pad: float = 1.25
    subject_scale: float = 0.80
    subject_offset_y: float = -0.02
    rembg_model: str = "u2net"
    feather_px: float = 18.0
    shoulder_fade: float = 0.16


@dataclass(slots=True)
class EnhanceConfig:
    """Grayscale, bilateral denoise, CLAHE, tone curve, and landmark face boost."""

    clahe_clip: float = 2.4
    clahe_grid: int = 8
    bilateral_d: int = 7
    bilateral_sigma_color: float = 35.0
    bilateral_sigma_space: float = 35.0
    gamma: float = 0.92
    contrast: float = 1.16
    shadow_lift: float = 0.06
    edge_rim: float = 0.14
    face_boost: float = 0.55
    face_boost_clip: float = 3.6


@dataclass(slots=True)
class LayoutConfig:
    """Dot coordinate placement parameters for grid or stipple modes."""

    mode: LayoutMode = "grid"
    spacing: float = 18.0
    grid_angle: float = 0.0
    stipple_iterations: int = 12
    stipple_density_power: float = 1.35
    stipple_edge_weight: float = 0.25
    seed: int = 42


@dataclass(slots=True)
class SamplingConfig:
    """Area-averaged brightness sampling and brightness-to-dot mapping."""

    sample_radius_factor: float = 0.58
    threshold: float = 0.10
    min_opacity: float = 0.18
    opacity_gamma: float = 0.85
    dot_radius: float = 3.6
    radius_variation: float = 0.35


@dataclass(slots=True)
class RenderConfig:
    """Skia 4K colors, additive dual-bloom layers, night sky, and city silhouette."""

    base_color: str = "#FFE9C4"
    cool_color: str = "#CFE0FF"
    gradient_strength: float = 0.16
    color_jitter: float = 0.035
    glow: float = 1.0
    small_bloom_sigma: float = 5.5
    small_bloom_alpha: float = 0.65
    large_bloom_sigma: float = 24.0
    large_bloom_alpha: float = 0.42
    core_hot_boost: float = 0.35
    sky_top_color: str = "#03050B"
    sky_bottom_color: str = "#0B1122"
    sky_horizon_glow: float = 0.12
    city_silhouette: bool = True
    city_color: str = "#030409"
    city_height_ratio: float = 0.065


@dataclass(slots=True)
class TextConfig:
    """Bottom-left dot-matrix text label settings."""

    text: str = "AARZOO"
    font: str | None = None
    text_grid: TextGridMode = "finer"
    text_grid_scale: float = 0.52
    text_size_ratio: float = 0.056
    text_margin_x: float = 0.045
    text_margin_y: float = 0.082
    text_color: str = "#FFE4B5"
    text_glow: float = 1.55
    text_dot_radius_scale: float = 1.25
    text_threshold: float = 0.28


@dataclass(slots=True)
class AnimationConfig:
    """Animation choreography and MP4 export parameters."""

    animate: bool = False
    fps: int = 30
    duration: float = 6.0
    fade_in_duration: float = 2.4
    fade_order: FadeOrder = "sweep"
    twinkle_amplitude: float = 0.18
    twinkle_speed: float = 2.8


@dataclass(slots=True)
class DroneLightConfig:
    """Top-level configuration combining all DroneLight pipeline stages."""

    canvas: CanvasConfig = field(default_factory=CanvasConfig)
    crop: CropConfig = field(default_factory=CropConfig)
    enhance: EnhanceConfig = field(default_factory=EnhanceConfig)
    layout: LayoutConfig = field(default_factory=LayoutConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    text: TextConfig = field(default_factory=TextConfig)
    animation: AnimationConfig = field(default_factory=AnimationConfig)
    cache_dir: str = ".dronelight_cache"
    use_cache: bool = True

    def validate(self) -> None:
        """Validate parameter ranges and color strings."""
        self.canvas.resolved_size()
        if self.layout.spacing <= 1.0:
            raise ValueError(f"layout.spacing must be > 1.0, got {self.layout.spacing}")
        if self.layout.mode not in ("grid", "stipple"):
            raise ValueError(f"Invalid layout.mode: {self.layout.mode!r}")
        if self.layout.stipple_iterations < 1:
            raise ValueError("layout.stipple_iterations must be >= 1")
        if not 0.0 <= self.sampling.threshold < 1.0:
            raise ValueError(f"sampling.threshold must be in [0, 1), got {self.sampling.threshold}")
        if self.sampling.dot_radius <= 0:
            raise ValueError("sampling.dot_radius must be positive")
        if self.crop.rotate is not None and self.crop.rotate not in (0, 90, 180, 270):
            raise ValueError(f"crop.rotate must be None, 0, 90, 180, or 270; got {self.crop.rotate}")
        if self.animation.fps <= 0:
            raise ValueError("animation.fps must be positive")
        if self.animation.duration <= 0:
            raise ValueError("animation.duration must be positive")
        if self.animation.fade_order not in ("sweep", "radial", "random"):
            raise ValueError(f"Invalid animation.fade_order: {self.animation.fade_order!r}")
        if self.text.text_grid not in ("same", "finer"):
            raise ValueError(f"Invalid text.text_grid: {self.text.text_grid!r}")
        for color_field in (
            self.render.base_color,
            self.render.cool_color,
            self.render.sky_top_color,
            self.render.sky_bottom_color,
            self.render.city_color,
            self.text.text_color,
        ):
            parse_hex_color(color_field)

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DroneLightConfig:
        """Create a validated `DroneLightConfig` from a nested mapping."""
        cfg = cls()
        _apply_mapping(cfg, data)
        cfg.validate()
        return cfg

    @classmethod
    def from_yaml(cls, path_or_name: str | Path) -> DroneLightConfig:
        """Load configuration from a built-in preset name or YAML file path."""
        preset_path = resolve_preset_path(path_or_name)
        raw = yaml.safe_load(preset_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Preset YAML at {preset_path} must contain a mapping.")
        return cls.from_dict(raw)


def resolve_preset_path(path_or_name: str | Path) -> Path:
    """Resolve a built-in preset name (`classic`, `soft`, `dense`) or YAML path."""
    candidate = Path(path_or_name)
    if candidate.is_file():
        return candidate

    name = str(path_or_name).strip()
    if not name.lower().endswith((".yaml", ".yml")):
        filename = f"{name}.yaml"
    else:
        filename = name

    repo_preset = Path(__file__).resolve().parents[2] / "presets" / filename
    if repo_preset.is_file():
        return repo_preset

    try:
        pkg_preset = resources.files("dronelight") / "presets" / filename
        pkg_path = Path(str(pkg_preset))
        if pkg_path.is_file():
            return pkg_path
    except Exception:
        pass

    raise FileNotFoundError(
        f"Preset {path_or_name!r} not found as file or built-in preset (classic, soft, dense)."
    )


def list_builtin_presets() -> list[str]:
    """Return available built-in preset names."""
    names: set[str] = set()
    repo_dir = Path(__file__).resolve().parents[2] / "presets"
    if repo_dir.is_dir():
        names.update(p.stem for p in repo_dir.glob("*.yaml"))
    try:
        pkg_dir = Path(str(resources.files("dronelight") / "presets"))
        if pkg_dir.is_dir():
            names.update(p.stem for p in pkg_dir.glob("*.yaml"))
    except Exception:
        pass
    return sorted(names)


def _apply_mapping(target: Any, updates: dict[str, Any]) -> None:
    """Recursively merge `updates` into a dataclass instance with strict key checking."""
    field_map = {f.name: f for f in fields(target)}
    for key, value in updates.items():
        if key not in field_map:
            raise ValueError(f"Unknown configuration key: {key!r}")
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Section {key!r} must be a mapping.")
            _apply_mapping(current, value)
        else:
            setattr(target, key, _coerce_value(field_map[key].type, value))


def _coerce_value(annotation: Any, value: Any) -> Any:
    """Best-effort validation for simple YAML types."""
    origin = get_origin(annotation)
    if origin is Literal:
        allowed = get_args(annotation)
        if value not in allowed:
            raise ValueError(f"Value {value!r} must be one of {allowed}")
    return value
