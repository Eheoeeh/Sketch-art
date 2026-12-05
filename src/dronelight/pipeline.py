"""End-to-end DroneLight orchestration pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from numpy.typing import NDArray

from dronelight.animate import render_animation_mp4
from dronelight.config import DroneLightConfig
from dronelight.enhance import enhance_portrait_luminance
from dronelight.layout import generate_dots
from dronelight.renderer import BackgroundLayer, create_background, render_frame_bgra, save_bgra_image
from dronelight.sampling import DotCloud, build_dot_cloud
from dronelight.text_dots import build_text_dot_cloud
from dronelight.vision import PreparedPortrait, prepare_portrait


@dataclass(slots=True)
class SceneDots:
    """Computed portrait and text dot clouds plus canvas placement metadata."""

    canvas_width: int
    canvas_height: int
    scale: float
    bounds: tuple[float, float, float, float]
    portrait_dots: DotCloud
    text_dots: DotCloud
    prepared: PreparedPortrait


@dataclass(slots=True)
class PipelineResult:
    """Artifacts and summary stats from running DroneLight."""

    output_path: Path
    width: int
    height: int
    portrait_dot_count: int
    text_dot_count: int
    from_cache: bool
    rotation_applied: int
    landmarks_detected: int


def _place_portrait_on_canvas(
    enhanced: NDArray[np.float32],
    canvas_w: int,
    canvas_h: int,
    cfg: DroneLightConfig,
) -> tuple[NDArray[np.float32], NDArray[np.float32], tuple[float, float, float, float]]:
    """Resize enhanced portrait onto the night-sky region of the target canvas."""
    src_h, src_w = enhanced.shape
    sky_ratio = 1.0 - (cfg.render.city_height_ratio if cfg.render.city_silhouette else 0.0)
    sky_h = canvas_h * sky_ratio

    max_w = canvas_w * 0.88
    max_h = sky_h * cfg.crop.subject_scale
    fit_scale = min(max_w / max(1, src_w), max_h / max(1, src_h))

    dst_w = max(8, int(round(src_w * fit_scale)))
    dst_h = max(8, int(round(src_h * fit_scale)))
    interp = cv2.INTER_AREA if fit_scale < 1.0 else cv2.INTER_CUBIC
    resized = np.clip(cv2.resize(enhanced, (dst_w, dst_h), interpolation=interp), 0.0, 1.0)

    x0 = int(round(0.5 * (canvas_w - dst_w)))
    cy = sky_h * (0.50 + cfg.crop.subject_offset_y)
    y0 = int(np.clip(round(cy - 0.5 * dst_h), 0, max(0, canvas_h - dst_h)))
    x0 = int(np.clip(x0, 0, max(0, canvas_w - dst_w)))

    luminance_canvas = np.zeros((canvas_h, canvas_w), dtype=np.float32)
    luminance_canvas[y0 : y0 + dst_h, x0 : x0 + dst_w] = resized

    # Compute local gradient edge boost map for density-weighted stipple placement
    gx = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    if grad.max() > 1e-6:
        grad = grad / float(grad.max())
    fg_mask = (resized > 0.02).astype(np.float32)
    density_patch = np.clip(
        resized + cfg.layout.stipple_edge_weight * grad * fg_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    bounds = (float(x0), float(y0), float(x0 + dst_w), float(y0 + dst_h))
    return luminance_canvas, density_patch, bounds


def default_output_path(input_path: Path, cfg: DroneLightConfig) -> Path:
    """Derive a clean default output filename based on input stem, preview, and animate."""
    suffix = ".mp4" if cfg.animation.animate else ".png"
    tag = "_preview" if cfg.canvas.preview else ""
    return input_path.with_name(f"{input_path.stem}_dronelight{tag}{suffix}")


def build_scene_dots(input_path: str | Path, cfg: DroneLightConfig) -> SceneDots:
    """Run vision, enhancement, layout, sampling, and text-dot generation without rendering."""
    cfg.validate()
    src = Path(input_path)
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    canvas_w, canvas_h = cfg.canvas.resolved_size()
    scale = cfg.canvas.effective_scale()

    prepared: PreparedPortrait = prepare_portrait(
        src,
        cfg.crop,
        target_aspect=canvas_w / float(canvas_h),
        cache_dir=cfg.cache_dir,
        use_cache=cfg.use_cache,
    )

    enhanced = enhance_portrait_luminance(
        prepared.rgb,
        prepared.alpha,
        prepared.landmarks,
        cfg.enhance,
    )

    luminance_canvas, density_patch, bounds = _place_portrait_on_canvas(
        enhanced, canvas_w, canvas_h, cfg
    )

    spacing_px = max(2.0, cfg.layout.spacing * scale)
    candidate_xy = generate_dots(
        density_map=density_patch,
        bounds=bounds,
        spacing=spacing_px,
        layout_cfg=cfg.layout,
    )

    sample_radius_px = max(0.8, spacing_px * cfg.sampling.sample_radius_factor)
    dot_radius_px = max(0.6, cfg.sampling.dot_radius * scale)
    portrait_dots: DotCloud = build_dot_cloud(
        luminance_canvas=luminance_canvas,
        coords_xy=candidate_xy,
        sample_radius=sample_radius_px,
        dot_radius_px=dot_radius_px,
        sampling_cfg=cfg.sampling,
        render_cfg=cfg.render,
        seed=cfg.layout.seed,
        bounds=bounds,
    )

    text_dots: DotCloud = build_text_dot_cloud(
        canvas_size=(canvas_w, canvas_h),
        portrait_spacing_px=spacing_px,
        dot_radius_px=dot_radius_px,
        text_cfg=cfg.text,
        seed=cfg.layout.seed,
    )

    return SceneDots(
        canvas_width=canvas_w,
        canvas_height=canvas_h,
        scale=scale,
        bounds=bounds,
        portrait_dots=portrait_dots,
        text_dots=text_dots,
        prepared=prepared,
    )


def run_pipeline(
    input_path: str | Path,
    output_path: str | Path | None,
    cfg: DroneLightConfig,
    *,
    progress_cb: Callable[[int, int], None] | None = None,
) -> PipelineResult:
    """Execute the complete DroneLight portrait-to-drones pipeline."""
    src = Path(input_path)
    scene = build_scene_dots(src, cfg)
    out = Path(output_path) if output_path is not None else default_output_path(src, cfg)
    canvas_w, canvas_h = scene.canvas_width, scene.canvas_height
    scale = scene.scale
    portrait_dots = scene.portrait_dots
    text_dots = scene.text_dots
    prepared = scene.prepared

    # 6 & 8. Render still (Skia 4K + dual additive Gaussian bloom) or MP4 animation
    bg: BackgroundLayer = create_background(
        canvas_w,
        canvas_h,
        cfg.render,
        seed=cfg.layout.seed,
    )

    if cfg.animation.animate:
        if out.suffix.lower() not in (".mp4", ".mov", ".mkv"):
            out = out.with_suffix(".mp4")
        render_animation_mp4(
            out,
            bg,
            portrait_dots,
            text_dots,
            cfg.render,
            cfg.text,
            cfg.animation,
            scale=scale,
            seed=cfg.layout.seed,
            progress_cb=progress_cb,
        )
    else:
        bgra = render_frame_bgra(
            bg,
            portrait_dots,
            text_dots,
            cfg.render,
            cfg.text,
            scale=scale,
            use_skia_blur=True,
        )
        save_bgra_image(bgra, out)

    return PipelineResult(
        output_path=out,
        width=canvas_w,
        height=canvas_h,
        portrait_dot_count=len(portrait_dots),
        text_dot_count=len(text_dots),
        from_cache=prepared.from_cache,
        rotation_applied=prepared.rotation_applied,
        landmarks_detected=len(prepared.landmarks),
    )
