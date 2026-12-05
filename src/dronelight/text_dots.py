"""Dot-matrix text label rasterization and placement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import skia

from dronelight.config import TextConfig, parse_hex_color
from dronelight.layout import generate_grid_dots
from dronelight.sampling import DotCloud, sample_brightness_area_averaged


def _load_typeface(font_spec: str | None) -> skia.Typeface:
    """Resolve user-specified font file/family or pick a bold geometric sans fallback."""
    bold = skia.FontStyle.Bold()
    if font_spec:
        font_path = Path(font_spec)
        if font_path.is_file():
            tf = skia.Typeface.MakeFromFile(str(font_path))
            if tf is not None:
                return tf
        tf = skia.Typeface.MakeFromName(font_spec, bold)
        if tf is not None:
            return tf

    for family in ("Segoe UI", "Arial", "Helvetica", "DejaVu Sans", "Liberation Sans"):
        tf = skia.Typeface.MakeFromName(family, bold)
        if tf is not None:
            return tf

    return skia.Typeface.MakeDefault()


def _rasterize_text_mask(
    text: str,
    font_spec: str | None,
    target_height_px: float,
    max_width_px: float,
) -> NDArray[np.float32]:
    """Rasterize `text` into a tight `[0, 1]` float32 alpha mask using Skia."""
    typeface = _load_typeface(font_spec)
    font_size = max(16.0, target_height_px / 0.72)
    font = skia.Font(typeface, font_size)
    font.setEdging(skia.Font.Edging.kAntiAlias)

    measured_w = float(font.measureText(text))
    if measured_w > max_width_px and measured_w > 1.0:
        font_size *= max_width_px / measured_w
        font = skia.Font(typeface, font_size)
        font.setEdging(skia.Font.Edging.kAntiAlias)
        measured_w = float(font.measureText(text))

    pad = max(12, int(round(font_size * 0.35)))
    surf_w = max(64, int(np.ceil(measured_w + 2 * pad)))
    surf_h = max(32, int(np.ceil(font_size * 1.6 + 2 * pad)))

    buf = np.zeros((surf_h, surf_w, 4), dtype=np.uint8)
    surface = skia.Surface.MakeRasterDirect(skia.ImageInfo.MakeN32Premul(surf_w, surf_h), buf)
    canvas = surface.getCanvas()
    canvas.clear(0)

    fill_paint = skia.Paint(Color=0xFFFFFFFF, AntiAlias=True)
    # Slight stroke thickening preserves continuous legible stems across dot grids
    stroke_paint = skia.Paint(
        Color=0xFFFFFFFF,
        AntiAlias=True,
        Style=skia.Paint.kStroke_Style,
        StrokeWidth=max(0.8, font_size * 0.03),
    )

    baseline_y = pad + font_size * 1.05
    canvas.drawString(text, float(pad), float(baseline_y), font, fill_paint)
    canvas.drawString(text, float(pad), float(baseline_y), font, stroke_paint)
    surface.flushAndSubmit()

    alpha = buf[:, :, 3].astype(np.float32) / 255.0
    nz_y, nz_x = np.nonzero(alpha > 0.04)
    if len(nz_y) == 0:
        return np.empty((0, 0), dtype=np.float32)

    y0 = max(0, int(nz_y.min()) - 2)
    y1 = min(surf_h, int(nz_y.max()) + 3)
    x0 = max(0, int(nz_x.min()) - 2)
    x1 = min(surf_w, int(nz_x.max()) + 3)
    return np.ascontiguousarray(alpha[y0:y1, x0:x1])


def build_text_dot_cloud(
    canvas_size: tuple[int, int],
    portrait_spacing_px: float,
    dot_radius_px: float,
    text_cfg: TextConfig,
    seed: int = 42,
) -> DotCloud:
    """Build a bottom-left dot-matrix `DotCloud` for the text label."""
    label = text_cfg.text.strip()
    if not label:
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    canvas_w, canvas_h = canvas_size
    # Use short canvas edge so dot-matrix label proportions stay consistent in landscape & portrait 4K
    target_h = max(14.0, min(canvas_w, canvas_h) * text_cfg.text_size_ratio)
    max_w = canvas_w * max(0.25, 1.0 - 2.0 * text_cfg.text_margin_x)
    mask = _rasterize_text_mask(label, text_cfg.font, target_h, max_w)
    if mask.size == 0:
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    mask_h, mask_w = mask.shape
    dst_x0 = float(canvas_w * text_cfg.text_margin_x)
    dst_y1 = float(canvas_h * (1.0 - text_cfg.text_margin_y))
    dst_y0 = dst_y1 - mask_h
    dst_x1 = dst_x0 + mask_w

    if text_cfg.text_grid == "same":
        step = max(2.0, portrait_spacing_px)
    else:
        step = max(2.0, portrait_spacing_px * text_cfg.text_grid_scale)

    grid_xy = generate_grid_dots((dst_x0, dst_y0, dst_x1, dst_y1), spacing=step, angle_deg=0.0)
    if len(grid_xy) == 0:
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    local_xy = np.column_stack(
        (
            grid_xy[:, 0] - dst_x0,
            grid_xy[:, 1] - dst_y0,
        )
    ).astype(np.float32)

    brightness = sample_brightness_area_averaged(mask, local_xy, sample_radius=max(0.7, step * 0.40))
    keep = brightness >= text_cfg.text_threshold
    if not np.any(keep):
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    pos = grid_xy[keep].astype(np.float32)
    b = brightness[keep]
    norm_b = np.clip((b - text_cfg.text_threshold) / max(1e-6, 1.0 - text_cfg.text_threshold), 0.0, 1.0)

    opacities = np.clip(0.62 + 0.38 * norm_b, 0.0, 1.0).astype(np.float32)
    base_r = dot_radius_px * text_cfg.text_dot_radius_scale
    if text_cfg.text_grid == "finer":
        # Scale dot size mildly so finer grids remain crisp without merging letters
        base_r *= max(0.65, min(1.05, text_cfg.text_grid_scale * 1.45))
    radii = np.maximum(0.6, base_r * (0.88 + 0.24 * norm_b)).astype(np.float32)

    base_rgb = np.array(parse_hex_color(text_cfg.text_color), dtype=np.float32)
    rng = np.random.default_rng(seed + 777)
    jitter = rng.normal(0.0, 4.0, size=(len(pos), 3)).astype(np.float32)
    colors = np.clip(np.round(base_rgb[None, :] + jitter), 0, 255).astype(np.uint8)

    return DotCloud(
        positions=pos,
        radii=radii,
        opacities=opacities,
        colors=colors,
        brightness=b,
    )
