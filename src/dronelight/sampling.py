"""Vectorized area-averaged brightness sampling and brightness-to-dot mapping."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

from dronelight.config import RenderConfig, SamplingConfig, parse_hex_color


@dataclass(slots=True)
class DotCloud:
    """Vectorized geometry and visual attributes of a drone dot ensemble."""

    positions: NDArray[np.float32]  # (N, 2) canvas (x, y)
    radii: NDArray[np.float32]  # (N,) radius in canvas px
    opacities: NDArray[np.float32]  # (N,) alpha in [0, 1]
    colors: NDArray[np.uint8]  # (N, 3) RGB uint8
    brightness: NDArray[np.float32]  # (N,) sampled brightness in [0, 1]

    def __len__(self) -> int:
        return int(self.positions.shape[0])


def sample_brightness_area_averaged(
    image: NDArray[np.float32],
    coords_xy: NDArray[np.float32],
    sample_radius: float,
) -> NDArray[np.float32]:
    """Sample area-averaged brightness at arbitrary `(x, y)` coordinates.

    Pre-filters `image` with an isotropic Gaussian kernel proportional to `sample_radius`
    so each sample integrates a neighborhood rather than reading a single raw pixel,
    then evaluates subpixel coordinates via vectorized bilinear interpolation.

    Args:
        image: 2D float32 image in `[0, 1]` with shape `(H, W)`.
        coords_xy: `(N, 2)` float32 coordinates `(x, y)` in `image` pixel space.
        sample_radius: Effective sampling aperture radius in pixels.

    Returns:
        `(N,)` float32 array of brightness values clipped to `[0, 1]`.
    """
    if coords_xy.size == 0:
        return np.empty((0,), dtype=np.float32)

    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {img.shape}")

    if sample_radius > 0.5:
        sigma = max(0.4, float(sample_radius) * 0.55)
        ksize = int(2 * np.ceil(2.5 * sigma) + 1)
        filtered = cv2.GaussianBlur(
            img,
            (ksize, ksize),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_CONSTANT,
        )
    else:
        filtered = img

    # map_coordinates expects (row=y, col=x)
    sample_yx = np.vstack((coords_xy[:, 1], coords_xy[:, 0]))
    sampled = map_coordinates(filtered, sample_yx, order=1, mode="constant", cval=0.0)
    return np.clip(sampled, 0.0, 1.0).astype(np.float32)


def build_dot_cloud(
    luminance_canvas: NDArray[np.float32],
    coords_xy: NDArray[np.float32],
    sample_radius: float,
    dot_radius_px: float,
    sampling_cfg: SamplingConfig,
    render_cfg: RenderConfig,
    seed: int = 42,
    bounds: tuple[float, float, float, float] | None = None,
) -> DotCloud:
    """Sample brightness, threshold dark dots, and map brightness to opacity, radius & color."""
    if len(coords_xy) == 0:
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    raw_b = sample_brightness_area_averaged(luminance_canvas, coords_xy, sample_radius)
    keep = raw_b >= sampling_cfg.threshold
    if not np.any(keep):
        return DotCloud(
            positions=np.empty((0, 2), dtype=np.float32),
            radii=np.empty((0,), dtype=np.float32),
            opacities=np.empty((0,), dtype=np.float32),
            colors=np.empty((0, 3), dtype=np.uint8),
            brightness=np.empty((0,), dtype=np.float32),
        )

    pos = coords_xy[keep].astype(np.float32)
    b = raw_b[keep]

    denom = max(1e-6, 1.0 - sampling_cfg.threshold)
    norm_b = np.clip((b - sampling_cfg.threshold) / denom, 0.0, 1.0)

    opacities = (
        sampling_cfg.min_opacity
        + (1.0 - sampling_cfg.min_opacity) * np.power(norm_b, sampling_cfg.opacity_gamma)
    ).astype(np.float32)
    opacities = np.clip(opacities, 0.0, 1.0)

    var = sampling_cfg.radius_variation
    radii = (dot_radius_px * (1.0 - 0.5 * var + var * norm_b)).astype(np.float32)
    radii = np.maximum(radii, 0.4)

    colors = compute_dot_colors(pos, luminance_canvas.shape, render_cfg, seed=seed, bounds=bounds)

    return DotCloud(
        positions=pos,
        radii=radii,
        opacities=opacities,
        colors=colors,
        brightness=b,
    )


def compute_dot_colors(
    positions: NDArray[np.float32],
    canvas_shape: tuple[int, int],
    render_cfg: RenderConfig,
    seed: int = 42,
    bounds: tuple[float, float, float, float] | None = None,
) -> NDArray[np.uint8]:
    """Apply warm-white base, subtle warm-to-cool spatial gradient, and per-dot jitter."""
    n = len(positions)
    if n == 0:
        return np.empty((0, 3), dtype=np.uint8)

    warm = np.array(parse_hex_color(render_cfg.base_color), dtype=np.float32)
    cool = np.array(parse_hex_color(render_cfg.cool_color), dtype=np.float32)

    if bounds is not None:
        x0, y0, x1, y1 = bounds
    else:
        h, w = canvas_shape
        x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)

    nx = np.clip((positions[:, 0] - x0) / max(1.0, x1 - x0), 0.0, 1.0)
    ny = np.clip((positions[:, 1] - y0) / max(1.0, y1 - y0), 0.0, 1.0)

    # Top/outer edge shifts subtly cooler; core/lower warmth remains rich #FFE9C4
    cool_t = np.clip((1.0 - ny) * 0.72 + np.abs(nx - 0.5) * 0.56, 0.0, 1.0)
    blend = (cool_t * render_cfg.gradient_strength)[:, None]
    rgb = warm[None, :] * (1.0 - blend) + cool[None, :] * blend

    if render_cfg.color_jitter > 0:
        rng = np.random.default_rng(seed + 101)
        jitter = rng.normal(0.0, render_cfg.color_jitter * 255.0, size=(n, 3)).astype(np.float32)
        rgb = rgb + jitter

    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)
