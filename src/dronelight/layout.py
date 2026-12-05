"""Vectorized dot placement algorithms (regular/rotated grid and Voronoi stippling)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from dronelight.config import LayoutConfig


def generate_grid_dots(
    bounds: tuple[float, float, float, float],
    spacing: float,
    angle_deg: float = 0.0,
) -> NDArray[np.float32]:
    """Generate a regular, optionally rotated 2D grid of `(x, y)` coordinates inside `bounds`.

    Args:
        bounds: `(x0, y0, x1, y1)` bounding box in canvas coordinates.
        spacing: Distance between neighboring grid dots in pixels.
        angle_deg: Counter-clockwise rotation angle around the bounds center in degrees.

    Returns:
        `(N, 2)` float32 array of `(x, y)` coordinates within `bounds`.
    """
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")

    x0, y0, x1, y1 = bounds
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    if w <= 0 or h <= 0:
        return np.empty((0, 2), dtype=np.float32)

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    half_diag = 0.5 * float(np.hypot(w, h)) + spacing

    axis = np.arange(-half_diag, half_diag + spacing * 0.5, spacing, dtype=np.float64)
    # Center the lattice symmetrically around (0, 0)
    axis = axis - 0.5 * (axis[0] + axis[-1])
    gx, gy = np.meshgrid(axis, axis)

    theta = np.deg2rad(angle_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    rx = cx + gx * cos_t - gy * sin_t
    ry = cy + gx * sin_t + gy * cos_t

    rx_flat = rx.ravel()
    ry_flat = ry.ravel()
    inside = (rx_flat >= x0) & (rx_flat < x1) & (ry_flat >= y0) & (ry_flat < y1)
    if not np.any(inside):
        return np.empty((0, 2), dtype=np.float32)

    return np.column_stack((rx_flat[inside], ry_flat[inside])).astype(np.float32)


def generate_stipple_dots(
    density_map: NDArray[np.float32],
    bounds: tuple[float, float, float, float],
    spacing: float,
    *,
    iterations: int = 12,
    density_power: float = 1.35,
    seed: int = 42,
    target_count: int | None = None,
    min_separation_factor: float = 0.40,
) -> NDArray[np.float32]:
    """Generate organic density-weighted dots via vectorized Lloyd/Voronoi relaxation.

    Args:
        density_map: 2D array in `[0, 1]` representing relative dot density over `bounds`.
        bounds: `(x0, y0, x1, y1)` canvas bounding box mapped to `density_map`.
        spacing: Nominal dot spacing in canvas pixels (used to derive dot count & min dist).
        iterations: Number of weighted Lloyd Voronoi relaxation steps.
        density_power: Exponent controlling bright-vs-dim density contrast.
        seed: Deterministic RNG seed for initial importance sampling.
        target_count: Optional explicit dot count override.
        min_separation_factor: Minimum inter-dot spacing as fraction of `spacing`.

    Returns:
        `(N, 2)` float32 array of `(x, y)` coordinates in canvas pixel space.
    """
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")

    x0, y0, x1, y1 = bounds
    box_w = max(0.0, x1 - x0)
    box_h = max(0.0, y1 - y0)
    if box_w <= 0 or box_h <= 0 or density_map.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    # Downsample density map to a bounded working grid for fast O(M log N) cKDTree Voronoi steps.
    src_h, src_w = density_map.shape
    max_work_dim = 420
    scale = min(1.0, max_work_dim / max(src_h, src_w))
    work_w = max(32, int(round(src_w * scale)))
    work_h = max(32, int(round(src_h * scale)))

    if work_w != src_w or work_h != src_h:
        ys_idx = np.linspace(0, src_h - 1, work_h).astype(np.int32)
        xs_idx = np.linspace(0, src_w - 1, work_w).astype(np.int32)
        work = density_map[np.ix_(ys_idx, xs_idx)].astype(np.float64)
    else:
        work = density_map.astype(np.float64, copy=True)

    work = np.clip(work, 0.0, 1.0)
    active_mask = work > 0.015
    if not np.any(active_mask):
        return np.empty((0, 2), dtype=np.float32)

    rho = np.where(active_mask, np.power(work, density_power) + 1e-4, 0.0)
    py, px = np.nonzero(active_mask)
    pixel_coords = np.column_stack((px, py)).astype(np.float64)
    weights = rho[py, px]
    total_weight = float(weights.sum())
    if total_weight <= 0:
        return np.empty((0, 2), dtype=np.float32)

    # Estimate dot count proportional to foreground canvas area / spacing^2
    fg_fraction = float(active_mask.mean())
    fg_canvas_area = box_w * box_h * fg_fraction
    if target_count is None:
        n_dots = int(round((fg_canvas_area / (spacing * spacing)) * 1.15))
    else:
        n_dots = int(target_count)
    n_dots = max(1, min(n_dots, len(weights)))

    rng = np.random.default_rng(seed)
    probs = weights / total_weight
    chosen = rng.choice(len(weights), size=n_dots, replace=(n_dots > len(weights)), p=probs)
    pts = pixel_coords[chosen] + rng.uniform(-0.45, 0.45, size=(n_dots, 2))
    pts[:, 0] = np.clip(pts[:, 0], 0.0, work_w - 1.0)
    pts[:, 1] = np.clip(pts[:, 1], 0.0, work_h - 1.0)

    # Vectorized weighted Lloyd relaxation via cKDTree + np.bincount
    for _ in range(max(1, iterations)):
        tree = cKDTree(pts)
        _, region_idx = tree.query(pixel_coords, workers=-1)

        sum_w = np.bincount(region_idx, weights=weights, minlength=n_dots)
        sum_x = np.bincount(region_idx, weights=weights * pixel_coords[:, 0], minlength=n_dots)
        sum_y = np.bincount(region_idx, weights=weights * pixel_coords[:, 1], minlength=n_dots)

        valid = sum_w > 1e-9
        pts[valid, 0] = sum_x[valid] / sum_w[valid]
        pts[valid, 1] = sum_y[valid] / sum_w[valid]

        empty = ~valid
        if np.any(empty):
            n_empty = int(empty.sum())
            repl = rng.choice(len(weights), size=n_empty, replace=True, p=probs)
            pts[empty] = pixel_coords[repl] + rng.uniform(-0.3, 0.3, size=(n_empty, 2))

    # Map working-grid coordinates into canvas coordinates
    canvas_x = x0 + (pts[:, 0] + 0.5) * (box_w / work_w)
    canvas_y = y0 + (pts[:, 1] + 0.5) * (box_h / work_h)
    canvas_pts = np.column_stack((canvas_x, canvas_y)).astype(np.float32)

    # Enforce minimum inter-dot clearance so dense highlights never collapse onto one spot
    min_dist = spacing * min_separation_factor
    if min_dist > 0 and len(canvas_pts) > 1:
        canvas_pts = _prune_close_dots(canvas_pts, min_dist, pts, work)

    return canvas_pts


def _prune_close_dots(
    canvas_pts: NDArray[np.float32],
    min_dist: float,
    work_pts: NDArray[np.float64],
    work_density: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Greedily suppress dots closer than `min_dist`, keeping higher-density points."""
    wx = np.clip(np.round(work_pts[:, 0]).astype(np.int32), 0, work_density.shape[1] - 1)
    wy = np.clip(np.round(work_pts[:, 1]).astype(np.int32), 0, work_density.shape[0] - 1)
    scores = work_density[wy, wx]
    order = np.argsort(-scores)
    ordered_pts = canvas_pts[order]

    tree = cKDTree(ordered_pts)
    pairs = tree.query_pairs(r=min_dist, output_type="ndarray")
    if len(pairs) == 0:
        return canvas_pts

    keep = np.ones(len(ordered_pts), dtype=bool)
    # Pairs are (i, j) with i < j; since ordered_pts is sorted high->low score, drop j when i kept
    for i, j in pairs:
        if keep[i]:
            keep[j] = False

    return ordered_pts[keep]


def generate_dots(
    density_map: NDArray[np.float32],
    bounds: tuple[float, float, float, float],
    spacing: float,
    layout_cfg: LayoutConfig,
) -> NDArray[np.float32]:
    """Dispatch dot coordinate placement according to `layout_cfg.mode`."""
    if layout_cfg.mode == "grid":
        return generate_grid_dots(bounds=bounds, spacing=spacing, angle_deg=layout_cfg.grid_angle)
    if layout_cfg.mode == "stipple":
        return generate_stipple_dots(
            density_map=density_map,
            bounds=bounds,
            spacing=spacing,
            iterations=layout_cfg.stipple_iterations,
            density_power=layout_cfg.stipple_density_power,
            seed=layout_cfg.seed,
        )
    raise ValueError(f"Unsupported layout mode: {layout_cfg.mode!r}")
