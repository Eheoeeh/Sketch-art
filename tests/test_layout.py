"""Unit tests for grid and density-weighted stipple dot placement."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from dronelight.layout import generate_grid_dots, generate_stipple_dots


def test_grid_dots_bounds_and_spacing() -> None:
    bounds = (100.0, 50.0, 500.0, 350.0)
    spacing = 20.0
    pts = generate_grid_dots(bounds, spacing=spacing, angle_deg=0.0)

    assert len(pts) > 250
    assert np.all(pts[:, 0] >= bounds[0]) and np.all(pts[:, 0] < bounds[2])
    assert np.all(pts[:, 1] >= bounds[1]) and np.all(pts[:, 1] < bounds[3])

    dists, _ = cKDTree(pts).query(pts, k=2)
    nn_dists = dists[:, 1]
    assert np.allclose(nn_dists, spacing, atol=1e-4)


def test_rotated_grid_preserves_nearest_neighbor_spacing() -> None:
    bounds = (0.0, 0.0, 400.0, 400.0)
    spacing = 25.0
    pts = generate_grid_dots(bounds, spacing=spacing, angle_deg=27.5)

    assert len(pts) > 150
    dists, _ = cKDTree(pts).query(pts, k=2)
    nn_dists = dists[:, 1]
    assert np.allclose(nn_dists, spacing, atol=1e-3)


def test_grid_empty_bounds() -> None:
    pts = generate_grid_dots((10.0, 10.0, 10.0, 50.0), spacing=10.0)
    assert pts.shape == (0, 2)


def test_stipple_dots_density_weighted_and_deterministic() -> None:
    density = np.zeros((200, 200), dtype=np.float32)
    density[:, :100] = 0.90  # Bright dense left half
    density[:, 100:] = 0.12  # Dim sparse right half

    bounds = (0.0, 0.0, 400.0, 400.0)
    pts_a = generate_stipple_dots(
        density,
        bounds,
        spacing=18.0,
        iterations=8,
        density_power=1.4,
        seed=7,
        min_separation_factor=0.35,
    )
    pts_b = generate_stipple_dots(
        density,
        bounds,
        spacing=18.0,
        iterations=8,
        density_power=1.4,
        seed=7,
        min_separation_factor=0.35,
    )

    assert np.allclose(pts_a, pts_b)
    assert np.all(pts_a[:, 0] >= 0.0) and np.all(pts_a[:, 0] <= 400.0)
    assert np.all(pts_a[:, 1] >= 0.0) and np.all(pts_a[:, 1] <= 400.0)

    left_count = int(np.sum(pts_a[:, 0] < 200.0))
    right_count = int(np.sum(pts_a[:, 0] >= 200.0))
    assert left_count > right_count * 2.5

    # Verify minimum separation constraint
    nn_dists, _ = cKDTree(pts_a).query(pts_a, k=2)
    assert float(nn_dists[:, 1].min()) >= 18.0 * 0.35 - 1e-4


def test_stipple_zero_density_returns_empty() -> None:
    empty_map = np.zeros((64, 64), dtype=np.float32)
    pts = generate_stipple_dots(empty_map, (0.0, 0.0, 128.0, 128.0), spacing=10.0)
    assert pts.shape == (0, 2)
