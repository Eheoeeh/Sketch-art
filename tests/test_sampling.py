"""Unit tests for area-averaged brightness sampling and dot attribute mapping."""

from __future__ import annotations

import numpy as np

from dronelight.config import RenderConfig, SamplingConfig
from dronelight.sampling import build_dot_cloud, sample_brightness_area_averaged


def test_area_averaged_sampling_integrates_neighborhood() -> None:
    img = np.zeros((101, 101), dtype=np.float32)
    img[50, 50] = 1.0  # Single hot pixel

    # Sampling at the hot pixel and 2px away with radius=6 should smooth out the impulse
    coords = np.array([[50.0, 50.0], [52.0, 50.0], [10.0, 10.0]], dtype=np.float32)
    vals = sample_brightness_area_averaged(img, coords, sample_radius=6.0)

    assert 0.0 < vals[0] < 0.20  # Much lower than raw single pixel (1.0)
    assert 0.0 < vals[1] < vals[0]  # Neighbor gets positive area contribution
    assert vals[2] == 0.0


def test_area_averaged_sampling_step_edge_and_uniform() -> None:
    uniform = np.full((64, 64), 0.6, dtype=np.float32)
    vals_u = sample_brightness_area_averaged(
        uniform, np.array([[32.0, 32.0]], dtype=np.float32), sample_radius=5.0
    )
    assert np.isclose(vals_u[0], 0.6, atol=1e-4)

    step = np.zeros((64, 64), dtype=np.float32)
    step[:, 32:] = 1.0
    vals_s = sample_brightness_area_averaged(
        step, np.array([[31.5, 32.0]], dtype=np.float32), sample_radius=6.0
    )
    assert 0.40 <= vals_s[0] <= 0.60


def test_build_dot_cloud_threshold_and_monotonic_mapping() -> None:
    img = np.zeros((100, 100), dtype=np.float32)
    img[20:40, 20:40] = 0.05  # Below threshold -> dropped
    img[20:40, 60:80] = 0.35  # Dim surviving dot
    img[60:80, 60:80] = 0.95  # Bright surviving dot

    coords = np.array(
        [[30.0, 30.0], [70.0, 30.0], [70.0, 70.0]],
        dtype=np.float32,
    )
    sampling_cfg = SamplingConfig(threshold=0.15, min_opacity=0.2, radius_variation=0.4)
    render_cfg = RenderConfig(base_color="#FFE9C4", gradient_strength=0.0, color_jitter=0.0)

    cloud = build_dot_cloud(
        img,
        coords,
        sample_radius=4.0,
        dot_radius_px=3.0,
        sampling_cfg=sampling_cfg,
        render_cfg=render_cfg,
    )

    assert len(cloud) == 2
    assert np.allclose(cloud.positions[0], [70.0, 30.0])
    assert np.allclose(cloud.positions[1], [70.0, 70.0])
    assert cloud.opacities[1] > cloud.opacities[0]
    assert cloud.radii[1] > cloud.radii[0]
    assert np.all(cloud.colors == np.array([255, 233, 196], dtype=np.uint8))


def test_dot_color_gradient_shifts_cool_toward_top_edge() -> None:
    img = np.ones((200, 200), dtype=np.float32)
    coords = np.array([[100.0, 10.0], [100.0, 190.0]], dtype=np.float32)
    cloud = build_dot_cloud(
        img,
        coords,
        sample_radius=2.0,
        dot_radius_px=3.0,
        sampling_cfg=SamplingConfig(threshold=0.1),
        render_cfg=RenderConfig(
            base_color="#FFE9C4",
            cool_color="#CFE0FF",
            gradient_strength=0.5,
            color_jitter=0.0,
        ),
    )

    top_rgb = cloud.colors[0]
    bottom_rgb = cloud.colors[1]
    assert int(top_rgb[2]) > int(bottom_rgb[2])  # Higher blue component near top
    assert int(top_rgb[0]) < int(bottom_rgb[0])  # Slightly lower red component near top
