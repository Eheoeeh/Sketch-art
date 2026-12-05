"""Integration and unit tests for enhancement, text dots, rendering, caching, animation, and CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from dronelight.animate import compute_fade_order_normalized, compute_frame_multipliers
from dronelight.cache import CachedPortrait, MaskCache
from dronelight.cli import app
from dronelight.config import CropConfig, EnhanceConfig, RenderConfig, SamplingConfig, TextConfig
from dronelight.enhance import build_landmark_feature_mask, enhance_portrait_luminance
from dronelight.renderer import create_background, render_frame_bgra
from dronelight.sampling import DotCloud
from dronelight.text_dots import build_text_dot_cloud
from dronelight.vision import feather_portrait_mask, trim_black_letterbox


def _synthetic_landmarks(w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(123)
    pts = np.empty((468, 2), dtype=np.float32)
    pts[:, 0] = rng.uniform(w * 0.32, w * 0.68, size=468)
    pts[:, 1] = rng.uniform(h * 0.25, h * 0.68, size=468)
    return pts


def test_trim_black_letterbox() -> None:
    img = np.full((120, 100, 3), 140, dtype=np.uint8)
    img[:20, :, :] = 0
    img[100:, :, :] = 3
    trimmed = trim_black_letterbox(img)
    assert trimmed.shape == (80, 100, 3)


def test_feather_mask_shoulder_fade() -> None:
    raw = np.ones((100, 80), dtype=np.float32)
    feathered = feather_portrait_mask(raw, feather_px=6.0, shoulder_fade=0.2)
    assert feathered.shape == (100, 80)
    assert feathered[50, 40] > 0.85
    assert feathered[-1, 40] < 0.05


def test_enhance_and_face_boost() -> None:
    h, w = 160, 140
    rng = np.random.default_rng(11)
    rgb = rng.integers(40, 210, size=(h, w, 3), dtype=np.uint8)
    alpha = np.zeros((h, w), dtype=np.float32)
    alpha[20:140, 20:120] = 1.0
    lm = _synthetic_landmarks(w, h)

    feat_mask = build_landmark_feature_mask((h, w), lm)
    assert feat_mask.max() > 0.5

    no_boost = enhance_portrait_luminance(rgb, alpha, lm, EnhanceConfig(face_boost=0.0))
    with_boost = enhance_portrait_luminance(rgb, alpha, lm, EnhanceConfig(face_boost=0.8))

    assert no_boost.shape == (h, w)
    assert np.all(no_boost[alpha == 0.0] == 0.0)
    assert np.all(with_boost >= 0.0) and np.all(with_boost <= 1.0)
    assert not np.allclose(no_boost, with_boost)


def test_text_dot_cloud_finer_vs_same() -> None:
    same = build_text_dot_cloud(
        (960, 540),
        portrait_spacing_px=6.0,
        dot_radius_px=1.2,
        text_cfg=TextConfig(text="AARZOO", text_grid="same"),
    )
    finer = build_text_dot_cloud(
        (960, 540),
        portrait_spacing_px=6.0,
        dot_radius_px=1.2,
        text_cfg=TextConfig(text="AARZOO", text_grid="finer", text_grid_scale=0.5),
    )

    assert len(same) > 20
    assert len(finer) > len(same)
    # Positioned in bottom-left region
    assert float(finer.positions[:, 0].max()) < 960 * 0.7
    assert float(finer.positions[:, 1].min()) > 540 * 0.65

    portrait_finer = build_text_dot_cloud(
        (540, 960),
        portrait_spacing_px=6.0,
        dot_radius_px=1.2,
        text_cfg=TextConfig(text="AARZOO", text_grid="finer", text_grid_scale=0.5),
    )
    assert abs(len(portrait_finer) - len(finer)) < 40
    assert float(portrait_finer.positions[:, 1].min()) > 960 * 0.65


def test_renderer_skia_and_fast_bloom() -> None:
    render_cfg = RenderConfig(city_silhouette=True)
    text_cfg = TextConfig(text="AARZOO")
    bg = create_background(320, 180, render_cfg, seed=1)

    portrait = DotCloud(
        positions=np.array([[160.0, 80.0]], dtype=np.float32),
        radii=np.array([3.0], dtype=np.float32),
        opacities=np.array([1.0], dtype=np.float32),
        colors=np.array([[255, 233, 196]], dtype=np.uint8),
        brightness=np.array([1.0], dtype=np.float32),
    )
    text_dots = DotCloud(
        positions=np.array([[40.0, 150.0]], dtype=np.float32),
        radii=np.array([2.5], dtype=np.float32),
        opacities=np.array([1.0], dtype=np.float32),
        colors=np.array([[255, 228, 181]], dtype=np.uint8),
        brightness=np.array([1.0], dtype=np.float32),
    )

    skia_frame = render_frame_bgra(
        bg, portrait, text_dots, render_cfg, text_cfg, scale=0.25, use_skia_blur=True
    )
    fast_frame = render_frame_bgra(
        bg, portrait, text_dots, render_cfg, text_cfg, scale=0.25, use_skia_blur=False
    )

    assert skia_frame.shape == (180, 320, 4)
    assert fast_frame.shape == (180, 320, 4)
    # Center of glowing dot must be much brighter than dark sky corner
    assert int(skia_frame[80, 160, 2]) > int(skia_frame[10, 10, 2]) + 150
    assert int(fast_frame[80, 160, 2]) > int(fast_frame[10, 10, 2]) + 150


def test_mask_cache_roundtrip(tmp_path: Path) -> None:
    cache = MaskCache(tmp_path, enabled=True)
    sample = CachedPortrait(
        rgb=np.full((16, 12, 3), 128, dtype=np.uint8),
        raw_alpha=np.full((16, 12), 0.75, dtype=np.float32),
        landmarks=np.array([[4.0, 5.0], [8.0, 9.0]], dtype=np.float32),
        rotation_applied=270,
    )
    cache.save("abc123", sample)
    loaded = cache.load("abc123")
    assert loaded is not None
    assert loaded.rotation_applied == 270
    assert np.array_equal(loaded.rgb, sample.rgb)
    assert np.allclose(loaded.raw_alpha, sample.raw_alpha)
    assert np.allclose(loaded.landmarks, sample.landmarks)


def test_animation_fade_and_twinkle_schedule() -> None:
    pos = np.array([[0.0, 100.0], [100.0, 0.0]], dtype=np.float32)
    order = compute_fade_order_normalized(pos, "sweep", seed=1)
    assert order[0] < order[1]  # Bottom-left sweeps in before top-right

    phases = np.array([0.0, 1.5], dtype=np.float32)
    freqs = np.array([1.0, 1.0], dtype=np.float32)

    start_mul = compute_frame_multipliers(
        0.0, order, phases, freqs,
        fade_in_duration=2.0, dot_window=0.5, twinkle_amplitude=0.1, twinkle_speed=2.0
    )
    end_mul = compute_frame_multipliers(
        3.0, order, phases, freqs,
        fade_in_duration=2.0, dot_window=0.5, twinkle_amplitude=0.1, twinkle_speed=2.0
    )
    assert np.all(start_mul == 0.0)
    assert np.all(end_mul > 0.85)


def test_cli_list_presets_and_help() -> None:
    runner = CliRunner()
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    assert "--animate" in res_help.stdout
    assert "--preview" in res_help.stdout

    res_presets = runner.invoke(app, ["--list-presets"])
    assert res_presets.exit_code == 0
    for name in ("classic", "soft", "dense"):
        assert name in res_presets.stdout
