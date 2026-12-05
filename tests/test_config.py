"""Unit tests for configuration, presets, and color parsing."""

from __future__ import annotations

import pytest

from dronelight.config import (
    CanvasConfig,
    DroneLightConfig,
    list_builtin_presets,
    parse_hex_color,
)


def test_parse_hex_color() -> None:
    assert parse_hex_color("#FFE9C4") == (255, 233, 196)
    assert parse_hex_color("03050b") == (3, 5, 11)
    assert parse_hex_color("#abc") == (170, 187, 204)
    with pytest.raises(ValueError):
        parse_hex_color("not-a-color")


def test_canvas_resolved_size() -> None:
    assert CanvasConfig(orientation="landscape").resolved_size() == (3840, 2160)
    assert CanvasConfig(orientation="portrait").resolved_size() == (2160, 3840)
    assert CanvasConfig(orientation="landscape", preview=True, preview_scale=0.25).resolved_size() == (
        960,
        540,
    )
    assert CanvasConfig(orientation="portrait", preview=True, preview_scale=0.25).resolved_size() == (
        540,
        960,
    )


def test_builtin_presets_load_and_differ() -> None:
    available = list_builtin_presets()
    assert {"classic", "soft", "dense"}.issubset(set(available))

    classic = DroneLightConfig.from_yaml("classic")
    soft = DroneLightConfig.from_yaml("soft")
    dense = DroneLightConfig.from_yaml("dense")

    assert classic.layout.mode == "grid"
    assert soft.layout.mode == "stipple"
    assert dense.layout.mode == "grid"
    assert dense.layout.spacing < classic.layout.spacing
    assert soft.render.glow > classic.render.glow > dense.render.glow
    assert dense.enhance.face_boost > soft.enhance.face_boost


def test_invalid_config_values() -> None:
    with pytest.raises(ValueError):
        DroneLightConfig.from_dict({"unknown_section": 123})
    with pytest.raises(ValueError):
        DroneLightConfig.from_dict({"sampling": {"threshold": 1.2}})
    with pytest.raises(ValueError):
        DroneLightConfig.from_dict({"crop": {"rotate": 45}})
