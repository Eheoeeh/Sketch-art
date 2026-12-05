"""JSON payload builder for the interactive localhost DroneLight web viewer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from dronelight.config import DroneLightConfig
from dronelight.pipeline import SceneDots, build_scene_dots
from dronelight.renderer import generate_city_skyline_points


def _pack_dots_flat(
    scene: SceneDots,
    cfg: DroneLightConfig,
) -> dict[str, Any]:
    """Serialize portrait and text DotClouds + skyline into compact numeric arrays."""
    p = scene.portrait_dots
    t = scene.text_dots

    # Concatenate portrait + text into a single flat dot buffer for GPU / canvas rendering
    if len(p) > 0 and len(t) > 0:
        pos = np.vstack((p.positions, t.positions))
        rad = np.concatenate((p.radii, t.radii))
        opa = np.concatenate((p.opacities, t.opacities))
        col = np.vstack((p.colors, t.colors))
        is_text = np.concatenate(
            (
                np.zeros(len(p), dtype=np.uint8),
                np.ones(len(t), dtype=np.uint8),
            )
        )
    elif len(p) > 0:
        pos, rad, opa, col = p.positions, p.radii, p.opacities, p.colors
        is_text = np.zeros(len(p), dtype=np.uint8)
    else:
        pos, rad, opa, col = t.positions, t.radii, t.opacities, t.colors
        is_text = np.ones(len(t), dtype=np.uint8)

    skyline: list[list[float]] = []
    if cfg.render.city_silhouette:
        pts = generate_city_skyline_points(
            scene.canvas_width,
            scene.canvas_height,
            cfg.render.city_height_ratio,
            seed=cfg.layout.seed,
        )
        skyline = [[round(float(x), 1), round(float(y), 1)] for x, y in pts]

    bx0, by0, bx1, by1 = scene.bounds
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)

    return {
        "width": scene.canvas_width,
        "height": scene.canvas_height,
        "scale": round(float(scene.scale), 4),
        "portraitCount": len(p),
        "textCount": len(t),
        "fromCache": scene.prepared.from_cache,
        "rotationApplied": scene.prepared.rotation_applied,
        "landmarksDetected": len(scene.prepared.landmarks),
        "portraitCenter": [round(float(cx), 2), round(float(cy), 2)],
        "bounds": [round(float(v), 2) for v in scene.bounds],
        "skyline": skyline,
        "render": {
            "skyTopColor": cfg.render.sky_top_color,
            "skyBottomColor": cfg.render.sky_bottom_color,
            "skyHorizonGlow": cfg.render.sky_horizon_glow,
            "citySilhouette": cfg.render.city_silhouette,
            "cityColor": cfg.render.city_color,
            "glow": cfg.render.glow,
            "textGlow": cfg.text.text_glow,
            "coreHotBoost": cfg.render.core_hot_boost,
            "baseColor": cfg.render.base_color,
        },
        # Compact rounded arrays keep 12k dots ~380KB uncompressed (~100KB gzipped)
        "x": np.round(pos[:, 0], 2).tolist(),
        "y": np.round(pos[:, 1], 2).tolist(),
        "r": np.round(rad, 2).tolist(),
        "a": np.round(opa, 3).tolist(),
        "rgb": col.astype(np.uint8).ravel().tolist(),
        "isText": is_text.tolist(),
    }


def build_web_payload(
    image_path: str | Path,
    cfg: DroneLightConfig,
) -> dict[str, Any]:
    """Run DroneLight layout/sampling at 4K virtual coordinate scale for smooth WebGL display."""
    # Compute in full 4K coordinates (preview=False) so dot positions stay crisp at any zoom/DPR;
    # mask cache keeps repeated preset/text switches fast (~0.2-0.5s).
    web_cfg = DroneLightConfig.from_dict(cfg.to_dict())
    web_cfg.canvas.preview = False
    scene = build_scene_dots(image_path, web_cfg)
    payload = _pack_dots_flat(scene, web_cfg)
    payload["sourceName"] = Path(image_path).name
    return payload
