"""Disk caching for expensive intermediate MediaPipe crops and rembg masks."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from dronelight.config import CropConfig

CACHE_SCHEMA_VERSION = "v1"


@dataclass(slots=True)
class CachedPortrait:
    """Intermediate cropped portrait RGB, raw alpha mask, and face landmarks."""

    rgb: NDArray[np.uint8]
    raw_alpha: NDArray[np.float32]
    landmarks: NDArray[np.float32]
    rotation_applied: int


def compute_cache_key(image_path: Path, crop_cfg: CropConfig, target_aspect: float) -> str:
    """Compute a deterministic cache key from source image bytes and crop/rembg settings."""
    file_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "image_sha256": file_hash,
        "auto_orient": crop_cfg.auto_orient,
        "rotate": crop_cfg.rotate,
        "trim_letterbox": crop_cfg.trim_letterbox,
        "crop_top_pad": round(crop_cfg.crop_top_pad, 4),
        "crop_bottom_pad": round(crop_cfg.crop_bottom_pad, 4),
        "crop_side_pad": round(crop_cfg.crop_side_pad, 4),
        "rembg_model": crop_cfg.rembg_model,
        "target_aspect": round(target_aspect, 4),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


class MaskCache:
    """Stores and loads intermediate cropped RGB + rembg alpha + landmarks on disk."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled

    def path_for(self, key: str) -> Path:
        return self.cache_dir / f"{key}.npz"

    def load(self, key: str) -> CachedPortrait | None:
        if not self.enabled:
            return None
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                return CachedPortrait(
                    rgb=data["rgb"].astype(np.uint8, copy=False),
                    raw_alpha=data["raw_alpha"].astype(np.float32, copy=False),
                    landmarks=data["landmarks"].astype(np.float32, copy=False),
                    rotation_applied=int(data["rotation_applied"][0]),
                )
        except Exception:
            return None

    def save(self, key: str, portrait: CachedPortrait) -> Path | None:
        if not self.enabled:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.path_for(key)
        tmp_path = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp_path,
            rgb=portrait.rgb.astype(np.uint8, copy=False),
            raw_alpha=portrait.raw_alpha.astype(np.float32, copy=False),
            landmarks=portrait.landmarks.astype(np.float32, copy=False),
            rotation_applied=np.array([portrait.rotation_applied], dtype=np.int32),
        )
        tmp_path.replace(path)
        return path
