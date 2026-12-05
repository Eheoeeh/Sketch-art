"""Vectorized portrait tone enhancement and MediaPipe-landmark face boost."""

from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from dronelight.config import EnhanceConfig

# Official MediaPipe FaceLandmarksConnections point sets for facial features
LEFT_EYE_INDICES = (249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466)
RIGHT_EYE_INDICES = (7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246)
LEFT_EYEBROW_INDICES = (276, 282, 283, 285, 293, 295, 296, 300, 334, 336)
RIGHT_EYEBROW_INDICES = (46, 52, 53, 55, 63, 65, 66, 70, 105, 107)
NOSE_INDICES = (
    1, 2, 4, 5, 6, 19, 45, 48, 64, 94, 97, 98,
    115, 168, 195, 197, 220, 275, 278, 294, 326, 327, 344, 440,
)
LIPS_INDICES = (
    0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95,
    146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312,
    314, 317, 318, 321, 324, 375, 402, 405, 409, 415,
)


def build_landmark_feature_mask(
    shape: tuple[int, int],
    landmarks: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Create a smooth `[0, 1]` ROI mask covering eyes, eyebrows, nose, and lips."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.float32)
    if len(landmarks) < 468:
        return mask

    # Scale padding proportionally to face height
    face_h = max(24.0, float(landmarks[:, 1].max() - landmarks[:, 1].min()))
    pad_px = max(3, int(round(face_h * 0.045)))

    feature_groups = (
        LEFT_EYE_INDICES,
        RIGHT_EYE_INDICES,
        LEFT_EYEBROW_INDICES,
        RIGHT_EYEBROW_INDICES,
        NOSE_INDICES,
        LIPS_INDICES,
    )

    binary = np.zeros((h, w), dtype=np.uint8)
    for idxs in feature_groups:
        pts = np.round(landmarks[list(idxs)]).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.fillConvexPoly(binary, hull, 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_px + 1, 2 * pad_px + 1))
    dilated = cv2.dilate(binary, kernel)

    sigma = max(1.5, face_h * 0.04)
    ksize = int(2 * np.ceil(2.5 * sigma) + 1)
    mask = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (ksize, ksize), sigmaX=sigma)
    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def enhance_portrait_luminance(
    rgb: NDArray[np.uint8],
    alpha: NDArray[np.float32],
    landmarks: NDArray[np.float32],
    cfg: EnhanceConfig,
) -> NDArray[np.float32]:
    """Enhance portrait into a high-contrast drone-ready `[0, 1]` luminance map.

    Steps:
    1. Perceptual grayscale conversion
    2. Edge-preserving bilateral denoise
    3. Global CLAHE contrast normalization
    4. Landmark-guided local contrast & detail boost ("face boost")
    5. Gamma + S-curve tone curve, shadow lift, and subtle silhouette rim inside `alpha`
    """
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Bilateral denoise smooths skin compression artifacts while preserving facial edges
    if cfg.bilateral_d > 0:
        denoised_u8 = cv2.bilateralFilter(
            gray_u8,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        )
    else:
        denoised_u8 = gray_u8

    grid_size = max(2, int(cfg.clahe_grid))
    clahe = cv2.createCLAHE(clipLimit=max(0.5, cfg.clahe_clip), tileGridSize=(grid_size, grid_size))
    global_u8 = clahe.apply(denoised_u8)
    base_f = global_u8.astype(np.float32) / 255.0

    # Face boost: stronger local CLAHE + unsharp micro-contrast over eyes, brows, nose & lips
    if cfg.face_boost > 0.0 and len(landmarks) >= 468:
        feature_mask = build_landmark_feature_mask(gray_u8.shape, landmarks)
        face_clahe = cv2.createCLAHE(
            clipLimit=max(1.0, cfg.face_boost_clip),
            tileGridSize=(max(4, grid_size + 4), max(4, grid_size + 4)),
        )
        local_f = face_clahe.apply(denoised_u8).astype(np.float32) / 255.0

        # Subtle unsharp mask emphasizes eyelashes, pupils, brow hair, and lip contours
        h, w = gray_u8.shape
        blur_sigma = max(1.0, min(h, w) * 0.008)
        ksize = int(2 * np.ceil(2.5 * blur_sigma) + 1)
        low_freq = cv2.GaussianBlur(local_f, (ksize, ksize), sigmaX=blur_sigma)
        boosted_f = np.clip(local_f + 0.55 * (local_f - low_freq), 0.0, 1.0)

        weight = np.clip(cfg.face_boost * feature_mask, 0.0, 1.0)
        luminance = base_f * (1.0 - weight) + boosted_f * weight
    else:
        luminance = base_f

    # Gamma + S-curve tone mapping
    luminance = np.clip(luminance, 0.0, 1.0)
    if cfg.gamma != 1.0:
        luminance = np.power(luminance, cfg.gamma)

    if cfg.contrast != 1.0:
        # Smooth centered sigmoid-style S-curve around 0.5
        shifted = luminance - 0.5
        luminance = np.clip(0.5 + shifted * cfg.contrast, 0.0, 1.0)

    # Gentle shadow lift ensures dark hair/clothing keep delicate structural dots
    if cfg.shadow_lift > 0.0:
        luminance = cfg.shadow_lift + (1.0 - cfg.shadow_lift) * luminance

    # Subtle inner rim contour along silhouette mask boundary frames dark hair against night sky
    if cfg.edge_rim > 0.0:
        rim_sigma = max(2.0, min(alpha.shape) * 0.012)
        ksize = int(2 * np.ceil(2.5 * rim_sigma) + 1)
        alpha_blur = cv2.GaussianBlur(alpha, (ksize, ksize), sigmaX=rim_sigma)
        # Positive inside edge where alpha transitions from 0 -> 1
        rim = np.clip((alpha - alpha_blur) * 3.2, 0.0, 1.0)
        luminance = np.clip(luminance + cfg.edge_rim * rim, 0.0, 1.0)

    # Mask strictly by feathered alpha so background sky remains clean
    return np.clip(luminance * alpha, 0.0, 1.0).astype(np.float32)
