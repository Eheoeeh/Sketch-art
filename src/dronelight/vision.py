"""Image loading, EXIF orientation, MediaPipe face cropping, and rembg segmentation."""

from __future__ import annotations

import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps

from dronelight.cache import CachedPortrait, MaskCache, compute_cache_key
from dronelight.config import CropConfig

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)

# Canonical MediaPipe indices for upright orientation check
_LEFT_EYE_CENTER_IDX = (33, 133, 159, 145)
_RIGHT_EYE_CENTER_IDX = (362, 263, 386, 374)
_MOUTH_CENTER_IDX = (13, 14, 78, 308)


@dataclass(slots=True)
class PreparedPortrait:
    """Cropped portrait RGB, feathered alpha mask, and cropped landmark coordinates."""

    rgb: NDArray[np.uint8]
    alpha: NDArray[np.float32]
    landmarks: NDArray[np.float32]
    rotation_applied: int
    from_cache: bool = False


def _ensure_env_dirs(cache_dir: Path) -> Path:
    """Ensure writable model & matplotlib config directories inside cache_dir."""
    models_dir = cache_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    if "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path(tempfile.gettempdir()) / "dronelight_mpl"
        mpl_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    if "U2NET_HOME" not in os.environ:
        user_u2net = Path.home() / ".u2net"
        if (user_u2net / "u2net.onnx").is_file():
            os.environ["U2NET_HOME"] = str(user_u2net)
        else:
            os.environ["U2NET_HOME"] = str(models_dir)
    return models_dir


def ensure_face_landmarker_model(models_dir: Path) -> Path:
    """Return path to `face_landmarker.task`, downloading it into cache if absent."""
    model_path = models_dir / "face_landmarker.task"
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = model_path.with_suffix(".tmp")
    urllib.request.urlretrieve(FACE_LANDMARKER_URL, tmp_path)
    tmp_path.replace(model_path)
    return model_path


def load_image_exif_corrected(image_path: Path) -> NDArray[np.uint8]:
    """Load an image file, apply EXIF orientation, and return RGB uint8 array."""
    with Image.open(image_path) as img:
        transposed = ImageOps.exif_transpose(img)
        rgb = transposed.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def trim_black_letterbox(rgb: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Trim uniform near-black outer letterbox bars (e.g. phone screenshots) vectorially."""
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return rgb

    max_trim_y = int(h * 0.35)
    max_trim_x = int(w * 0.35)

    row_max = rgb.max(axis=(1, 2))
    row_std = rgb.std(axis=(1, 2))
    is_black_row = (row_max < 18) & (row_std < 6.0)

    y0 = 0
    while y0 < max_trim_y and is_black_row[y0]:
        y0 += 1
    y1 = h
    while (h - y1) < max_trim_y and is_black_row[y1 - 1]:
        y1 -= 1

    col_max = rgb.max(axis=(0, 2))
    col_std = rgb.std(axis=(0, 2))
    is_black_col = (col_max < 18) & (col_std < 6.0)

    x0 = 0
    while x0 < max_trim_x and is_black_col[x0]:
        x0 += 1
    x1 = w
    while (w - x1) < max_trim_x and is_black_col[x1 - 1]:
        x1 -= 1

    if y1 - y0 >= 32 and x1 - x0 >= 32:
        return rgb[y0:y1, x0:x1]
    return rgb


def rotate_image_cw(rgb: NDArray[np.uint8], degrees_cw: int) -> NDArray[np.uint8]:
    """Rotate an RGB image clockwise by 0, 90, 180, or 270 degrees."""
    deg = degrees_cw % 360
    if deg == 0:
        return rgb
    if deg == 90:
        return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(rgb, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported rotation degrees: {degrees_cw}")


def _detect_landmarks_mp(
    rgb: NDArray[np.uint8],
    model_path: Path,
) -> NDArray[np.float32] | None:
    """Detect facial landmarks `(N, 2)` in pixel coordinates using MediaPipe FaceLandmarker."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.35,
        min_face_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    h, w = rgb.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    with mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return None

    lm_list = result.face_landmarks[0]
    coords = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
    return coords


def _is_face_upright(landmarks: NDArray[np.float32]) -> bool:
    """Check whether eye-to-mouth vector points downward in image coordinates."""
    if len(landmarks) < 390:
        return True
    eye_pts = landmarks[list(_LEFT_EYE_CENTER_IDX + _RIGHT_EYE_CENTER_IDX)]
    mouth_pts = landmarks[list(_MOUTH_CENTER_IDX)]
    eye_center = eye_pts.mean(axis=0)
    mouth_center = mouth_pts.mean(axis=0)
    dx = float(mouth_center[0] - eye_center[0])
    dy = float(mouth_center[1] - eye_center[1])
    return dy > abs(dx) * 0.75


def _infer_upright_rotation(landmarks: NDArray[np.float32]) -> int:
    """Infer clockwise rotation (0/90/180/270) needed to bring detected landmarks upright."""
    eye_pts = landmarks[list(_LEFT_EYE_CENTER_IDX + _RIGHT_EYE_CENTER_IDX)]
    mouth_pts = landmarks[list(_MOUTH_CENTER_IDX)]
    eye_center = eye_pts.mean(axis=0)
    mouth_center = mouth_pts.mean(axis=0)
    dx = float(mouth_center[0] - eye_center[0])
    dy = float(mouth_center[1] - eye_center[1])
    # In upright image, vector (dx, dy) points +y (down).
    if abs(dy) >= abs(dx):
        return 0 if dy >= 0 else 180
    # Mouth is to the left of eyes -> top of head is right -> rotate 270 CW (90 CCW).
    return 270 if dx < 0 else 90


def detect_and_orient(
    rgb: NDArray[np.uint8],
    model_path: Path,
    crop_cfg: CropConfig,
) -> tuple[NDArray[np.uint8], NDArray[np.float32], int]:
    """Detect face landmarks, rotating automatically if baked-in orientation is sideways."""
    if crop_cfg.rotate is not None:
        rotated = rotate_image_cw(rgb, crop_cfg.rotate)
        lm = _detect_landmarks_mp(rotated, model_path)
        return rotated, (lm if lm is not None else np.empty((0, 2), dtype=np.float32)), crop_cfg.rotate

    lm0 = _detect_landmarks_mp(rgb, model_path)
    if lm0 is not None:
        if _is_face_upright(lm0) or not crop_cfg.auto_orient:
            return rgb, lm0, 0
        # Detected sideways/inverted face: compute exact rotation and re-detect cleanly
        rot = _infer_upright_rotation(lm0)
        rotated = rotate_image_cw(rgb, rot)
        lm_rot = _detect_landmarks_mp(rotated, model_path)
        if lm_rot is not None:
            return rotated, lm_rot, rot

    if crop_cfg.auto_orient:
        for rot in (270, 90, 180):
            candidate = rotate_image_cw(rgb, rot)
            lm = _detect_landmarks_mp(candidate, model_path)
            if lm is not None and _is_face_upright(lm):
                return candidate, lm, rot

    return rgb, np.empty((0, 2), dtype=np.float32), 0


def compute_head_shoulders_crop_box(
    image_shape: tuple[int, int],
    landmarks: NDArray[np.float32],
    crop_cfg: CropConfig,
) -> tuple[int, int, int, int]:
    """Compute `(x0, y0, x1, y1)` crop bounds around head and shoulders with padding."""
    h, w = image_shape
    if len(landmarks) == 0:
        return 0, 0, w, h

    fx0 = float(landmarks[:, 0].min())
    fy0 = float(landmarks[:, 1].min())
    fx1 = float(landmarks[:, 0].max())
    fy1 = float(landmarks[:, 1].max())
    face_w = max(16.0, fx1 - fx0)
    face_h = max(16.0, fy1 - fy0)
    face_cx = 0.5 * (fx0 + fx1)

    y0 = int(max(0, np.floor(fy0 - crop_cfg.crop_top_pad * face_h)))
    y1 = int(min(h, np.ceil(fy1 + crop_cfg.crop_bottom_pad * face_h)))

    half_w = max(
        0.5 * face_w + crop_cfg.crop_side_pad * face_w,
        0.44 * (y1 - y0),
    )
    x0 = int(max(0, np.floor(face_cx - half_w)))
    x1 = int(min(w, np.ceil(face_cx + half_w)))

    if x1 - x0 < 32 or y1 - y0 < 32:
        return 0, 0, w, h
    return x0, y0, x1, y1


def remove_background_rembg(
    rgb: NDArray[np.uint8],
    model_name: str = "u2net",
) -> NDArray[np.float32]:
    """Run `rembg` segmentation to extract foreground alpha mask in `[0, 1]`."""
    import rembg

    session = rembg.new_session(model_name)
    pil_crop = Image.fromarray(rgb, mode="RGB")
    mask_img = rembg.remove(pil_crop, session=session, only_mask=True)
    alpha = np.asarray(mask_img.convert("L"), dtype=np.float32) / 255.0
    return np.clip(alpha, 0.0, 1.0)


def feather_portrait_mask(
    raw_alpha: NDArray[np.float32],
    feather_px: float,
    shoulder_fade: float,
) -> NDArray[np.float32]:
    """Feather mask edges cleanly and apply a soft fade along the bottom shoulder cut."""
    h, w = raw_alpha.shape
    mask = np.clip(raw_alpha, 0.0, 1.0).astype(np.float32, copy=True)

    # Remove tiny isolated specks without eating fine hair detail
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx((mask > 0.25).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    mask = mask * cv2.GaussianBlur(opened.astype(np.float32), (5, 5), sigmaX=1.0)

    if feather_px > 0.5:
        # Scale feather relative to 800px reference crop height for resolution consistency
        scaled_feather = feather_px * (max(h, w) / 800.0)
        sigma = max(0.5, scaled_feather * 0.45)
        ksize = int(2 * np.ceil(2.5 * sigma) + 1)

        # Inward-biased edge feather prevents bright wall halos bleeding into edge dots
        erode_r = max(1, int(round(sigma * 0.45)))
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1)
        )
        eroded = cv2.erode(mask, erode_kernel)
        blurred = cv2.GaussianBlur(eroded, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
        # Keep confident core intact while softly feathering boundary
        core = np.clip((mask - 0.85) / 0.15, 0.0, 1.0)
        mask = np.maximum(core * mask, np.minimum(mask, blurred * 1.15))
        mask = np.clip(mask, 0.0, 1.0)

    if shoulder_fade > 0.0:
        fade_rows = max(4, int(round(h * min(0.5, shoulder_fade))))
        t = np.linspace(1.0, 0.0, fade_rows, dtype=np.float32)
        # Smoothstep cosine roll-off
        ramp = 0.5 * (1.0 + np.cos(np.pi * (1.0 - t)))
        mask[h - fade_rows :, :] *= ramp[:, None]

    # Softly fade left/right crop boundaries when subject arms/shoulders extend past frame edges
    side_cols = max(4, int(round(w * 0.09)))
    if float(raw_alpha[:, :4].max()) > 0.15:
        t_l = np.linspace(0.0, 1.0, side_cols, dtype=np.float32)
        ramp_l = 0.5 * (1.0 - np.cos(np.pi * t_l))
        mask[:, :side_cols] *= ramp_l[None, :]
    if float(raw_alpha[:, -4:].max()) > 0.15:
        t_r = np.linspace(1.0, 0.0, side_cols, dtype=np.float32)
        ramp_r = 0.5 * (1.0 - np.cos(np.pi * t_r))
        mask[:, w - side_cols :] *= ramp_r[None, :]

    return np.clip(mask, 0.0, 1.0).astype(np.float32)


def prepare_portrait(
    image_path: Path,
    crop_cfg: CropConfig,
    target_aspect: float,
    cache_dir: str | Path,
    use_cache: bool = True,
) -> PreparedPortrait:
    """Load, orient, crop head+shoulders, segment background, and feather mask (with caching)."""
    cache_root = Path(cache_dir)
    models_dir = _ensure_env_dirs(cache_root)
    cache = MaskCache(cache_root, enabled=use_cache)
    cache_key = compute_cache_key(image_path, crop_cfg, target_aspect)

    cached = cache.load(cache_key)
    if cached is not None:
        feathered = feather_portrait_mask(
            cached.raw_alpha,
            feather_px=crop_cfg.feather_px,
            shoulder_fade=crop_cfg.shoulder_fade,
        )
        return PreparedPortrait(
            rgb=cached.rgb,
            alpha=feathered,
            landmarks=cached.landmarks,
            rotation_applied=cached.rotation_applied,
            from_cache=True,
        )

    rgb = load_image_exif_corrected(image_path)
    if crop_cfg.trim_letterbox:
        rgb = trim_black_letterbox(rgb)

    model_path = ensure_face_landmarker_model(models_dir)
    rgb, landmarks, rot_applied = detect_and_orient(rgb, model_path, crop_cfg)

    x0, y0, x1, y1 = compute_head_shoulders_crop_box(rgb.shape[:2], landmarks, crop_cfg)
    cropped_rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    cropped_lm = (
        (landmarks - np.array([x0, y0], dtype=np.float32)).astype(np.float32)
        if len(landmarks) > 0
        else landmarks
    )

    raw_alpha = remove_background_rembg(cropped_rgb, model_name=crop_cfg.rembg_model)

    cache.save(
        cache_key,
        CachedPortrait(
            rgb=cropped_rgb,
            raw_alpha=raw_alpha,
            landmarks=cropped_lm,
            rotation_applied=rot_applied,
        ),
    )

    feathered = feather_portrait_mask(
        raw_alpha,
        feather_px=crop_cfg.feather_px,
        shoulder_fade=crop_cfg.shoulder_fade,
    )
    return PreparedPortrait(
        rgb=cropped_rgb,
        alpha=feathered,
        landmarks=cropped_lm,
        rotation_applied=rot_applied,
        from_cache=False,
    )
