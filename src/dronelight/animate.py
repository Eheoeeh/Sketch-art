"""Vectorized animation choreography and MP4 export via imageio-ffmpeg."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import imageio_ffmpeg
import numpy as np
from numpy.typing import NDArray

from dronelight.config import AnimationConfig, RenderConfig, TextConfig
from dronelight.renderer import BackgroundLayer, render_frame_bgra
from dronelight.sampling import DotCloud


def compute_fade_order_normalized(
    positions: NDArray[np.float32],
    order: str,
    seed: int = 42,
) -> NDArray[np.float32]:
    """Compute normalized `[0, 1]` fade-in schedule offsets for a dot cloud."""
    n = len(positions)
    if n == 0:
        return np.empty((0,), dtype=np.float32)
    if n == 1:
        return np.zeros((1,), dtype=np.float32)

    xs = positions[:, 0]
    ys = positions[:, 1]
    nx = (xs - xs.min()) / max(1e-5, float(xs.max() - xs.min()))
    ny = (ys - ys.min()) / max(1e-5, float(ys.max() - ys.min()))

    if order == "sweep":
        # Bottom-to-top + slight left-to-right drone ascension sweep
        raw = (1.0 - ny) * 0.72 + nx * 0.28
    elif order == "radial":
        cx = 0.5 * (float(xs.min()) + float(xs.max()))
        cy = 0.5 * (float(ys.min()) + float(ys.max()))
        dist = np.hypot(xs - cx, ys - cy)
        raw = dist / max(1e-5, float(dist.max()))
    elif order == "random":
        rng = np.random.default_rng(seed + 505)
        raw = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    else:
        raise ValueError(f"Unsupported fade_order: {order!r}")

    r_min = float(raw.min())
    r_max = float(raw.max())
    return ((raw - r_min) / max(1e-6, r_max - r_min)).astype(np.float32)


def compute_frame_multipliers(
    t: float,
    fade_order_u: NDArray[np.float32],
    phases: NDArray[np.float32],
    freq_scales: NDArray[np.float32],
    *,
    fade_in_duration: float,
    dot_window: float,
    twinkle_amplitude: float,
    twinkle_speed: float,
    start_delay: float = 0.0,
) -> NDArray[np.float32]:
    """Evaluate vectorized fade-in and per-dot phase twinkle multipliers at time `t`."""
    if len(fade_order_u) == 0:
        return np.empty((0,), dtype=np.float32)

    effective_span = max(0.05, fade_in_duration - dot_window)
    t_start = start_delay + fade_order_u * effective_span
    progress = np.clip((t - t_start) / max(1e-4, dot_window), 0.0, 1.0)
    # Smoothstep ease-in-out
    fade = progress * progress * (3.0 - 2.0 * progress)

    twinkle = 1.0 + twinkle_amplitude * np.sin(twinkle_speed * freq_scales * t + phases)
    return np.clip(fade * twinkle, 0.0, 1.25).astype(np.float32)


def render_animation_mp4(
    output_path: str | Path,
    bg: BackgroundLayer,
    portrait_dots: DotCloud,
    text_dots: DotCloud,
    render_cfg: RenderConfig,
    text_cfg: TextConfig,
    anim_cfg: AnimationConfig,
    *,
    scale: float,
    seed: int = 42,
    progress_cb: Callable[[int, int], None] | None = None,
) -> Path:
    """Render fade-in + twinkle drone animation and stream directly to MP4."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fps = int(anim_cfg.fps)
    total_frames = max(2, int(round(anim_cfg.duration * fps)))
    fade_dur = min(anim_cfg.fade_in_duration, anim_cfg.duration * 0.85)
    dot_window = max(0.18, min(0.75, fade_dur * 0.35))

    rng = np.random.default_rng(seed + 303)
    p_order = compute_fade_order_normalized(portrait_dots.positions, anim_cfg.fade_order, seed=seed)
    p_phases = rng.uniform(0.0, 2.0 * np.pi, size=len(portrait_dots)).astype(np.float32)
    p_freqs = rng.uniform(0.80, 1.25, size=len(portrait_dots)).astype(np.float32)

    # Text sweeps crisply left-to-right during the second half of the portrait fade-in
    t_order = compute_fade_order_normalized(
        np.column_stack((text_dots.positions[:, 0], np.zeros(len(text_dots), dtype=np.float32)))
        if len(text_dots) > 0
        else np.empty((0, 2), dtype=np.float32),
        order="sweep",
        seed=seed + 1,
    )
    t_phases = rng.uniform(0.0, 2.0 * np.pi, size=len(text_dots)).astype(np.float32)
    t_freqs = rng.uniform(0.85, 1.18, size=len(text_dots)).astype(np.float32)
    text_start_delay = fade_dur * 0.35
    text_fade_dur = max(0.35, fade_dur * 0.65)
    text_window = max(0.15, min(0.45, text_fade_dur * 0.45))

    # Even dimensions required by H.264 yuv420p
    enc_w = bg.width & ~1
    enc_h = bg.height & ~1

    writer = imageio_ffmpeg.write_frames(
        str(out_path),
        size=(enc_w, enc_h),
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        fps=fps,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="warning",
    )
    writer.send(None)
    try:
        for frame_idx in range(total_frames):
            t = frame_idx / float(fps)
            p_mul = compute_frame_multipliers(
                t,
                p_order,
                p_phases,
                p_freqs,
                fade_in_duration=fade_dur,
                dot_window=dot_window,
                twinkle_amplitude=anim_cfg.twinkle_amplitude,
                twinkle_speed=anim_cfg.twinkle_speed,
                start_delay=0.0,
            )
            t_mul = compute_frame_multipliers(
                t,
                t_order,
                t_phases,
                t_freqs,
                fade_in_duration=text_fade_dur,
                dot_window=text_window,
                twinkle_amplitude=anim_cfg.twinkle_amplitude * 0.55,
                twinkle_speed=anim_cfg.twinkle_speed,
                start_delay=text_start_delay,
            )

            bgra = render_frame_bgra(
                bg,
                portrait_dots,
                text_dots,
                render_cfg,
                text_cfg,
                scale=scale,
                portrait_alpha_mul=p_mul,
                text_alpha_mul=t_mul,
                use_skia_blur=False,
            )
            rgb = cv2.cvtColor(bgra[:enc_h, :enc_w], cv2.COLOR_BGRA2RGB)
            writer.send(rgb)
            if progress_cb is not None:
                progress_cb(frame_idx + 1, total_frames)
    finally:
        writer.close()

    return out_path
