"""Skia 4K renderer with night sky gradient, city silhouette, and additive dual bloom."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray
import skia

from dronelight.config import RenderConfig, TextConfig, parse_hex_color
from dronelight.sampling import DotCloud


@dataclass(slots=True)
class BackgroundLayer:
    """Cached premultiplied BGRA background buffer."""

    width: int
    height: int
    bgra: NDArray[np.uint8]


def _skia_color(rgb: tuple[int, int, int], alpha: int = 255) -> int:
    return skia.ColorSetARGB(int(alpha), int(rgb[0]), int(rgb[1]), int(rgb[2]))


def create_background(
    width: int,
    height: int,
    render_cfg: RenderConfig,
    seed: int = 42,
) -> BackgroundLayer:
    """Render the near-black night sky gradient, subtle stars, and optional city silhouette."""
    bgra = np.zeros((height, width, 4), dtype=np.uint8)
    surface = skia.Surface.MakeRasterDirect(skia.ImageInfo.MakeN32Premul(width, height), bgra)
    canvas = surface.getCanvas()

    top_rgb = parse_hex_color(render_cfg.sky_top_color)
    bot_rgb = parse_hex_color(render_cfg.sky_bottom_color)
    mid_rgb = tuple(int(0.65 * t + 0.35 * b) for t, b in zip(top_rgb, bot_rgb))

    sky_shader = skia.GradientShader.MakeLinear(
        points=[skia.Point(0, 0), skia.Point(0, height)],
        colors=[_skia_color(top_rgb), _skia_color(mid_rgb), _skia_color(bot_rgb)],
        positions=[0.0, 0.62, 1.0],
    )
    canvas.drawPaint(skia.Paint(Shader=sky_shader))

    # Faint horizon atmospheric glow
    if render_cfg.sky_horizon_glow > 0:
        glow_alpha = int(np.clip(render_cfg.sky_horizon_glow * 255.0, 0, 120))
        horizon_y = height * 0.94
        glow_r = max(width, height) * 0.68
        radial = skia.GradientShader.MakeRadial(
            center=skia.Point(width * 0.5, horizon_y),
            radius=glow_r,
            colors=[
                _skia_color((38, 48, 86), glow_alpha),
                _skia_color((14, 18, 36), glow_alpha // 3),
                _skia_color((0, 0, 0), 0),
            ],
            positions=[0.0, 0.45, 1.0],
        )
        canvas.drawPaint(skia.Paint(Shader=radial, BlendMode=skia.BlendMode.kPlus))

    # Ultra-subtle distant night stars in upper sky
    rng = np.random.default_rng(seed + 17)
    n_stars = max(35, int((width * height) / 90_000))
    star_x = rng.uniform(0.0, width, size=n_stars)
    star_y = rng.uniform(0.0, height * 0.72, size=n_stars)
    star_r = rng.uniform(0.5, 1.35, size=n_stars) * (max(width, height) / 3840.0)
    star_a = rng.integers(18, 56, size=n_stars)
    star_paint = skia.Paint(AntiAlias=True)
    for sx, sy, sr, sa in zip(star_x, star_y, star_r, star_a):
        star_paint.setColor(skia.ColorSetARGB(int(sa), 210, 224, 255))
        canvas.drawCircle(float(sx), float(sy), float(max(0.45, sr)), star_paint)

    if render_cfg.city_silhouette:
        _draw_city_silhouette(canvas, width, height, render_cfg, seed=seed)

    surface.flushAndSubmit()
    return BackgroundLayer(width=width, height=height, bgra=bgra)


def generate_city_skyline_points(
    width: int,
    height: int,
    city_height_ratio: float,
    seed: int = 42,
) -> list[tuple[float, float]]:
    """Generate procedural `(x, y)` polygon vertices for the bottom city silhouette."""
    max_h = max(12.0, height * city_height_ratio)
    base_y = float(height)

    rng = np.random.default_rng(seed + 909)
    pts: list[tuple[float, float]] = [(0.0, base_y)]

    x = 0.0
    step_unit = max(8.0, width / 120.0)
    while x < width:
        b_w = float(rng.uniform(1.1, 3.8) * step_unit)
        b_h = float(rng.uniform(0.22, 0.92) * max_h)
        top_y = base_y - b_h
        next_x = min(float(width), x + b_w)

        style = int(rng.integers(0, 5))
        if style == 0 and b_w > step_unit * 2.0:
            tier_w = b_w * 0.22
            tier_h = b_h * 0.16
            pts.extend(
                [
                    (x, top_y + tier_h),
                    (x + tier_w, top_y + tier_h),
                    (x + tier_w, top_y),
                    (next_x - tier_w, top_y),
                    (next_x - tier_w, top_y + tier_h),
                    (next_x, top_y + tier_h),
                ]
            )
        elif style == 1 and b_h > max_h * 0.55:
            mid = 0.5 * (x + next_x)
            spire_w = max(1.5, width / 1400.0)
            spire_h = float(rng.uniform(0.15, 0.35) * max_h)
            pts.extend(
                [
                    (x, top_y),
                    (mid - spire_w, top_y),
                    (mid, max(base_y - max_h * 1.15, top_y - spire_h)),
                    (mid + spire_w, top_y),
                    (next_x, top_y),
                ]
            )
        elif style == 2:
            slant = float(rng.uniform(-0.14, 0.14) * max_h)
            pts.extend([(x, top_y), (next_x, top_y + slant)])
        else:
            pts.extend([(x, top_y), (next_x, top_y)])

        x = next_x + float(rng.uniform(0.0, 0.35) * step_unit)
        if x < width:
            gap_y = base_y - float(rng.uniform(0.14, 0.32) * max_h)
            pts.extend([(next_x, gap_y), (x, gap_y)])

    pts.append((float(width), base_y))
    return pts


def _draw_city_silhouette(
    canvas: skia.Canvas,
    width: int,
    height: int,
    render_cfg: RenderConfig,
    seed: int = 42,
) -> None:
    """Draw a crisp procedural cityscape silhouette across the bottom horizon."""
    city_rgb = parse_hex_color(render_cfg.city_color)
    pts = generate_city_skyline_points(width, height, render_cfg.city_height_ratio, seed=seed)

    path = skia.Path()
    path.moveTo(pts[0][0], pts[0][1])
    for px, py in pts[1:]:
        path.lineTo(px, py)
    path.close()

    paint = skia.Paint(Color=_skia_color(city_rgb, 255), AntiAlias=True)
    canvas.drawPath(path, paint)


def _draw_dot_cloud_onto_surface(
    canvas: skia.Canvas,
    cloud: DotCloud,
    alpha_mul: NDArray[np.float32] | None = None,
    hot_boost: float = 0.0,
    radius_scale: float = 1.0,
) -> None:
    """Draw a `DotCloud` onto a Skia canvas using anti-aliased circles."""
    if len(cloud) == 0:
        return

    alphas = cloud.opacities if alpha_mul is None else (cloud.opacities * alpha_mul)
    active = alphas > 0.01
    if not np.any(active):
        return

    pos = cloud.positions[active]
    radii = cloud.radii[active] * radius_scale
    cols = cloud.colors[active].astype(np.float32)
    a_u8 = np.clip(np.round(alphas[active] * 255.0), 0, 255).astype(np.uint32)

    if hot_boost > 0.0:
        # Shift core RGB slightly hotter toward incandescent white (#FFFDF7)
        hot_target = np.array([255.0, 251.0, 244.0], dtype=np.float32)
        cols = cols * (1.0 - hot_boost) + hot_target[None, :] * hot_boost

    cols_u8 = np.clip(np.round(cols), 0, 255).astype(np.uint32)
    # Pack ARGB ints vectorized in NumPy to minimize per-dot Python overhead
    argb_ints = (
        (a_u8 << 24)
        | (cols_u8[:, 0] << 16)
        | (cols_u8[:, 1] << 8)
        | cols_u8[:, 2]
    ).tolist()

    paint = skia.Paint(AntiAlias=True, BlendMode=skia.BlendMode.kPlus)
    xs = pos[:, 0].tolist()
    ys = pos[:, 1].tolist()
    rs = radii.tolist()

    for x, y, r, color_int in zip(xs, ys, rs, argb_ints):
        paint.setColor(color_int)
        canvas.drawCircle(x, y, r, paint)


def _scale_premul_bgra(buf: NDArray[np.uint8], factor: float) -> NDArray[np.uint8]:
    """Scale premultiplied BGRA buffer brightness vectorially."""
    if abs(factor - 1.0) < 1e-4:
        return buf
    return np.clip(buf.astype(np.float32) * factor, 0.0, 255.0).astype(np.uint8)


def render_frame_bgra(
    bg: BackgroundLayer,
    portrait_dots: DotCloud,
    text_dots: DotCloud,
    render_cfg: RenderConfig,
    text_cfg: TextConfig,
    *,
    scale: float,
    portrait_alpha_mul: NDArray[np.float32] | None = None,
    text_alpha_mul: NDArray[np.float32] | None = None,
    use_skia_blur: bool = True,
) -> NDArray[np.uint8]:
    """Render sharp core dots plus small and large additive Gaussian bloom layers onto `bg`."""
    w, h = bg.width, bg.height
    info = skia.ImageInfo.MakeN32Premul(w, h)

    # 1. Sharp core dots drawn via Skia (hotter white centers for crisp LED look)
    portrait_core_buf = np.zeros((h, w, 4), dtype=np.uint8)
    p_surf = skia.Surface.MakeRasterDirect(info, portrait_core_buf)
    _draw_dot_cloud_onto_surface(
        p_surf.getCanvas(),
        portrait_dots,
        alpha_mul=portrait_alpha_mul,
        hot_boost=render_cfg.core_hot_boost,
        radius_scale=1.0,
    )
    p_surf.flushAndSubmit()

    text_core_buf = np.zeros((h, w, 4), dtype=np.uint8)
    if len(text_dots) > 0:
        t_surf = skia.Surface.MakeRasterDirect(info, text_core_buf)
        _draw_dot_cloud_onto_surface(
            t_surf.getCanvas(),
            text_dots,
            alpha_mul=text_alpha_mul,
            hot_boost=min(0.65, render_cfg.core_hot_boost * 1.15),
            radius_scale=1.0,
        )
        t_surf.flushAndSubmit()

    core_buf = cv2.add(portrait_core_buf, text_core_buf)

    # 2. Bloom source uses pure warm dot hues (hot_boost=0) so glow halos retain rich #FFE9C4 warmth
    if render_cfg.core_hot_boost > 0.0:
        portrait_bloom_buf = np.zeros((h, w, 4), dtype=np.uint8)
        pb_surf = skia.Surface.MakeRasterDirect(info, portrait_bloom_buf)
        _draw_dot_cloud_onto_surface(
            pb_surf.getCanvas(),
            portrait_dots,
            alpha_mul=portrait_alpha_mul,
            hot_boost=0.0,
            radius_scale=1.08,
        )
        pb_surf.flushAndSubmit()

        text_bloom_buf = np.zeros((h, w, 4), dtype=np.uint8)
        if len(text_dots) > 0:
            tb_surf = skia.Surface.MakeRasterDirect(info, text_bloom_buf)
            _draw_dot_cloud_onto_surface(
                tb_surf.getCanvas(),
                text_dots,
                alpha_mul=text_alpha_mul,
                hot_boost=0.0,
                radius_scale=1.12,
            )
            tb_surf.flushAndSubmit()
    else:
        portrait_bloom_buf = portrait_core_buf
        text_bloom_buf = text_core_buf

    bloom_src = cv2.add(
        _scale_premul_bgra(portrait_bloom_buf, max(0.0, render_cfg.glow)),
        _scale_premul_bgra(text_bloom_buf, max(0.0, text_cfg.text_glow)),
    )

    sm_sigma = max(0.5, render_cfg.small_bloom_sigma * scale)
    lg_sigma = max(1.0, render_cfg.large_bloom_sigma * scale)
    sm_alpha = float(np.clip(render_cfg.small_bloom_alpha, 0.0, 2.5))
    lg_alpha = float(np.clip(render_cfg.large_bloom_alpha, 0.0, 2.5))

    out_buf = bg.bgra.copy()

    if use_skia_blur:
        out_surf = skia.Surface.MakeRasterDirect(info, out_buf)
        out_canvas = out_surf.getCanvas()
        lin = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone)

        bloom_img = skia.Image.fromarray(
            bloom_src,
            skia.ColorType.kBGRA_8888_ColorType,
            skia.AlphaType.kPremul_AlphaType,
        )

        # Small bloom on 1/2 resolution Skia surface
        w2, h2 = max(16, w // 2), max(16, h // 2)
        s2 = skia.Surface.MakeRasterN32Premul(w2, h2)
        s2.getCanvas().drawImageRect(bloom_img, skia.Rect.MakeWH(w2, h2), lin)
        s2_img = s2.makeImageSnapshot()

        s2_blur = skia.Surface.MakeRasterN32Premul(w2, h2)
        s2_blur.getCanvas().drawImage(
            s2_img,
            0,
            0,
            lin,
            skia.Paint(ImageFilter=skia.ImageFilters.Blur(sm_sigma * 0.5, sm_sigma * 0.5)),
        )

        # Large bloom on 1/4 resolution Skia surface
        w4, h4 = max(16, w // 4), max(16, h // 4)
        s4 = skia.Surface.MakeRasterN32Premul(w4, h4)
        s4.getCanvas().drawImageRect(s2_img, skia.Rect.MakeWH(w4, h4), lin)
        s4_blur = skia.Surface.MakeRasterN32Premul(w4, h4)
        s4_blur.getCanvas().drawImage(
            s4.makeImageSnapshot(),
            0,
            0,
            lin,
            skia.Paint(ImageFilter=skia.ImageFilters.Blur(lg_sigma * 0.25, lg_sigma * 0.25)),
        )

        lg_paint = skia.Paint(BlendMode=skia.BlendMode.kPlus)
        lg_paint.setAlpha(int(np.clip(lg_alpha * 255.0, 0, 255)))
        out_canvas.drawImageRect(
            s4_blur.makeImageSnapshot(), skia.Rect.MakeWH(w, h), lin, lg_paint
        )

        sm_paint = skia.Paint(BlendMode=skia.BlendMode.kPlus)
        sm_paint.setAlpha(int(np.clip(sm_alpha * 255.0, 0, 255)))
        out_canvas.drawImageRect(
            s2_blur.makeImageSnapshot(), skia.Rect.MakeWH(w, h), lin, sm_paint
        )

        core_img = skia.Image.fromarray(
            core_buf,
            skia.ColorType.kBGRA_8888_ColorType,
            skia.AlphaType.kPremul_AlphaType,
        )
        out_canvas.drawImage(core_img, 0, 0, lin, skia.Paint(BlendMode=skia.BlendMode.kPlus))
        out_surf.flushAndSubmit()
    else:
        # High-throughput vectorized dual Gaussian bloom for multi-frame MP4 rendering
        w2, h2 = max(16, w // 2), max(16, h // 2)
        w4, h4 = max(16, w // 4), max(16, h // 4)
        half = cv2.resize(bloom_src, (w2, h2), interpolation=cv2.INTER_AREA)
        sm_blur = cv2.GaussianBlur(half, (0, 0), sigmaX=max(0.3, sm_sigma * 0.5))
        quarter = cv2.resize(half, (w4, h4), interpolation=cv2.INTER_AREA)
        lg_blur = cv2.GaussianBlur(quarter, (0, 0), sigmaX=max(0.3, lg_sigma * 0.25))

        sm_up = cv2.resize(sm_blur, (w, h), interpolation=cv2.INTER_LINEAR)
        lg_up = cv2.resize(lg_blur, (w, h), interpolation=cv2.INTER_LINEAR)

        cv2.addWeighted(out_buf, 1.0, lg_up, lg_alpha, 0.0, dst=out_buf)
        cv2.addWeighted(out_buf, 1.0, sm_up, sm_alpha, 0.0, dst=out_buf)
        cv2.add(out_buf, core_buf, dst=out_buf)

    out_buf[:, :, 3] = 255
    return out_buf


def save_bgra_image(bgra: NDArray[np.uint8], output_path: str | bytes | object) -> None:
    """Save a BGRA image buffer to PNG/JPEG using Pillow."""
    from pathlib import Path
    from PIL import Image

    path = Path(str(output_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = bgra[:, :, 2::-1]
    Image.fromarray(rgb, mode="RGB").save(path)
