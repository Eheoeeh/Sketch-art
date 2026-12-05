"""Typer CLI entrypoint for DroneLight."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
import yaml
from rich.console import Console
from rich.progress import Progress

from dronelight.config import DroneLightConfig, list_builtin_presets
from dronelight.pipeline import run_pipeline
from dronelight.server import run_server

app = typer.Typer(
    name="dronelight",
    help="Turn a portrait photo into a 4K drone-light-show dot portrait or MP4 animation.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


@app.command()
def render(
    input_image: Annotated[
        Optional[Path],
        typer.Argument(help="Path to the input portrait photo."),
    ] = None,
    output: Annotated[
        Optional[Path],
        typer.Option("-o", "--output", help="Output PNG or MP4 file path."),
    ] = None,
    preset: Annotated[
        str,
        typer.Option("-p", "--preset", help="Built-in preset name (classic, soft, dense) or YAML file."),
    ] = "classic",
    list_presets: Annotated[
        bool,
        typer.Option("--list-presets", help="List available built-in presets and exit."),
    ] = False,
    orientation: Annotated[
        Optional[str],
        typer.Option("--orientation", help="Canvas orientation: 'landscape' (3840x2160) or 'portrait' (2160x3840)."),
    ] = None,
    preview: Annotated[
        bool,
        typer.Option("--preview", help="Render fast at low resolution (25% scale)."),
    ] = False,
    mode: Annotated[
        Optional[str],
        typer.Option("--mode", help="Dot layout mode: 'grid' or 'stipple'."),
    ] = None,
    spacing: Annotated[
        Optional[float],
        typer.Option("--spacing", help="Dot spacing in 4K pixels."),
    ] = None,
    grid_angle: Annotated[
        Optional[float],
        typer.Option("--grid-angle", help="Grid rotation angle in degrees."),
    ] = None,
    threshold: Annotated[
        Optional[float],
        typer.Option("--threshold", help="Minimum brightness threshold [0, 1) to keep a dot."),
    ] = None,
    dot_radius: Annotated[
        Optional[float],
        typer.Option("--dot-radius", help="Base dot core radius in 4K pixels."),
    ] = None,
    glow: Annotated[
        Optional[float],
        typer.Option("--glow", help="Portrait glow intensity multiplier."),
    ] = None,
    face_boost: Annotated[
        Optional[float],
        typer.Option("--face-boost", help="Landmark contrast boost around eyes, brows, nose & lips."),
    ] = None,
    base_color: Annotated[
        Optional[str],
        typer.Option("--base-color", help="Warm base dot hex color (default #FFE9C4)."),
    ] = None,
    cool_color: Annotated[
        Optional[str],
        typer.Option("--cool-color", help="Cool accent hex color for subtle gradient."),
    ] = None,
    text: Annotated[
        Optional[str],
        typer.Option("--text", help="Bottom-left dot-matrix label text (pass '' to omit)."),
    ] = None,
    font: Annotated[
        Optional[str],
        typer.Option("--font", help="Font path (.ttf/.otf) or font family name for text label."),
    ] = None,
    text_grid: Annotated[
        Optional[str],
        typer.Option("--text-grid", help="Text dot grid density: 'same' or 'finer'."),
    ] = None,
    text_glow: Annotated[
        Optional[float],
        typer.Option("--text-glow", help="Glow multiplier for the text label."),
    ] = None,
    text_color: Annotated[
        Optional[str],
        typer.Option("--text-color", help="Hex color for the dotted text label."),
    ] = None,
    city: Annotated[
        Optional[bool],
        typer.Option("--city/--no-city", help="Include or hide bottom city skyline silhouette."),
    ] = None,
    rotate: Annotated[
        Optional[int],
        typer.Option("--rotate", help="Explicit clockwise rotation override (0, 90, 180, 270)."),
    ] = None,
    animate: Annotated[
        bool,
        typer.Option("--animate", help="Export animated MP4 with fade-in and per-dot twinkle."),
    ] = False,
    fps: Annotated[
        Optional[int],
        typer.Option("--fps", help="Animation frames per second (e.g. 30 or 60)."),
    ] = None,
    duration: Annotated[
        Optional[float],
        typer.Option("--duration", help="Animation duration in seconds."),
    ] = None,
    fade_order: Annotated[
        Optional[str],
        typer.Option("--fade-order", help="Animation fade-in order: 'sweep', 'radial', or 'random'."),
    ] = None,
    seed: Annotated[
        Optional[int],
        typer.Option("--seed", help="Random seed for stippling, jitter, and twinkle phases."),
    ] = None,
    cache_dir: Annotated[
        Optional[Path],
        typer.Option("--cache-dir", help="Directory for cached intermediate masks and models."),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Disable loading/saving cached intermediate masks."),
    ] = False,
    save_config: Annotated[
        Optional[Path],
        typer.Option("--save-config", help="Write the effective YAML preset config to this path."),
    ] = None,
    serve: Annotated[
        bool,
        typer.Option("--serve", help="Start interactive localhost WebGL viewer with dramatic reveal & dot-by-dot hover."),
    ] = False,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address for --serve localhost server."),
    ] = "127.0.0.1",
    port: Annotated[
        int,
        typer.Option("--port", help="Port number for --serve localhost server."),
    ] = 8765,
    open_browser: Annotated[
        bool,
        typer.Option("--open/--no-open", help="Automatically open the localhost URL in your browser."),
    ] = False,
) -> None:
    """Generate a drone-light-show dot portrait (PNG), animation (MP4), or interactive localhost show."""
    if list_presets:
        names = list_builtin_presets()
        console.print("[bold]Available presets:[/bold] " + ", ".join(names))
        raise typer.Exit(code=0)

    # Support `dronelight serve` as a convenient alias for `dronelight --serve`
    if input_image is not None and str(input_image) == "serve" and not input_image.exists():
        serve = True
        input_image = None

    if input_image is None and not serve:
        console.print("[red]Error:[/red] Missing argument 'INPUT_IMAGE' (or pass --serve).")
        raise typer.Exit(code=2)

    try:
        cfg = DroneLightConfig.from_yaml(preset)
    except Exception as exc:
        console.print(f"[red]Failed to load preset {preset!r}:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    # Apply explicit CLI overrides cleanly over preset defaults
    if orientation is not None:
        cfg.canvas.orientation = orientation  # type: ignore[assignment]
    if preview:
        cfg.canvas.preview = True
    if mode is not None:
        cfg.layout.mode = mode  # type: ignore[assignment]
    if spacing is not None:
        cfg.layout.spacing = spacing
    if grid_angle is not None:
        cfg.layout.grid_angle = grid_angle
    if threshold is not None:
        cfg.sampling.threshold = threshold
    if dot_radius is not None:
        cfg.sampling.dot_radius = dot_radius
    if glow is not None:
        cfg.render.glow = glow
    if face_boost is not None:
        cfg.enhance.face_boost = face_boost
    if base_color is not None:
        cfg.render.base_color = base_color
    if cool_color is not None:
        cfg.render.cool_color = cool_color
    if text is not None:
        cfg.text.text = text
    if font is not None:
        cfg.text.font = font
    if text_grid is not None:
        cfg.text.text_grid = text_grid  # type: ignore[assignment]
    if text_glow is not None:
        cfg.text.text_glow = text_glow
    if text_color is not None:
        cfg.text.text_color = text_color
    if city is not None:
        cfg.render.city_silhouette = city
    if rotate is not None:
        cfg.crop.rotate = rotate
    if animate:
        cfg.animation.animate = True
    if fps is not None:
        cfg.animation.fps = fps
    if duration is not None:
        cfg.animation.duration = duration
    if fade_order is not None:
        cfg.animation.fade_order = fade_order  # type: ignore[assignment]
    if seed is not None:
        cfg.layout.seed = seed
    if cache_dir is not None:
        cfg.cache_dir = str(cache_dir)
    if no_cache:
        cfg.use_cache = False

    try:
        cfg.validate()
    except ValueError as exc:
        console.print(f"[red]Invalid configuration:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if save_config is not None:
        save_config.parent.mkdir(parents=True, exist_ok=True)
        save_config.write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8")

    if serve:
        preset_label = preset if not Path(preset).is_file() else Path(preset).stem
        run_server(
            workspace_dir=Path.cwd(),
            base_config=cfg,
            preset_name=preset_label,
            default_image=input_image,
            host=host,
            port=port,
            open_browser=open_browser,
        )
        return

    assert input_image is not None
    if cfg.animation.animate:
        with Progress() as progress:
            task = progress.add_task("Rendering drone animation", total=100)

            def _on_progress(done: int, total: int) -> None:
                progress.update(task, completed=done, total=total)

            result = run_pipeline(input_image, output, cfg, progress_cb=_on_progress)
    else:
        result = run_pipeline(input_image, output, cfg)

    cache_note = "cache hit" if result.from_cache else "fresh segmentation"
    console.print(
        f"[green]Done[/green] -> [bold]{result.output_path}[/bold] "
        f"({result.width}x{result.height}, "
        f"{result.portrait_dot_count} portrait dots, "
        f"{result.text_dot_count} text dots, "
        f"rot={result.rotation_applied}deg, "
        f"landmarks={result.landmarks_detected}, {cache_note})"
    )


if __name__ == "__main__":
    app()
