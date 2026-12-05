# DroneLight

**DroneLight** transforms portrait photos into 4K drone-light-show dot portraits, animated MP4 light shows, and an interactive WebGL2 localhost experience: warm-white glowing LED dots suspended over a near-black midnight sky, a procedural city horizon silhouette, and a glowing dot-matrix label at the bottom left.

---

## Features

- **Automatic Orientation & Framing**: Fixes EXIF rotation (`ImageOps.exif_transpose`), strips black letterbox bars, detects 478 MediaPipe FaceLandmarker landmarks (including automatic 90°/180°/270° upright correction when EXIF is stripped), and crops cleanly to head and shoulders.
- **Matte Segmentation & Soft Dissolve**: Removes backgrounds with `rembg` (`u2net`), cleans specks, applies inward-biased Gaussian edge feathering, and softly fades cropped bottom/side edges into the night sky.
- **Tone Enhancement & Landmark "Face Boost"**: Vectorized perceptual grayscale, bilateral denoising, global CLAHE, local landmark-guided contrast boost around eyes, eyebrows, nose, and lips, gamma/S-curve tone mapping, and subtle silhouette rim lighting.
- **Dual Dot Placement Modes**:
  - `grid`: Regular 2D lattice, optionally rotated (`--grid-angle`), with configurable `--spacing`.
  - `stipple`: Vectorized density-weighted Lloyd/Voronoi stippling (`scipy.spatial.cKDTree` + `np.bincount`) with minimum inter-dot clearance.
- **Area-Averaged Sampling**: Pre-filtered Gaussian neighborhood sampling (`sample_brightness_area_averaged`) rather than single-pixel lookups, thresholding dim points and mapping brightness monotonically to opacity and radius.
- **Skia 4K Compositor**: Sharp incandescent dot cores plus two additive (`BlendMode.kPlus`) Gaussian bloom layers (small and large), warm-white `#FFE9C4` base with subtle warm-to-cool gradient and deterministic per-dot jitter, twilight sky gradient, and optional city skyline silhouette.
- **Dot-Matrix Text Label**: Renders custom labels (e.g. `"AARZOO"`) at the bottom-left using any system or `.ttf`/`.otf` font on either the same dot grid or a finer grid with bolder glow.
- **MP4 Animation (`--animate`)**: Supports `sweep`, `radial`, or `random` fade-in orders followed by per-dot phase-offset twinkling, streamed directly via `imageio-ffmpeg` at `30` or `60` fps.
- **Disk Caching & Fast Preview**: Caches expensive MediaPipe crops and `rembg` masks in `.dronelight_cache/` for rapid iteration, plus `--preview` for fast 25%-scale renders.

---

## Installation

Requires **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
```

> On first run, `mediapipe` (`face_landmarker.task`) and `rembg` (`u2net.onnx`) download and cache their model weights inside `.dronelight_cache/models/`.
>
> For full cross-platform instructions (Windows, macOS, and Linux) when cloning onto a new device, see [SETUP.md](SETUP.md).

---

## CLI Usage

Run via `uv run` or directly with the virtual environment Python (`python -m dronelight`):

```bash
# Launch interactive localhost WebGL viewer (dramatic slow-mo reveal + dot-by-dot cursor hover)
python -m dronelight --serve
# Or pre-load a specific portrait and auto-open your browser:
python -m dronelight photo.jpg --serve --open

# Fast low-res preview with the classic preset
python -m dronelight photo.jpg --preset classic --preview

# Full 4K landscape (3840x2160) with organic stippling
python -m dronelight photo.jpg --preset soft --text "AARZOO" -o out_4k.png

# Full 4K vertical portrait (2160x3840) with dense rotated grid
python -m dronelight photo.jpg --preset dense --orientation portrait --grid-angle 20 -o vertical_4k.png

# Animated MP4 (fade-in sweep + per-dot twinkle at 60 fps)
python -m dronelight photo.jpg --preset classic --animate --fps 60 --duration 6.0 --fade-order sweep -o show.mp4

# Custom font, custom warm/cool colors, and no city skyline
python -m dronelight photo.jpg --text "SKYLINE" --font "C:/Windows/Fonts/arialbd.ttf" --base-color "#FFE9C4" --cool-color "#BFE0FF" --no-city

# List built-in presets
python -m dronelight --list-presets
```

### Key CLI Options

| Flag | Description |
| :--- | :--- |
| `-p, --preset` | Built-in preset (`classic`, `soft`, `dense`) or path to a custom `.yaml` file |
| `-o, --output` | Output PNG or MP4 path |
| `--orientation` | `landscape` (`3840x2160`) or `portrait` (`2160x3840`) |
| `--preview` | Fast 25% resolution render (`960x540` or `540x960`) |
| `--mode` | `grid` or `stipple` |
| `--spacing`, `--grid-angle` | Dot spacing in 4K pixels and lattice rotation in degrees |
| `--threshold`, `--dot-radius` | Brightness cutoff `[0, 1)` and base core dot radius in 4K pixels |
| `--glow`, `--face-boost` | Bloom multiplier and facial-landmark contrast enhancement weight |
| `--base-color`, `--cool-color` | Warm base (`#FFE9C4`) and cool accent hex colors |
| `--text`, `--font`, `--text-grid`, `--text-glow`, `--text-color` | Dot-matrix label customization (`same` vs `finer` grid) |
| `--city / --no-city` | Toggle bottom cityscape silhouette |
| `--animate`, `--fps`, `--duration`, `--fade-order` | Export MP4 at `30` or `60` fps (`sweep`, `radial`, `random`) |
| `--serve`, `--host`, `--port`, `--open` | Start interactive localhost WebGL2 viewer (`http://127.0.0.1:8765`) |
| `--cache-dir`, `--no-cache` | Control intermediate mask cache location or bypass cache |
| `--save-config` | Export the merged effective YAML configuration |

---

## Presets

Three ready-to-use YAML presets live in [`presets/`](presets):

- **[`classic.yaml`](presets/classic.yaml)**: Balanced `grid` placement (`spacing: 18`), `#FFE9C4` warm-white dual bloom, `finer` dot-matrix label, and subtle city horizon.
- **[`soft.yaml`](presets/soft.yaml)**: Organic Voronoi/Lloyd `stipple` layout, softer contrast, gentler feathering, and wider atmospheric glow.
- **[`dense.yaml`](presets/dense.yaml)**: Tight `spacing: 12` rotated at `15°`, high facial landmark boost (`face_boost: 0.72`), crisp core dots, and `60 fps` animation default.

---

## Project Layout

```text
src/dronelight/
├── __init__.py
├── __main__.py
├── cli.py          # Typer CLI interface
├── config.py       # Typed dataclasses and YAML preset loader
├── cache.py        # SHA-256 disk cache for crops, masks, and landmarks
├── vision.py       # EXIF transpose, MediaPipe FaceLandmarker, rembg, feathering
├── enhance.py      # Grayscale, bilateral denoise, CLAHE, face boost, tone curve
├── layout.py       # Vectorized rotated grid & Lloyd/Voronoi stippling
├── sampling.py     # Area-averaged Gaussian sampling & dot attribute mapping
├── text_dots.py    # Skia text rasterization & dot-matrix sampling
├── renderer.py     # Skia 4K compositor, sky gradient, city silhouette, dual bloom
├── animate.py      # Vectorized sweep/radial/random fade & twinkle MP4 exporter
├── pipeline.py     # End-to-end orchestration
├── web_payload.py  # JSON dot-cloud serializer for interactive web playback
├── web_ui.py       # WebGL2 slow-motion reveal & dot-by-dot cursor physics UI
└── server.py       # Localhost HTTP server (/ , /api/dots, /api/portraits, /api/upload)
presets/            # classic.yaml, soft.yaml, dense.yaml
tests/              # Unit & integration tests (sampling, layout, config, pipeline)
```

---

## Running Tests

```bash
python -m pytest -v
```
