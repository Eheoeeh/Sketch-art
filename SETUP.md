# Setup & Usage on Another Device

Step-by-step guide to clone and run **DroneLight** on another machine (**Windows**, **macOS**, or **Linux**).

---

## 1. Prerequisites

- **Git**
- **`uv`** (`0.4+` recommended) — if not installed:
  - **Windows (PowerShell)**:
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```
  - **macOS / Linux**:
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```
  *(Requires **Python 3.11+**; `uv` will use your installed Python 3.11+ or install one automatically.)*

---

## 2. Clone & Install Dependencies

```bash
git clone https://github.com/Eheoeeh/Sketch-art.git
cd Sketch-art
uv sync
```

> **Windows note:** If `git clone` fails with `schannel: SEC_E_UNTRUSTED_ROOT`, run:
> ```powershell
> git -c http.sslbackend=openssl clone https://github.com/Eheoeeh/Sketch-art.git
> ```
> **First-run models:** The very first time you process a portrait, `dronelight` automatically downloads `face_landmarker.task` (~3.7 MB) and `u2net.onnx` (~176 MB) into `.dronelight_cache/models/`. After that, segmentation and mask caching work offline.

---

## 3. Run the Interactive Localhost Viewer

Start the local web server and open **http://127.0.0.1:8765**:

- **Cross-platform (`uv run`):**
  ```bash
  uv run dronelight --serve --open
  ```
- **Direct Python module (recommended on Windows if Application Control blocks `.venv\Scripts\*.exe`):**
  - **Windows**:
    ```powershell
    .venv\Scripts\python.exe -m dronelight --serve --open
    ```
  - **macOS / Linux**:
    ```bash
    .venv/bin/python -m dronelight --serve --open
    ```

Once open in your browser:
- Watch the slow-motion drone reveal (`R` to replay).
- Move your cursor across the portrait for dot-by-dot hover interaction.
- Use the **Controls** panel (`H` to hide/show) to switch presets (**Classic**, **Soft**, **Dense**), toggle **Grid** vs **Stipple**, adjust the **Shine** slider, edit the bottom-left label, or drag-and-drop / upload any portrait photo directly onto the page.

---

## 4. Generate 4K Images & MP4 Animations via CLI

Replace `uv run dronelight` with `.venv\Scripts\python.exe -m dronelight` on Windows if `.exe` shims are restricted:

```bash
# Fast low-res preview
uv run dronelight path/to/portrait.jpg --preset classic --preview

# Full 4K landscape PNG (3840x2160)
uv run dronelight path/to/portrait.jpg --preset soft --text "AARZOO" -o portrait_4k.png

# Full 4K vertical portrait PNG (2160x3840)
uv run dronelight path/to/portrait.jpg --preset dense --orientation portrait -o vertical_4k.png

# Animated MP4 (fade-in sweep + per-dot twinkle at 60 fps)
uv run dronelight path/to/portrait.jpg --preset classic --animate --fps 60 --duration 6.0 --fade-order sweep -o show.mp4

# List available presets
uv run dronelight --list-presets
```

---

## 5. Verify with Tests

```bash
uv run pytest -v
# or on Windows:
.venv\Scripts\python.exe -m pytest -v
```
