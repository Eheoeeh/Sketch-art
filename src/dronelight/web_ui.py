"""Self-contained interactive WebGL2 + Canvas2D localhost UI for DroneLight."""

from __future__ import annotations

import json
from typing import Any


def render_web_html(initial_config: dict[str, Any]) -> str:
    """Return the complete HTML document for the interactive DroneLight localhost viewer."""
    config_json = json.dumps(initial_config)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>DroneLight — Interactive Night-Sky Dot Portrait</title>
  <style>
    :root {{
      --bg: #03050b;
      --panel: rgba(10, 14, 26, 0.72);
      --border: rgba(255, 233, 196, 0.16);
      --warm: #ffe9c4;
      --warm-dim: rgba(255, 233, 196, 0.65);
      --text: #f6efe2;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    html, body {{
      width: 100%; height: 100%; overflow: hidden;
      background: var(--bg); color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      user-select: none;
    }}
    .stage {{
      position: fixed; inset: 0;
      display: flex; align-items: center; justify-content: center;
      cursor: crosshair;
    }}
    canvas {{
      position: absolute; inset: 0; width: 100%; height: 100%;
      display: block;
    }}
    #droneCanvas {{ pointer-events: none; }}

    .hud-toggle {{
      position: fixed; top: 18px; right: 18px; z-index: 30;
      display: flex; gap: 8px; align-items: center;
    }}
    .pill-btn {{
      background: var(--panel);
      backdrop-filter: blur(14px);
      -webkit-backdrop-filter: blur(14px);
      border: 1px solid var(--border);
      color: var(--warm);
      padding: 8px 14px;
      border-radius: 999px;
      font-size: 12.5px;
      letter-spacing: 0.03em;
      cursor: pointer;
      transition: all 0.22s ease;
    }}
    .pill-btn:hover {{
      border-color: rgba(255, 233, 196, 0.55);
      background: rgba(24, 30, 52, 0.86);
      box-shadow: 0 0 18px rgba(255, 233, 196, 0.16);
    }}

    .panel {{
      position: fixed; top: 62px; right: 18px; z-index: 25;
      width: 296px;
      background: var(--panel);
      backdrop-filter: blur(18px);
      -webkit-backdrop-filter: blur(18px);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      display: flex; flex-direction: column; gap: 12px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.6);
      transition: opacity 0.3s ease, transform 0.3s ease;
    }}
    .panel.hidden {{
      opacity: 0; pointer-events: none; transform: translateY(-8px);
    }}
    .panel-header {{
      display: flex; justify-content: space-between; align-items: baseline;
      border-bottom: 1px solid rgba(255, 233, 196, 0.1);
      padding-bottom: 8px;
    }}
    .brand {{
      font-size: 13px; font-weight: 700; letter-spacing: 0.14em;
      color: var(--warm); text-transform: uppercase;
    }}
    .stats {{
      font-size: 11px; color: var(--warm-dim);
    }}
    label.field {{
      display: flex; flex-direction: column; gap: 5px;
      font-size: 11px; letter-spacing: 0.06em;
      text-transform: uppercase; color: var(--warm-dim);
    }}
    select, input[type="text"] {{
      width: 100%;
      background: rgba(5, 8, 18, 0.82);
      border: 1px solid rgba(255, 233, 196, 0.2);
      color: var(--text);
      padding: 7px 10px;
      border-radius: 9px;
      font-size: 12.5px;
      outline: none;
    }}
    select:focus, input[type="text"]:focus {{
      border-color: var(--warm);
    }}
    input[type="range"] {{
      width: 100%;
      accent-color: var(--warm);
      cursor: pointer;
    }}
    .field-row {{
      display: flex; justify-content: space-between; align-items: center;
    }}
    .seg-row {{
      display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px;
    }}
    .seg-row.two {{ grid-template-columns: repeat(2, 1fr); }}
    .seg-btn {{
      background: rgba(8, 12, 24, 0.72);
      border: 1px solid rgba(255, 233, 196, 0.14);
      color: var(--warm-dim);
      padding: 6px 8px;
      border-radius: 8px;
      font-size: 12px;
      cursor: pointer;
      transition: all 0.18s ease;
    }}
    .seg-btn.active {{
      background: rgba(255, 233, 196, 0.16);
      border-color: rgba(255, 233, 196, 0.65);
      color: var(--warm);
      font-weight: 600;
    }}
    .text-row {{
      display: flex; gap: 6px;
    }}
    .text-row button {{
      padding: 0 12px;
      border-radius: 9px;
      border: 1px solid rgba(255, 233, 196, 0.28);
      background: rgba(255, 233, 196, 0.14);
      color: var(--warm);
      font-size: 12px;
      cursor: pointer;
    }}
    .upload-zone {{
      border: 1px dashed rgba(255, 233, 196, 0.28);
      border-radius: 10px;
      padding: 9px 10px;
      text-align: center;
      font-size: 12px;
      color: var(--warm-dim);
      cursor: pointer;
      transition: all 0.2s ease;
    }}
    .upload-zone:hover {{
      border-color: var(--warm);
      color: var(--warm);
      background: rgba(255, 233, 196, 0.06);
    }}
    .hint {{
      position: fixed; bottom: 16px; right: 18px; z-index: 20;
      background: rgba(6, 10, 20, 0.55);
      border: 1px solid rgba(255, 233, 196, 0.12);
      backdrop-filter: blur(8px);
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 11.5px;
      color: var(--warm-dim);
      pointer-events: none;
      transition: opacity 0.4s ease;
    }}
    .hint.dimmed {{ opacity: 0.22; }}
    .loader {{
      position: fixed; inset: 0; z-index: 40;
      display: flex; flex-direction: column; align-items: center; justify-content: center;
      gap: 12px;
      background: rgba(3, 5, 11, 0.85);
      backdrop-filter: blur(8px);
      font-size: 13px; letter-spacing: 0.12em; color: var(--warm);
      text-transform: uppercase;
      transition: opacity 0.4s ease;
    }}
    .loader.hidden {{ opacity: 0; pointer-events: none; }}
    .pulse-dot {{
      width: 10px; height: 10px; border-radius: 50%;
      background: var(--warm);
      box-shadow: 0 0 18px var(--warm), 0 0 36px var(--warm);
      animation: pulse 1.2s ease-in-out infinite;
    }}
    @keyframes pulse {{
      0%, 100% {{ transform: scale(0.8); opacity: 0.5; }}
      50% {{ transform: scale(1.4); opacity: 1.0; }}
    }}
  </style>
</head>
<body>
  <div class="stage" id="stage">
    <canvas id="bgCanvas"></canvas>
    <canvas id="droneCanvas"></canvas>
  </div>

  <div class="hud-toggle">
    <button class="pill-btn" id="replayBtn" title="Replay slow-motion reveal (R)">Replay Reveal</button>
    <button class="pill-btn" id="togglePanelBtn" title="Toggle controls (H)">Controls</button>
  </div>

  <div class="panel" id="panel">
    <div class="panel-header">
      <span class="brand">DroneLight</span>
      <span class="stats" id="statsLabel">Loading...</span>
    </div>

    <label class="field">
      Portrait
      <select id="portraitSelect"></select>
    </label>

    <label class="field">
      Preset
      <div class="seg-row" id="presetGroup">
        <button class="seg-btn" data-val="classic">Classic</button>
        <button class="seg-btn" data-val="soft">Soft</button>
        <button class="seg-btn" data-val="dense">Dense</button>
      </div>
    </label>

    <label class="field">
      Dot Layout
      <div class="seg-row two" id="modeGroup">
        <button class="seg-btn" data-val="grid">Grid</button>
        <button class="seg-btn" data-val="stipple">Stipple</button>
      </div>
    </label>

    <label class="field">
      <div class="field-row">
        <span>Shine</span>
        <span id="shineValue">0.68</span>
      </div>
      <input type="range" id="shineRange" min="0.15" max="1.40" step="0.02" value="0.68" />
    </label>

    <label class="field">
      Cursor Hover Effect
      <select id="hoverModeSelect">
        <option value="ripple">Dot-by-Dot Ripple &amp; Glow</option>
        <option value="swirl">Orbital Drone Swirl</option>
        <option value="attract">Magnetic Lift &amp; Spark</option>
        <option value="scatter">Starburst Scatter</option>
      </select>
    </label>

    <label class="field">
      Bottom-Left Label
      <div class="text-row">
        <input type="text" id="textInput" maxlength="24" placeholder="AARZOO" />
        <button id="applyTextBtn">Apply</button>
      </div>
    </label>

    <div class="upload-zone" id="uploadZone">
      Drop portrait photo or click to upload
      <input type="file" id="fileInput" accept="image/*" style="display:none" />
    </div>
  </div>

  <div class="hint" id="hint">
    Move cursor across the sky to animate dot by dot &middot; Press R to replay &middot; H to hide controls
  </div>

  <div class="loader" id="loader">
    <div class="pulse-dot"></div>
    <span id="loaderText">Preparing drone formation...</span>
  </div>

  <script>
  (() => {{
    const INITIAL = {config_json};
    const state = {{
      image: INITIAL.image || "",
      preset: INITIAL.preset || "classic",
      mode: INITIAL.mode || "",
      text: INITIAL.text ?? "AARZOO",
      orientation: INITIAL.orientation || "landscape",
      hoverMode: "ripple",
      shine: 0.68,
      panelOpen: true,
    }};

    const stage = document.getElementById("stage");
    const bgCanvas = document.getElementById("bgCanvas");
    const droneCanvas = document.getElementById("droneCanvas");
    const panel = document.getElementById("panel");
    const loader = document.getElementById("loader");
    const loaderText = document.getElementById("loaderText");
    const statsLabel = document.getElementById("statsLabel");
    const portraitSelect = document.getElementById("portraitSelect");
    const textInput = document.getElementById("textInput");
    const hoverModeSelect = document.getElementById("hoverModeSelect");
    const shineRange = document.getElementById("shineRange");
    const shineValue = document.getElementById("shineValue");
    const hint = document.getElementById("hint");

    textInput.value = state.text;

    // Scene geometry & per-dot physics arrays
    let scene = null;
    let N = 0;
    let tx, ty, sx, sy, ox, oy, vx, vy, baseR, baseA, colR, colG, colB, isText;
    let launchDelay, travelDur, twinklePhase, twinkleFreq, hoverEnergy, hoverDelay;
    let densityRadiusScale = 1.0;
    let densityGlowScale = 1.0;
    let revealStartMs = 0;
    let stars = [];

    // Viewport transform mapping virtual canvas (scene.width x scene.height) -> CSS px
    const view = {{ scale: 1, offX: 0, offY: 0, cssW: 1, cssH: 1, dpr: 1 }};

    // Cursor state in virtual canvas coordinates
    const pointer = {{
      active: false,
      x: -9999, y: -9999,
      px: -9999, py: -9999,
      vx: 0, vy: 0,
      speed: 0,
      lastMoveMs: 0,
      ripples: [], // {{ x, y, bornMs }}
    }};

    // --- WebGL2 setup (with graceful Canvas2D fallback) ---
    let gl = droneCanvas.getContext("webgl2", {{
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      powerPreference: "high-performance",
    }});
    let glProg = null;
    let glVao = null;
    let instBuffer = null;
    let instData = null; // 8 floats per dot: x, y, radius, alpha, r, g, b, energy
    let uResolutionLoc = null;
    let uGlowLoc = null;

    function initWebGL() {{
      if (!gl) return false;
      const vsSrc = `#version 300 es
        layout(location = 0) in vec2 aCorner;
        layout(location = 1) in vec4 aPosRadAlpha; // x, y, radius, alpha
        layout(location = 2) in vec4 aColorEnergy; // r, g, b, energy

        uniform vec2 uResolution;
        out vec2 vLocal;
        out float vRadius;
        out float vAlpha;
        out vec3 vColor;
        out float vEnergy;

        void main() {{
          float rad = aPosRadAlpha.z;
          float energy = aColorEnergy.w;
          float quadScale = rad * (5.2 + energy * 0.9);
          vec2 worldPos = aPosRadAlpha.xy + aCorner * quadScale;
          vec2 clip = (worldPos / uResolution) * 2.0 - 1.0;
          clip.y = -clip.y;
          gl_Position = vec4(clip, 0.0, 1.0);

          vLocal = aCorner * quadScale;
          vRadius = rad;
          vAlpha = aPosRadAlpha.w;
          vColor = aColorEnergy.rgb;
          vEnergy = energy;
        }}
      `;
      const fsSrc = `#version 300 es
        precision highp float;
        in vec2 vLocal;
        in float vRadius;
        in float vAlpha;
        in vec3 vColor;
        in float vEnergy;

        uniform float uGlow;
        out vec4 fragColor;

        void main() {{
          float d = length(vLocal);
          float r = max(0.5, vRadius);

          // Crisp incandescent core dot
          float core = 1.0 - smoothstep(r * 0.38, r * 1.12, d);
          // Small tight Gaussian aureole
          float sigSm = r * 1.02;
          float bloomSm = exp(-(d * d) / (2.0 * sigSm * sigSm));
          // Wide soft atmospheric Gaussian halo
          float sigLg = r * (1.70 + vEnergy * 0.08);
          float bloomLg = exp(-(d * d) / (2.0 * sigLg * sigLg));

          vec3 hotCore = mix(vColor, vec3(1.0, 0.985, 0.955), 0.16 + 0.08 * vEnergy);
          float glowBoost = uGlow * (1.0 + 0.10 * vEnergy);

          vec3 outRgb =
            (hotCore * (core * (0.68 + 0.08 * vEnergy) * uGlow) +
             vColor * (bloomSm * 0.14 * glowBoost + bloomLg * 0.038 * glowBoost)) * vAlpha;

          float maxChan = max(outRgb.r, max(outRgb.g, outRgb.b));
          if (maxChan < 0.0015) discard;
          fragColor = vec4(outRgb, clamp(maxChan, 0.0, 1.0));
        }}
      `;

      function compile(type, src) {{
        const s = gl.createShader(type);
        gl.shaderSource(s, src);
        gl.compileShader(s);
        if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {{
          console.error(gl.getShaderInfoLog(s));
          return null;
        }}
        return s;
      }}
      const vs = compile(gl.VERTEX_SHADER, vsSrc);
      const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
      if (!vs || !fs) return false;

      glProg = gl.createProgram();
      gl.attachShader(glProg, vs);
      gl.attachShader(glProg, fs);
      gl.linkProgram(glProg);
      if (!gl.getProgramParameter(glProg, gl.LINK_STATUS)) {{
        console.error(gl.getProgramInfoLog(glProg));
        return false;
      }}

      glVao = gl.createVertexArray();
      gl.bindVertexArray(glVao);

      const corners = new Float32Array([
        -1, -1,  1, -1,  -1,  1,
        -1,  1,  1, -1,   1,  1,
      ]);
      const quadBuf = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.bufferData(gl.ARRAY_BUFFER, corners, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

      instBuffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, instBuffer);
      const stride = 8 * 4;
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 4, gl.FLOAT, false, stride, 0);
      gl.vertexAttribDivisor(1, 1);

      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, stride, 4 * 4);
      gl.vertexAttribDivisor(2, 1);

      gl.bindVertexArray(null);
      uResolutionLoc = gl.getUniformLocation(glProg, "uResolution");
      uGlowLoc = gl.getUniformLocation(glProg, "uGlow");

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      return true;
    }}

    const hasWebGL = initWebGL();
    const ctx2d = !hasWebGL ? droneCanvas.getContext("2d") : null;

    function resizeCanvases() {{
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cssW = window.innerWidth;
      const cssH = window.innerHeight;
      view.cssW = cssW;
      view.cssH = cssH;
      view.dpr = dpr;

      bgCanvas.width = Math.max(1, Math.floor(cssW * dpr));
      bgCanvas.height = Math.max(1, Math.floor(cssH * dpr));
      droneCanvas.width = bgCanvas.width;
      droneCanvas.height = bgCanvas.height;

      if (scene) {{
        const fit = Math.min(cssW / scene.width, cssH / scene.height);
        view.scale = fit;
        view.offX = (cssW - scene.width * fit) * 0.5;
        view.offY = (cssH - scene.height * fit) * 0.5;
      }}
      if (gl) {{
        gl.viewport(0, 0, droneCanvas.width, droneCanvas.height);
      }}
      drawBackground();
    }}

    function drawBackground() {{
      const ctx = bgCanvas.getContext("2d");
      const w = bgCanvas.width;
      const h = bgCanvas.height;
      const rCfg = scene ? scene.render : {{
        skyTopColor: "#03050B",
        skyBottomColor: "#0D152B",
        skyHorizonGlow: 0.16,
        citySilhouette: true,
        cityColor: "#030409",
      }};

      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0.0, rCfg.skyTopColor);
      grad.addColorStop(0.65, "#060b18");
      grad.addColorStop(1.0, rCfg.skyBottomColor);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);

      // Faint horizon glow
      if (rCfg.skyHorizonGlow > 0) {{
        const rad = ctx.createRadialGradient(w * 0.5, h * 0.94, 0, w * 0.5, h * 0.94, Math.max(w, h) * 0.65);
        rad.addColorStop(0.0, `rgba(42, 56, 102, ${{rCfg.skyHorizonGlow}})`);
        rad.addColorStop(0.5, `rgba(18, 24, 48, ${{rCfg.skyHorizonGlow * 0.3}})`);
        rad.addColorStop(1.0, "rgba(0,0,0,0)");
        ctx.fillStyle = rad;
        ctx.fillRect(0, 0, w, h);
      }}

      // Subtle background night stars
      for (const s of stars) {{
        ctx.fillStyle = `rgba(215, 228, 255, ${{s.a}})`;
        ctx.beginPath();
        ctx.arc(s.x * w, s.y * h, s.r * view.dpr, 0, Math.PI * 2);
        ctx.fill();
      }}

      // City skyline mapped smoothly onto viewport bottom
      if (scene && scene.skyline && scene.skyline.length > 2) {{
        ctx.save();
        ctx.fillStyle = rCfg.cityColor || "#030409";
        ctx.beginPath();
        const baseScreenY = h;
        const virtualBottomY = (view.offY + scene.height * view.scale) * view.dpr;
        ctx.moveTo(0, baseScreenY);
        ctx.lineTo(0, virtualBottomY);
        for (let i = 0; i < scene.skyline.length; i++) {{
          const px = (view.offX + scene.skyline[i][0] * view.scale) * view.dpr;
          const py = (view.offY + scene.skyline[i][1] * view.scale) * view.dpr;
          ctx.lineTo(px, py);
        }}
        ctx.lineTo(w, virtualBottomY);
        ctx.lineTo(w, baseScreenY);
        ctx.closePath();
        ctx.fill();
        ctx.restore();
      }}
    }}

    function prepareScene(data) {{
      scene = data;
      N = data.x.length;

      tx = new Float32Array(N);
      ty = new Float32Array(N);
      sx = new Float32Array(N);
      sy = new Float32Array(N);
      ox = new Float32Array(N);
      oy = new Float32Array(N);
      vx = new Float32Array(N);
      vy = new Float32Array(N);
      baseR = new Float32Array(N);
      baseA = new Float32Array(N);
      colR = new Float32Array(N);
      colG = new Float32Array(N);
      colB = new Float32Array(N);
      isText = new Uint8Array(N);

      launchDelay = new Float32Array(N);
      travelDur = new Float32Array(N);
      twinklePhase = new Float32Array(N);
      twinkleFreq = new Float32Array(N);
      hoverEnergy = new Float32Array(N);
      hoverDelay = new Float32Array(N);
      instData = new Float32Array(N * 8);

      const W = data.width;
      const H = data.height;
      // Attenuate portrait radius & alpha smoothly for ultra-dense formations (e.g. Dense + Stipple)
      // without dimming the bottom-left text label.
      const pCount = Math.max(1, data.portraitCount || N);
      densityGlowScale = Math.min(1.0, Math.pow(5500 / Math.max(5500, pCount), 0.42));
      densityRadiusScale = Math.min(1.0, Math.pow(6000 / Math.max(6000, pCount), 0.25));
      const [bx0, by0, bx1, by1] = data.bounds;
      const bH = Math.max(1, by1 - by0);
      const bW = Math.max(1, bx1 - bx0);
      const pcx = data.portraitCenter[0];
      const pcy = data.portraitCenter[1];

      let textMinX = W, textMaxX = 0;
      for (let i = 0; i < N; i++) {{
        if (data.isText[i]) {{
          if (data.x[i] < textMinX) textMinX = data.x[i];
          if (data.x[i] > textMaxX) textMaxX = data.x[i];
        }}
      }}
      const textSpanX = Math.max(1, textMaxX - textMinX);

      // Deterministic pseudo-random helper
      let seed = 1337;
      const rand = () => {{
        seed = (seed * 1664525 + 1013904223) >>> 0;
        return seed / 4294967296;
      }};

      stars = [];
      for (let k = 0; k < 85; k++) {{
        stars.push({{
          x: rand(),
          y: rand() * 0.74,
          r: 0.4 + rand() * 0.9,
          a: 0.08 + rand() * 0.22,
        }});
      }}

      for (let i = 0; i < N; i++) {{
        const x = data.x[i];
        const y = data.y[i];
        tx[i] = x;
        ty[i] = y;
        baseR[i] = data.r[i];
        baseA[i] = data.a[i];
        colR[i] = data.rgb[i * 3] / 255.0;
        colG[i] = data.rgb[i * 3 + 1] / 255.0;
        colB[i] = data.rgb[i * 3 + 2] / 255.0;
        isText[i] = data.isText[i];

        twinklePhase[i] = rand() * Math.PI * 2;
        twinkleFreq[i] = 1.6 + rand() * 1.4;
        hoverDelay[i] = rand() * 0.14;

        if (isText[i]) {{
          // Text ignites dramatically dot-by-dot from left to right after portrait starts forming
          const u = (x - textMinX) / textSpanX;
          launchDelay[i] = 4.6 + u * 2.4 + (rand() - 0.5) * 0.16;
          travelDur[i] = 1.45 + rand() * 0.45;
          sx[i] = x + (rand() - 0.5) * W * 0.05;
          sy[i] = H * 1.04 + rand() * H * 0.08;
        }} else {{
          // Slow-motion sweeping wave from bottom shoulders up through eyes & hair
          const ny = 1.0 - Math.max(0, Math.min(1, (y - by0) / bH));
          const distCenter = Math.hypot(x - pcx, y - pcy) / Math.hypot(bW * 0.5, bH * 0.5);
          const wave = ny * 0.72 + distCenter * 0.28;
          launchDelay[i] = 0.25 + wave * 3.8 + rand() * 0.55;
          travelDur[i] = 3.1 + rand() * 1.1;

          // Drones rise from behind the dark skyline with gentle wide lateral drift
          const sideSign = x >= pcx ? 1 : -1;
          sx[i] = x + sideSign * (W * 0.08 + rand() * W * 0.22) + (rand() - 0.5) * W * 0.12;
          sy[i] = H * (1.03 + rand() * 0.22);
        }}
      }}

      resizeCanvases();
      if (gl) {{
        gl.bindBuffer(gl.ARRAY_BUFFER, instBuffer);
        gl.bufferData(gl.ARRAY_BUFFER, instData.byteLength, gl.DYNAMIC_DRAW);
      }}
      startDramaticReveal();
      statsLabel.textContent = `${{data.portraitCount.toLocaleString()}} + ${{data.textCount}} dots`;
    }}

    function startDramaticReveal() {{
      revealStartMs = performance.now();
      for (let i = 0; i < N; i++) {{
        ox[i] = 0; oy[i] = 0; vx[i] = 0; vy[i] = 0; hoverEnergy[i] = 0;
      }}
    }}

    // Smooth quintic ease-out for slow-motion drone deceleration
    function easeOutQuint(u) {{
      const inv = 1.0 - u;
      return 1.0 - inv * inv * inv * inv * inv;
    }}

    let lastFrameMs = performance.now();

    function tick(nowMs) {{
      requestAnimationFrame(tick);
      if (!scene || N === 0) return;

      const dt = Math.min(0.05, Math.max(0.001, (nowMs - lastFrameMs) / 1000.0));
      lastFrameMs = nowMs;
      const elapsed = (nowMs - revealStartMs) / 1000.0;

      // Decay cursor speed smoothly & expire old trail ripples
      pointer.vx *= Math.pow(0.04, dt);
      pointer.vy *= Math.pow(0.04, dt);
      pointer.speed = Math.hypot(pointer.vx, pointer.vy);
      if (nowMs - pointer.lastMoveMs > 180) {{
        pointer.speed *= 0.85;
      }}
      while (pointer.ripples.length > 0 && nowMs - pointer.ripples[0].bornMs > 1600) {{
        pointer.ripples.shift();
      }}

      const hoverR = Math.min(scene.width, scene.height) * 0.105;
      const hoverR2 = hoverR * hoverR;
      const hMode = state.hoverMode;

      const stiffness = 26.0;
      const damping = 5.4;
      const vScale = view.scale * view.dpr;
      const vOffX = view.offX * view.dpr;
      const vOffY = view.offY * view.dpr;

      for (let i = 0; i < N; i++) {{
        // 1. Slow-motion reveal trajectory
        const tLocal = elapsed - launchDelay[i];
        let x, y, revealAlpha, flare = 0.0;

        if (tLocal <= 0) {{
          x = sx[i];
          y = sy[i];
          revealAlpha = 0.0;
        }} else if (tLocal < travelDur[i]) {{
          const u = tLocal / travelDur[i];
          const e = easeOutQuint(u);
          // Graceful sweeping arc perpendicular to travel path
          const arcAmp = Math.sin(u * Math.PI) * (isText[i] ? 18.0 : 95.0);
          const arcDir = (i % 2 === 0 ? 1 : -1) * Math.sin(twinklePhase[i]);
          x = sx[i] + (tx[i] - sx[i]) * e + arcAmp * arcDir;
          y = sy[i] + (ty[i] - sy[i]) * e - Math.sin(u * Math.PI) * 36.0;

          // Smooth ignition curve + arrival beacon flare
          const fadeUp = Math.min(1.0, u * 3.4);
          revealAlpha = fadeUp * fadeUp * (3.0 - 2.0 * fadeUp);
          flare = Math.exp(-Math.pow((u - 0.88) / 0.11, 2.0)) * 0.55;
        }} else {{
          x = tx[i];
          y = ty[i];
          revealAlpha = 1.0;
          // Gentle post-landing lock shimmer
          const settleAge = tLocal - travelDur[i];
          if (settleAge < 0.8) {{
            flare = (1.0 - settleAge / 0.8) * 0.25;
          }}
        }}

        // Subtle atmospheric drone station-keeping drift
        const hoverSwayX = Math.sin(elapsed * 0.85 + twinklePhase[i]) * 1.4;
        const hoverSwayY = Math.cos(elapsed * 0.72 + twinklePhase[i] * 1.3) * 1.4;

        // 2. Dot-by-dot cursor hover interaction + trailing ripple wave
        let targetForceX = 0.0;
        let targetForceY = 0.0;
        let energyTarget = flare;

        if (revealAlpha > 0.15) {{
          // Trailing dot-by-dot cursor wave ripples
          for (let rIdx = 0; rIdx < pointer.ripples.length; rIdx++) {{
            const rp = pointer.ripples[rIdx];
            const age = (nowMs - rp.bornMs) / 1000.0;
            const ringR = age * 420.0;
            const dRip = Math.hypot(x - rp.x, y - rp.y);
            const band = Math.exp(-Math.pow((dRip - ringR) / 48.0, 2.0));
            const fade = Math.max(0.0, 1.0 - age / 1.35);
            energyTarget += band * fade * 0.09;
          }}

          if (pointer.active) {{
            const dx = x - pointer.x;
            const dy = y - pointer.y;
            const d2 = dx * dx + dy * dy;

            if (d2 < hoverR2) {{
              const d = Math.sqrt(d2) + 1e-4;
              const prox = 1.0 - d / hoverR;
              const smooth = prox * prox * (3.0 - 2.0 * prox);

              // Sequential dot-by-dot ripple pulse radiating outward across dots
              const wave = 0.5 + 0.5 * Math.sin(d * 0.065 - elapsed * 6.5 + twinklePhase[i] * 0.8);
              const dotBeat = smooth * (0.35 + 0.65 * wave);
              energyTarget = Math.max(energyTarget, dotBeat * 0.18);

              const nx = dx / d;
              const ny = dy / d;
              const pushScale = scene.width * 0.010;

              if (hMode === "ripple") {{
                const pulseMag = pushScale * smooth * (0.50 + 0.55 * wave);
                targetForceX = nx * pulseMag + pointer.vx * 0.015 * smooth;
                targetForceY = ny * pulseMag + pointer.vy * 0.015 * smooth;
              }} else if (hMode === "swirl") {{
                const txDir = -ny;
                const tyDir = nx;
                const swirlMag = pushScale * 0.85 * smooth;
                targetForceX = (txDir * 0.85 + nx * 0.20) * swirlMag;
                targetForceY = (tyDir * 0.85 + ny * 0.20) * swirlMag;
              }} else if (hMode === "attract") {{
                const pullMag = -pushScale * 0.42 * smooth * (0.55 + 0.45 * wave);
                targetForceX = nx * pullMag;
                targetForceY = ny * pullMag;
              }} else {{
                const burstMag = pushScale * 1.25 * smooth;
                targetForceX = nx * burstMag + pointer.vx * 0.022 * smooth;
                targetForceY = ny * burstMag + pointer.vy * 0.022 * smooth;
              }}
            }}
          }}
        }}

        // Spring-damper integration per dot (each dot animates & settles individually)
        const ax = (targetForceX - ox[i]) * stiffness - vx[i] * damping;
        const ay = (targetForceY - oy[i]) * stiffness - vy[i] * damping;
        vx[i] += ax * dt;
        vy[i] += ay * dt;
        ox[i] += vx[i] * dt;
        oy[i] += vy[i] * dt;

        // Smooth per-dot luminous response
        const riseRate = energyTarget > hoverEnergy[i] ? 14.0 : 4.2;
        hoverEnergy[i] += (energyTarget - hoverEnergy[i]) * Math.min(1.0, dt * riseRate);

        // 3. Ambient per-dot twinkle
        const twinkle = 1.0 + 0.16 * Math.sin(elapsed * twinkleFreq[i] + twinklePhase[i]);
        const dAlphaScale = isText[i] ? 1.0 : densityGlowScale;
        const finalA = Math.min(1.0, revealAlpha * baseA[i] * dAlphaScale * twinkle * (1.0 + 0.08 * hoverEnergy[i]));
        const rScale = isText[i] ? 1.0 : densityRadiusScale;
        const finalR = (baseR[i] * rScale * (1.0 + 0.08 * hoverEnergy[i])) * vScale;

        const screenX = vOffX + (x + hoverSwayX + ox[i]) * vScale;
        const screenY = vOffY + (y + hoverSwayY + oy[i]) * vScale;

        const off = i * 8;
        instData[off + 0] = screenX;
        instData[off + 1] = screenY;
        instData[off + 2] = Math.max(0.45, finalR);
        instData[off + 3] = finalA;
        instData[off + 4] = colR[i];
        instData[off + 5] = colG[i];
        instData[off + 6] = colB[i];
        instData[off + 7] = Math.min(0.45, hoverEnergy[i] + (isText[i] ? 0.08 : 0.0));
      }}

      if (gl) {{
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.useProgram(glProg);
        gl.uniform2f(uResolutionLoc, droneCanvas.width, droneCanvas.height);
        gl.uniform1f(uGlowLoc, (scene.render.glow || 1.0) * state.shine);
        gl.bindVertexArray(glVao);
        gl.bindBuffer(gl.ARRAY_BUFFER, instBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, instData);
        gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, N);
        gl.bindVertexArray(null);
      }} else if (ctx2d) {{
        ctx2d.clearRect(0, 0, droneCanvas.width, droneCanvas.height);
        ctx2d.globalCompositeOperation = "lighter";
        const cGlow = state.shine;
        for (let i = 0; i < N; i++) {{
          const off = i * 8;
          const a = instData[off + 3];
          if (a < 0.01) continue;
          const r = instData[off + 2];
          const cr = Math.round(instData[off + 4] * 255);
          const cg = Math.round(instData[off + 5] * 255);
          const cb = Math.round(instData[off + 6] * 255);
          ctx2d.fillStyle = `rgba(${{cr}},${{cg}},${{cb}},${{a * 0.10 * cGlow}})`;
          ctx2d.beginPath();
          ctx2d.arc(instData[off], instData[off + 1], r * 2.1, 0, Math.PI * 2);
          ctx2d.fill();
          ctx2d.fillStyle = `rgba(255,248,236,${{a * Math.min(1.0, 0.78 * cGlow)}})`;
          ctx2d.beginPath();
          ctx2d.arc(instData[off], instData[off + 1], r, 0, Math.PI * 2);
          ctx2d.fill();
        }}
      }}
    }}

    // --- Pointer events mapped into virtual 4K canvas coordinates ---
    function updatePointer(clientX, clientY) {{
      const rect = stage.getBoundingClientRect();
      const vxNew = (clientX - rect.left - view.offX) / Math.max(1e-4, view.scale);
      const vyNew = (clientY - rect.top - view.offY) / Math.max(1e-4, view.scale);
      const now = performance.now();

      if (pointer.active) {{
        const dt = Math.max(0.008, (now - pointer.lastMoveMs) / 1000.0);
        const rawVx = (vxNew - pointer.x) / dt;
        const rawVy = (vyNew - pointer.y) / dt;
        pointer.vx = pointer.vx * 0.55 + Math.max(-3500, Math.min(3500, rawVx)) * 0.45;
        pointer.vy = pointer.vy * 0.55 + Math.max(-3500, Math.min(3500, rawVy)) * 0.45;
        const distStep = Math.hypot(vxNew - pointer.px, vyNew - pointer.py);
        if (distStep > 48) {{
          pointer.ripples.push({{ x: vxNew, y: vyNew, bornMs: now }});
          if (pointer.ripples.length > 10) pointer.ripples.shift();
          pointer.px = vxNew;
          pointer.py = vyNew;
        }}
      }} else {{
        pointer.px = vxNew;
        pointer.py = vyNew;
        pointer.ripples.push({{ x: vxNew, y: vyNew, bornMs: now }});
      }}

      pointer.active = true;
      pointer.x = vxNew;
      pointer.y = vyNew;
      pointer.lastMoveMs = now;
      hint.classList.add("dimmed");
    }}

    stage.addEventListener("pointermove", (e) => updatePointer(e.clientX, e.clientY));
    stage.addEventListener("pointerdown", (e) => {{
      updatePointer(e.clientX, e.clientY);
      pointer.ripples.push({{ x: pointer.x, y: pointer.y, bornMs: performance.now() }});
    }});
    stage.addEventListener("pointerleave", () => {{
      pointer.active = false;
      hint.classList.remove("dimmed");
    }});

    // --- API loading & controls ---
    function syncActiveButtons() {{
      document.querySelectorAll("#presetGroup .seg-btn").forEach((b) => {{
        b.classList.toggle("active", b.dataset.val === state.preset);
      }});
      document.querySelectorAll("#modeGroup .seg-btn").forEach((b) => {{
        const effectiveMode = state.mode || (state.preset === "soft" ? "stipple" : "grid");
        b.classList.toggle("active", b.dataset.val === effectiveMode);
      }});
    }}

    async function loadDots() {{
      loaderText.textContent = "Synthesizing drone constellation...";
      loader.classList.remove("hidden");
      syncActiveButtons();

      const params = new URLSearchParams();
      if (state.image) params.set("image", state.image);
      params.set("preset", state.preset);
      if (state.mode) params.set("mode", state.mode);
      params.set("text", state.text);
      params.set("orientation", state.orientation);

      try {{
        const res = await fetch("/api/dots?" + params.toString());
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        prepareScene(data);
      }} catch (err) {{
        loaderText.textContent = "Error: " + err.message;
        return;
      }}
      loader.classList.add("hidden");
    }}

    async function loadPortraits() {{
      const res = await fetch("/api/portraits");
      const data = await res.json();
      portraitSelect.innerHTML = "";
      for (const name of data.portraits) {{
        const opt = document.createElement("option");
        opt.value = name;
        opt.textContent = name;
        portraitSelect.appendChild(opt);
      }}
      if (!state.image && data.portraits.length > 0) {{
        state.image = data.default || data.portraits[0];
      }}
      portraitSelect.value = state.image;
    }}

    async function uploadImageFile(file) {{
      loaderText.textContent = "Detecting face & extracting dots...";
      loader.classList.remove("hidden");
      try {{
        const buf = await file.arrayBuffer();
        const res = await fetch("/api/upload", {{
          method: "POST",
          headers: {{
            "Content-Type": "application/octet-stream",
            "X-Filename": encodeURIComponent(file.name),
          }},
          body: buf,
        }});
        if (!res.ok) throw new Error(await res.text());
        const info = await res.json();
        state.image = info.name;
        await loadPortraits();
        portraitSelect.value = state.image;
        await loadDots();
      }} catch (err) {{
        loaderText.textContent = "Upload error: " + err.message;
      }}
    }}

    portraitSelect.addEventListener("change", () => {{
      state.image = portraitSelect.value;
      loadDots();
    }});

    document.querySelectorAll("#presetGroup .seg-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        state.preset = btn.dataset.val;
        state.mode = "";
        loadDots();
      }});
    }});

    document.querySelectorAll("#modeGroup .seg-btn").forEach((btn) => {{
      btn.addEventListener("click", () => {{
        state.mode = btn.dataset.val;
        loadDots();
      }});
    }});

    hoverModeSelect.addEventListener("change", () => {{
      state.hoverMode = hoverModeSelect.value;
    }});

    shineRange.addEventListener("input", () => {{
      state.shine = parseFloat(shineRange.value);
      shineValue.textContent = state.shine.toFixed(2);
    }});

    document.getElementById("applyTextBtn").addEventListener("click", () => {{
      state.text = textInput.value;
      loadDots();
    }});
    textInput.addEventListener("keydown", (e) => {{
      if (e.key === "Enter") {{
        state.text = textInput.value;
        loadDots();
      }}
    }});

    document.getElementById("replayBtn").addEventListener("click", startDramaticReveal);
    document.getElementById("togglePanelBtn").addEventListener("click", () => {{
      state.panelOpen = !state.panelOpen;
      panel.classList.toggle("hidden", !state.panelOpen);
    }});

    const uploadZone = document.getElementById("uploadZone");
    const fileInput = document.getElementById("fileInput");
    uploadZone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", () => {{
      if (fileInput.files && fileInput.files[0]) uploadImageFile(fileInput.files[0]);
    }});
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => {{
      e.preventDefault();
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {{
        uploadImageFile(e.dataTransfer.files[0]);
      }}
    }});

    window.addEventListener("keydown", (e) => {{
      if (document.activeElement === textInput) return;
      if (e.key.toLowerCase() === "r") startDramaticReveal();
      if (e.key.toLowerCase() === "h") {{
        state.panelOpen = !state.panelOpen;
        panel.classList.toggle("hidden", !state.panelOpen);
      }}
    }});

    window.addEventListener("resize", resizeCanvases);

    async function boot() {{
      resizeCanvases();
      await loadPortraits();
      if (state.image) {{
        await loadDots();
      }} else {{
        loader.classList.add("hidden");
        statsLabel.textContent = "Drop a photo to start";
        hint.textContent = "Drop any portrait photo onto the sky or click Upload in Controls";
      }}
      requestAnimationFrame(tick);
    }}

    boot();
  }})();
  </script>
</body>
</html>
"""
