"""Localhost HTTP server for interactive DroneLight WebGL portrait viewing."""

from __future__ import annotations

import gzip
import json
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from rich.console import Console

from dronelight.config import DroneLightConfig, list_builtin_presets
from dronelight.web_payload import build_web_payload
from dronelight.web_ui import render_web_html

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


@dataclass(slots=True)
class ServerState:
    """Thread-safe shared state for the DroneLight localhost HTTP server."""

    workspace_dir: Path
    upload_dir: Path
    base_config: DroneLightConfig
    default_preset: str
    default_image: str
    lock: threading.Lock
    payload_cache: dict[tuple[str, str, str, str, str], bytes]

    def list_portraits(self) -> list[str]:
        """Discover portrait image filenames in workspace root and upload directory."""
        names: list[str] = []
        seen: set[str] = set()
        for folder in (self.workspace_dir, self.upload_dir):
            if not folder.is_dir():
                continue
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.name not in seen:
                    seen.add(p.name)
                    names.append(p.name)
        return names

    def resolve_portrait_path(self, name: str) -> Path:
        """Safely resolve a portrait filename inside workspace_dir or upload_dir."""
        clean_name = Path(name).name
        if not clean_name:
            raise FileNotFoundError("Empty portrait name.")
        for folder in (self.workspace_dir, self.upload_dir):
            candidate = (folder / clean_name).resolve()
            if candidate.parent == folder.resolve() and candidate.is_file():
                return candidate
        # Fallback if an explicit path inside workspace was passed
        direct = Path(name)
        if direct.is_file():
            return direct
        raise FileNotFoundError(f"Portrait not found: {clean_name}")


def create_server(
    workspace_dir: str | Path,
    base_config: DroneLightConfig,
    *,
    preset_name: str = "classic",
    default_image: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> tuple[ThreadingHTTPServer, ServerState]:
    """Create a configured `ThreadingHTTPServer` bound to `(host, port)`."""
    ws = Path(workspace_dir).resolve()
    upload_dir = Path(base_config.cache_dir).resolve() / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    state = ServerState(
        workspace_dir=ws,
        upload_dir=upload_dir,
        base_config=base_config,
        default_preset=preset_name,
        default_image="",
        lock=threading.Lock(),
        payload_cache={},
    )

    portraits = state.list_portraits()
    if default_image is not None and default_image.is_file():
        if default_image.name not in portraits:
            target = upload_dir / default_image.name
            if not target.exists():
                target.write_bytes(default_image.read_bytes())
        state.default_image = default_image.name
    elif portraits:
        # Prefer the upright second portrait when present, else first available
        state.default_image = portraits[-1]

    class DroneLightHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            *,
            gzip_encode: bool = False,
        ) -> None:
            accept_enc = self.headers.get("Accept-Encoding", "")
            payload = body
            encoded = False
            if gzip_encode and "gzip" in accept_enc and len(body) > 2048:
                payload = gzip.compress(body, compresslevel=5)
                encoded = True

            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            if encoded:
                self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, obj: Any, *, gzip_encode: bool = False) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw, gzip_encode=gzip_encode)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)

            if path == "/" or path == "/index.html":
                html = render_web_html(
                    {
                        "image": state.default_image,
                        "preset": state.default_preset,
                        "mode": state.base_config.layout.mode,
                        "text": state.base_config.text.text,
                        "orientation": state.base_config.canvas.orientation,
                    }
                ).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html, gzip_encode=True)
                return

            if path == "/api/portraits":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "portraits": state.list_portraits(),
                        "default": state.default_image,
                    },
                )
                return

            if path == "/api/presets":
                self._send_json(HTTPStatus.OK, {"presets": list_builtin_presets()})
                return

            if path == "/api/dots":
                try:
                    image_name = query.get("image", [state.default_image])[0]
                    preset = query.get("preset", [state.default_preset])[0]
                    mode = query.get("mode", [""])[0]
                    text = query.get("text", [state.base_config.text.text])[0]
                    orientation = query.get("orientation", [state.base_config.canvas.orientation])[0]

                    cache_key = (image_name, preset, mode, text, orientation)
                    with state.lock:
                        cached_bytes = state.payload_cache.get(cache_key)
                    if cached_bytes is not None:
                        self._send_bytes(
                            HTTPStatus.OK,
                            "application/json; charset=utf-8",
                            cached_bytes,
                            gzip_encode=True,
                        )
                        return

                    src_path = state.resolve_portrait_path(image_name)
                    cfg = DroneLightConfig.from_yaml(preset) if preset else DroneLightConfig.from_dict(
                        state.base_config.to_dict()
                    )
                    cfg.cache_dir = state.base_config.cache_dir
                    cfg.use_cache = state.base_config.use_cache
                    cfg.text.text = text
                    if mode in ("grid", "stipple"):
                        cfg.layout.mode = mode  # type: ignore[assignment]
                    if orientation in ("landscape", "portrait"):
                        cfg.canvas.orientation = orientation  # type: ignore[assignment]

                    with state.lock:
                        payload = build_web_payload(src_path, cfg)
                        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
                        state.payload_cache[cache_key] = raw

                    self._send_bytes(
                        HTTPStatus.OK,
                        "application/json; charset=utf-8",
                        raw,
                        gzip_encode=True,
                    )
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != "/api/upload":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})
                return

            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > 30 * 1024 * 1024:
                    raise ValueError("Upload size must be between 1 byte and 30 MB.")
                raw_bytes = self.rfile.read(content_len)
                raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "uploaded.png"))
                safe_name = Path(raw_name).name or "uploaded.png"
                if Path(safe_name).suffix.lower() not in IMAGE_EXTENSIONS:
                    safe_name = f"{Path(safe_name).stem}.png"
                dst = state.upload_dir / safe_name
                dst.write_bytes(raw_bytes)
                self._send_json(HTTPStatus.OK, {"name": safe_name})
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), DroneLightHandler)
    server.daemon_threads = True
    return server, state


def run_server(
    workspace_dir: str | Path,
    base_config: DroneLightConfig,
    *,
    preset_name: str = "classic",
    default_image: Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Start the interactive DroneLight localhost web server and block until Ctrl+C."""
    server, state = create_server(
        workspace_dir=workspace_dir,
        base_config=base_config,
        preset_name=preset_name,
        default_image=default_image,
        host=host,
        port=port,
    )
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"
    console = Console()
    console.print(f"\n[bold green]DroneLight interactive server running:[/bold green] [link={url}]{url}[/link]")
    if state.default_image:
        console.print(f"[dim]Loaded default portrait: {state.default_image} (preset: {preset_name})[/dim]")
    console.print("[dim]Press Ctrl+C to stop.[/dim]\n")

    if open_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[yellow]Stopping DroneLight server...[/yellow]")
    finally:
        server.server_close()
