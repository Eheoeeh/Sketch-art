"""Tests for localhost HTTP server endpoints and web dot-cloud payload serialization."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from dronelight.cli import app
from dronelight.config import DroneLightConfig
from dronelight.pipeline import SceneDots
from dronelight.sampling import DotCloud
from dronelight.server import create_server
from dronelight.vision import PreparedPortrait
from dronelight.web_payload import _pack_dots_flat


def test_pack_dots_flat_shape_and_fields() -> None:
    cfg = DroneLightConfig()
    portrait = DotCloud(
        positions=np.array([[100.0, 200.0], [150.0, 250.0]], dtype=np.float32),
        radii=np.array([3.5, 4.0], dtype=np.float32),
        opacities=np.array([0.8, 1.0], dtype=np.float32),
        colors=np.array([[255, 233, 196], [240, 230, 210]], dtype=np.uint8),
        brightness=np.array([0.7, 0.95], dtype=np.float32),
    )
    text = DotCloud(
        positions=np.array([[50.0, 1900.0]], dtype=np.float32),
        radii=np.array([3.2], dtype=np.float32),
        opacities=np.array([0.9], dtype=np.float32),
        colors=np.array([[255, 228, 181]], dtype=np.uint8),
        brightness=np.array([0.9], dtype=np.float32),
    )
    prepared = PreparedPortrait(
        rgb=np.zeros((10, 10, 3), dtype=np.uint8),
        alpha=np.ones((10, 10), dtype=np.float32),
        landmarks=np.zeros((478, 2), dtype=np.float32),
        rotation_applied=0,
        from_cache=True,
    )
    scene = SceneDots(
        canvas_width=3840,
        canvas_height=2160,
        scale=1.0,
        bounds=(1000.0, 200.0, 2840.0, 1800.0),
        portrait_dots=portrait,
        text_dots=text,
        prepared=prepared,
    )

    packed = _pack_dots_flat(scene, cfg)
    assert packed["portraitCount"] == 2
    assert packed["textCount"] == 1
    assert len(packed["x"]) == 3
    assert len(packed["y"]) == 3
    assert len(packed["r"]) == 3
    assert len(packed["a"]) == 3
    assert len(packed["rgb"]) == 9
    assert packed["isText"] == [0, 0, 1]
    assert len(packed["skyline"]) > 4
    assert packed["portraitCenter"] == [1920.0, 1000.0]


def test_localhost_server_routes_and_upload(tmp_path: Path) -> None:
    sample_img = tmp_path / "sample.png"
    Image.new("RGB", (64, 64), (180, 140, 120)).save(sample_img)

    cfg = DroneLightConfig()
    cfg.cache_dir = str(tmp_path / "cache")

    server, _ = create_server(
        workspace_dir=tmp_path,
        base_config=cfg,
        preset_name="classic",
        default_image=sample_img,
        host="127.0.0.1",
        port=0,
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "DroneLight" in html
            assert "drawArraysInstanced" in html

        with opener.open(f"http://127.0.0.1:{port}/api/portraits") as resp:
            data = json.loads(resp.read().decode("utf-8"))
            assert "sample.png" in data["portraits"]
            assert data["default"] == "sample.png"

        with opener.open(f"http://127.0.0.1:{port}/api/presets") as resp:
            presets_data = json.loads(resp.read().decode("utf-8"))
            assert {"classic", "soft", "dense"}.issubset(set(presets_data["presets"]))

        upload_bytes = sample_img.read_bytes()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/upload",
            data=upload_bytes,
            headers={"Content-Type": "application/octet-stream", "X-Filename": "custom.png"},
            method="POST",
        )
        with opener.open(req) as resp:
            up_res = json.loads(resp.read().decode("utf-8"))
            assert up_res["name"] == "custom.png"

        # Verify missing portrait returns 404 JSON error
        try:
            opener.open(f"http://127.0.0.1:{port}/api/dots?image=missing.jpg")
            assert False, "Expected HTTP 404"
        except urllib.error.HTTPError as err:
            assert err.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_cli_help_includes_serve_options() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["--help"])
    assert res.exit_code == 0
    assert "--serve" in res.stdout
    assert "--port" in res.stdout
    assert "--open" in res.stdout
