import json
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from screenwatch import costs
from screenwatch.analyze import build_request, encode_png
from screenwatch.detect import find_screen, order_corners, quad_size, warp_screen
from screenwatch.web import State, start_server

ROOT = Path(__file__).resolve().parents[1]


def make_scene(corners, size=(1080, 1920), seed=0):
    """Dim, cluttered room with a bright, perspective-distorted 'laptop screen'."""
    rng = np.random.default_rng(seed)
    h, w = size
    # smooth room lighting gradient + mild sensor noise (sigma ~4, like a real webcam)
    grad = np.linspace(30, 75, w, dtype=np.float32)[None, :, None] + np.linspace(0, 20, h, dtype=np.float32)[:, None, None]
    scene = np.clip(grad + rng.normal(0, 4, (h, w, 3)), 0, 255).astype(np.uint8)
    cv2.rectangle(scene, (100, 800), (700, 1000), (60, 60, 60), -1)        # desk-ish clutter
    cv2.circle(scene, (1600, 200), 80, (90, 90, 90), -1)
    screen = np.full((1000, 1600, 3), 235, np.uint8)                     # 16:10 screen content
    for i in range(12):
        cv2.putText(screen, f"line {i}: BUILD OK", (40, 80 + i * 75), cv2.FONT_HERSHEY_SIMPLEX, 2, (20, 20, 20), 4)
    cv2.rectangle(screen, (1200, 40), (1560, 200), (0, 0, 255), -1)      # red marker top-right
    src = np.float32([[0, 0], [1599, 0], [1599, 999], [0, 999]])
    m = cv2.getPerspectiveTransform(src, np.float32(corners))
    warped = cv2.warpPerspective(screen, m, (w, h))
    mask = cv2.warpPerspective(np.full((1000, 1600), 255, np.uint8), m, (w, h))
    # dark bezel around the screen, like a real laptop
    bezel = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    scene[bezel > 0] = (15, 15, 15)
    scene[mask > 0] = warped[mask > 0]
    return scene


@pytest.mark.parametrize("corners", [
    [[700, 400], [1180, 420], [1170, 720], [705, 700]],     # ~1 m, slightly skewed
    [[880, 500], [1000, 505], [998, 577], [882, 574]],      # ~2 m: tiny (~120 px wide)
    [[300, 150], [1500, 220], [1450, 900], [320, 950]],     # close, strong perspective
])
def test_detects_screen_and_corners(corners):
    det = find_screen(make_scene(corners))
    assert det is not None
    err = np.abs(det.corners - order_corners(corners)).max()
    w, _ = quad_size(order_corners(corners))
    assert err <= max(4, 0.04 * w), f"corner error {err:.1f}px"


def test_no_screen_in_dark_room():
    rng = np.random.default_rng(1)
    assert find_screen(rng.integers(20, 70, (1080, 1920, 3), dtype=np.uint8)) is None


def test_warp_rectifies_and_upscales():
    corners = [[880, 500], [1000, 505], [998, 577], [882, 574]]
    out = warp_screen(make_scene(corners), np.float32(corners), min_output_width=1600, sharpen=True)
    assert out.shape[1] == 1600
    assert 1.5 < out.shape[1] / out.shape[0] < 1.75
    # red marker must land top-right after rectification
    h, w = out.shape[:2]
    tr = out[int(h * 0.06):int(h * 0.18), int(w * 0.78):int(w * 0.95)].reshape(-1, 3).mean(0)
    assert tr[2] > 150 and tr[0] < 100


def test_warp_keeps_native_size_without_upscale():
    corners = np.float32([[700, 400], [1180, 400], [1180, 700], [700, 700]])
    out = warp_screen(make_scene(corners), corners, min_output_width=0)
    assert out.shape[:2] == (300, 480)


def test_image_tokens_match_openai_doc_examples():
    # Worked examples from OpenAI's vision guide (gpt-6-astra, detail=high)
    assert costs.image_tokens(1024, 1024, "gpt-6-astra", "high") == 1229
    assert costs.image_tokens(2048, 2048, "gpt-6-astra", "high") == 3000
    assert costs.image_tokens(4096, 512, "gpt-6-astra", "high") == 2458


def test_image_tokens_1080p():
    assert costs.image_tokens(1920, 1080, "gpt-5.4-mini", "high") == 2448   # 60*34 patches * 1.2
    with pytest.raises(ValueError):
        costs.image_tokens(100, 100, "gpt-4.1-mini", "original")


def test_build_request_shape():
    png = encode_png(np.zeros((10, 16, 3), np.uint8))
    req = build_request(png, "gpt-5.4-mini", "hi", "high", "low", 500)
    img = req["input"][0]["content"][1]
    assert img["type"] == "input_image" and img["image_url"].startswith("data:image/png;base64,")
    assert req["reasoning"] == {"effort": "low"}
    assert "reasoning" not in build_request(png, "m", "hi", "high", None, 5)


def test_dashboard_serves_state_and_requires_key():
    state = State()
    state.add({"time": "t", "text": "hello", "cost_usd": 0.001}, encode_png(np.zeros((4, 4, 3), np.uint8)))
    srv = start_server(state, "127.0.0.1", 0, access_key="secret")
    port = srv.server_address[1]
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state")
        assert e.value.code == 403
        d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state?key=secret"))
        assert d["history"][0]["text"] == "hello"
        png = urllib.request.urlopen(f"http://127.0.0.1:{port}/latest.png?key=secret").read()
        assert png[:4] == b"\x89PNG"
    finally:
        srv.shutdown()


class FakeOpenAI(BaseHTTPRequestHandler):
    seen = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.seen.append((self.path, body))
        resp = {"id": "resp_1", "object": "response", "created_at": 0, "model": body["model"],
                "status": "completed", "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                "status": "completed", "content": [{"type": "output_text", "text": "Build finished OK.",
                                                    "annotations": []}]}],
                "usage": {"input_tokens": 2700, "output_tokens": 120, "total_tokens": 2820,
                          "input_tokens_details": {"cached_tokens": 0},
                          "output_tokens_details": {"reasoning_tokens": 60}},
                "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_end_to_end_run_once_against_fake_openai(tmp_path):
    corners = [[700, 400], [1180, 420], [1170, 720], [705, 700]]
    img = tmp_path / "scene.png"
    cv2.imwrite(str(img), make_scene(corners))
    cfg = (ROOT / "config.example.toml").read_text()
    cfg = cfg.replace('enabled = true', 'enabled = false').replace('mode = "fixed"', 'mode = "auto"')
    (tmp_path / "config.toml").write_text(cfg)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    env = {"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": f"http://127.0.0.1:{srv.server_address[1]}/v1",
           "PATH": "", "PYTHONPATH": str(ROOT)}
    try:
        r = subprocess.run([sys.executable, "-m", "screenwatch", "-c", str(tmp_path / "config.toml"),
                            "run", "--once", "--image", str(img)], capture_output=True, text=True,
                           env=env, timeout=60)
    finally:
        srv.shutdown()
    assert r.returncode == 0, r.stdout + r.stderr
    assert "Build finished OK." in r.stdout
    path, body = FakeOpenAI.seen[-1]
    assert path == "/v1/responses" and body["model"] == "gpt-5.4-mini"
    rec = json.loads((tmp_path / "data" / "results.jsonl").read_text().splitlines()[-1])
    assert rec["input_tokens"] == 2700 and rec["size"].startswith("1600x")
    assert rec["cost_usd"] == pytest.approx((2700 * 0.75 + 120 * 4.5) / 1e6, abs=1e-6)


def test_pick_interval_is_random_within_bounds():
    import random
    from screenwatch.__main__ import pick_interval
    rng = random.Random(42)
    sched = {"min_interval_seconds": 100, "max_interval_seconds": 150}
    waits = [pick_interval(sched, rng) for _ in range(2000)]
    assert all(100 <= w <= 150 for w in waits)
    assert min(waits) < 105 and max(waits) > 145 and len(set(waits)) > 1900


def test_config_rejects_min_above_max(tmp_path):
    from screenwatch.config import load_config
    cfg = (ROOT / "config.example.toml").read_text().replace("min_interval_seconds = 100",
                                                              "min_interval_seconds = 200")
    (tmp_path / "c.toml").write_text(cfg)
    with pytest.raises(ValueError, match="min_interval_seconds"):
        load_config(tmp_path / "c.toml")
