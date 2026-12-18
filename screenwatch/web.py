"""Tiny phone-friendly dashboard served on the local network (stdlib only)."""
from __future__ import annotations

import hmac
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


class State:
    def __init__(self, keep: int = 30):
        self.lock = threading.Lock()
        self.keep = keep
        self.history: list[dict] = []   # newest first
        self.latest_png: bytes = b""
        self.status = "starting"
        self.total_cost = 0.0

    def add(self, entry: dict, png: bytes) -> None:
        with self.lock:
            self.history.insert(0, entry)
            del self.history[self.keep:]
            self.latest_png = png
            self.total_cost += entry.get("cost_usd", 0.0)

    def set_status(self, status: str) -> None:
        with self.lock:
            self.status = status

    def snapshot(self) -> dict:
        with self.lock:
            return {"status": self.status, "total_cost_usd": round(self.total_cost, 4),
                    "history": list(self.history)}


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="apple-mobile-web-app-capable" content="yes">
<title>Screen watcher</title>
<style>
 body{font:16px -apple-system,system-ui,sans-serif;margin:0;padding:12px;background:#111;color:#eee}
 .s{color:#9a9;font-size:13px;margin-bottom:8px}
 .c{background:#1d1d1d;border-radius:12px;padding:12px;margin:10px 0;white-space:pre-wrap}
 .t{color:#888;font-size:12px;margin-bottom:6px}
 img{width:100%;border-radius:8px;margin-top:6px}
 .err{border-left:4px solid #e55}
</style></head><body>
<div class="s" id="s">loading…</div>
<div id="h"></div>
<details><summary class="s">latest image sent</summary><img id="img"></details>
<script>
const key = new URLSearchParams(location.search).get('key') || '';
const q = key ? ('?key=' + encodeURIComponent(key)) : '';
let last = '';
async function tick(){
  try{
    const r = await fetch('/api/state' + q); const d = await r.json();
    document.getElementById('s').textContent =
      d.status + ' · spent $' + d.total_cost_usd.toFixed(4) + ' this run · ' + new Date().toLocaleTimeString();
    const h = document.getElementById('h'); h.innerHTML = '';
    for (const e of d.history){
      const div = document.createElement('div'); div.className = 'c' + (e.error ? ' err' : '');
      const t = document.createElement('div'); t.className = 't';
      t.textContent = e.time + (e.cost_usd ? ' · $' + e.cost_usd.toFixed(5) : '');
      div.appendChild(t); div.appendChild(document.createTextNode(e.error || e.text)); h.appendChild(div);
    }
    const top = d.history[0] ? d.history[0].time : '';
    if (top !== last){ last = top; document.getElementById('img').src = '/latest.png' + q + (q ? '&' : '?') + 't=' + Date.now(); }
  }catch(e){ document.getElementById('s').textContent = 'connection lost – retrying… (' + e + ')'; }
}
tick(); setInterval(tick, 10000);
</script></body></html>"""


def make_handler(state: State, access_key: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the console clean
            pass

        def _authorized(self, query: dict) -> bool:
            if not access_key:
                return True
            return hmac.compare_digest(query.get("key", [""])[0], access_key)

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if not self._authorized(parse_qs(url.query)):
                return self._send(403, b"forbidden: add ?key=<access_key> to the URL", "text/plain")
            if url.path == "/":
                return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if url.path == "/api/state":
                return self._send(200, json.dumps(state.snapshot()).encode(), "application/json")
            if url.path == "/latest.png":
                with state.lock:
                    png = state.latest_png
                if not png:
                    return self._send(404, b"no image yet", "text/plain")
                return self._send(200, png, "image/png")
            return self._send(404, b"not found", "text/plain")

    return Handler


def lan_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # no packet is sent; just picks the LAN interface
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def start_server(state: State, host: str, port: int, access_key: str = "") -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), make_handler(state, access_key))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
