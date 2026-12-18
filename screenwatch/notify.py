"""Push notifications to the phone via ntfy (free iOS/Android app, no account needed)."""
from __future__ import annotations

import urllib.request


class Ntfy:
    def __init__(self, topic: str, server: str = "https://ntfy.sh", token: str = ""):
        if not topic:
            raise ValueError("ntfy topic is empty")
        self.url = f"{server.rstrip('/')}/{topic}"
        self.token = token

    def send(self, message: str, title: str = "Screen watcher", priority: str = "default",
             tags: str = "", click_url: str = "") -> None:
        body = message.encode("utf-8")[:4000]  # ntfy message limit is 4096 bytes
        headers = {"Title": title.encode("utf-8").decode("latin-1", "ignore"),
                   "Priority": priority}
        if tags:
            headers["Tags"] = tags
        if click_url:
            headers["Click"] = click_url
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=15) as r:
            if r.status >= 300:
                raise RuntimeError(f"ntfy returned HTTP {r.status}")
