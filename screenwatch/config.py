from __future__ import annotations

import copy
import json
import tomllib
from datetime import datetime
from pathlib import Path

import numpy as np

DEFAULTS = {
    "camera": {"index": 0, "width": 1920, "height": 1080, "fourcc": "MJPG",
               "warmup_frames": 20, "flush_frames": 5, "exposure": None},
    "screen": {"mode": "fixed", "calibration_file": "calibration.json",
               "min_output_width": 1600, "sharpen": True, "skip_if_unchanged_below": 0.0},
    "schedule": {"min_interval_seconds": 100, "max_interval_seconds": 150, "max_consecutive_failures": 3},
    "openai": {"model": "gpt-5.4-mini", "detail": "high", "reasoning_effort": "low",
               "max_output_tokens": 1500, "prompt": "Describe what is on this screen in 2 sentences."},
    "notify": {"ntfy_topic": "", "ntfy_server": "https://ntfy.sh", "ntfy_token": "",
               "silent_reply": "NOTHING", "notify_errors": True},
    "web": {"enabled": True, "host": "0.0.0.0", "port": 8765, "access_key": ""},
    "storage": {"data_dir": "data", "save_images": True},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in out:
            raise KeyError(f"Unknown config section/key: {k!r}")
        if isinstance(v, dict):
            unknown = set(v) - set(out[k])
            if unknown:
                raise KeyError(f"Unknown key(s) in [{k}]: {sorted(unknown)}")
            out[k].update(v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config {p} not found. Copy config.example.toml to {p} and edit it.")
    with p.open("rb") as f:
        cfg = _merge(DEFAULTS, tomllib.load(f))
    s = cfg["schedule"]
    if not 0 < s["min_interval_seconds"] <= s["max_interval_seconds"]:
        raise ValueError("[schedule] needs 0 < min_interval_seconds <= max_interval_seconds, got "
                         f"{s['min_interval_seconds']} and {s['max_interval_seconds']}")
    cfg["_base_dir"] = str(p.resolve().parent)
    return cfg


def resolve(cfg: dict, rel: str) -> Path:
    q = Path(rel)
    return q if q.is_absolute() else Path(cfg["_base_dir"]) / q


def save_calibration(path: Path, corners: np.ndarray, frame_shape) -> None:
    path.write_text(json.dumps({
        "corners": np.asarray(corners).round(2).tolist(),
        "frame_size": [int(frame_shape[1]), int(frame_shape[0])],
        "created": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))


def load_calibration(path: Path, frame_shape) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"No calibration at {path}. Run: python -m screenwatch calibrate")
    data = json.loads(path.read_text())
    w, h = data["frame_size"]
    if (w, h) != (frame_shape[1], frame_shape[0]):
        raise ValueError(f"Calibration was made at {w}x{h} but camera gives "
                         f"{frame_shape[1]}x{frame_shape[0]}. Re-run calibrate.")
    return np.array(data["corners"], dtype=np.float32)
