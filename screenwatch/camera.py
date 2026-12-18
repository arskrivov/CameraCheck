"""Webcam capture via OpenCV (works on Windows, macOS and Linux)."""
from __future__ import annotations

import sys

import cv2
import numpy as np


def _backend() -> int:
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW  # DirectShow honours MJPG + 1080p on most UVC webcams
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_V4L2


class CameraError(RuntimeError):
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 1920, height: int = 1080,
                 fourcc: str = "MJPG", flush_frames: int = 5, exposure: float | None = None):
        self.index, self.width, self.height = index, width, height
        self.fourcc, self.flush_frames, self.exposure = fourcc, flush_frames, exposure
        self.cap: cv2.VideoCapture | None = None

    def open(self, warmup_frames: int = 20) -> "Camera":
        cap = cv2.VideoCapture(self.index, _backend())
        if not cap.isOpened():
            raise CameraError(
                f"Cannot open camera index {self.index}. Run `python -m screenwatch cameras` "
                "to list cameras, and close other apps using the webcam (Zoom, Teams, NexiGo app)."
            )
        if self.fourcc:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.exposure is not None:
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if sys.platform.startswith("linux") else 0)
            cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure)
        self.cap = cap
        for _ in range(warmup_frames):  # let auto-exposure / white balance settle
            cap.read()
        frame = self.read()
        h, w = frame.shape[:2]
        if (w, h) != (self.width, self.height):
            self.close()
            raise CameraError(
                f"Camera delivered {w}x{h}, but {self.width}x{self.height} was requested. "
                "Set [camera] width/height to a mode the camera supports, or try fourcc = \"YUY2\"."
            )
        return self

    def read(self) -> np.ndarray:
        if self.cap is None:
            raise CameraError("Camera is not open")
        # Drop buffered (stale) frames so the picture is from *now*, not 2 minutes ago.
        for _ in range(self.flush_frames):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise CameraError(f"Failed to read a frame from camera {self.index} (unplugged?)")
        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()


def list_cameras(max_index: int = 6) -> list[tuple[int, int, int]]:
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, _backend())
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                found.append((i, frame.shape[1], frame.shape[0]))
        cap.release()
    return found
