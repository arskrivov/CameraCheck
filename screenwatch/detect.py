"""Find a laptop display in a camera frame and rectify (un-warp) it.

The display is located as the best bright, convex, display-shaped quadrilateral.
Once found (or clicked manually during calibration) its four corners are used
to perspective-warp the screen into a straight, front-facing image.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Plausible width/height ratios of a laptop screen seen roughly head-on
# (3:2 = 1.5, 16:10 = 1.6, 16:9 = 1.78). Wide margins allow for perspective.
MIN_ASPECT = 1.15
MAX_ASPECT = 2.4
MIN_AREA_FRACTION = 0.001   # screen at 2 m with a 110° lens is ~0.5 % of the frame
MAX_AREA_FRACTION = 0.8
BORDER_MARGIN_PX = 3        # the whole screen must be in view, not cut by the frame edge
MIN_BRIGHTNESS_GAP = 12.0   # screen must be brighter than its surroundings (0..255)


@dataclass
class Detection:
    corners: np.ndarray  # float32 (4, 2), order: top-left, top-right, bottom-right, bottom-left
    score: float
    aspect: float
    area_fraction: float
    brightness_gap: float


def order_corners(pts) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = pts[:, 1] - pts[:, 0]  # y - x
    return np.array(
        [pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]],
        dtype=np.float32,
    )


def quad_size(corners: np.ndarray) -> tuple[float, float]:
    tl, tr, br, bl = corners
    width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    return float(width), float(height)


def _candidate_masks(gray: np.ndarray) -> list[np.ndarray]:
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    masks = []
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(otsu)
    for pct in (60, 75, 85, 92):
        t = float(np.percentile(blur, pct))
        masks.append(((blur > t) * 255).astype(np.uint8))
    edges = cv2.Canny(blur, 30, 100)
    masks.append(cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2))
    kernel = np.ones((5, 5), np.uint8)
    return [cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel) for m in masks]


def _brightness_gap(gray: np.ndarray, quad: np.ndarray) -> float:
    inside = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(inside, quad.astype(np.int32), 255)
    w, h = quad_size(quad)
    ring_px = max(3, int(0.08 * min(w, h)))
    outer = cv2.dilate(inside, np.ones((ring_px * 2 + 1,) * 2, np.uint8))
    ring = cv2.subtract(outer, inside)
    if not inside.any() or not ring.any():
        return 0.0
    return float(cv2.mean(gray, inside)[0] - cv2.mean(gray, ring)[0])


def find_screen(frame: np.ndarray) -> Detection | None:
    """Return the most display-like quadrilateral in the frame, or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    frame_area = float(gray.shape[0] * gray.shape[1])
    fh, fw = gray.shape[:2]
    cands: list[Detection] = []

    for mask in _candidate_masks(gray):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            frac = area / frame_area
            if not (MIN_AREA_FRACTION <= frac <= MAX_AREA_FRACTION):
                continue
            hull = cv2.convexHull(c)
            peri = cv2.arcLength(hull, True)
            approx = None
            for eps in (0.02, 0.035, 0.05):
                a = cv2.approxPolyDP(hull, eps * peri, True)
                if len(a) == 4:
                    approx = a
                    break
            if approx is None or not cv2.isContourConvex(approx):
                continue
            quad = order_corners(approx)
            if (quad.min() < BORDER_MARGIN_PX or quad[:, 0].max() > fw - 1 - BORDER_MARGIN_PX
                    or quad[:, 1].max() > fh - 1 - BORDER_MARGIN_PX):
                continue
            quad_area = cv2.contourArea(quad)
            if quad_area <= 0 or area / quad_area < 0.80:  # must fill its quad (rectangular)
                continue
            w, h = quad_size(quad)
            aspect = w / h if h else 0.0
            if not (MIN_ASPECT <= aspect <= MAX_ASPECT):
                continue
            gap = _brightness_gap(gray, quad)
            if gap < MIN_BRIGHTNESS_GAP:
                continue
            cands.append(Detection(quad, quad_area * min(gap, 80.0), aspect, quad_area / frame_area, gap))
    if not cands:
        return None
    best = max(cands, key=lambda d: d.score)
    # The winner may be the outer edge of the dark bezel. Prefer a slightly smaller,
    # brighter quad nested inside it: that is the lit panel itself.
    outer = cv2.dilate(_fill(gray.shape, best.corners), np.ones((5, 5), np.uint8))
    nested = [d for d in cands
              if d.area_fraction >= 0.6 * best.area_fraction
              and all(outer[int(round(y)), int(round(x))] for x, y in d.corners)]
    return max(nested, key=lambda d: d.brightness_gap)


def _fill(shape, quad: np.ndarray) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, quad.astype(np.int32), 255)
    return m


def warp_screen(
    frame: np.ndarray,
    corners: np.ndarray,
    min_output_width: int = 0,
    sharpen: bool = False,
) -> np.ndarray:
    """Perspective-correct the screen region.

    The output keeps the screen's native pixel size in the camera image; if that is
    narrower than ``min_output_width`` it is upscaled in the same single warp
    (upscaling adds no detail, but the vision model then sees small text across
    more 32 px patches, which helps it read).
    """
    corners = order_corners(corners)
    w, h = quad_size(corners)
    scale = max(1.0, min_output_width / w) if min_output_width else 1.0
    out_w, out_h = int(round(w * scale)), int(round(h * scale))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(corners, dst)
    out = cv2.warpPerspective(frame, m, (out_w, out_h), flags=cv2.INTER_CUBIC)
    if sharpen:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=max(1.0, scale * 0.8))
        out = cv2.addWeighted(out, 1.6, blurred, -0.6, 0)
    return out


def draw_overlay(frame: np.ndarray, corners: np.ndarray | None, label: str = "") -> np.ndarray:
    vis = frame.copy()
    if corners is not None:
        pts = order_corners(corners).astype(np.int32)
        cv2.polylines(vis, [pts], True, (0, 255, 0), 3)
        for i, (x, y) in enumerate(pts):
            cv2.circle(vis, (int(x), int(y)), 8, (0, 0, 255), -1)
            cv2.putText(vis, "TL TR BR BL".split()[i], (int(x) + 10, int(y) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    if label:
        cv2.putText(vis, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return vis
