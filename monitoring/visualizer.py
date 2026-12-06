"""OpenCV visualization helpers for road damage boxes and severity HUD."""

from __future__ import annotations

import cv2
import numpy as np

from .severity import DetectionItem, FrameSummary

# BGR colors for OpenCV drawing
CLASS_COLORS = {
    "D00": (0, 215, 255),   # Amber / Yellow
    "D10": (0, 140, 255),   # Orange
    "D20": (255, 0, 200),   # Magenta
    "D40": (0, 0, 255),     # Red (highest priority)
}

CONDITION_COLORS = {
    "Good": (60, 180, 75),
    "Fair": (0, 180, 255),
    "Poor": (0, 0, 230),
}


def draw_detections_and_hud(
    frame_bgr: np.ndarray,
    detections: list[DetectionItem],
    summary: FrameSummary,
) -> np.ndarray:
    """Draw bounding boxes, labels, and a compact severity HUD onto a frame copy."""
    canvas = frame_bgr.copy()

    for det in detections:
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        color = CLASS_COLORS.get(det.cls_name, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{det.cls_name} {det.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        top = max(y1 - th - 6, 0)
        cv2.rectangle(canvas, (x1, top), (x1 + tw + 6, top + th + 6), color, -1)
        cv2.putText(canvas, label, (x1 + 3, top + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Compact HUD banner at top-left
    hud_color = CONDITION_COLORS.get(summary.condition, (200, 200, 200))
    cv2.rectangle(canvas, (8, 8), (355, 62), (20, 20, 20), -1)
    cv2.rectangle(canvas, (8, 8), (14, 62), hud_color, -1)

    line1 = f"Road: {summary.condition} | Score: {summary.severity_score:.1f}/100"
    c = summary.counts
    line2 = f"D00:{c['D00']}  D10:{c['D10']}  D20:{c['D20']}  D40:{c['D40']}"
    cv2.putText(canvas, line1, (22, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (22, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas
