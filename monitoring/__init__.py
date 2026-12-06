"""Monitoring layer: severity scoring, logging, GPS matching, and visualization."""

from .logger import MonitoringLogger, load_gps_track, match_gps
from .severity import (
    CLASS_FULL_NAMES,
    CLASS_WEIGHTS,
    DetectionItem,
    FrameSummary,
    VideoSummary,
    classify_condition,
    compute_frame_severity,
    summarize_video,
)
from .visualizer import draw_detections_and_hud

__all__ = [
    "CLASS_FULL_NAMES",
    "CLASS_WEIGHTS",
    "DetectionItem",
    "FrameSummary",
    "VideoSummary",
    "classify_condition",
    "compute_frame_severity",
    "summarize_video",
    "MonitoringLogger",
    "load_gps_track",
    "match_gps",
    "draw_detections_and_hud",
]
