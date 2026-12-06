"""Road damage severity scoring and per-frame / per-video aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field

CLASS_NAMES = ("D00", "D10", "D20", "D40")

CLASS_FULL_NAMES = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole",
}

# Potholes (D40) receive the highest hazard weight, followed by alligator cracks (D20).
CLASS_WEIGHTS = {
    "D00": 1.0,
    "D10": 1.2,
    "D20": 1.8,
    "D40": 3.0,
}

# Empirical scale factor mapping weighted area ratio -> 0..100 score.
SEVERITY_SCALE = 500.0
GOOD_MAX_SCORE = 15.0
FAIR_MAX_SCORE = 45.0


@dataclass(frozen=True)
class DetectionItem:
    """Single bounding-box detection in pixel xyxy coordinates."""

    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class FrameSummary:
    """Per-frame damage counts, area ratio, severity score, and condition label."""

    frame_idx: int
    timestamp_sec: float
    counts: dict[str, int] = field(default_factory=lambda: {c: 0 for c in CLASS_NAMES})
    damage_area_ratio: float = 0.0
    severity_score: float = 0.0
    condition: str = "Good"
    lat: float | None = None
    lon: float | None = None


@dataclass
class VideoSummary:
    """Aggregated road condition summary across a processed video."""

    total_frames: int
    total_detections: int
    counts: dict[str, int]
    avg_damage_area_ratio: float
    avg_severity_score: float
    max_severity_score: float
    overall_condition: str


def classify_condition(score: float) -> str:
    """Map a 0..100 severity score to Good / Fair / Poor."""
    if score < GOOD_MAX_SCORE:
        return "Good"
    if score < FAIR_MAX_SCORE:
        return "Fair"
    return "Poor"


def compute_frame_severity(
    detections: list[DetectionItem],
    frame_width: int,
    frame_height: int,
    frame_idx: int = 0,
    timestamp_sec: float = 0.0,
) -> FrameSummary:
    """Compute weighted box-area severity score (0..100) for one frame."""
    frame_area = max(float(frame_width * frame_height), 1.0)
    counts = {c: 0 for c in CLASS_NAMES}
    total_area = 0.0
    weighted_ratio = 0.0

    for det in detections:
        if det.cls_name in counts:
            counts[det.cls_name] += 1
        area_ratio = min(det.area / frame_area, 1.0)
        total_area += area_ratio
        weight = CLASS_WEIGHTS.get(det.cls_name, 1.0)
        weighted_ratio += weight * area_ratio

    damage_area_ratio = min(total_area, 1.0)
    score = min(100.0, round(weighted_ratio * SEVERITY_SCALE, 2))
    condition = classify_condition(score)

    return FrameSummary(
        frame_idx=frame_idx,
        timestamp_sec=round(timestamp_sec, 3),
        counts=counts,
        damage_area_ratio=round(damage_area_ratio, 6),
        severity_score=score,
        condition=condition,
    )


def summarize_video(frames: list[FrameSummary]) -> VideoSummary:
    """Aggregate per-frame summaries into a single video-level report."""
    total_counts = {c: 0 for c in CLASS_NAMES}
    if not frames:
        return VideoSummary(
            total_frames=0,
            total_detections=0,
            counts=total_counts,
            avg_damage_area_ratio=0.0,
            avg_severity_score=0.0,
            max_severity_score=0.0,
            overall_condition="Good",
        )

    for fr in frames:
        for c in CLASS_NAMES:
            total_counts[c] += fr.counts.get(c, 0)

    n = len(frames)
    avg_area = sum(fr.damage_area_ratio for fr in frames) / n
    avg_score = sum(fr.severity_score for fr in frames) / n
    max_score = max(fr.severity_score for fr in frames)

    return VideoSummary(
        total_frames=n,
        total_detections=sum(total_counts.values()),
        counts=total_counts,
        avg_damage_area_ratio=round(avg_area, 6),
        avg_severity_score=round(avg_score, 2),
        max_severity_score=round(max_score, 2),
        overall_condition=classify_condition(avg_score),
    )
