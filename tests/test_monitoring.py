"""Unit tests for road condition severity scoring, GPS matching, and logging."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

import pytest

from monitoring import (
    DetectionItem,
    MonitoringLogger,
    classify_condition,
    compute_frame_severity,
    load_gps_track,
    match_gps,
    summarize_video,
)


def test_severity_empty_and_thresholds():
    empty = compute_frame_severity([], frame_width=640, frame_height=480)
    assert empty.severity_score == 0.0
    assert empty.condition == "Good"
    assert classify_condition(0.0) == "Good"
    assert classify_condition(20.0) == "Fair"
    assert classify_condition(50.0) == "Poor"


def test_pothole_weighted_higher_than_crack():
    # Identical box area (100x100 on 640x480)
    crack = [DetectionItem("D00", 0.9, 0, 0, 100, 100)]
    pothole = [DetectionItem("D40", 0.9, 0, 0, 100, 100)]
    s_crack = compute_frame_severity(crack, 640, 480)
    s_pothole = compute_frame_severity(pothole, 640, 480)
    assert s_pothole.severity_score == pytest.approx(s_crack.severity_score * 3.0, abs=0.05)


def test_video_summary_aggregation():
    f1 = compute_frame_severity([DetectionItem("D00", 0.8, 0, 0, 80, 40)], 640, 480, frame_idx=0, timestamp_sec=0.0)
    f2 = compute_frame_severity([DetectionItem("D40", 0.9, 0, 0, 200, 150)], 640, 480, frame_idx=1, timestamp_sec=1.0)
    summary = summarize_video([f1, f2])
    assert summary.total_frames == 2
    assert summary.total_detections == 2
    assert summary.counts["D00"] == 1
    assert summary.counts["D40"] == 1
    assert summary.max_severity_score >= summary.avg_severity_score


def test_gps_matching_and_logger(tmp_path: Path):
    gps_csv = tmp_path / "gps.csv"
    gps_csv.write_text("timestamp,lat,lon\n0.0,28.60,77.20\n2.0,28.61,77.21\n", encoding="utf-8")
    pts = load_gps_track(gps_csv)
    assert match_gps(pts, 1.8) == (28.61, 77.21)

    logger = MonitoringLogger(tmp_path / "logs", session_name="test_run")
    fr = compute_frame_severity([DetectionItem("D20", 0.7, 10, 10, 110, 110)], 640, 480, frame_idx=0, timestamp_sec=0.0)
    fr.lat, fr.lon = match_gps(pts, 0.1)
    logger.log_frame(fr)
    logger.finalize(summarize_video([fr]))

    with (tmp_path / "logs" / "test_run_frames.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["D20"] == "1"

    conn = sqlite3.connect(tmp_path / "logs" / "road_monitoring.db")
    n_logs = conn.execute("SELECT COUNT(*) FROM frame_logs").fetchone()[0]
    conn.close()
    assert n_logs == 1
