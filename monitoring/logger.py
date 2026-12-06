"""Timestamped CSV + SQLite logging and optional GPS track matching."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .severity import FrameSummary, VideoSummary


@dataclass(frozen=True)
class GpsPoint:
    """Single GPS coordinate anchored to relative elapsed seconds."""

    t_sec: float
    lat: float
    lon: float


def _parse_timestamp_to_sec(raw: str, base_dt: datetime | None) -> tuple[float, datetime | None]:
    """Parse either numeric seconds ('1.5') or an ISO-8601 timestamp string."""
    raw = raw.strip()
    try:
        return float(raw), base_dt
    except ValueError:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if base_dt is None:
            base_dt = dt
        return (dt - base_dt).total_seconds(), base_dt


def load_gps_track(csv_path: str | Path) -> list[GpsPoint]:
    """Load GPS track from a CSV with columns: lat, lon, timestamp."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"GPS CSV not found: {path}")

    points: list[GpsPoint] = []
    base_dt: datetime | None = None
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            norm = {k.strip().lower(): v for k, v in row.items() if k is not None}
            lat = float(norm["lat"])
            lon = float(norm["lon"])
            t_sec, base_dt = _parse_timestamp_to_sec(norm["timestamp"], base_dt)
            points.append(GpsPoint(t_sec=t_sec, lat=lat, lon=lon))

    points.sort(key=lambda p: p.t_sec)
    return points


def match_gps(points: list[GpsPoint], elapsed_sec: float) -> tuple[float | None, float | None]:
    """Return nearest GPS (lat, lon) for a given elapsed video timestamp."""
    if not points:
        return None, None
    nearest = min(points, key=lambda p: abs(p.t_sec - elapsed_sec))
    return nearest.lat, nearest.lon


class MonitoringLogger:
    """Persist per-frame road condition metrics to CSV and SQLite."""

    CSV_FIELDS = [
        "session_id",
        "logged_at_utc",
        "frame_idx",
        "timestamp_sec",
        "D00",
        "D10",
        "D20",
        "D40",
        "total_detections",
        "damage_area_ratio",
        "severity_score",
        "condition",
        "lat",
        "lon",
    ]

    def __init__(self, log_dir: str | Path, session_name: str = "session") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.session_name = session_name
        self.created_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

        self.csv_path = self.log_dir / f"{session_name}_frames.csv"
        self.db_path = self.log_dir / "road_monitoring.db"

        self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self.CSV_FIELDS)
        self._csv_writer.writeheader()

        self._conn = sqlite3.connect(self.db_path)
        self._init_db()
        self.session_id = self._insert_session()

    def _init_db(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_name TEXT NOT NULL,
                created_utc TEXT NOT NULL,
                total_frames INTEGER DEFAULT 0,
                total_detections INTEGER DEFAULT 0,
                avg_severity REAL DEFAULT 0.0,
                overall_condition TEXT DEFAULT 'Good'
            );
            CREATE TABLE IF NOT EXISTS frame_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                logged_at_utc TEXT NOT NULL,
                frame_idx INTEGER NOT NULL,
                timestamp_sec REAL NOT NULL,
                d00 INTEGER NOT NULL,
                d10 INTEGER NOT NULL,
                d20 INTEGER NOT NULL,
                d40 INTEGER NOT NULL,
                damage_area_ratio REAL NOT NULL,
                severity_score REAL NOT NULL,
                condition TEXT NOT NULL,
                lat REAL,
                lon REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );
            """
        )
        self._conn.commit()

    def _insert_session(self) -> int:
        cur = self._conn.execute(
            "INSERT INTO sessions (session_name, created_utc) VALUES (?, ?)",
            (self.session_name, self.created_utc),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def log_frame(self, summary: FrameSummary) -> None:
        """Write one frame summary to CSV and SQLite."""
        now_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        d00 = summary.counts.get("D00", 0)
        d10 = summary.counts.get("D10", 0)
        d20 = summary.counts.get("D20", 0)
        d40 = summary.counts.get("D40", 0)
        total_det = d00 + d10 + d20 + d40

        self._csv_writer.writerow(
            {
                "session_id": self.session_id,
                "logged_at_utc": now_utc,
                "frame_idx": summary.frame_idx,
                "timestamp_sec": summary.timestamp_sec,
                "D00": d00,
                "D10": d10,
                "D20": d20,
                "D40": d40,
                "total_detections": total_det,
                "damage_area_ratio": summary.damage_area_ratio,
                "severity_score": summary.severity_score,
                "condition": summary.condition,
                "lat": summary.lat if summary.lat is not None else "",
                "lon": summary.lon if summary.lon is not None else "",
            }
        )

        self._conn.execute(
            """
            INSERT INTO frame_logs (
                session_id, logged_at_utc, frame_idx, timestamp_sec,
                d00, d10, d20, d40, damage_area_ratio, severity_score,
                condition, lat, lon
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.session_id,
                now_utc,
                summary.frame_idx,
                summary.timestamp_sec,
                d00,
                d10,
                d20,
                d40,
                summary.damage_area_ratio,
                summary.severity_score,
                summary.condition,
                summary.lat,
                summary.lon,
            ),
        )

    def finalize(self, video_summary: VideoSummary) -> None:
        """Update session summary row and close file/DB handles."""
        self._conn.execute(
            """
            UPDATE sessions
            SET total_frames = ?, total_detections = ?, avg_severity = ?, overall_condition = ?
            WHERE id = ?
            """,
            (
                video_summary.total_frames,
                video_summary.total_detections,
                video_summary.avg_severity_score,
                video_summary.overall_condition,
                self.session_id,
            ),
        )
        self._conn.commit()
        self.close()

    def close(self) -> None:
        if not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()
        self._conn.close()
