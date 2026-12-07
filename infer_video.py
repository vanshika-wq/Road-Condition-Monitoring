"""CPU-friendly video & webcam inference with road damage monitoring logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from monitoring import (
    DetectionItem,
    FrameSummary,
    MonitoringLogger,
    VideoSummary,
    compute_frame_severity,
    draw_detections_and_hud,
    load_gps_track,
    match_gps,
    summarize_video,
)

DEFAULT_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def resolve_weights(explicit_weights: str | None = None) -> Path:
    """Pick explicit weights, else weights/best.pt (final), else baseline/best.pt."""
    if explicit_weights:
        p = Path(explicit_weights)
        if not p.exists():
            raise FileNotFoundError(f"Weights file not found: {p}")
        return p
    for cand in (Path("weights/best.pt"), Path("baseline/best.pt")):
        if cand.exists():
            return cand
    raise FileNotFoundError("No model weights found (checked weights/best.pt, baseline/best.pt).")


def extract_detections(result, model_names: dict[int, str] | None = None) -> list[DetectionItem]:
    """Convert a single Ultralytics Results object into DetectionItem records."""
    names = model_names or getattr(result, "names", None) or DEFAULT_NAMES
    items: list[DetectionItem] = []
    if result.boxes is None or len(result.boxes) == 0:
        return items

    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    clss = result.boxes.cls.cpu().numpy().astype(int)
    for box, conf, cls_id in zip(xyxy, confs, clss):
        cls_name = names.get(int(cls_id), f"C{int(cls_id)}")
        items.append(
            DetectionItem(
                cls_name=cls_name,
                conf=float(conf),
                x1=float(box[0]),
                y1=float(box[1]),
                x2=float(box[2]),
                y2=float(box[3]),
            )
        )
    return items


def iter_video_monitoring(
    source: str | int,
    weights: str | Path,
    imgsz: int = 640,
    conf: float = 0.25,
    skip_frames: int = 1,
    gps_csv: str | Path | None = None,
    log_dir: str | Path | None = "outputs/logs",
    output_video: str | Path | None = None,
    max_frames: int | None = None,
    session_name: str = "road_run",
    model=None,
) -> Iterator[tuple[np.ndarray, FrameSummary, list[DetectionItem]]]:
    """Stream annotated frames and FrameSummary objects from video or webcam."""
    if model is None:
        from ultralytics import YOLO

        model = YOLO(str(weights))
    gps_points = load_gps_track(gps_csv) if gps_csv else []
    logger = MonitoringLogger(log_dir, session_name=session_name) if log_dir else None

    cap_source: str | int = int(source) if isinstance(source, str) and source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        if logger:
            logger.close()
        raise RuntimeError(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    writer = None
    if output_video:
        out_path = Path(output_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    summaries: list[FrameSummary] = []
    last_detections: list[DetectionItem] = []
    frame_idx = 0
    step = max(1, int(skip_frames))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if max_frames is not None and frame_idx >= max_frames:
                break

            timestamp_sec = frame_idx / fps
            if frame_idx % step == 0:
                preds = model.predict(frame, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
                last_detections = extract_detections(preds[0], model.names)

            summary = compute_frame_severity(
                last_detections,
                frame_width=width,
                frame_height=height,
                frame_idx=frame_idx,
                timestamp_sec=timestamp_sec,
            )
            if gps_points:
                summary.lat, summary.lon = match_gps(gps_points, timestamp_sec)

            annotated = draw_detections_and_hud(frame, last_detections, summary)
            if writer is not None:
                writer.write(annotated)
            if logger is not None:
                logger.log_frame(summary)

            summaries.append(summary)
            frame_idx += 1
            yield annotated, summary, last_detections
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if logger is not None:
            video_summary = summarize_video(summaries)
            logger.finalize(video_summary)
            summary_json = Path(log_dir) / f"{session_name}_summary.json"
            summary_json.write_text(json.dumps(video_summary.__dict__, indent=2), encoding="utf-8")


def run_cli(args: argparse.Namespace) -> VideoSummary:
    weights = resolve_weights(args.weights)
    summaries: list[FrameSummary] = []
    for _annotated, summary, _dets in iter_video_monitoring(
        source=args.source,
        weights=weights,
        imgsz=args.imgsz,
        conf=args.conf,
        skip_frames=args.skip_frames,
        gps_csv=args.gps,
        log_dir=args.log_dir,
        output_video=args.output,
        max_frames=args.max_frames,
        session_name=args.session_name,
    ):
        summaries.append(summary)

    final_summary = summarize_video(summaries)
    print(f"Processed {final_summary.total_frames} frames | Detections: {final_summary.total_detections}")
    print(f"Counts: {final_summary.counts}")
    print(
        f"Overall Condition: {final_summary.overall_condition} "
        f"(avg severity={final_summary.avg_severity_score}, max={final_summary.max_severity_score})"
    )
    return final_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run road damage detection & monitoring on video or webcam.")
    parser.add_argument("--source", type=str, default="assets/sample_road.mp4", help="Video path or webcam index (e.g. 0).")
    parser.add_argument("--weights", type=str, default=None, help="Path to .pt weights (default: best.pt or baseline/best.pt).")
    parser.add_argument("--output", type=str, default="outputs/annotated_road.mp4", help="Annotated output video path.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--skip-frames", type=int, default=1, help="Run inference every N frames for faster CPU playback.")
    parser.add_argument("--gps", type=str, default=None, help="Optional GPS CSV (lat, lon, timestamp).")
    parser.add_argument("--log-dir", type=str, default="outputs/logs", help="Directory for CSV/SQLite/JSON logs.")
    parser.add_argument("--session-name", type=str, default="road_run")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap for quick tests.")
    return parser.parse_args()


if __name__ == "__main__":
    run_cli(parse_args())
