"""Streamlit dashboard for Road Condition Monitoring (Video / Image / Webcam / --demo)."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from infer_video import extract_detections, iter_video_monitoring, resolve_weights
from monitoring import CLASS_FULL_NAMES, compute_frame_severity, draw_detections_and_hud, summarize_video

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Road Condition Monitoring",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def ensure_ultralytics_patched() -> bool:
    """Ensure custom DAT/Slim-neck blocks are registered (needed on cloud hosts)."""
    try:
        from tools.patch_ultralytics import apply_patches, check_patches, find_ultralytics_dir

        pkg_dir = find_ultralytics_dir()
        ok, _ = check_patches(pkg_dir)
        if not ok:
            apply_patches(pkg_dir)
        return True
    except Exception:
        return False


@st.cache_resource
def load_yolo_model(weights_path: str):
    """Cache YOLO model in memory across Streamlit reruns (saves RAM on cloud)."""
    from ultralytics import YOLO

    return YOLO(weights_path)


def parse_cli_args() -> argparse.Namespace:
    """Parse optional flags passed after `--` (e.g. `streamlit run app.py -- --demo`)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--demo", action="store_true", help="Auto-run bundled sample road video.")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--conf", type=float, default=0.12)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--skip-frames", type=int, default=2)
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args


def resolve_default_weights(cli_weights: str | None) -> str:
    if cli_weights:
        return cli_weights
    for cand in (APP_DIR / "weights" / "best.pt", APP_DIR / "baseline" / "best.pt"):
        if cand.exists():
            return str(cand)
    try:
        return str(resolve_weights(None))
    except FileNotFoundError:
        return str(APP_DIR / "baseline" / "best.pt")


def run_single_image(image_bgr: np.ndarray, weights_path: str, imgsz: int, conf: float):
    """Run detection + severity scoring on a single BGR image."""
    model = load_yolo_model(weights_path)
    preds = model.predict(image_bgr, imgsz=imgsz, conf=conf, device="cpu", verbose=False)
    dets = extract_detections(preds[0], model.names)
    h, w = image_bgr.shape[:2]
    summary = compute_frame_severity(dets, frame_width=w, frame_height=h, frame_idx=0, timestamp_sec=0.0)
    annotated = draw_detections_and_hud(image_bgr, dets, summary)
    return annotated, summary, dets


def main() -> None:
    ensure_ultralytics_patched()
    cli = parse_cli_args()

    st.title("Road Condition Monitoring System")
    st.caption("YOLOv8 + DAT + Slim-neck + MPDIoU | RDD2022 4-Class Damage Detection & Severity Analytics")

    with st.sidebar:
        st.header("Configuration")
        modes = ["Demo Video", "Upload Video", "Photo / Browser Camera", "Webcam (Local)"]
        source_mode = st.radio("Input Source", modes, index=0)

        weights_path = st.text_input("Model Weights (.pt)", value=resolve_default_weights(cli.weights))
        st.caption(f"Using `{Path(weights_path).name}` (use `0.10–0.15` for close-up photos, `0.20–0.25` for dashcam).")
        conf_thres = st.slider("Confidence Threshold", min_value=0.05, max_value=0.80, value=float(cli.conf), step=0.01)
        imgsz_opts = [320, 480, 640]
        imgsz = st.selectbox(
            "Inference Image Size",
            options=imgsz_opts,
            index=imgsz_opts.index(cli.imgsz) if cli.imgsz in imgsz_opts else 2,
        )
        skip_frames = st.slider("Skip Frames (CPU speedup)", min_value=1, max_value=5, value=int(cli.skip_frames))

        uploaded_video = None
        uploaded_gps = None
        uploaded_image = None
        camera_snap = None
        cam_index = 0

        if source_mode == "Upload Video":
            uploaded_video = st.file_uploader("Upload Road Video", type=["mp4", "avi", "mov", "mkv"])
            uploaded_gps = st.file_uploader("Optional GPS Track CSV (timestamp,lat,lon)", type=["csv"])
        elif source_mode == "Photo / Browser Camera":
            uploaded_image = st.file_uploader("Upload Road Image", type=["jpg", "jpeg", "png"])
            camera_snap = st.camera_input("Or Take a Snapshot")
        elif source_mode == "Webcam (Local)":
            cam_index = int(st.number_input("Webcam Index", min_value=0, max_value=5, value=0, step=1))

        run_clicked = st.button("Start Monitoring", type="primary", width="stretch")
        stop_clicked = st.button("Stop", width="stretch")

    if stop_clicked:
        st.session_state["stop_requested"] = True

    col_video, col_stats = st.columns([3, 2])
    with col_video:
        st.subheader("Annotated Feed")
        frame_slot = st.empty()
        btn_slot = st.empty()
        quick_demo_clicked = False
        if not run_clicked and "last_df" not in st.session_state and source_mode == "Demo Video":
            quick_demo_clicked = btn_slot.button("Run Demo Video Now", type="primary")
    with col_stats:
        st.subheader("Live Road Condition")
        cond_slot = st.empty()
        kpi_row = st.columns(4)
        d00_slot = kpi_row[0].empty()
        d10_slot = kpi_row[1].empty()
        d20_slot = kpi_row[2].empty()
        d40_slot = kpi_row[3].empty()
        chart_slot = st.empty()

    map_slot = st.empty()
    report_slot = st.empty()

    auto_demo = cli.demo and source_mode == "Demo Video" and not st.session_state.get("demo_ran", False)
    should_run = (
        run_clicked
        or quick_demo_clicked
        or auto_demo
        or (source_mode == "Photo / Browser Camera" and (uploaded_image is not None or camera_snap is not None))
    )

    if not should_run and "last_df" not in st.session_state:
        frame_slot.info("Click **Run Demo Video Now** below (or choose another source in the sidebar and click **Start Monitoring**).")

    if should_run:
        btn_slot.empty()
        st.session_state["stop_requested"] = False
        if auto_demo:
            st.session_state["demo_ran"] = True

        resolved_weights = Path(weights_path)
        if not resolved_weights.is_absolute():
            resolved_weights = APP_DIR / resolved_weights
        if not resolved_weights.exists():
            st.error(f"Weights file not found: {resolved_weights}")
            return

        if source_mode == "Photo / Browser Camera":
            img_file = camera_snap if camera_snap is not None else uploaded_image
            if img_file is None:
                st.warning("Upload an image or take a camera snapshot.")
                return
            file_bytes = np.asarray(bytearray(img_file.getvalue()), dtype=np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                st.error("Could not decode the uploaded image.")
                return

            annotated, summary, dets = run_single_image(img_bgr, str(resolved_weights), imgsz, conf_thres)
            frame_slot.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
            if not dets:
                chart_slot.info(
                    f"No detections >= {conf_thres:.2f} with `{resolved_weights.name}` at imgsz={imgsz}. "
                    "For close-up web photos, try `Inference Image Size = 480` or lower Confidence."
                )
            badge = {"Good": "🟢 Good", "Fair": "🟡 Fair", "Poor": "🔴 Poor"}.get(summary.condition, summary.condition)
            cond_slot.metric("Road Condition", badge, delta=f"Score: {summary.severity_score:.1f} / 100")
            d00_slot.metric("D00", summary.counts["D00"], help=CLASS_FULL_NAMES["D00"])
            d10_slot.metric("D10", summary.counts["D10"], help=CLASS_FULL_NAMES["D10"])
            d20_slot.metric("D20", summary.counts["D20"], help=CLASS_FULL_NAMES["D20"])
            d40_slot.metric("D40", summary.counts["D40"], help=CLASS_FULL_NAMES["D40"])
            df = pd.DataFrame(
                [
                    {
                        "time_s": 0.0,
                        "severity": summary.severity_score,
                        "D00": summary.counts["D00"],
                        "D10": summary.counts["D10"],
                        "D20": summary.counts["D20"],
                        "D40": summary.counts["D40"],
                        "area_ratio": summary.damage_area_ratio,
                        "condition": summary.condition,
                        "lat": None,
                        "lon": None,
                    }
                ]
            )
            st.session_state["last_df"] = df
            st.session_state["last_summary"] = summarize_video([summary])
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="rcm_dash_"))
            log_dir = Path(tempfile.gettempdir()) / "rcm_logs"
            gps_path: Path | None = None

            if source_mode == "Demo Video":
                demo_vid = APP_DIR / "assets" / "sample_road.mp4"
                if not demo_vid.exists():
                    st.error(f"Demo video not found at {demo_vid}")
                    return
                source: str | int = str(demo_vid)
                sample_gps = APP_DIR / "assets" / "sample_gps.csv"
                if sample_gps.exists():
                    gps_path = sample_gps
            elif source_mode == "Upload Video":
                if uploaded_video is None:
                    st.warning("Please upload a video file first.")
                    return
                vid_file = tmp_dir / uploaded_video.name
                vid_file.write_bytes(uploaded_video.getbuffer())
                source = str(vid_file)
                if uploaded_gps is not None:
                    gps_path = tmp_dir / uploaded_gps.name
                    gps_path.write_bytes(uploaded_gps.getbuffer())
            else:
                source = cam_index

            records: list[dict] = []
            summaries = []
            max_frames = 300 if source_mode == "Webcam (Local)" else None
            cached_model = load_yolo_model(str(resolved_weights))

            try:
                for annotated, summary, _dets in iter_video_monitoring(
                    source=source,
                    weights=resolved_weights,
                    imgsz=imgsz,
                    conf=conf_thres,
                    skip_frames=skip_frames,
                    gps_csv=gps_path,
                    log_dir=log_dir,
                    output_video=None,
                    max_frames=max_frames,
                    session_name="dashboard_run",
                    model=cached_model,
                ):
                    if st.session_state.get("stop_requested", False):
                        break

                    summaries.append(summary)
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    frame_slot.image(rgb, channels="RGB", width="stretch")

                    badge = {"Good": "🟢 Good", "Fair": "🟡 Fair", "Poor": "🔴 Poor"}.get(summary.condition, summary.condition)
                    cond_slot.metric("Current Condition", badge, delta=f"Score: {summary.severity_score:.1f} / 100")

                    d00_slot.metric("D00", summary.counts["D00"], help=CLASS_FULL_NAMES["D00"])
                    d10_slot.metric("D10", summary.counts["D10"], help=CLASS_FULL_NAMES["D10"])
                    d20_slot.metric("D20", summary.counts["D20"], help=CLASS_FULL_NAMES["D20"])
                    d40_slot.metric("D40", summary.counts["D40"], help=CLASS_FULL_NAMES["D40"])

                    records.append(
                        {
                            "time_s": summary.timestamp_sec,
                            "severity": summary.severity_score,
                            "D00": summary.counts["D00"],
                            "D10": summary.counts["D10"],
                            "D20": summary.counts["D20"],
                            "D40": summary.counts["D40"],
                            "area_ratio": summary.damage_area_ratio,
                            "condition": summary.condition,
                            "lat": summary.lat,
                            "lon": summary.lon,
                        }
                    )
                    df = pd.DataFrame(records)
                    chart_slot.line_chart(df.set_index("time_s")[["severity"]], height=220)
            except Exception as exc:
                st.error(
                    f"Playback/Inference error: {exc}. "
                    "Note: Local OpenCV webcam only works on your laptop; on cloud, use Demo Video, Upload Video, or Photo / Browser Camera."
                )
                return

            if records:
                st.session_state["last_df"] = pd.DataFrame(records)
                st.session_state["last_summary"] = summarize_video(summaries)

    if "last_df" in st.session_state:
        df = st.session_state["last_df"]
        video_summary = st.session_state["last_summary"]

        gps_df = df.dropna(subset=["lat", "lon"])
        if not gps_df.empty:
            with map_slot.container():
                st.subheader("GPS Damage Track")
                st.map(gps_df[["lat", "lon"]])

        with report_slot.container():
            st.subheader("Session Summary & Report")
            s_cols = st.columns(4)
            s_cols[0].metric("Overall Condition", video_summary.overall_condition)
            s_cols[1].metric("Avg Severity", f"{video_summary.avg_severity_score:.1f} / 100")
            s_cols[2].metric("Max Severity", f"{video_summary.max_severity_score:.1f} / 100")
            s_cols[3].metric("Total Detections", video_summary.total_detections)

            st.dataframe(df.tail(25), width="stretch")
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Road Condition Report (CSV)",
                data=csv_bytes,
                file_name="road_condition_report.csv",
                mime="text/csv",
                width="stretch",
            )


if __name__ == "__main__":
    main()
