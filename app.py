from __future__ import annotations

import tempfile
import time
from pathlib import Path

import cv2
import streamlit as st

from core import BlurConfig, PrivacyDetector, process_video
from core.video import FrameAnonymizer, LatestFrameCamera

st.set_page_config(
    page_title="Video Privacy Protection",
    page_icon="🛡️",
    layout="centered",
)


@st.cache_resource
def load_detector() -> PrivacyDetector:
    return PrivacyDetector(prefer_yolo=True)


def main() -> None:
    st.title("Video Privacy Protection")

    detector = load_detector()

    with st.sidebar:
        st.header("Settings")
        blur_label = st.radio("Blur Style", ["Gaussian Blur", "Pixelate"], horizontal=True)
        blur_mode = "pixelate" if blur_label == "Pixelate" else "gaussian"
        blur_strength = st.slider("Blur Strength", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
        person_conf = st.slider("Person Confidence", min_value=0.15, max_value=0.80, value=0.30, step=0.05)
        st.divider()
        st.caption(f"Detector: **{detector.backend_label}**")

    detector.person_conf = person_conf
    blur_config = BlurConfig(mode=blur_mode, strength=blur_strength)

    tab_upload, tab_live = st.tabs(["Upload Video", "Live Camera"])

    with tab_upload:
        _render_upload_tab(detector, blur_config)

    with tab_live:
        _render_live_camera_tab(detector, blur_config)


def _render_upload_tab(detector: PrivacyDetector, blur_config: BlurConfig) -> None:
    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"],
        help="Supported formats: MP4, AVI, MOV, MKV",
    )

    if uploaded is None:
        return

    if st.button("Process Video", type="primary", use_container_width=True):
        suffix = Path(uploaded.name).suffix.lower() or ".mp4"
        stem = Path(uploaded.name).stem

        progress_bar = st.progress(0, text="Reading video...")
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / f"input{suffix}"
            out_path = Path(tmpdir) / f"{stem}_anonymized.mp4"
            in_path.write_bytes(uploaded.getvalue())

            def on_progress(done: int, total: int) -> None:
                pct = min(100, int(round((done / max(total, 1)) * 100)))
                progress_bar.progress(pct, text=f"Processing frame {done} / {total} ({pct}%)")

            try:
                stats = process_video(
                    in_path,
                    out_path,
                    detector=detector,
                    blur_config=blur_config,
                    progress_callback=on_progress,
                )
                output_bytes = out_path.read_bytes()
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Processing failed: {exc}")
                return

        progress_bar.progress(100, text="Done!")
        st.session_state["last_result"] = {
            "bytes": output_bytes,
            "filename": f"{stem}_anonymized.mp4",
            "stats": stats,
        }

    result = st.session_state.get("last_result")
    if result is not None:
        stats = result["stats"]
        st.video(result["bytes"])

        st.download_button(
            label="Download Anonymized Video",
            data=result["bytes"],
            file_name=result["filename"],
            mime="video/mp4",
            type="primary",
            use_container_width=True,
        )

        if stats.total_people == 0:
            st.info("No people were detected in this video. All frames were preserved cleanly.")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Frames", stats.total_frames)
        c2.metric("Frames w/ People", stats.frames_with_people)
        c3.metric("Face / Fallback", f"{stats.face_blurs} / {stats.fallback_blurs}")
        c4.metric("Time", f"{stats.elapsed_seconds:.1f}s")
        st.caption(f"{stats.width}×{stats.height} · {stats.fps:.1f} FPS · {stats.backend}")


def _render_live_camera_tab(detector: PrivacyDetector, blur_config: BlurConfig) -> None:
    run_cam = st.toggle("Start Live Camera", value=False)

    if not run_cam:
        st.info("Toggle **Start Live Camera** to preview real-time head-to-neck privacy blurring.")
        return

    frame_slot = st.empty()
    status_slot = st.empty()

    cam = LatestFrameCamera(camera_index=0, width=640, height=480)
    if not cam.is_opened():
        st.error("Could not access the camera. Check macOS Camera permissions.")
        return

    # Fast live mode: 320px YOLO11 + detect every 2nd frame + JPEG streaming
    anonymizer = FrameAnonymizer(
        detector,
        blur_config,
        persistence_frames=3,
        fast_mode=True,
        detect_every_n=2,
    )
    jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), 75]
    try:
        while True:
            t0 = time.perf_counter()
            frame = cam.read_latest()
            if frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)  # Mirror view for natural webcam preview
            blurred, _, people_count = anonymizer.process_frame(frame)

            ok, encoded = cv2.imencode(".jpg", blurred, jpeg_params)
            if ok:
                frame_slot.image(encoded.tobytes(), use_container_width=True)

            fps = 1.0 / max(time.perf_counter() - t0, 1e-4)
            status_slot.caption(f"Live · {people_count} person(s) detected · {fps:.1f} FPS")
    finally:
        cam.release()


if __name__ == "__main__":
    main()
