"""Frame-by-frame video anonymization and live frame processing."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from .blur import BlurConfig, PrivacyRegion, apply_blur, estimate_privacy_region
from .detector import BoundingBox, PrivacyDetector


@dataclass
class VideoStats:
    """Summary metrics for a processed video."""

    width: int
    height: int
    fps: float
    total_frames: int
    frames_with_people: int
    total_people: int
    face_blurs: int
    fallback_blurs: int
    backend: str
    codec: str
    elapsed_seconds: float


@dataclass
class _TrackedBox:
    box: BoundingBox
    missed: int = 0


class LatestFrameCamera:
    """Background webcam reader that always returns the most recent frame (zero buffer lag)."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self._cap = cv2.VideoCapture(camera_index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._stopped = False
        self._thread: Optional[threading.Thread] = None

        if self._cap.isOpened():
            ok, first = self._cap.read()
            if ok and first is not None:
                self._frame = first
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def is_opened(self) -> bool:
        return self._cap.isOpened()

    def _reader_loop(self) -> None:
        while not self._stopped and self._cap.isOpened():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame

    def read_latest(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self) -> None:
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=0.5)
        self._cap.release()


class FrameAnonymizer:
    """Stateful per-frame anonymizer usable for both uploaded videos and live webcam."""

    def __init__(
        self,
        detector: PrivacyDetector,
        blur_config: Optional[BlurConfig] = None,
        persistence_frames: int = 2,
        fast_mode: bool = False,
        detect_every_n: int = 1,
    ) -> None:
        self.detector = detector
        self.blur_config = blur_config or BlurConfig()
        self.persistence_frames = max(0, persistence_frames)
        self.fast_mode = fast_mode
        self.detect_every_n = max(1, detect_every_n)
        self._tracked: List[_TrackedBox] = []
        self._frame_idx = 0
        self._last_regions: List[PrivacyRegion] = []
        self._last_count = 0

    def reset(self) -> None:
        self._tracked.clear()
        self._frame_idx = 0
        self._last_regions.clear()
        self._last_count = 0

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, List[PrivacyRegion], int]:
        """Detect people/faces in one BGR frame and return (blurred_frame, regions, person_count)."""
        self._frame_idx += 1
        h, w = frame.shape[:2]

        # On skipped frames in live mode, reuse the most recent blur boxes for high FPS
        if self.detect_every_n > 1 and (self._frame_idx - 1) % self.detect_every_n != 0:
            regions = self._last_regions
            person_count = self._last_count
        else:
            if self.fast_mode:
                detections = self.detector.detect(
                    frame, imgsz=320, yunet_max_dim=480, crop_fallback=False
                )
            else:
                detections = self.detector.detect(frame)

            regions = [estimate_privacy_region(det, w, h, self.blur_config) for det in detections]
            person_count = len(detections)

            if self.persistence_frames > 0:
                current_boxes = [r.box for r in regions]
                next_tracked: List[_TrackedBox] = []
                for prev in self._tracked:
                    if any(_iou(prev.box, cur) >= 0.25 for cur in current_boxes):
                        continue
                    if prev.missed + 1 <= self.persistence_frames:
                        regions.append(PrivacyRegion(prev.box, "tracked"))
                        next_tracked.append(_TrackedBox(prev.box, prev.missed + 1))
                for cur in current_boxes:
                    next_tracked.append(_TrackedBox(cur, 0))
                self._tracked = next_tracked

            self._last_regions = regions
            self._last_count = person_count

        if not regions:
            return frame, regions, person_count

        out = frame.copy()
        for reg in regions:
            apply_blur(out, reg, self.blur_config)
        return out, regions, person_count


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    detector: PrivacyDetector,
    blur_config: Optional[BlurConfig] = None,
    persistence_frames: int = 2,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> VideoStats:
    """Process an entire video sequentially, preserving resolution and FPS."""
    start = time.perf_counter()
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {in_path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (raw_fps and not math.isnan(raw_fps) and raw_fps > 0) else 25.0
        reported_total = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions: {width}x{height}")

        writer, codec = _open_writer(out_path, fps, (width, height))
        if writer is None:
            raise RuntimeError(f"Could not create VideoWriter for {out_path}")

        anonymizer = FrameAnonymizer(detector, blur_config, persistence_frames)
        total_frames = 0
        frames_with_people = 0
        total_people = 0
        face_blurs = 0
        fallback_blurs = 0

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                out_frame, regions, person_count = anonymizer.process_frame(frame)
                if person_count > 0:
                    frames_with_people += 1
                    total_people += person_count

                for reg in regions:
                    if reg.source == "face":
                        face_blurs += 1
                    elif reg.source == "upper_person_fallback":
                        fallback_blurs += 1

                writer.write(out_frame)
                total_frames += 1

                if progress_callback is not None:
                    progress_callback(total_frames, max(reported_total, total_frames))
        finally:
            writer.release()
    finally:
        cap.release()

    if total_frames == 0:
        raise ValueError("Uploaded video contains no readable frames.")

    return VideoStats(
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        frames_with_people=frames_with_people,
        total_people=total_people,
        face_blurs=face_blurs,
        fallback_blurs=fallback_blurs,
        backend=detector.backend_label,
        codec=codec,
        elapsed_seconds=time.perf_counter() - start,
    )


def _open_writer(
    output_path: Path, fps: float, size: Tuple[int, int]
) -> Tuple[Optional[cv2.VideoWriter], str]:
    for codec in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    return None, ""


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return inter / float(union) if union > 0 else 0.0
