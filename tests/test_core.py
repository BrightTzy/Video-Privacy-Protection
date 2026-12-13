"""Tests for YOLO11 + YuNet video privacy protection core pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import List

import cv2
import numpy as np

from core import (
    BlurConfig,
    BoundingBox,
    PersonDetection,
    PrivacyDetector,
    PrivacyRegion,
    apply_blur,
    estimate_privacy_region,
    process_video,
)


class _StubDetector:
    backend_label = "STUB"

    def __init__(self, detections_by_frame: dict[int, List[PersonDetection]]) -> None:
        self._map = detections_by_frame
        self._i = 0

    def detect(self, frame: np.ndarray) -> List[PersonDetection]:
        out = self._map.get(self._i, [])
        self._i += 1
        return out


def _make_video(path: Path, frames: int = 8, w: int = 320, h: int = 240, fps: float = 20.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    rng = np.random.default_rng(123)
    base = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    for _ in range(frames):
        writer.write(base.copy())
    writer.release()


class TestCorePipeline(unittest.TestCase):
    def test_yolo11_and_yunet_load(self) -> None:
        detector = PrivacyDetector(prefer_yolo=True)
        self.assertEqual(detector.person_backend, "yolo11n")
        self.assertEqual(detector.face_backend, "yunet")
        self.assertEqual(detector.backend_label, "YOLO11N + YUNET")

    def test_head_to_neck_expansion_and_fallback(self) -> None:
        det_face = PersonDetection(BoundingBox(80, 30, 220, 340), BoundingBox(125, 70, 175, 120))
        reg = estimate_privacy_region(det_face, 640, 480)
        self.assertEqual(reg.source, "face")
        self.assertLess(reg.box.y1, 70)
        self.assertGreater(reg.box.y2, 120)

        det_no_face = PersonDetection(BoundingBox(80, 30, 200, 330), None)
        fb = estimate_privacy_region(det_no_face, 640, 480)
        self.assertEqual(fb.source, "upper_person_fallback")
        self.assertEqual(fb.box.y1, 30)
        self.assertLess(fb.box.y2, 130)

    def test_selective_blur_preserves_background(self) -> None:
        rng = np.random.default_rng(9)
        img = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
        reg = PrivacyRegion(BoundingBox(100, 40, 180, 140), "face")
        for mode in ("gaussian", "pixelate"):
            out = apply_blur(img.copy(), reg, BlurConfig(mode=mode, strength=1.1))
            self.assertLess(float(np.std(out[70:110, 120:160])), float(np.std(img[70:110, 120:160])))
            np.testing.assert_array_equal(img[0:25, 0:50], out[0:25, 0:50])

    def test_full_video_processing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_path = Path(tmp) / "in.mp4"
            out_path = Path(tmp) / "out.mp4"
            _make_video(in_path, frames=8, w=320, h=240, fps=20.0)

            two_people = [
                PersonDetection(BoundingBox(20, 30, 120, 220), BoundingBox(50, 50, 90, 90)),
                PersonDetection(BoundingBox(180, 40, 280, 220), None),
            ]
            stub = _StubDetector({0: two_people, 1: two_people, 2: two_people})
            stats = process_video(in_path, out_path, detector=stub, persistence_frames=0)

            self.assertTrue(out_path.exists())
            self.assertEqual(stats.total_frames, 8)
            self.assertEqual((stats.width, stats.height), (320, 240))
            self.assertEqual(stats.frames_with_people, 3)
            self.assertEqual(stats.face_blurs, 3)
            self.assertEqual(stats.fallback_blurs, 3)


if __name__ == "__main__":
    unittest.main()
