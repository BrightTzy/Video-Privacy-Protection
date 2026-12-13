"""Person and face detection using YOLO11n and OpenCV YuNet."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BoundingBox:
    """Pixel-space bounding box (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float = 1.0

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def clamp(self, frame_w: int, frame_h: int) -> "BoundingBox":
        x1 = max(0, min(self.x1, frame_w - 1))
        y1 = max(0, min(self.y1, frame_h - 1))
        x2 = max(x1 + 1, min(self.x2, frame_w))
        y2 = max(y1 + 1, min(self.y2, frame_h))
        return BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=self.confidence)


@dataclass(frozen=True)
class PersonDetection:
    """A detected person and their optional localized face bounding box."""

    person_box: BoundingBox
    face_box: Optional[BoundingBox] = None


class PrivacyDetector:
    """Detects people with YOLO11n and locates faces inside each person region with YuNet."""

    def __init__(
        self,
        yolo_path: Optional[str] = None,
        yunet_path: Optional[str] = None,
        person_conf: float = 0.30,
        face_conf: float = 0.55,
        prefer_yolo: bool = True,
    ) -> None:
        self.person_conf = person_conf
        self.face_conf = face_conf
        self.person_backend = "hog"
        self.face_backend = "haar"
        self._yolo = None
        self._hog: Optional[cv2.HOGDescriptor] = None
        self._yunet = None

        models_dir = Path(__file__).resolve().parent.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        resolved_yolo = yolo_path or str(models_dir / "yolo11n.pt")
        resolved_yunet = yunet_path or str(models_dir / "face_detection_yunet_2023mar.onnx")

        if prefer_yolo:
            self._load_yolo(resolved_yolo, models_dir)
        if self._yolo is None:
            self._load_hog()

        self._load_yunet(resolved_yunet)
        self._load_haar()

    @property
    def backend_label(self) -> str:
        return f"{self.person_backend.upper()} + {self.face_backend.upper()}"

    def _load_yolo(self, model_path: str, models_dir: Path) -> None:
        try:
            cfg_dir = models_dir / ".ultralytics"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))

            from ultralytics import YOLO

            self._yolo = YOLO(model_path)
            self.person_backend = "yolo11n"
            logger.info("Loaded YOLO11n person detector: %s", model_path)
        except Exception as exc:
            logger.warning("YOLO11n failed to load (%s); falling back to OpenCV HOG.", exc)
            self._yolo = None

    def _load_hog(self) -> None:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self._hog = hog
        self.person_backend = "hog"

    def _load_yunet(self, yunet_path: str) -> None:
        if not hasattr(cv2, "FaceDetectorYN") or not os.path.exists(yunet_path):
            return
        try:
            self._yunet = cv2.FaceDetectorYN.create(
                model=yunet_path,
                config="",
                input_size=(320, 320),
                score_threshold=self.face_conf,
                nms_threshold=0.3,
                top_k=50,
            )
            self.face_backend = "yunet"
            logger.info("Loaded YuNet face detector: %s", yunet_path)
        except Exception as exc:
            logger.warning("YuNet failed to load (%s); using Haar cascade fallback.", exc)
            self._yunet = None

    def _load_haar(self) -> None:
        cascade_dir = cv2.data.haarcascades
        self._haar_frontal = self._safe_cascade(
            os.path.join(cascade_dir, "haarcascade_frontalface_default.xml")
        )
        self._haar_profile = self._safe_cascade(
            os.path.join(cascade_dir, "haarcascade_profileface.xml")
        )

    @staticmethod
    def _safe_cascade(path: str) -> Optional[cv2.CascadeClassifier]:
        if not os.path.exists(path):
            return None
        clf = cv2.CascadeClassifier(path)
        return None if clf.empty() else clf

    def detect_people(self, frame: np.ndarray, imgsz: int = 640) -> List[BoundingBox]:
        if frame is None or frame.size == 0:
            return []
        h, w = frame.shape[:2]
        if self._yolo is not None:
            return self._detect_people_yolo(frame, w, h, imgsz=imgsz)
        return self._detect_people_hog(frame, w, h)

    def _detect_people_yolo(
        self, frame: np.ndarray, frame_w: int, frame_h: int, imgsz: int = 640
    ) -> List[BoundingBox]:
        results = self._yolo.predict(
            source=frame,
            classes=[0],  # COCO class 0 = person
            conf=self.person_conf,
            imgsz=imgsz,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []

        boxes: List[BoundingBox] = []
        for coords, conf in zip(
            results[0].boxes.xyxy.cpu().numpy(),
            results[0].boxes.conf.cpu().numpy(),
        ):
            x1, y1, x2, y2 = (int(round(v)) for v in coords)
            box = BoundingBox(x1, y1, x2, y2, float(conf)).clamp(frame_w, frame_h)
            if box.width >= 16 and box.height >= 16:
                boxes.append(box)
        return boxes

    def _detect_people_hog(
        self, frame: np.ndarray, frame_w: int, frame_h: int
    ) -> List[BoundingBox]:
        if self._hog is None:
            return []
        scale = 1.0
        if max(frame_w, frame_h) > 800:
            scale = 800.0 / max(frame_w, frame_h)
            img = cv2.resize(frame, (int(frame_w * scale), int(frame_h * scale)))
        else:
            img = frame
        if img.shape[0] < 128 or img.shape[1] < 64:
            return []
        rects, weights = self._hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
        inv = 1.0 / scale
        boxes: List[BoundingBox] = []
        for (x, y, w, h), weight in zip(rects, weights):
            if float(weight) < 0.35:
                continue
            boxes.append(
                BoundingBox(
                    int(round(x * inv)),
                    int(round(y * inv)),
                    int(round((x + w) * inv)),
                    int(round((y + h) * inv)),
                    float(weight),
                ).clamp(frame_w, frame_h)
            )
        return boxes

    def _detect_faces_yunet(self, image: np.ndarray, max_dim: int = 640) -> List[BoundingBox]:
        if self._yunet is None or image is None or image.size == 0:
            return []
        h, w = image.shape[:2]
        if w < 16 or h < 16:
            return []

        scale = 1.0
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            inp = cv2.resize(
                image,
                (max(16, int(round(w * scale))), max(16, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            inp = image

        ih, iw = inp.shape[:2]
        self._yunet.setInputSize((iw, ih))
        self._yunet.setScoreThreshold(self.face_conf)
        _, faces = self._yunet.detect(inp)
        if faces is None or len(faces) == 0:
            return []

        inv = 1.0 / scale
        boxes: List[BoundingBox] = []
        for row in faces:
            fx, fy, fw, fh = row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv
            score = float(row[14]) if len(row) > 14 else 1.0
            if fw < 8 or fh < 8:
                continue
            boxes.append(
                BoundingBox(
                    int(round(fx)),
                    int(round(fy)),
                    int(round(fx + fw)),
                    int(round(fy + fh)),
                    score,
                ).clamp(w, h)
            )
        return boxes

    def _detect_face_in_person(
        self, frame: np.ndarray, person_box: BoundingBox
    ) -> Optional[BoundingBox]:
        frame_h, frame_w = frame.shape[:2]
        pw, ph = person_box.width, person_box.height
        if pw < 16 or ph < 16:
            return None

        pad_x = int(pw * 0.12)
        pad_top = int(ph * 0.06)
        rx1 = max(0, person_box.x1 - pad_x)
        ry1 = max(0, person_box.y1 - pad_top)
        rx2 = min(frame_w, person_box.x2 + pad_x)
        ry2 = min(frame_h, person_box.y1 + max(int(ph * 0.60), 40))
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            return None

        roi = frame[ry1:ry2, rx1:rx2]
        if self._yunet is not None:
            faces = self._detect_faces_yunet(roi, max_dim=480)
            if not faces:
                return None
            best = max(faces, key=lambda b: (b.confidence, b.area))
            return BoundingBox(
                rx1 + best.x1, ry1 + best.y1, rx1 + best.x2, ry1 + best.y2, best.confidence
            ).clamp(frame_w, frame_h)

        # Haar fallback
        gray = cv2.equalizeHist(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
        min_face = max(16, int(min(gray.shape[:2]) * 0.14))
        for cascade in (self._haar_frontal, self._haar_profile):
            if cascade is None:
                continue
            found = cascade.detectMultiScale(gray, 1.1, 4, minSize=(min_face, min_face))
            if found is not None and len(found) > 0:
                fx, fy, fw, fh = max(found, key=lambda r: r[2] * r[3])
                return BoundingBox(
                    rx1 + int(fx), ry1 + int(fy), rx1 + int(fx + fw), ry1 + int(fy + fh), 1.0
                ).clamp(frame_w, frame_h)
        return None

    def detect(
        self,
        frame: np.ndarray,
        imgsz: int = 640,
        yunet_max_dim: int = 720,
        crop_fallback: bool = True,
    ) -> List[PersonDetection]:
        """Detect all visible people and locate faces inside each person region."""
        frame_h, frame_w = frame.shape[:2]
        people = self.detect_people(frame, imgsz=imgsz)
        full_faces = (
            self._detect_faces_yunet(frame, max_dim=yunet_max_dim)
            if self._yunet is not None
            else []
        )
        matched = set()

        detections: List[PersonDetection] = []
        for person_box in people:
            face_box = self._match_face(person_box, full_faces, matched)
            if face_box is None and crop_fallback:
                face_box = self._detect_face_in_person(frame, person_box)
            detections.append(PersonDetection(person_box=person_box, face_box=face_box))

        # Safety net for tight close-up faces not wrapped by a full person box
        for idx, face in enumerate(full_faces):
            if idx in matched:
                continue
            fw, fh = face.width, face.height
            approx_person = BoundingBox(
                int(face.x1 - fw * 0.6),
                int(face.y1 - fh * 0.6),
                int(face.x2 + fw * 0.6),
                int(face.y2 + fh * 1.4),
                face.confidence,
            ).clamp(frame_w, frame_h)
            detections.append(PersonDetection(person_box=approx_person, face_box=face))

        return detections

    @staticmethod
    def _match_face(
        person_box: BoundingBox, faces: List[BoundingBox], matched: set
    ) -> Optional[BoundingBox]:
        if not faces:
            return None
        pw, ph = person_box.width, person_box.height
        upper_y2 = person_box.y1 + ph * 0.62
        pad_x = pw * 0.12

        best_idx = -1
        best_score = -1.0
        for idx, face in enumerate(faces):
            if idx in matched:
                continue
            cx, cy = face.center
            if not (person_box.x1 - pad_x <= cx <= person_box.x2 + pad_x):
                continue
            if not (person_box.y1 - ph * 0.08 <= cy <= upper_y2):
                continue
            score = face.confidence * (1.0 - abs(cx - person_box.center[0]) / max(pw, 1.0) * 0.3)
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx >= 0:
            matched.add(best_idx)
            return faces[best_idx]
        return None
