"""Head-to-neck privacy region estimation and selective blurring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import cv2
import numpy as np

from .detector import BoundingBox, PersonDetection

BlurMode = Literal["gaussian", "pixelate"]


@dataclass
class BlurConfig:
    """Controls blur style, strength, and head-to-neck expansion."""

    mode: BlurMode = "gaussian"
    strength: float = 1.0
    head_expand_up: float = 0.50
    neck_expand_down: float = 0.60
    side_expand: float = 0.25
    feather_mask: bool = True


@dataclass(frozen=True)
class PrivacyRegion:
    """Estimated region covering face, upper head, and neck."""

    box: BoundingBox
    source: Literal["face", "upper_person_fallback", "tracked"]


def estimate_privacy_region(
    detection: PersonDetection,
    frame_w: int,
    frame_h: int,
    config: Optional[BlurConfig] = None,
) -> PrivacyRegion:
    """Estimate head-to-neck privacy region from a face box or upper-person fallback."""
    cfg = config or BlurConfig()
    person = detection.person_box

    if detection.face_box is not None:
        face = detection.face_box
        fw, fh = face.width, face.height

        x1 = int(round(face.x1 - fw * cfg.side_expand))
        x2 = int(round(face.x2 + fw * cfg.side_expand))
        y1 = int(round(face.y1 - fh * cfg.head_expand_up))
        y2 = int(round(face.y2 + fh * cfg.neck_expand_down))

        margin_x = int(person.width * 0.15)
        margin_y = int(person.height * 0.10)
        x1 = min(face.x1, max(x1, person.x1 - margin_x))
        x2 = max(face.x2, min(x2, person.x2 + margin_x))
        y1 = min(face.y1, max(y1, person.y1 - margin_y))
        y2 = max(face.y2, min(y2, person.y2))

        return PrivacyRegion(BoundingBox(x1, y1, x2, y2).clamp(frame_w, frame_h), "face")

    # Upper-person-region fallback when face detection fails (e.g., back-facing/occluded)
    pw, ph = person.width, person.height
    aspect = ph / float(max(pw, 1))
    if aspect >= 1.6:
        top_ratio, inset_ratio = 0.28, 0.16
    elif aspect >= 1.0:
        top_ratio, inset_ratio = 0.42, 0.14
    else:
        top_ratio, inset_ratio = 0.56, 0.12

    inset_x = int(round(pw * inset_ratio))
    x1 = person.x1 + inset_x
    x2 = person.x2 - inset_x
    if x2 - x1 < max(16, int(pw * 0.4)):
        x1, x2 = person.x1, person.x2

    y1 = person.y1
    y2 = person.y1 + max(16, int(round(ph * top_ratio)))
    return PrivacyRegion(
        BoundingBox(x1, y1, x2, y2).clamp(frame_w, frame_h),
        "upper_person_fallback",
    )


def apply_blur(
    frame: np.ndarray,
    region: PrivacyRegion,
    config: Optional[BlurConfig] = None,
) -> np.ndarray:
    """Apply selective Gaussian blur or pixelation to a privacy region."""
    cfg = config or BlurConfig()
    h, w = frame.shape[:2]
    box = region.box.clamp(w, h)
    rw, rh = box.width, box.height
    if rw < 2 or rh < 2:
        return frame

    roi = frame[box.y1 : box.y2, box.x1 : box.x2]
    strength = max(0.3, min(cfg.strength, 3.0))

    if cfg.mode == "pixelate":
        blurred = _pixelate(roi, strength)
    else:
        blurred = _gaussian_blur(roi, strength)

    if cfg.feather_mask and rw >= 10 and rh >= 10:
        mask = _elliptical_mask(rw, rh)
        blended = (
            blurred.astype(np.float32) * mask + roi.astype(np.float32) * (1.0 - mask)
        ).astype(np.uint8)
        frame[box.y1 : box.y2, box.x1 : box.x2] = blended
    else:
        frame[box.y1 : box.y2, box.x1 : box.x2] = blurred

    return frame


def _gaussian_blur(roi: np.ndarray, strength: float) -> np.ndarray:
    """Fast strong Gaussian blur via downscale -> blur -> upscale (~25x faster on CPU)."""
    rh, rw = roi.shape[:2]
    # Scale down inversely with blur strength for strong anonymization at real-time speed
    scale = max(0.06, min(0.25, 0.16 / max(strength, 0.3)))
    sw = max(4, int(round(rw * scale)))
    sh = max(4, int(round(rh * scale)))
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)

    k = max(5, int(round(min(sw, sh) * 0.45 * strength)) | 1)
    k = min(k, 31)
    small_blur = cv2.GaussianBlur(small, (k, k), 0)
    return cv2.resize(small_blur, (rw, rh), interpolation=cv2.INTER_LINEAR)


def _pixelate(roi: np.ndarray, strength: float) -> np.ndarray:
    rh, rw = roi.shape[:2]
    blocks = max(4, int(round(10 / strength)))
    sw = max(2, min(rw, blocks))
    sh = max(2, min(rh, max(2, int(round(blocks * (rh / float(max(rw, 1))))))))
    small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (rw, rh), interpolation=cv2.INTER_NEAREST)


def _elliptical_mask(rw: int, rh: int) -> np.ndarray:
    outer = np.zeros((rh, rw), dtype=np.float32)
    center = (rw // 2, rh // 2)
    cv2.ellipse(outer, center, (max(1, int(rw * 0.48)), max(1, int(rh * 0.49))), 0, 0, 360, 1.0, -1)
    fk = min(35, max(5, int(min(rw, rh) * 0.12) | 1))
    soft = cv2.GaussianBlur(outer, (fk, fk), 0)

    inner = np.zeros((rh, rw), dtype=np.float32)
    cv2.ellipse(inner, center, (max(1, int(rw * 0.40)), max(1, int(rh * 0.42))), 0, 0, 360, 1.0, -1)
    return np.clip(np.maximum(soft, inner), 0.0, 1.0)[:, :, np.newaxis]
