"""YOLO11 + YuNet Automatic Video Privacy Protection core package."""

from .blur import BlurConfig, PrivacyRegion, apply_blur, estimate_privacy_region
from .detector import BoundingBox, PersonDetection, PrivacyDetector
from .video import VideoStats, process_video

__all__ = [
    "BlurConfig",
    "BoundingBox",
    "PersonDetection",
    "PrivacyDetector",
    "PrivacyRegion",
    "VideoStats",
    "apply_blur",
    "estimate_privacy_region",
    "process_video",
]
