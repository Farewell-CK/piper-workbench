"""Vision-guided object localization stack for AgileX PiPER + Orbbec Gemini 336L."""

from __future__ import annotations

from .camera import (
    CameraIntrinsics,
    CameraSource,
    MockRgbdCamera,
    OrbbecGeminiCamera,
    RgbdFrame,
    deproject_pixel_to_3d,
)
from .detector import (
    ArucoMarkerDetector,
    ColorBlobDetector,
    CompositeDetector,
    Detection2D,
    MockObjectDetector,
    ObjectDetector,
    OpenAICompatVlmDetector,
)
from .hand_eye import (
    HandEyeCalibration,
    default_mock_hand_eye,
    solve_rigid_transform_kabsch,
)
from .pipeline import VisionError, VisionGraspPipeline, VisionLocalizationResult

__all__ = [
    "ArucoMarkerDetector",
    "CameraIntrinsics",
    "CameraSource",
    "ColorBlobDetector",
    "CompositeDetector",
    "Detection2D",
    "HandEyeCalibration",
    "MockObjectDetector",
    "MockRgbdCamera",
    "ObjectDetector",
    "OpenAICompatVlmDetector",
    "OrbbecGeminiCamera",
    "RgbdFrame",
    "VisionError",
    "VisionGraspPipeline",
    "VisionLocalizationResult",
    "default_mock_hand_eye",
    "deproject_pixel_to_3d",
    "solve_rigid_transform_kabsch",
]
