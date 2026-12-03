"""End-to-end RGB-D -> 3-D ``base_link`` object localization pipeline."""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..safety import SafetyGuard, SafetyViolationError
from .camera import CameraSource, deproject_pixel_to_3d
from .detector import Detection2D, ObjectDetector
from .hand_eye import HandEyeCalibration


class VisionError(RuntimeError):
    """Raised when camera capture, detection, depth sampling, or calibration fails."""


@dataclass(frozen=True)
class VisionLocalizationResult:
    """Metric 3-D grasp target localized in PiPER ``base_link`` frame."""

    target_object: str
    detection: Detection2D
    p_cam_m: tuple[float, float, float]
    p_base_m: tuple[float, float, float]
    grasp_yaw_rad: float
    estimated_width_m: float | None
    camera_source: str
    calibration_rms_m: float

    def as_dict(self) -> dict[str, object]:
        return {
            "target_object": self.target_object,
            "detection": self.detection.as_dict(),
            "p_cam_m": [round(v, 5) for v in self.p_cam_m],
            "p_base_m": [round(v, 5) for v in self.p_base_m],
            "grasp_yaw_rad": round(self.grasp_yaw_rad, 4),
            "estimated_width_m": round(self.estimated_width_m, 4) if self.estimated_width_m is not None else None,
            "camera_source": self.camera_source,
            "calibration_rms_mm": round(self.calibration_rms_m * 1000.0, 3),
        }


class VisionGraspPipeline:
    """Orchestrates aligned RGB-D capture, detection, deprojection, and hand-eye transform."""

    def __init__(
        self,
        *,
        camera: CameraSource,
        detector: ObjectDetector,
        hand_eye: HandEyeCalibration,
        min_confidence: float = 0.50,
        depth_window_px: int = 5,
    ) -> None:
        self.camera = camera
        self.detector = detector
        self.hand_eye = hand_eye
        self.min_confidence = float(min_confidence)
        self.depth_window_px = int(depth_window_px)

    def start(self) -> None:
        """Connect camera stream if not already connected."""
        if not self.camera.is_connected():
            self.camera.connect()

    def stop(self) -> None:
        """Close camera stream cleanly."""
        self.camera.close()

    def is_ready(self) -> bool:
        """Return True when camera stream is active and calibration is valid."""
        return self.camera.is_connected()

    def latest_frame(self) -> tuple[Any, int, float]:
        """Return thread-safe ``(RgbdFrame | None, seq, fps)`` from the shared camera cache."""
        if not self.camera.is_connected():
            return None, 0, 0.0
        getter = getattr(self.camera, "latest_frame", None)
        if callable(getter):
            return getter()
        frame = self.camera.capture()
        return frame, 1, 0.0

    def status(self) -> dict[str, object]:
        """Return read-only vision subsystem telemetry."""
        _, seq, fps = self.latest_frame() if self.camera.is_connected() else (None, 0, 0.0)
        return {
            "ready": self.is_ready(),
            "camera_source": self.camera.source_name,
            "detector": self.detector.detector_name,
            "min_confidence": self.min_confidence,
            "live_cache_seq": seq,
            "live_fps": round(fps, 1),
            "hand_eye": self.hand_eye.as_dict(),
        }

    def localize(
        self,
        target_object: str,
        *,
        safety_guard: SafetyGuard | None = None,
        z_offset_m: float = 0.0,
    ) -> VisionLocalizationResult:
        """Capture one RGB-D frame and return fail-closed metric 3-D target in ``base_link``."""
        if not self.camera.is_connected():
            raise VisionError(f"camera `{self.camera.source_name}` is not connected")

        frame = self.camera.capture()
        cand_fn = getattr(self.detector, "detect_candidates", None)
        if callable(cand_fn):
            candidates = list(cand_fn(frame, target_object, max_candidates=8))
        else:
            single = self.detector.detect(frame, target_object)
            candidates = [single] if single is not None else []

        if not candidates:
            raise VisionError(f"target `{target_object}` not detected by {self.detector.detector_name}")

        # Evaluate candidates in priority order; skip background clutter outside workspace
        # when multiple candidates exist, while still failing closed if none are inside bounds.
        first_err: Exception | None = None
        chosen: tuple[Detection2D, tuple[float, float, float], tuple[float, float, float]] | None = None
        for det in candidates:
            if det.confidence < self.min_confidence:
                if first_err is None:
                    first_err = VisionError(
                        f"target `{target_object}` confidence {det.confidence:.2f} < min {self.min_confidence:.2f}"
                    )
                continue
            try:
                p_cam = deproject_pixel_to_3d(
                    det.u_px,
                    det.v_px,
                    frame.depth_m,
                    frame.intrinsics,
                    window_px=self.depth_window_px,
                )
            except ValueError as exc:
                if first_err is None:
                    first_err = VisionError(f"depth deprojection failed for `{target_object}`: {exc}")
                continue

            bx, by, bz = self.hand_eye.cam_point_to_base(p_cam)
            bz_adj = bz + float(z_offset_m)
            if safety_guard is not None:
                z_floor = safety_guard.effective_z_min(bx, by)
                if bz_adj < z_floor:
                    if first_err is None:
                        first_err = SafetyViolationError(
                            "TABLE_Z_MIN_VIOLATION",
                            f"localized `{target_object}` ({bx:.3f}, {by:.3f}, z={bz_adj:.4f} m) breaches z_min={z_floor:.4f} m",
                        )
                    continue
                if math.hypot(bx, by) > safety_guard.config.max_reach_xy_m:
                    if first_err is None:
                        first_err = SafetyViolationError(
                            "RADIAL_ENVELOPE_VIOLATION",
                            f"localized `{target_object}` radial distance {math.hypot(bx, by):.4f} m exceeds "
                            f"max_reach_xy={safety_guard.config.max_reach_xy_m:.4f} m",
                        )
                    continue
            chosen = (det, p_cam, (bx, by, bz_adj))
            break

        if chosen is None:
            assert first_err is not None
            raise first_err

        det, p_cam, p_base = chosen

        # Estimate physical object width from bbox width and metric depth if detector didn't supply it
        est_w = det.estimated_width_m
        if est_w is None:
            bbox_w_px = abs(det.bbox_xyxy[2] - det.bbox_xyxy[0])
            bbox_h_px = abs(det.bbox_xyxy[3] - det.bbox_xyxy[1])
            narrow_px = min(bbox_w_px, bbox_h_px)
            if narrow_px > 2.0:
                est_w = (narrow_px * p_cam[2]) / frame.intrinsics.fx

        return VisionLocalizationResult(
            target_object=target_object,
            detection=det,
            p_cam_m=p_cam,
            p_base_m=p_base,
            grasp_yaw_rad=det.yaw_rad,
            estimated_width_m=est_w,
            camera_source=frame.source,
            calibration_rms_m=self.hand_eye.rms_error_m,
        )
