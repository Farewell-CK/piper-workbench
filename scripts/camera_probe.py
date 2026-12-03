#!/usr/bin/env python3
"""Read-only Orbbec Gemini 336L RGB-D probe & dry-run grasp target preview.

Zero arm motion and zero CAN bus interaction. Use during Stage 2.5 to verify:
  1. Gemini 336L USB stream + Color-aligned Depth intrinsics & valid depth ratio.
  2. Target 2-D detection (ArUco / HSV color blob / OpenAI-compat VLM).
  3. Optional base_link 3-D localization + DLS IK feasibility check (with --hand-eye).
  4. Optional annotated snapshot export (--save /tmp/gemini_snap.png).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from piper_workbench.ik import plan_top_down_grasp  # noqa: E402
from piper_workbench.kinematics import PiperKinematics  # noqa: E402
from piper_workbench.safety import SafetyConfig, SafetyGuard, SafetyViolationError  # noqa: E402
from piper_workbench.vision import (  # noqa: E402
    ColorBlobDetector,
    CompositeDetector,
    HandEyeCalibration,
    MockObjectDetector,
    MockRgbdCamera,
    ObjectDetector,
    OpenAICompatVlmDetector,
    OrbbecGeminiCamera,
    VisionError,
    VisionGraspPipeline,
    default_mock_hand_eye,
    deproject_pixel_to_3d,
)


def _save_snapshot(
    frame: Any,
    output_path: Path,
    *,
    det_dict: dict[str, Any] | None = None,
    p_base: tuple[float, float, float] | None = None,
) -> str | None:
    if frame.rgb_bgr is None:
        return None
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import cv2  # type: ignore[import-not-found]

        img = frame.rgb_bgr.copy()
        if det_dict is not None:
            x1, y1, x2, y2 = (int(round(v)) for v in det_dict["bbox_xyxy"])
            u, v = int(round(det_dict["u_px"])), int(round(det_dict["v_px"]))
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.drawMarker(img, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 16, 2)
            label = f"{det_dict['label']} ({det_dict['confidence']:.2f})"
            cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            if p_base is not None:
                coord = f"base=({p_base[0]:.3f}, {p_base[1]:.3f}, {p_base[2]:.3f})m"
                cv2.putText(img, coord, (x1, min(img.shape[0] - 10, y2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
        cv2.imwrite(str(output_path), img)
        return str(output_path)
    except ImportError:
        from PIL import Image  # type: ignore[import-not-found]

        rgb = frame.rgb_bgr[:, :, ::-1]
        Image.fromarray(rgb).save(output_path)
        return str(output_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="camera_probe.py",
        description="Read-only Orbbec Gemini 336L RGB-D probe & dry-run vision localization check.",
    )
    parser.add_argument("--camera", choices=("gemini336l", "mock"), default="gemini336l")
    parser.add_argument("--detector", choices=("auto", "mock", "color_blob", "vlm_http"), default="auto")
    parser.add_argument("--detect", default=None, help="Optional target label to localize, e.g. 'red cube' or 'aruco:0'.")
    parser.add_argument("--hand-eye", type=Path, default=None, help="Optional calibrated hand_eye.yaml for base_link + IK dry-run.")
    parser.add_argument("--vlm-url", default=None, help="OpenAI-compatible VLM URL for --detector vlm_http.")
    parser.add_argument("--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--vlm-api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--z-min", type=float, default=0.040, help="Tabletop geofence z_min (m) for IK check.")
    parser.add_argument("--save", type=Path, default=None, help="Optional PNG output path for annotated RGB snapshot.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.camera == "mock":
        hand_eye = HandEyeCalibration.from_yaml(args.hand_eye) if args.hand_eye else default_mock_hand_eye()
        cam: MockRgbdCamera | OrbbecGeminiCamera = MockRgbdCamera(hand_eye=hand_eye)
    else:
        hand_eye = HandEyeCalibration.from_yaml(args.hand_eye) if args.hand_eye else None
        cam = OrbbecGeminiCamera()

    det_mode = args.detector
    if det_mode == "auto":
        det_mode = "mock" if args.camera == "mock" else "color_blob"

    primary: ObjectDetector
    if det_mode == "mock":
        if not isinstance(cam, MockRgbdCamera):
            raise SystemExit("--detector mock requires --camera mock")
        primary = MockObjectDetector(cam)
    elif det_mode == "color_blob":
        primary = ColorBlobDetector()
    else:
        if not args.vlm_url:
            raise SystemExit("--vlm-url is required for --detector vlm_http")
        primary = OpenAICompatVlmDetector(
            base_url=args.vlm_url,
            model=args.vlm_model,
            api_key_env=args.vlm_api_key_env,
        )
    detector = CompositeDetector(primary)

    cam.connect()
    try:
        frame = cam.capture()
        intr = frame.intrinsics
        # Center depth & valid depth ratio summary
        center_p_cam: tuple[float, float, float] | None = None
        center_err: str | None = None
        try:
            center_p_cam = deproject_pixel_to_3d(intr.cx, intr.cy, frame.depth_m, intr, window_px=9)
        except ValueError as exc:
            center_err = str(exc)

        valid_count = 0
        total_sampled = 0
        step_y = max(1, intr.height // 24)
        step_x = max(1, intr.width // 32)
        for yy in range(0, intr.height, step_y):
            row = frame.depth_m[yy]
            for xx in range(0, intr.width, step_x):
                total_sampled += 1
                val = float(row[xx])
                if math.isfinite(val) and 0.12 <= val <= 2.5:
                    valid_count += 1

        report: dict[str, Any] = {
            "read_only_arm_guarantee": True,
            "camera_source": frame.source,
            "intrinsics": intr.as_dict(),
            "depth_valid_ratio": round(valid_count / max(1, total_sampled), 4),
            "center_p_cam_m": [round(v, 5) for v in center_p_cam] if center_p_cam else None,
            "center_depth_error": center_err,
            "hand_eye_loaded": hand_eye is not None,
        }

        det_dict: dict[str, Any] | None = None
        p_base: tuple[float, float, float] | None = None

        if args.detect:
            if hand_eye is not None:
                pipeline = VisionGraspPipeline(camera=cam, detector=detector, hand_eye=hand_eye)
                guard = SafetyGuard(kinematics=PiperKinematics(), config=SafetyConfig(z_min_m=args.z_min))
                try:
                    loc = pipeline.localize(args.detect, safety_guard=guard)
                    det_dict = loc.detection.as_dict()
                    p_base = loc.p_base_m
                    plan = plan_top_down_grasp(
                        guard.kinematics,
                        guard,
                        loc.p_base_m,
                        grasp_yaw_rad=loc.grasp_yaw_rad,
                    )
                    report["localization"] = loc.as_dict()
                    report["ik_dry_run"] = {
                        "reachable": True,
                        "pre_grasp_joints_rad": [round(v, 5) for v in plan.pre_grasp.joints_rad],
                        "grasp_joints_rad": [round(v, 5) for v in plan.grasp.joints_rad],
                        "grasp_pos_error_mm": round(plan.grasp.position_error_m * 1000.0, 3),
                    }
                except (VisionError, SafetyViolationError) as exc:
                    report["localization_error"] = str(exc)
            else:
                det = detector.detect(frame, args.detect)
                if det is None:
                    report["detection"] = None
                else:
                    det_dict = det.as_dict()
                    try:
                        p_cam = deproject_pixel_to_3d(det.u_px, det.v_px, frame.depth_m, intr)
                        report["detection"] = det_dict
                        report["p_cam_m"] = [round(v, 5) for v in p_cam]
                    except ValueError as exc:
                        report["detection"] = det_dict
                        report["deproject_error"] = str(exc)

        if args.save is not None:
            saved = _save_snapshot(frame, args.save, det_dict=det_dict, p_base=p_base)
            report["saved_snapshot"] = saved

        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
