#!/usr/bin/env python3
"""Interactive Eye-to-Hand calibration (Kabsch SVD) for Orbbec Gemini 336L + AgileX PiPER.

STRICTLY READ-ONLY ON PiPER CAN BUS:
  - Uses ``C_PiperInterface_V2(..., can_name=...).ConnectPort(piper_init=False)``.
  - NEVER enables, disables, or commands PiPER motors.
  - Operator enters drag-teach mode on the PiPER arm button, holds an ArUco marker
    (DICT_4X4_50, default ID 0) in the gripper, moves the gripper through 6..10
    diverse 3-D positions spanning X/Y/Z in the workspace, and presses Enter to
    capture each paired ``(p_cam, p_base)`` sample.

Also supports:
  - ``--mock``: offline self-test using synthetic 3-D points & ``default_mock_hand_eye``.
  - ``--generate-aruco-png <path>``: generates a crisp printable DICT_4X4_50 marker PNG.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from piper_workbench.kinematics import PiperKinematics  # noqa: E402
from piper_workbench.vision import (  # noqa: E402
    ArucoMarkerDetector,
    OrbbecGeminiCamera,
    default_mock_hand_eye,
    deproject_pixel_to_3d,
    solve_rigid_transform_kabsch,
)

MILLIDEG_TO_RAD = (math.pi / 180.0) / 1000.0


def _generate_aruco_png(output_path: Path, marker_id: int, size_px: int = 400) -> None:
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("opencv-python-headless is required for --generate-aruco-png") from exc

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    else:
        marker = cv2.aruco.drawMarker(aruco_dict, marker_id, size_px)
    # Add generous white quiet-zone border so printed tags detect reliably
    border = max(32, size_px // 8)
    bordered = cv2.copyMakeBorder(marker, border, border, border, border, cv2.BORDER_CONSTANT, value=255)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), bordered)


def _compute_marker_in_base(
    kinematics: PiperKinematics,
    joints_rad: tuple[float, ...],
    tip_offset_m: tuple[float, float, float],
) -> tuple[float, float, float]:
    state = kinematics.forward_kinematics_full(joints_rad)
    tx, ty, tz = state.tip_xyz
    ox, oy, oz = tip_offset_m
    r = state.tip_rotation
    return (
        tx + r[0][0] * ox + r[0][1] * oy + r[0][2] * oz,
        ty + r[1][0] * ox + r[1][1] * oy + r[1][2] * oz,
        tz + r[2][0] * ox + r[2][1] * oy + r[2][2] * oz,
    )


def _read_piper_joints_readonly(piper: Any) -> tuple[float, ...]:
    msg = piper.GetArmJointMsgs()
    js = msg.joint_state
    return (
        float(js.joint_1) * MILLIDEG_TO_RAD,
        float(js.joint_2) * MILLIDEG_TO_RAD,
        float(js.joint_3) * MILLIDEG_TO_RAD,
        float(js.joint_4) * MILLIDEG_TO_RAD,
        float(js.joint_5) * MILLIDEG_TO_RAD,
        float(js.joint_6) * MILLIDEG_TO_RAD,
    )


def _run_mock_calibration(output_path: Path | None, max_rms_mm: float) -> int:
    gt = default_mock_hand_eye()
    pts_base = [
        (0.24, -0.14, 0.08),
        (0.38, -0.12, 0.10),
        (0.40, 0.14, 0.09),
        (0.25, 0.15, 0.12),
        (0.32, 0.00, 0.22),
        (0.28, -0.06, 0.19),
        (0.36, 0.08, 0.20),
        (0.31, -0.16, 0.15),
    ]
    # Add deterministic sub-millimetre synthetic depth noise (~0.4 mm)
    offsets = [
        (0.0003, -0.0002, 0.0004),
        (-0.0002, 0.0003, -0.0003),
        (0.0004, 0.0001, 0.0002),
        (-0.0003, -0.0004, 0.0003),
        (0.0002, 0.0002, -0.0004),
        (-0.0001, -0.0002, 0.0003),
        (0.0003, -0.0003, -0.0002),
        (-0.0004, 0.0002, 0.0001),
    ]
    pts_cam = []
    for pb, (dx, dy, dz) in zip(pts_base, offsets):
        cx, cy, cz = gt.base_point_to_cam(pb)
        pts_cam.append((cx + dx, cy + dy, cz + dz))

    calib, errs = solve_rigid_transform_kabsch(pts_cam, pts_base)
    rms_mm = calib.rms_error_m * 1000.0
    if rms_mm > max_rms_mm:
        raise SystemExit(f"mock calibration RMS {rms_mm:.3f} mm exceeds {max_rms_mm:.1f} mm")
    if output_path is not None:
        calib.to_yaml(output_path)

    print(
        json.dumps(
            {
                "mode": "mock_self_test",
                "num_samples": calib.num_samples,
                "rms_error_mm": round(rms_mm, 4),
                "max_sample_error_mm": round(max(errs) * 1000.0, 4),
                "camera_origin_in_base_m": [
                    round(calib.t_base_cam[0][3], 5),
                    round(calib.t_base_cam[1][3], 5),
                    round(calib.t_base_cam[2][3], 5),
                ],
                "saved_to": str(output_path) if output_path else None,
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="calibrate_hand_eye.py",
        description="Read-only Eye-to-Hand calibration for Orbbec Gemini 336L + AgileX PiPER.",
    )
    parser.add_argument("--can-channel", default="can0", help="PiPER SocketCAN channel (read-only).")
    parser.add_argument("--marker-id", type=int, default=0, help="ArUco DICT_4X4_50 marker ID held by gripper.")
    parser.add_argument("--min-samples", type=int, default=8, help="Target number of diverse 3-D samples (>=4).")
    parser.add_argument("--tip-offset-x", type=float, default=0.0, help="Marker X offset from gripper tip frame (m).")
    parser.add_argument("--tip-offset-y", type=float, default=0.0, help="Marker Y offset from gripper tip frame (m).")
    parser.add_argument("--tip-offset-z", type=float, default=0.0, help="Marker Z offset from gripper tip frame (m).")
    parser.add_argument("--max-rms-mm", type=float, default=15.0, help="Fail-closed RMS residual ceiling in mm.")
    parser.add_argument("--allow-high-rms", action="store_true", help="Save even if RMS > --max-rms-mm.")
    parser.add_argument("--output", type=Path, default=Path("hand_eye.yaml"), help="Output YAML path.")
    parser.add_argument("--mock", action="store_true", help="Run offline synthetic Kabsch calibration self-test.")
    parser.add_argument("--generate-aruco-png", type=Path, default=None, help="Generate printable ArUco marker PNG and exit.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.generate_aruco_png is not None:
        _generate_aruco_png(args.generate_aruco_png, args.marker_id)
        print(f"Generated printable DICT_4X4_50 ArUco marker ID={args.marker_id} at {args.generate_aruco_png}")
        return 0

    if args.mock:
        return _run_mock_calibration(args.output, args.max_rms_mm)

    if args.min_samples < 4:
        raise SystemExit("--min-samples must be >= 4")

    try:
        from piper_sdk import C_PiperInterface_V2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit("piper_sdk is required for live hand-eye calibration (or pass --mock)") from exc

    kinematics = PiperKinematics()
    tip_offset = (args.tip_offset_x, args.tip_offset_y, args.tip_offset_z)
    aruco = ArucoMarkerDetector()

    piper = C_PiperInterface_V2(can_name=args.can_channel)
    # Strictly passive CAN listen (piper_init=False sends ZERO TX frames!)
    piper.ConnectPort(piper_init=False)
    time.sleep(0.4)

    cam = OrbbecGeminiCamera()
    cam.connect()

    pts_cam: list[tuple[float, float, float]] = []
    pts_base: list[tuple[float, float, float]] = []

    print(
        f"\n=== Gemini 336L + PiPER Eye-to-Hand Calibration (READ-ONLY CAN: {args.can_channel}) ===\n"
        f"1. Put PiPER in drag-teach mode and hold ArUco DICT_4X4_50 marker ID={args.marker_id} firmly in gripper.\n"
        f"2. Move gripper to >= {args.min_samples} diverse 3-D spots covering LEFT/RIGHT, NEAR/FAR, LOW/HIGH.\n"
        f"3. Keep arm still at each pose and press [Enter] to sample; type 'done' to solve or 'undo' / 'quit'.\n"
    )

    try:
        while True:
            prompt = f"[Sample {len(pts_cam) + 1}/{args.min_samples}] Enter=capture | undo | done | quit > "
            cmd = input(prompt).strip().lower()
            if cmd in {"q", "quit"}:
                print("Aborted without saving.")
                return 1
            if cmd == "undo":
                if pts_cam:
                    pts_cam.pop()
                    pts_base.pop()
                    print(f"Removed last sample; remaining={len(pts_cam)}")
                continue
            if cmd == "done":
                if len(pts_cam) < 4:
                    print(f"Need at least 4 samples (have {len(pts_cam)}).")
                    continue
                break

            joints = _read_piper_joints_readonly(piper)
            p_base = _compute_marker_in_base(kinematics, joints, tip_offset)

            # Average 3 consecutive frames for low-noise depth measurement
            cam_samples: list[tuple[float, float, float]] = []
            for _ in range(3):
                frame = cam.capture()
                det = aruco.detect_marker_id(frame, args.marker_id)
                if det is None:
                    continue
                try:
                    pc = deproject_pixel_to_3d(det.u_px, det.v_px, frame.depth_m, frame.intrinsics, window_px=7)
                    cam_samples.append(pc)
                except ValueError:
                    continue

            if not cam_samples:
                print(f"  [WARN] ArUco ID={args.marker_id} not detected or depth invalid; adjust angle/lighting and retry.")
                continue

            p_cam = (
                sum(p[0] for p in cam_samples) / len(cam_samples),
                sum(p[1] for p in cam_samples) / len(cam_samples),
                sum(p[2] for p in cam_samples) / len(cam_samples),
            )
            pts_cam.append(p_cam)
            pts_base.append(p_base)
            print(
                f"  [OK #{len(pts_cam)}] p_base=({p_base[0]:+.4f}, {p_base[1]:+.4f}, {p_base[2]:+.4f}) m  "
                f"p_cam=({p_cam[0]:+.4f}, {p_cam[1]:+.4f}, {p_cam[2]:+.4f}) m"
            )

        calib, errs = solve_rigid_transform_kabsch(pts_cam, pts_base)
        rms_mm = calib.rms_error_m * 1000.0
        print("\n--- Calibration Residuals ---")
        for i, err_m in enumerate(errs, start=1):
            print(f"  Sample {i:2d}: {err_m * 1000.0:.2f} mm")
        print(f"  RMS error: {rms_mm:.2f} mm (limit: {args.max_rms_mm:.1f} mm)")
        print(
            f"  Solved camera origin in base_link: "
            f"({calib.t_base_cam[0][3]:+.4f}, {calib.t_base_cam[1][3]:+.4f}, {calib.t_base_cam[2][3]:+.4f}) m"
        )

        if rms_mm > args.max_rms_mm and not args.allow_high_rms:
            print(
                f"ERROR: RMS {rms_mm:.2f} mm > {args.max_rms_mm:.1f} mm; refusing to write {args.output}. "
                "Re-sample or pass --allow-high-rms."
            )
            return 2

        calib.to_yaml(args.output)
        print(f"Saved validated hand-eye calibration to {args.output}")
        return 0
    finally:
        cam.close()


if __name__ == "__main__":
    raise SystemExit(main())
