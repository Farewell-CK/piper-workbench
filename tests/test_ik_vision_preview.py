"""Standalone tests for 6-DoF DLS IK, Kabsch hand-eye, RGB-D vision pipeline, and read-only preview."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from piper_workbench.ik import plan_top_down_grasp, solve_top_down_ik
from piper_workbench.kinematics import JOINT_NAMES, PiperKinematics
from piper_workbench.preview_server import PiperPreviewServer
from piper_workbench.safety import DropZoneConfig, SafetyConfig, SafetyGuard, SafetyViolationError
from piper_workbench.vision import (
    ColorBlobDetector,
    CompositeDetector,
    HandEyeCalibration,
    MockObjectDetector,
    MockRgbdCamera,
    VisionGraspPipeline,
    default_mock_hand_eye,
    solve_rigid_transform_kabsch,
)


def test_dls_ik_solves_top_down_grasp_with_sub_millimeter_accuracy() -> None:
    kin = PiperKinematics()
    guard = SafetyGuard(kinematics=kin, config=SafetyConfig(z_min_m=0.020))
    home = (0.0, 0.65, -0.65, 0.0, 0.35, 0.0)
    plan = plan_top_down_grasp(
        kin,
        guard,
        (0.38, -0.06, 0.05),
        grasp_yaw_rad=0.25,
        approach_height_m=0.09,
        start_joints=home,
    )
    assert plan.grasp.position_error_m < 0.001
    assert plan.pre_grasp.position_error_m < 0.001
    guard.validate_trajectory_segment(plan.pre_grasp.joints_rad, plan.grasp.joints_rad)


def test_kabsch_hand_eye_recovers_rigid_transform_and_roundtrips_yaml(tmp_path: Path) -> None:
    true_he = default_mock_hand_eye()
    base_pts = [
        (0.25, -0.12, 0.08),
        (0.35, 0.14, 0.12),
        (0.42, -0.05, 0.18),
        (0.30, 0.08, 0.22),
        (0.46, 0.10, 0.09),
        (0.28, -0.18, 0.16),
    ]
    cam_pts = [true_he.base_point_to_cam(p) for p in base_pts]
    solved, per_pt_errs = solve_rigid_transform_kabsch(cam_pts, base_pts)
    assert solved.rms_error_m < 1e-6
    assert max(per_pt_errs) < 1e-6

    out = tmp_path / "hand_eye.yaml"
    solved.to_yaml(out)
    reloaded = HandEyeCalibration.from_yaml(out)
    p_check = reloaded.cam_point_to_base(cam_pts[0])
    assert math.dist(p_check, base_pts[0]) < 1e-5


def test_vision_pipeline_localizes_in_bounds_and_supports_drop_zone() -> None:
    pytest.importorskip("numpy")
    he = default_mock_hand_eye()
    cam = MockRgbdCamera(
        hand_eye=he,
        scene_objects={
            "red cube": {"xyz_base": (0.38, -0.04, 0.06), "color_bgr": (30, 30, 230), "width_m": 0.045, "yaw_rad": 0.0},
            "dog basket": {"xyz_base": (0.20, 0.48, -0.15), "color_bgr": (40, 210, 40), "width_m": 0.14, "yaw_rad": 0.0},
        },
        width=1280,
        height=720,
    )
    pipeline = VisionGraspPipeline(
        camera=cam,
        detector=CompositeDetector(MockObjectDetector(cam)),
        hand_eye=he,
    )
    pipeline.start()
    try:
        guard = SafetyGuard(
            config=SafetyConfig(
                z_min_m=0.020,
                drop_zone=DropZoneConfig(x_min_m=-0.30, x_max_m=0.36, y_min_m=0.35, y_max_m=0.66, z_min_m=-0.22),
            )
        )
        loc_cube = pipeline.localize("red cube", safety_guard=guard)
        assert math.dist(loc_cube.p_base_m, (0.38, -0.04, 0.06)) < 0.015

        loc_basket = pipeline.localize("dog basket", safety_guard=guard)
        assert loc_basket.p_base_m[2] < 0.0
        assert math.dist(loc_basket.p_base_m, (0.20, 0.48, -0.15)) < 0.02

        strict_guard = SafetyGuard(config=SafetyConfig(z_min_m=0.020))
        with pytest.raises(SafetyViolationError) as exc_info:
            pipeline.localize("dog basket", safety_guard=strict_guard)
        assert exc_info.value.code == "TABLE_Z_MIN_VIOLATION"
    finally:
        pipeline.stop()


def test_color_blob_detector_finds_red_cube_on_synthetic_frame() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    he = default_mock_hand_eye()
    cam = MockRgbdCamera(
        hand_eye=he,
        scene_objects={
            "red cube": {"xyz_base": (0.36, 0.02, 0.06), "color_bgr": (20, 20, 235), "width_m": 0.05, "yaw_rad": 0.0},
        },
    )
    cam.connect()
    try:
        frame = cam.capture()
        det = ColorBlobDetector().detect(frame, "red cube")
        assert det is not None
        assert det.confidence >= 0.5
    finally:
        cam.close()


class _DummyPreviewTarget:
    """Minimal standalone preview target proving PiperPreviewServer has zero RoboGuide dependency."""

    def __init__(self, vision: VisionGraspPipeline) -> None:
        self.vision = vision

    def state(self) -> dict[str, Any]:
        return {
            "node_id": "standalone-piper",
            "backend": "mock",
            "connected": True,
            "enabled": True,
            "holding": True,
            "moving": False,
            "control_mode": "POSITION_HOLD",
            "has_fault": False,
            "bus_voltage_v": 23.0,
            "gripper": {"width_m": 0.060, "effort_nm": 0.05},
            "joints_rad": {n: 0.0 for n in JOINT_NAMES},
            "forward_kinematics_m": {"gripper_tip_xyz": [0.27, 0.0, 0.31]},
            "active_execution": None,
            "vision": self.vision_status(),
            "extras": {"disable_arm_calls": 0},
        }

    def vision_status(self) -> dict[str, Any]:
        return {"enabled": True, "ready": self.vision.is_ready(), "pipeline": self.vision.status(), "last_localization": None}


def test_standalone_readonly_preview_server_renders_curved_zones_and_blocks_mutations() -> None:
    pytest.importorskip("numpy")
    he = default_mock_hand_eye()
    cam = MockRgbdCamera(hand_eye=he)
    vision = VisionGraspPipeline(camera=cam, detector=CompositeDetector(MockObjectDetector(cam)), hand_eye=he)
    vision.start()
    target = _DummyPreviewTarget(vision)
    preview = PiperPreviewServer(("127.0.0.1", 0), target, default_jpeg_quality=85)
    port = preview.server_address[1]
    thread = threading.Thread(target=preview.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/status", timeout=5) as r:
            st = json.loads(r.read().decode())
            assert st["read_only"] is True
            zone_ids = {z["id"] for z in st["workspace_zones"]}
            assert {"desk_usable_zone", "off_desk_drop_zone", "dog_parking_zone"} <= zone_ids

        with urllib.request.urlopen(f"{base}/frame.jpg?zones=1", timeout=5) as r:
            jpg = r.read()
            assert jpg[:2] == b"\xff\xd8"

        req = urllib.request.Request(f"{base}/status", data=b"{}", method="POST")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 405
    finally:
        preview.shutdown()
        preview.server_close()
        vision.stop()


def test_vlm_detector_parses_bbox_1000_and_ccw_pinch_yaw(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from piper_workbench.vision.detector import OpenAICompatVlmDetector

    captured: dict[str, Any] = {}

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": '{"found": true, "bbox_1000": [400, 300, 600, 500], "yaw_deg": 57.0, "confidence": 0.98}'
                            }
                        }
                    ]
                }
            ).encode("utf-8")

    def _fake_urlopen(req: urllib.request.Request, timeout: float = 0.0) -> _FakeResp:
        captured["body"] = json.loads(req.data.decode("utf-8"))  # type: ignore[union-attr]
        return _FakeResp()

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    cam = MockRgbdCamera(width=1280, height=720)
    cam.connect()
    try:
        frame = cam.capture()
    finally:
        cam.close()

    det = OpenAICompatVlmDetector(base_url="http://127.0.0.1:9999/v1", model="mock-vlm").detect(frame, "red box")
    assert det is not None
    assert det.u_px == pytest.approx(640.0, abs=1.0)
    assert det.v_px == pytest.approx(288.0, abs=1.0)
    assert det.yaw_rad == pytest.approx(math.radians(57.0), abs=1e-4)
    prompt_text = captured["body"]["messages"][0]["content"][0]["text"]
    assert "+45 = bottom-left to top-right" in prompt_text
