"""Strict read-only AST audit of piper_probe.py, synthetic CAN decode, and shell script LF checks."""

from __future__ import annotations

import ast
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from piper_workbench.safety import SafetyConfig

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"


def test_piper_probe_is_strictly_readonly_via_ast_audit() -> None:
    """Guarantee piper_probe.py NEVER calls any write, enable, disable, or motion API."""
    probe_path = SCRIPTS_DIR / "piper_probe.py"
    source = probe_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(probe_path))

    forbidden_calls = {
        "EnableArm",
        "EnablePiper",
        "DisableArm",
        "DisablePiper",
        "MotionCtrl_1",
        "MotionCtrl_2",
        "JointCtrl",
        "GripperCtrl",
        "EndPoseCtrl",
        "ResetPiper",
        "EmergencyStop",
        "send",
        "sendto",
        "sendall",
        "sendmsg",
    }

    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden_calls:
                found.append(node.func.attr)
            elif isinstance(node.func, ast.Name) and node.func.id in forbidden_calls:
                found.append(node.func.id)
    assert found == [], f"piper_probe.py contains forbidden non-readonly calls: {found}"


def test_piper_probe_decodes_synthetic_can_frames() -> None:
    probe_path = SCRIPTS_DIR / "piper_probe.py"
    spec = importlib.util.spec_from_file_location("piper_probe_mod", probe_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    state: dict[str, Any] = {
        "joints_rad": [0.0] * 6,
        "seen_joints": set(),
        "gripper": None,
        "arm_status": None,
        "high_speed": {},
        "low_speed": {},
    }
    mod.decode_piper_can_frame(0x2A5, struct.pack(">ii", 0, 37242), state)
    mod.decode_piper_can_frame(0x2A6, struct.pack(">ii", -37242, 0), state)
    mod.decode_piper_can_frame(0x2A7, struct.pack(">ii", 20054, 0), state)
    mod.decode_piper_can_frame(0x2A8, struct.pack(">ihBB", 60000, 800, 0, 0), state)
    mod.decode_piper_can_frame(0x261, struct.pack(">HhbBH", 243, 32, 34, 0x40, 120), state)

    report = mod.annotate_safety_report(state, SafetyConfig())
    assert report["read_only_guarantee"] is True
    assert report["within_soft_envelope"] is True
    assert report["bus_voltage_avg_v"] == pytest.approx(24.3, abs=0.05)
    assert report["low_speed"]["joint1"]["driver_enabled"] is True
    assert report["low_speed"]["joint1"]["fault_bits"] == 0
    assert report["gripper"]["width_m"] == pytest.approx(0.060, abs=1e-4)


def test_linux_shell_scripts_use_unix_lf_line_endings() -> None:
    for script_name in ("host_preflight.sh", "setup_can.sh"):
        raw = (SCRIPTS_DIR / script_name).read_bytes()
        assert b"\r\n" not in raw, f"{script_name} must use Unix LF line endings for Linux"


def test_calibrate_hand_eye_is_strictly_readonly_via_ast_audit() -> None:
    """Guarantee calibrate_hand_eye.py NEVER enables, disables, or commands PiPER motors."""
    cal_path = SCRIPTS_DIR / "calibrate_hand_eye.py"
    tree = ast.parse(cal_path.read_text(encoding="utf-8"), filename=str(cal_path))
    forbidden = {
        "EnableArm",
        "EnablePiper",
        "DisableArm",
        "DisablePiper",
        "MotionCtrl_1",
        "MotionCtrl_2",
        "JointCtrl",
        "GripperCtrl",
        "EndPoseCtrl",
        "ResetPiper",
        "EmergencyStop",
    }
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr in forbidden:
                found.append(node.func.attr)
            elif isinstance(node.func, ast.Name) and node.func.id in forbidden:
                found.append(node.func.id)
    assert found == [], f"calibrate_hand_eye.py contains forbidden motion calls: {found}"


def test_camera_probe_and_calibrate_hand_eye_mock_cli(tmp_path: Path) -> None:
    probe_proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "camera_probe.py"), "--camera", "mock", "--detect", "red cube"],
        capture_output=True,
        text=True,
        check=True,
    )
    probe_data = json.loads(probe_proc.stdout)
    assert probe_data["read_only_arm_guarantee"] is True
    assert probe_data["ik_dry_run"]["reachable"] is True
    assert probe_data["localization"]["p_base_m"] == pytest.approx([0.33, 0.10, 0.075], abs=0.002)

    pytest.importorskip("numpy")
    cal_out = tmp_path / "hand_eye_mock.yaml"
    cal_proc = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "calibrate_hand_eye.py"), "--mock", "--output", str(cal_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    cal_data = json.loads(cal_proc.stdout)
    assert cal_data["mode"] == "mock_self_test"
    assert cal_data["rms_error_mm"] < 1.0
    assert cal_out.exists()

