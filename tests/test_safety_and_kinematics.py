"""Unit tests for PiPER URDF kinematics, safety guardrails, 3-D zoned fence, and reach correction."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from piper_workbench.ik import solve_top_down_ik
from piper_workbench.kinematics import DEFAULT_PIPER_CHAIN, PiperKinematics
from piper_workbench.poses import PoseLibrary
from piper_workbench.safety import DropZoneConfig, SafetyConfig, SafetyGuard, SafetyViolationError

POSES_PATH = Path(__file__).resolve().parent.parent / "poses.yaml"


def test_urdf_kinematics_chain_and_home_pose_clearance() -> None:
    kin = PiperKinematics()
    assert len(kin.urdf_joint_limits) == 6
    assert DEFAULT_PIPER_CHAIN[0].name == "joint1"

    guard = SafetyGuard(kinematics=kin, config=SafetyConfig(z_min_m=0.040, max_speed_percent=20))
    poses = PoseLibrary.from_yaml(POSES_PATH, guard)
    for name in ("rest", "home", "ready", "pick_above", "pick", "place_above", "place"):
        pose = poses.get(name)
        fk = kin.forward_kinematics(pose.joints_rad)
        assert fk.min_z >= 0.040, f"pose {name} breached tabletop z_min: {fk.min_z}"


def test_joint_soft_limits_reject_near_hard_stop() -> None:
    guard = SafetyGuard(config=SafetyConfig(soft_limit_margin_rad=0.05))
    lo, hi = guard.kinematics.urdf_joint_limits[0]
    with pytest.raises(SafetyViolationError) as exc_info:
        guard.validate_joints([hi - 0.01, 0.5, -0.5, 0.0, 0.2, 0.0])
    assert exc_info.value.code == "JOINT_SOFT_LIMIT_EXCEEDED"

    with pytest.raises(SafetyViolationError) as exc_info:
        guard.validate_joints([lo + 0.01, 0.5, -0.5, 0.0, 0.2, 0.0])
    assert exc_info.value.code == "JOINT_SOFT_LIMIT_EXCEEDED"


def test_tabletop_z_min_rejects_diving_wrist() -> None:
    guard = SafetyGuard(config=SafetyConfig(z_min_m=0.05))
    with pytest.raises(SafetyViolationError) as exc_info:
        guard.validate_joints([0.0, 2.75, -0.35, 0.0, 0.9, 0.0])
    assert exc_info.value.code == "TABLE_Z_MIN_VIOLATION"


def test_speed_and_gripper_bounds_enforced_fail_closed() -> None:
    guard = SafetyGuard(
        config=SafetyConfig(max_speed_percent=20, default_speed_percent=15, gripper_max_m=0.070)
    )
    assert guard.validate_speed(None) == 15
    assert guard.validate_speed(20) == 20
    with pytest.raises(SafetyViolationError) as exc_info:
        guard.validate_speed(25)
    assert exc_info.value.code == "SPEED_LIMIT_EXCEEDED"

    assert guard.validate_gripper(0.065, 0.8) == (0.065, 0.8)
    with pytest.raises(SafetyViolationError) as exc_info:
        guard.validate_gripper(0.085)
    assert exc_info.value.code == "GRIPPER_LIMIT_EXCEEDED"


def test_safe_disable_gate_requires_explicit_rest_and_zero_velocity() -> None:
    guard = SafetyGuard()
    rest = (0.0, 0.08, -0.08, 0.0, 0.05, 0.0)
    home = (0.0, 0.65, -0.65, 0.0, 0.35, 0.0)
    still = (0.0,) * 6
    moving = (0.0, 0.2, 0.0, 0.0, 0.0, 0.0)

    with pytest.raises(SafetyViolationError) as exc_info:
        guard.verify_safe_to_disable(rest, still, rest, explicit_request=False)
    assert exc_info.value.code == "DISABLE_FORBIDDEN"

    with pytest.raises(SafetyViolationError) as exc_info:
        guard.verify_safe_to_disable(rest, moving, rest, explicit_request=True)
    assert exc_info.value.code == "ARM_NOT_SETTLED"

    with pytest.raises(SafetyViolationError) as exc_info:
        guard.verify_safe_to_disable(home, still, rest, explicit_request=True)
    assert exc_info.value.code == "ARM_NOT_AT_REST_POSE"

    guard.verify_safe_to_disable(rest, still, rest, explicit_request=True)


def test_zoned_drop_geofence_protects_desk_while_allowing_off_desk_descent() -> None:
    kin = PiperKinematics()
    guard = SafetyGuard(
        kinematics=kin,
        config=SafetyConfig(
            z_min_m=0.020,
            drop_zone=DropZoneConfig(
                x_min_m=-0.30,
                x_max_m=0.36,
                y_min_m=0.35,
                y_max_m=0.66,
                z_min_m=-0.22,
            ),
        ),
    )

    with pytest.raises(SafetyViolationError) as exc_info:
        solve_top_down_ik(kin, guard, (0.35, 0.05, 0.005))
    assert exc_info.value.code == "TABLE_Z_MIN_VIOLATION"

    with pytest.raises(SafetyViolationError) as exc_info:
        solve_top_down_ik(kin, guard, (0.20, 0.29, -0.05))
    assert exc_info.value.code in {"TABLE_Z_MIN_VIOLATION", "DESK_COLLISION_VIOLATION"}

    sol_hi, _, _ = solve_top_down_ik(kin, guard, (0.20, 0.48, 0.04))
    sol_lo, _, _ = solve_top_down_ik(kin, guard, (0.20, 0.48, -0.17), reference_joints=sol_hi.joints_rad)
    assert sol_lo.links.elbow_xyz[2] >= 0.040
    guard.validate_trajectory_segment(sol_hi.joints_rad, sol_lo.joints_rad)

    with pytest.raises(SafetyViolationError) as exc_info:
        solve_top_down_ik(kin, guard, (0.20, 0.48, -0.25))
    assert exc_info.value.code == "TABLE_Z_MIN_VIOLATION"


def test_drop_zone_reach_correction_provides_actionable_deltas() -> None:
    guard = SafetyGuard(
        config=SafetyConfig(
            z_min_m=0.020,
            drop_zone=DropZoneConfig(x_min_m=-0.30, x_max_m=0.36, y_min_m=0.35, y_max_m=0.66, z_min_m=-0.22),
        )
    )
    ok = guard.compute_drop_zone_correction(0.20, 0.48, -0.17)
    assert ok["in_drop_zone"] is True
    assert ok["dx_m"] == 0.0 and ok["dy_m"] == 0.0

    # Dog parked too far back (+x=0.45) and slightly wide (+y=0.62) -> r=0.766m > 0.60m
    oob = guard.compute_drop_zone_correction(0.45, 0.62, -0.17)
    assert oob["in_drop_zone"] is False
    assert float(oob["dx_m"]) < -0.10  # must move forward (-x)
    assert float(oob["dy_m"]) < -0.05  # must move closer to desk (-y)
    assert "forward" in str(oob["hint"])
    assert math.isfinite(float(oob["radial_m"]))
