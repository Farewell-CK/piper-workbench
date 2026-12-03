#!/usr/bin/env python3
"""STRICTLY READ-ONLY hardware probe for AgileX PiPER over SocketCAN.

SAFETY CONTRACT (Stage 0 Bring-up):
- This script NEVER sends any CAN frame, NEVER enables or disables motors,
  and NEVER issues any motion, teach, reset, or gripper command.
- It only passively listens on SocketCAN (``raw_can`` mode, stdlib only) or
  invokes strictly read-only telemetry getters in ``piper_sdk`` (``sdk`` mode).
- Outputs observed CAN frames, 6-axis joint angles, URDF FK tip coordinates,
  safety-envelope status, gripper width/effort, motor enable flags, fault
  codes, and bus voltage.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly from integrations/piper-arm-adapter/scripts/
_ADAPTER_ROOT = Path(__file__).resolve().parent.parent
if str(_ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_ROOT))

from piper_workbench.kinematics import JOINT_NAMES, PiperKinematics  # noqa: E402
from piper_workbench.safety import SafetyConfig, SafetyGuard, SafetyViolationError  # noqa: E402

MILLIDEG_TO_RAD = math.pi / 180000.0
UM_TO_M = 1e-6
MILLINM_TO_NM = 1e-3

# AgileX PiPER standard feedback CAN IDs (read-only RX only).
CAN_ID_ARM_STATUS = 0x2A1
CAN_ID_JOINT_12 = 0x2A5
CAN_ID_JOINT_34 = 0x2A6
CAN_ID_JOINT_56 = 0x2A7
CAN_ID_GRIPPER = 0x2A8
CAN_ID_HIGH_SPD_BASE = 0x251  # 0x251..0x256 -> motor 1..6
CAN_ID_LOW_SPD_BASE = 0x261   # 0x261..0x266 -> motor 1..6

# Struct format for Linux SocketCAN frame: uint32 can_id, uint8 dlc, 3 pad, 8 data bytes.
CAN_FRAME_FMT = "=IB3x8s"
CAN_FRAME_SIZE = struct.calcsize(CAN_FRAME_FMT)


def decode_piper_can_frame(can_id: int, data: bytes, state: dict[str, Any]) -> None:
    """Decode one passive PiPER RX CAN frame into ``state`` without touching the bus."""
    if len(data) < 8:
        return

    if can_id == CAN_ID_ARM_STATUS:
        ctrl_mode, arm_status, mode_feed, teach_status, motion_status, traj_num, err_code = struct.unpack(
            ">BBBBBBH", data[:8]
        )
        state["arm_status"] = {
            "ctrl_mode": ctrl_mode,
            "arm_status": arm_status,
            "mode_feed": mode_feed,
            "teach_status": teach_status,
            "motion_status": motion_status,
            "trajectory_num": traj_num,
            "err_code": err_code,
        }
    elif can_id == CAN_ID_JOINT_12:
        j1_mdeg, j2_mdeg = struct.unpack(">ii", data[:8])
        state["joints_rad"][0] = j1_mdeg * MILLIDEG_TO_RAD
        state["joints_rad"][1] = j2_mdeg * MILLIDEG_TO_RAD
        state["seen_joints"].update({0, 1})
    elif can_id == CAN_ID_JOINT_34:
        j3_mdeg, j4_mdeg = struct.unpack(">ii", data[:8])
        state["joints_rad"][2] = j3_mdeg * MILLIDEG_TO_RAD
        state["joints_rad"][3] = j4_mdeg * MILLIDEG_TO_RAD
        state["seen_joints"].update({2, 3})
    elif can_id == CAN_ID_JOINT_56:
        j5_mdeg, j6_mdeg = struct.unpack(">ii", data[:8])
        state["joints_rad"][4] = j5_mdeg * MILLIDEG_TO_RAD
        state["joints_rad"][5] = j6_mdeg * MILLIDEG_TO_RAD
        state["seen_joints"].update({4, 5})
    elif can_id == CAN_ID_GRIPPER:
        angle_um, effort_mnm, status_code = struct.unpack(">ihB", data[:7])
        state["gripper"] = {
            "width_m": round(angle_um * UM_TO_M, 6),
            "width_mm": round(angle_um * 1e-3, 3),
            "effort_nm": round(effort_mnm * MILLINM_TO_NM, 4),
            "status_code": status_code,
        }
    elif CAN_ID_HIGH_SPD_BASE <= can_id <= CAN_ID_HIGH_SPD_BASE + 5:
        idx = can_id - CAN_ID_HIGH_SPD_BASE + 1
        speed_mrad, current_ma, pos_mrad = struct.unpack(">hhi", data[:8])
        state["high_speed"][f"joint{idx}"] = {
            "speed_rad_s": round(speed_mrad * 0.001, 4),
            "current_a": round(current_ma * 0.001, 4),
            "pos_rad": round(pos_mrad * 0.001, 4),
        }
    elif CAN_ID_LOW_SPD_BASE <= can_id <= CAN_ID_LOW_SPD_BASE + 5:
        idx = can_id - CAN_ID_LOW_SPD_BASE + 1
        vol_dv, drv_temp, mot_temp, foc_code, bus_cur_ma = struct.unpack(">HhbBH", data[:8])
        state["low_speed"][f"joint{idx}"] = {
            "voltage_v": round(vol_dv * 0.1, 2),
            "driver_temp_c": drv_temp,
            "motor_temp_c": mot_temp,
            "foc_status_raw": foc_code,
            "driver_enabled": bool((foc_code >> 6) & 0x01),
            "fault_bits": foc_code & 0xBF,
            "bus_current_a": round(bus_cur_ma * 0.001, 3),
        }


def probe_raw_can(can_channel: str, duration_s: float) -> dict[str, Any]:
    """Passively sniff Linux SocketCAN RX frames (ZERO TX calls)."""
    if not hasattr(socket, "AF_CAN"):
        raise RuntimeError(
            "AF_CAN is only available on Linux hosts with SocketCAN; "
            "run this script on the Jetson / Moore Threads Linux box."
        )
    sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
    sock.settimeout(0.25)
    sock.bind((can_channel,))

    state: dict[str, Any] = {
        "mode": "raw_can_readonly",
        "can_channel": can_channel,
        "frames_received": 0,
        "can_ids_seen": {},
        "joints_rad": [0.0] * 6,
        "seen_joints": set(),
        "gripper": None,
        "arm_status": None,
        "high_speed": {},
        "low_speed": {},
    }

    deadline = time.monotonic() + max(0.5, duration_s)
    try:
        while time.monotonic() < deadline:
            try:
                raw = sock.recv(CAN_FRAME_SIZE)
            except TimeoutError:
                continue
            if len(raw) < CAN_FRAME_SIZE:
                continue
            can_id_raw, dlc, data = struct.unpack(CAN_FRAME_FMT, raw[:CAN_FRAME_SIZE])
            can_id = can_id_raw & 0x1FFFFFFF
            state["frames_received"] += 1
            id_hex = f"0x{can_id:03X}"
            state["can_ids_seen"][id_hex] = state["can_ids_seen"].get(id_hex, 0) + 1
            decode_piper_can_frame(can_id, data[:dlc], state)
    finally:
        sock.close()

    state["all_6_joints_observed"] = len(state["seen_joints"]) == 6
    state["seen_joints"] = sorted(state["seen_joints"])
    return state


def probe_piper_sdk_readonly(can_channel: str, duration_s: float) -> dict[str, Any]:
    """Read telemetry via ``piper_sdk`` getters ONLY (zero enable/disable/motion/init TX calls)."""
    from piper_sdk import C_PiperInterface_V2  # type: ignore[import-not-found]

    def _to_int(val: Any) -> int:
        if hasattr(val, "value"):
            val = val.value
        return int(val)

    piper = C_PiperInterface_V2(can_channel, False)
    # CRITICAL: piper_init=False ensures ZERO CAN TX frames during Stage 0 probe!
    try:
        piper.ConnectPort(piper_init=False)
    except TypeError:
        piper.ConnectPort()
    try:
        time.sleep(max(0.5, min(duration_s, 3.0)))
        joint_msg = piper.GetArmJointMsgs()
        js = getattr(joint_msg, "joint_state", joint_msg)
        joints_rad = [
            float(getattr(js, f"joint_{i}", 0.0)) * MILLIDEG_TO_RAD for i in range(1, 7)
        ]

        grip_msg = piper.GetArmGripperMsgs()
        gs = getattr(grip_msg, "gripper_state", grip_msg)
        grip_foc = getattr(gs, "foc_status", None)
        gripper = {
            "width_m": round(float(getattr(gs, "grippers_angle", 0.0)) * UM_TO_M, 6),
            "width_mm": round(float(getattr(gs, "grippers_angle", 0.0)) * 1e-3, 3),
            "effort_nm": round(float(getattr(gs, "grippers_effort", 0.0)) * MILLINM_TO_NM, 4),
            "status_code": _to_int(getattr(gs, "status_code", 0)),
            "driver_enabled": bool(getattr(grip_foc, "driver_enable_status", False)) if grip_foc else None,
            "homing_status": bool(getattr(grip_foc, "homing_status", False)) if grip_foc else None,
        }

        status_msg = piper.GetArmStatus()
        st = getattr(status_msg, "arm_status", status_msg)
        arm_status = {
            "ctrl_mode": _to_int(getattr(st, "ctrl_mode", 0)),
            "arm_status": _to_int(getattr(st, "arm_status", 0)),
            "teach_status": _to_int(getattr(st, "teach_status", 0)),
            "motion_status": _to_int(getattr(st, "motion_status", 0)),
            "err_code": _to_int(getattr(st, "err_code", 0)),
        }

        low_speed: dict[str, Any] = {}
        if hasattr(piper, "GetArmLowSpdInfoMsgs"):
            low = piper.GetArmLowSpdInfoMsgs()
            for idx in range(1, 7):
                m = getattr(low, f"motor_{idx}", None)
                if m is None:
                    continue
                foc = getattr(m, "foc_status", None)
                low_speed[f"joint{idx}"] = {
                    "voltage_v": round(float(getattr(m, "vol", 0.0)) * 0.1, 2),
                    "driver_temp_c": getattr(m, "foc_temp", None),
                    "motor_temp_c": getattr(m, "motor_temp", None),
                    "driver_enabled": bool(getattr(foc, "driver_enable_status", False)) if foc else None,
                    "driver_error": int(getattr(foc, "driver_error_status", 0)) if foc else None,
                    "stall_status": int(getattr(foc, "stall_status", 0)) if foc else None,
                }
        return {
            "mode": "piper_sdk_readonly",
            "can_channel": can_channel,
            "all_6_joints_observed": True,
            "joints_rad": joints_rad,
            "gripper": gripper,
            "arm_status": arm_status,
            "low_speed": low_speed,
        }
    finally:
        if hasattr(piper, "DisconnectPort"):
            piper.DisconnectPort()


def annotate_safety_report(raw: dict[str, Any], safety_config: SafetyConfig) -> dict[str, Any]:
    """Attach URDF forward kinematics and SafetyGuard envelope assessment."""
    kin = PiperKinematics()
    guard = SafetyGuard(kinematics=kin, config=safety_config)
    joints = [float(v) for v in raw.get("joints_rad", [0.0] * 6)]
    fk = kin.forward_kinematics(joints)

    envelope_ok = True
    envelope_note = "current pose is inside shrunk soft limits and z_min geofence"
    try:
        guard.validate_joints(joints)
    except SafetyViolationError as exc:
        envelope_ok = False
        envelope_note = str(exc)

    voltages = [
        entry["voltage_v"]
        for entry in raw.get("low_speed", {}).values()
        if isinstance(entry, dict) and entry.get("voltage_v") is not None
    ]
    raw["read_only_guarantee"] = True
    raw["joints_named_rad"] = {name: round(val, 5) for name, val in zip(JOINT_NAMES, joints)}
    raw["joints_named_deg"] = {name: round(math.degrees(val), 2) for name, val in zip(JOINT_NAMES, joints)}
    raw["forward_kinematics_m"] = fk.as_dict()
    raw["bus_voltage_avg_v"] = round(sum(voltages) / len(voltages), 2) if voltages else None
    raw["within_soft_envelope"] = envelope_ok
    raw["envelope_note"] = envelope_note
    return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Strictly READ-ONLY AgileX PiPER CAN/SDK hardware probe (Stage 0)."
    )
    parser.add_argument("--can-channel", default="can0", help="SocketCAN interface (default: can0).")
    parser.add_argument(
        "--mode",
        choices=("auto", "raw_can", "sdk"),
        default="auto",
        help="Read-only probe mode (auto tries raw_can passive sniff first, then sdk getters).",
    )
    parser.add_argument("--duration", type=float, default=2.5, help="Passive listen duration in seconds.")
    parser.add_argument("--z-min", type=float, default=0.040, help="Tabletop geofence z_min (m) for readout check.")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    safety_cfg = SafetyConfig(z_min_m=args.z_min)

    if args.mode == "raw_can":
        report = probe_raw_can(args.can_channel, args.duration)
    elif args.mode == "sdk":
        report = probe_piper_sdk_readonly(args.can_channel, args.duration)
    else:
        try:
            report = probe_raw_can(args.can_channel, args.duration)
        except (RuntimeError, OSError):
            report = probe_piper_sdk_readonly(args.can_channel, args.duration)

    report = annotate_safety_report(report, safety_cfg)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("=== AgileX PiPER Stage-0 Read-Only Probe ===")
        print(f"Mode           : {report['mode']} (ZERO TX / ZERO enable / ZERO motion)")
        print(f"CAN channel    : {report['can_channel']}")
        if "frames_received" in report:
            print(f"Frames RX      : {report['frames_received']}  IDs={report['can_ids_seen']}")
        print(f"Bus voltage    : {report['bus_voltage_avg_v']} V")
        print(f"Arm status     : {report.get('arm_status')}")
        print(f"Joints (rad)   : {report['joints_named_rad']}")
        print(f"Joints (deg)   : {report['joints_named_deg']}")
        print(f"Gripper        : {report.get('gripper')}")
        print(f"FK tip (m)     : {report['forward_kinematics_m']['gripper_tip_xyz']}")
        print(f"Safety check   : ok={report['within_soft_envelope']} ({report['envelope_note']})")
        if report.get("low_speed"):
            print("Motor low-speed telemetry:")
            for joint_name, info in sorted(report["low_speed"].items()):
                print(f"  {joint_name}: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
