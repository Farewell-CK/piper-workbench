#!/usr/bin/env python3
"""Interactive drag-teach semantic pose recorder for AgileX PiPER -> ``poses.yaml``.

Usage (on Jetson / Moore Threads edge box during Stage 2):
  1. Press PiPER's physical drag-teach button on the arm (or enable teach mode).
  2. Run:
       python3 scripts/record_poses.py --can-channel can0 --output poses.yaml
  3. Move the arm gently by hand to each named waypoint (`rest`, `home`, `ready`,
     `pick_above`, `pick`, `place_above`, `place`) and press Enter to record.
  4. Every recorded pose is checked immediately against URDF shrunk soft limits
     and tabletop ``z_min`` forward-kinematics geofence before saving.

Dry-run / offline test mode (no hardware required):
  python3 scripts/record_poses.py --mock --output /tmp/poses.test.yaml
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import yaml

_ADAPTER_ROOT = Path(__file__).resolve().parent.parent
if str(_ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(_ADAPTER_ROOT))

from piper_workbench.backends import MockPiperBackend, PiperSdkBackend  # noqa: E402
from piper_workbench.kinematics import JOINT_NAMES, PiperKinematics  # noqa: E402
from piper_workbench.poses import REQUIRED_SEMANTIC_POSES  # noqa: E402
from piper_workbench.safety import SafetyConfig, SafetyGuard, SafetyViolationError  # noqa: E402

DEFAULT_DESCRIPTIONS: dict[str, str] = {
    "rest": "Safe compact park pose required before DisableArm.",
    "home": "Upright neutral home pose with high table clearance.",
    "ready": "Forward workbench staging pose.",
    "pick_above": "Pre-grasp hover directly above pick target.",
    "pick": "Grasp pose at pick target.",
    "place_above": "Pre-release hover above handover tray.",
    "place": "Release pose over handover tray.",
}


def build_poses_document(recorded: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Assemble a schema-tagged ``poses.yaml`` document."""
    return {
        "schema_version": "roboguide.piper-poses/v0.1",
        "frame": "base_link",
        "poses": recorded,
    }


def save_poses_atomic(output_path: Path, recorded: dict[str, dict[str, Any]]) -> None:
    """Atomically write validated poses to YAML."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    doc = build_poses_document(recorded)
    tmp_path.write_text(
        yaml.safe_dump(doc, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    tmp_path.replace(output_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive AgileX PiPER pose recorder -> poses.yaml")
    parser.add_argument("--can-channel", default="can0", help="SocketCAN interface (default: can0).")
    parser.add_argument("--output", type=Path, default=_ADAPTER_ROOT / "poses.yaml", help="Output YAML path.")
    parser.add_argument("--z-min", type=float, default=0.040, help="Tabletop geofence z_min (m).")
    parser.add_argument("--gripper-max-m", type=float, default=0.070, help="Physical max gripper width (m).")
    parser.add_argument("--soft-limit-margin-rad", type=float, default=0.05, help="URDF soft-limit shrink margin (rad).")
    parser.add_argument("--mock", action="store_true", help="Use mock backend for offline dry-run.")
    args = parser.parse_args(argv)

    safety_cfg = SafetyConfig(
        soft_limit_margin_rad=args.soft_limit_margin_rad,
        gripper_max_m=args.gripper_max_m,
        z_min_m=args.z_min,
    )
    kin = PiperKinematics()
    guard = SafetyGuard(kinematics=kin, config=safety_cfg)

    recorded: dict[str, dict[str, Any]] = {}
    if args.output.exists():
        existing = yaml.safe_load(args.output.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("poses"), dict):
            recorded.update(existing["poses"])

    backend: MockPiperBackend | PiperSdkBackend
    if args.mock:
        backend = MockPiperBackend(safety_config=safety_cfg)
    else:
        backend = PiperSdkBackend(can_channel=args.can_channel, safety_config=safety_cfg)

    backend.connect()
    print("=== AgileX PiPER Interactive Pose Recorder (Read-Only Telemetry) ===")
    print(f"Output file : {args.output}")
    print(f"Safety guard: z_min={safety_cfg.z_min_m:.3f} m, margin={safety_cfg.soft_limit_margin_rad:.3f} rad")
    print(f"Standard poses: {', '.join(REQUIRED_SEMANTIC_POSES)}")
    print("Commands: <pose_name> to capture | 'list' | 'read' | 'save' | 'quit'")

    try:
        while True:
            try:
                cmd = input("\npose> ").strip()
            except EOFError:
                break
            if not cmd:
                continue
            if cmd in {"q", "quit", "exit"}:
                break
            if cmd == "list":
                for name, entry in recorded.items():
                    print(f"  {name:12s}: joints={entry.get('joints_rad')} gripper={entry.get('gripper_width_m')}")
                continue
            if cmd == "save":
                save_poses_atomic(args.output, recorded)
                print(f"[SAVED] Wrote {len(recorded)} poses to {args.output}")
                continue

            snap = backend.read_state()
            fk = kin.forward_kinematics(snap.joints_rad)
            print("  Live joints (rad):", [round(v, 5) for v in snap.joints_rad])
            print("  Live joints (deg):", [round(math.degrees(v), 2) for v in snap.joints_rad])
            print("  Live gripper (m) :", round(snap.gripper_width_m, 5))
            print("  FK gripper tip   :", [round(v, 4) for v in fk.gripper_tip_xyz], f"(min_z={fk.min_z:.4f} m)")
            if cmd == "read":
                continue

            pose_name = cmd
            try:
                validated_joints, _ = guard.validate_joints(snap.joints_rad)
                clamped_gripper = max(
                    safety_cfg.gripper_min_m,
                    min(safety_cfg.gripper_max_m, snap.gripper_width_m),
                )
                guard.validate_gripper(clamped_gripper)
            except SafetyViolationError as exc:
                print(f"  [REJECTED] Pose `{pose_name}` violates safety guard: {exc}")
                print("  Adjust the physical arm slightly inward / above z_min and capture again.")
                continue

            recorded[pose_name] = {
                "description": DEFAULT_DESCRIPTIONS.get(pose_name, f"Recorded pose `{pose_name}`"),
                "joints_rad": [round(v, 5) for v in validated_joints],
                "gripper_width_m": round(clamped_gripper, 5),
            }
            save_poses_atomic(args.output, recorded)
            print(f"  [CAPTURED & SAVED] `{pose_name}` -> {args.output}")
            missing = [p for p in REQUIRED_SEMANTIC_POSES if p not in recorded]
            if missing:
                print(f"  Remaining standard poses: {missing}")
            else:
                print("  All 7 standard semantic poses are now recorded and validated!")
    finally:
        backend.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
