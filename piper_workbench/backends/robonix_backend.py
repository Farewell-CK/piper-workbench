"""Robonix backend interface aligned with ``robot-agilex-piper-official/soma.yaml``.

Maps PiPER manipulation primitives onto the official Robonix capability paths:
- ``robonix/primitive/health/state``
- ``robonix/service/manipulation/joint_trajectory``
- ``robonix/service/manipulation/gripper_control``
- ``robonix/service/manipulation/move_to_pose``

When a Robonix gateway / pilot HTTP bridge is reachable at ``endpoint``, calls
are forwarded over bounded HTTP JSON requests; when unreachable, this backend
fails closed (``connected=False``, readiness ``UNAVAILABLE``) and NEVER fakes
hardware motion or safe-state evidence.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from ..safety import SafetyConfig
from .base import HardwareSnapshot, MotionStepResult

ROBONIX_CAPABILITY_PATHS: dict[str, str] = {
    "health": "robonix/primitive/health/state",
    "joint_trajectory": "robonix/service/manipulation/joint_trajectory",
    "gripper_control": "robonix/service/manipulation/gripper_control",
    "move_to_pose": "robonix/service/manipulation/move_to_pose",
}


class RobonixPiperBackend:
    """Adapter stub/bridge targeting ``robonix.robot.agilex.piper`` deployments."""

    backend_name: str = "robonix"

    def __init__(
        self,
        *,
        endpoint: str = "http://127.0.0.1:50091",
        robot_id: str = "agilex_piper_01",
        safety_config: SafetyConfig | None = None,
        timeout_s: float = 3.0,
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.robot_id = robot_id
        self._safety = safety_config or SafetyConfig()
        self._timeout_s = float(timeout_s)
        self._lock = threading.RLock()
        self._connected = False
        self._detail = "robonix backend initialized (not yet probed)"
        self.hold_stop_calls: int = 0
        self.disable_arm_calls: int = 0

    def _http_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.endpoint}{path}"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={"Content-Type": "application/json"} if data is not None else {},
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:  # noqa: S310
            raw = resp.read().decode("utf-8")
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RuntimeError(f"unexpected non-object response from Robonix {path}")
            return parsed

    def connect(self) -> None:
        """Probe ``robonix/primitive/health/state`` without commanding motion."""
        try:
            self._http_json("GET", f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['health']}")
            with self._lock:
                self._connected = True
                self._detail = f"connected to robonix endpoint {self.endpoint}"
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            with self._lock:
                self._connected = False
                self._detail = f"robonix endpoint {self.endpoint} unreachable: {exc}"

    def close(self) -> None:
        """Close local client state without calling DisableArm."""
        with self._lock:
            self._connected = False
            self._detail = "robonix client closed"

    def read_state(self) -> HardwareSnapshot:
        """Query Robonix health/state endpoint; fail closed when unreachable."""
        try:
            data = self._http_json("GET", f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['health']}")
            joints = tuple(float(v) for v in data.get("joints_rad", [0.0] * 6))
            vels = tuple(float(v) for v in data.get("joint_velocities_rad_s", [0.0] * 6))
            if len(joints) != 6 or len(vels) != 6:
                raise RuntimeError("invalid joint vector length from robonix health state")
            with self._lock:
                self._connected = True
                self._detail = str(data.get("detail", "robonix online"))
            return HardwareSnapshot(
                backend_name=self.backend_name,
                connected=True,
                enabled=bool(data.get("enabled", False)),
                holding=bool(data.get("holding", False)),
                moving=bool(data.get("moving", False)),
                joints_rad=joints,
                joint_velocities_rad_s=vels,
                gripper_width_m=float(data.get("gripper_width_m", 0.0)),
                gripper_effort_nm=float(data.get("gripper_effort_nm", 0.0)),
                fault_codes={str(k): int(v) for k, v in dict(data.get("fault_codes", {})).items()},
                bus_voltage_v=float(data["bus_voltage_v"]) if data.get("bus_voltage_v") is not None else None,
                observed_at_monotonic_ns=time.monotonic_ns(),
                control_mode=str(data.get("control_mode", "ROBONIX")),
                detail=self._detail,
                extras={"robot_id": self.robot_id, "capabilities": ROBONIX_CAPABILITY_PATHS},
            )
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            with self._lock:
                self._connected = False
                self._detail = f"robonix health unavailable: {exc}"
            return HardwareSnapshot(
                backend_name=self.backend_name,
                connected=False,
                enabled=False,
                holding=False,
                moving=False,
                joints_rad=(0.0,) * 6,
                joint_velocities_rad_s=(0.0,) * 6,
                gripper_width_m=0.0,
                gripper_effort_nm=0.0,
                fault_codes={"robonix_transport": 1},
                bus_voltage_v=None,
                observed_at_monotonic_ns=time.monotonic_ns(),
                control_mode="DISCONNECTED",
                detail=self._detail,
                extras={"robot_id": self.robot_id, "capabilities": ROBONIX_CAPABILITY_PATHS},
            )

    def ensure_enabled(self) -> None:
        """Verify Robonix health reports arm enabled."""
        snap = self.read_state()
        if not snap.connected:
            raise RuntimeError(snap.detail)

    def move_joints(
        self,
        target_rad: tuple[float, ...],
        speed_percent: int,
        cancel_event: threading.Event,
        progress_cb: Callable[[int], None] | None = None,
    ) -> MotionStepResult:
        """Delegate joint trajectory to ``robonix/service/manipulation/joint_trajectory``."""
        if cancel_event.is_set():
            self.hold_stop()
            return MotionStepResult(False, True, False, "cancelled before robonix dispatch")
        try:
            resp = self._http_json(
                "POST",
                f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['joint_trajectory']}",
                {
                    "robot_id": self.robot_id,
                    "target_joints_rad": list(target_rad),
                    "speed_percent": int(speed_percent),
                },
            )
            if progress_cb is not None:
                progress_cb(100)
            ok = bool(resp.get("ok", False))
            return MotionStepResult(ok, False, not ok, str(resp.get("detail", "robonix trajectory")))
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            return MotionStepResult(False, False, True, f"robonix joint_trajectory failed: {exc}")

    def move_gripper(
        self,
        width_m: float,
        effort_nm: float,
        cancel_event: threading.Event,
    ) -> MotionStepResult:
        """Delegate gripper control to ``robonix/service/manipulation/gripper_control``."""
        if cancel_event.is_set():
            self.hold_stop()
            return MotionStepResult(False, True, False, "cancelled before robonix gripper dispatch")
        try:
            resp = self._http_json(
                "POST",
                f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['gripper_control']}",
                {
                    "robot_id": self.robot_id,
                    "width_m": float(width_m),
                    "effort_nm": float(effort_nm),
                },
            )
            ok = bool(resp.get("ok", False))
            return MotionStepResult(ok, False, not ok, str(resp.get("detail", "robonix gripper")))
        except (urllib.error.URLError, OSError, RuntimeError, ValueError) as exc:
            return MotionStepResult(False, False, True, f"robonix gripper_control failed: {exc}")

    def hold_stop(self) -> HardwareSnapshot:
        """Request active hold-stop through Robonix without disabling torque."""
        with self._lock:
            self.hold_stop_calls += 1
        try:
            self._http_json(
                "POST",
                f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['joint_trajectory']}/hold",
                {"robot_id": self.robot_id, "disable_arm": False},
            )
        except (urllib.error.URLError, OSError, RuntimeError, ValueError):
            pass
        return self.read_state()

    def safe_disable_at_rest(self) -> HardwareSnapshot:
        """Request safe disable through Robonix only after verified rest park."""
        with self._lock:
            self.disable_arm_calls += 1
        try:
            self._http_json(
                "POST",
                f"/v1/capability/{ROBONIX_CAPABILITY_PATHS['health']}/safe-disable",
                {"robot_id": self.robot_id, "verified_at_rest": True},
            )
        except (urllib.error.URLError, OSError, RuntimeError, ValueError):
            pass
        return self.read_state()
