"""Backend protocol and immutable hardware snapshot types for PiPER."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time read-only snapshot of PiPER arm telemetry and safety posture."""

    backend_name: str
    connected: bool
    enabled: bool
    holding: bool
    moving: bool
    joints_rad: tuple[float, ...]
    joint_velocities_rad_s: tuple[float, ...]
    gripper_width_m: float
    gripper_effort_nm: float
    fault_codes: dict[str, int]
    bus_voltage_v: float | None
    observed_at_monotonic_ns: int
    control_mode: str = "IDLE"
    detail: str = ""
    extras: dict[str, object] = field(default_factory=dict)

    @property
    def has_fault(self) -> bool:
        """Return True if any reported motor/controller fault code is non-zero."""
        return any(code != 0 for code in self.fault_codes.values())

    @property
    def max_joint_speed_rad_s(self) -> float:
        """Return peak instantaneous joint angular speed (rad/s)."""
        return max((abs(v) for v in self.joint_velocities_rad_s), default=0.0)


@dataclass(frozen=True)
class MotionStepResult:
    """Outcome of a single bounded joint or gripper motion primitive."""

    reached: bool
    cancelled: bool
    faulted: bool
    detail: str = ""


class ArmBackend(Protocol):
    """Uniform hardware/simulation interface consumed by :class:`PiperAdapter`."""

    backend_name: str

    def connect(self) -> None:
        """Establish communication with the backend (without moving the arm)."""

    def close(self) -> None:
        """Release communication resources WITHOUT calling DisableArm."""

    def read_state(self) -> HardwareSnapshot:
        """Read current joints, velocities, gripper, faults, voltage, and hold state."""

    def ensure_enabled(self) -> None:
        """Ensure joint servos and gripper are enabled for position-velocity control."""

    def move_joints(
        self,
        target_rad: tuple[float, ...],
        speed_percent: int,
        cancel_event: threading.Event,
        progress_cb: Callable[[int], None] | None = None,
    ) -> MotionStepResult:
        """Execute a bounded joint-space move, aborting into active HOLD if cancelled."""

    def move_gripper(
        self,
        width_m: float,
        effort_nm: float,
        cancel_event: threading.Event,
    ) -> MotionStepResult:
        """Move parallel gripper to target opening width (m) and effort (Nm)."""

    def hold_stop(self) -> HardwareSnapshot:
        """Immediately latch current joint posture (HOLD) and settle velocity to zero.

        SAFETY RED LINE: Must NEVER call ``DisableArm`` or release holding torque.
        """

    def safe_disable_at_rest(self) -> HardwareSnapshot:
        """Disable arm servos ONLY after caller verified safe rest posture."""
