"""Deterministic physics-paced mock backend for offline testing and Mock E2E."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from ..safety import SafetyConfig
from .base import HardwareSnapshot, MotionStepResult


class MockPiperBackend:
    """Simulates a 6-DoF AgileX PiPER + parallel gripper with active HOLD on cancel.

    Key safety invariants modeled faithfully:
    - ``hold_stop()`` freezes the commanded target at the instantaneous joint
      position, maintains ``enabled=True`` and ``holding=True``, waits for
      velocity convergence, and NEVER increments ``disable_arm_calls``.
    - ``safe_disable_at_rest()`` is the sole path that sets ``enabled=False``
      and increments ``disable_arm_calls``.
    """

    backend_name: str = "mock"

    def __init__(
        self,
        *,
        initial_joints_rad: tuple[float, ...] = (0.0, 0.08, -0.08, 0.0, 0.05, 0.0),
        initial_gripper_width_m: float = 0.005,
        safety_config: SafetyConfig | None = None,
        tick_s: float = 0.02,
        full_speed_rad_s: float = 2.0,
        gripper_speed_m_s: float = 0.12,
        bus_voltage_v: float = 24.2,
    ) -> None:
        self._safety = safety_config or SafetyConfig()
        self._tick_s = max(0.005, float(tick_s))
        self._full_speed_rad_s = max(0.1, float(full_speed_rad_s))
        self._gripper_speed_m_s = max(0.01, float(gripper_speed_m_s))
        self._bus_voltage_v = float(bus_voltage_v)

        self._lock = threading.RLock()
        self._connected = False
        self._enabled = True
        self._holding = True
        self._moving = False
        self._joints = list(initial_joints_rad)
        self._velocities = [0.0] * 6
        self._gripper_width_m = float(initial_gripper_width_m)
        self._gripper_effort_nm = 0.6
        self._fault_codes: dict[str, int] = {f"joint{i}": 0 for i in range(1, 7)}
        self._fault_codes["gripper"] = 0
        self._control_mode = "HOLD"
        self._detail = "mock initialized at rest pose"

        # Auditable hardware-safety counters for unit and E2E verification.
        self.hold_stop_calls: int = 0
        self.disable_arm_calls: int = 0
        self.last_held_joints_rad: tuple[float, ...] | None = None
        self.last_commanded_speed_percent: int | None = None

    def connect(self) -> None:
        """Mark mock backend connected without inducing motion."""
        with self._lock:
            self._connected = True
            self._detail = "mock connected"

    def close(self) -> None:
        """Disconnect mock transport WITHOUT calling DisableArm."""
        with self._lock:
            self._connected = False
            self._moving = False
            self._velocities = [0.0] * 6
            self._detail = "mock closed (torque state unchanged)"

    def inject_fault(self, component: str, code: int) -> None:
        """Inject a simulated motor or gripper fault code (for testing)."""
        with self._lock:
            self._fault_codes[component] = int(code)
            if code != 0:
                self._moving = False
                self._velocities = [0.0] * 6
                self._holding = True
                self._control_mode = "FAULT_HOLD"
                self._detail = f"simulated fault {component}={code}"

    def clear_faults(self) -> None:
        """Clear all simulated fault codes."""
        with self._lock:
            for key in list(self._fault_codes):
                self._fault_codes[key] = 0
            self._control_mode = "HOLD"
            self._detail = "faults cleared"

    def read_state(self) -> HardwareSnapshot:
        """Return a thread-safe snapshot of current mock arm telemetry."""
        with self._lock:
            return HardwareSnapshot(
                backend_name=self.backend_name,
                connected=self._connected,
                enabled=self._enabled,
                holding=self._holding,
                moving=self._moving,
                joints_rad=tuple(self._joints),
                joint_velocities_rad_s=tuple(self._velocities),
                gripper_width_m=self._gripper_width_m,
                gripper_effort_nm=self._gripper_effort_nm,
                fault_codes=dict(self._fault_codes),
                bus_voltage_v=self._bus_voltage_v,
                observed_at_monotonic_ns=time.monotonic_ns(),
                control_mode=self._control_mode,
                detail=self._detail,
                extras={
                    "hold_stop_calls": self.hold_stop_calls,
                    "disable_arm_calls": self.disable_arm_calls,
                },
            )

    def ensure_enabled(self) -> None:
        """Enable simulated servos if connected and fault-free."""
        with self._lock:
            if not self._connected:
                raise RuntimeError("mock backend is not connected")
            if any(code != 0 for code in self._fault_codes.values()):
                raise RuntimeError(f"cannot enable arm with active faults: {self._fault_codes}")
            self._enabled = True
            self._holding = True
            self._control_mode = "POSITION_HOLD"
            self._detail = "servos enabled"

    def move_joints(
        self,
        target_rad: tuple[float, ...],
        speed_percent: int,
        cancel_event: threading.Event,
        progress_cb: Callable[[int], None] | None = None,
    ) -> MotionStepResult:
        """Interpolate smoothly toward ``target_rad``, immediately holding on cancel."""
        with self._lock:
            if not self._connected:
                return MotionStepResult(False, False, True, "backend disconnected")
            if any(code != 0 for code in self._fault_codes.values()):
                return MotionStepResult(False, False, True, f"active faults: {self._fault_codes}")
            if not self._enabled:
                self._enabled = True
            start = tuple(self._joints)
            self.last_commanded_speed_percent = int(speed_percent)
            self._moving = True
            self._holding = False
            self._control_mode = "MOVING_JOINT"
            self._detail = f"moving joints at {speed_percent}%"

        max_delta = max(abs(t - s) for s, t in zip(start, target_rad))
        if max_delta <= 1e-4:
            with self._lock:
                self._joints = list(target_rad)
                self._velocities = [0.0] * 6
                self._moving = False
                self._holding = True
                self._control_mode = "POSITION_HOLD"
                self._detail = "already at target"
            if progress_cb is not None:
                progress_cb(100)
            return MotionStepResult(True, False, False, "target reached")

        max_rad_s = self._full_speed_rad_s * (max(1, speed_percent) / 100.0)
        duration_s = max(self._tick_s, max_delta / max_rad_s)
        t0 = time.monotonic()

        while True:
            if cancel_event.is_set():
                self.hold_stop()
                return MotionStepResult(False, True, False, "cancelled and held in position")

            with self._lock:
                if not self._connected:
                    self._moving = False
                    self._velocities = [0.0] * 6
                    return MotionStepResult(False, False, True, "backend disconnected mid-move")
                if any(code != 0 for code in self._fault_codes.values()):
                    self._moving = False
                    self._velocities = [0.0] * 6
                    self._holding = True
                    return MotionStepResult(False, False, True, f"fault mid-move: {self._fault_codes}")

                elapsed = time.monotonic() - t0
                alpha = min(1.0, elapsed / duration_s)
                prev = list(self._joints)
                self._joints = [s + alpha * (t - s) for s, t in zip(start, target_rad)]
                if alpha < 1.0:
                    self._velocities = [(t - s) / duration_s for s, t in zip(start, target_rad)]
                else:
                    self._velocities = [0.0] * 6
                    self._moving = False
                    self._holding = True
                    self._control_mode = "POSITION_HOLD"
                    self._detail = "joint target reached and held"
                    _ = prev

            if progress_cb is not None:
                progress_cb(min(100, int(math.floor(alpha * 100.0))))

            if alpha >= 1.0:
                return MotionStepResult(True, False, False, "target reached")

            cancel_event.wait(self._tick_s)

    def move_gripper(
        self,
        width_m: float,
        effort_nm: float,
        cancel_event: threading.Event,
    ) -> MotionStepResult:
        """Smoothly actuate simulated parallel gripper to ``width_m``."""
        with self._lock:
            if not self._connected:
                return MotionStepResult(False, False, True, "backend disconnected")
            if any(code != 0 for code in self._fault_codes.values()):
                return MotionStepResult(False, False, True, f"active faults: {self._fault_codes}")
            start_w = self._gripper_width_m
            self._gripper_effort_nm = float(effort_nm)
            self._moving = True
            self._holding = False
            self._control_mode = "MOVING_GRIPPER"
            self._detail = f"moving gripper to {width_m:.4f} m"

        delta = abs(width_m - start_w)
        duration_s = max(self._tick_s, delta / self._gripper_speed_m_s)
        t0 = time.monotonic()

        while True:
            if cancel_event.is_set():
                self.hold_stop()
                return MotionStepResult(False, True, False, "gripper cancelled and held")

            with self._lock:
                if any(code != 0 for code in self._fault_codes.values()):
                    self._moving = False
                    self._holding = True
                    return MotionStepResult(False, False, True, f"fault during gripper move: {self._fault_codes}")
                elapsed = time.monotonic() - t0
                alpha = min(1.0, elapsed / duration_s)
                self._gripper_width_m = start_w + alpha * (width_m - start_w)
                if alpha >= 1.0:
                    self._moving = False
                    self._holding = True
                    self._control_mode = "POSITION_HOLD"
                    self._detail = f"gripper reached {width_m:.4f} m"
                    return MotionStepResult(True, False, False, "gripper reached")

            cancel_event.wait(self._tick_s)

    def hold_stop(self) -> HardwareSnapshot:
        """Freeze motion and actively hold current pose; NEVER calls DisableArm."""
        with self._lock:
            self.hold_stop_calls += 1
            self._moving = False
            self._velocities = [0.0] * 6
            # Torque remains enabled in active position-hold!
            self._enabled = True
            self._holding = True
            self._control_mode = "EMERGENCY_HOLD"
            self.last_held_joints_rad = tuple(self._joints)
            self._detail = "active position hold latched (DisableArm NOT called)"
        # Deterministic settle wait matching SafetyConfig.stop_settle_duration_s
        time.sleep(min(self._safety.stop_settle_duration_s, 0.25))
        return self.read_state()

    def safe_disable_at_rest(self) -> HardwareSnapshot:
        """Disable simulated arm ONLY after SafetyGuard verified rest pose."""
        with self._lock:
            self.disable_arm_calls += 1
            self._moving = False
            self._velocities = [0.0] * 6
            self._holding = False
            self._enabled = False
            self._control_mode = "DISABLED_AT_REST"
            self._detail = "safely disabled after verified rest park"
        return self.read_state()
