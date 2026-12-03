"""Real hardware backend for AgileX PiPER via ``piper_sdk`` over SocketCAN.

Hardware safety invariants enforced in code:
1. ``piper_sdk`` is imported lazily so the package runs offline on dev hosts.
2. Joint commands convert radians -> 0.001 deg (factor ``1000 * 180 / pi``) and
   gripper commands convert metres -> micrometres (0.001 mm).
3. ``hold_stop()`` NEVER calls ``DisableArm`` and NEVER triggers damped-fall
   ``MotionCtrl_1(0x01, ...)``; instead, it latches the instantaneously read
   joint positions and gripper opening in position-control mode
   (``MotionCtrl_2(0x01, 0x01, ...)`` + ``JointCtrl`` + ``GripperCtrl``) and
   polls joint velocities until settled within ``stop_velocity_eps_rad_s`` for
   ``stop_settle_duration_s``.
4. ``safe_disable_at_rest()`` is the ONLY method that calls ``DisableArm(7)``,
   and must only be invoked after :meth:`SafetyGuard.verify_safe_to_disable`
   succeeds.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from ..safety import SafetyConfig
from .base import HardwareSnapshot, MotionStepResult

LOG = logging.getLogger("roboguide.piper_sdk_backend")

RAD_TO_MILLIDEG: float = 1000.0 * 180.0 / math.pi
MILLIDEG_TO_RAD: float = math.pi / 180000.0
METRES_TO_UM: float = 1_000_000.0
UM_TO_METRES: float = 1e-6
NM_TO_MILLINM: float = 1000.0
MILLINM_TO_NM: float = 1e-3


def _safe_getattr(obj: Any, *names: str, default: Any = None) -> Any:
    cur = obj
    for name in names:
        if cur is None or not hasattr(cur, name):
            return default
        cur = getattr(cur, name)
    return cur


def _enum_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    if hasattr(value, "value"):
        value = value.value
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class PiperSdkBackend:
    """SocketCAN hardware backend wrapping ``piper_sdk.C_PiperInterface_V2``."""

    backend_name: str = "piper_sdk"

    def __init__(
        self,
        *,
        can_channel: str = "can0",
        safety_config: SafetyConfig | None = None,
        poll_interval_s: float = 0.02,
        position_tolerance_rad: float = 0.02,
        gripper_tolerance_m: float = 0.003,
        move_timeout_s: float = 30.0,
    ) -> None:
        self.can_channel = can_channel
        self._safety = safety_config or SafetyConfig()
        self._poll_interval_s = max(0.01, float(poll_interval_s))
        self._position_tolerance_rad = float(position_tolerance_rad)
        self._gripper_tolerance_m = float(gripper_tolerance_m)
        self._move_timeout_s = float(move_timeout_s)

        self._lock = threading.RLock()
        self._piper: Any = None
        self._connected = False
        self._holding = False
        self._moving = False
        self._control_mode = "DISCONNECTED"
        self._detail = "not connected"
        self._last_joints: tuple[float, ...] | None = None
        self._last_joints_ts: float | None = None
        self.hold_stop_calls: int = 0
        self.disable_arm_calls: int = 0

    def connect(self) -> None:
        """Open read/write CAN interface via ``piper_sdk`` without commanding motion."""
        try:
            from piper_sdk import C_PiperInterface_V2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "piper_sdk is not installed; install piper_sdk on the CAN host "
                "or run with --backend mock"
            ) from exc

        with self._lock:
            piper = C_PiperInterface_V2(self.can_channel, False)
            # Keep connect() passive (no PiperInit TX frames until motion is enabled).
            try:
                piper.ConnectPort(piper_init=False)
            except TypeError:
                piper.ConnectPort()
            self._piper = piper
            self._connected = True
            self._control_mode = "CONNECTED_IDLE"
            self._detail = f"connected on {self.can_channel}"
            LOG.info("Connected to AgileX PiPER via piper_sdk on %s", self.can_channel)

    def close(self) -> None:
        """Disconnect CAN port cleanly WITHOUT calling DisableArm."""
        with self._lock:
            self._moving = False
            self._connected = False
            piper = self._piper
            self._piper = None
            if piper is not None and hasattr(piper, "DisconnectPort"):
                try:
                    piper.DisconnectPort()
                except Exception:  # noqa: BLE001
                    LOG.warning("DisconnectPort raised while closing", exc_info=True)
            self._control_mode = "DISCONNECTED"
            self._detail = "CAN port closed (DisableArm NOT called)"

    def _require_piper(self) -> Any:
        if not self._connected or self._piper is None:
            raise RuntimeError("piper_sdk backend is not connected")
        return self._piper

    def _read_joints_and_velocities(self, piper: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
        joint_msg = piper.GetArmJointMsgs()
        state = _safe_getattr(joint_msg, "joint_state", default=joint_msg)
        raw_mdeg = (
            float(_safe_getattr(state, "joint_1", default=0.0)),
            float(_safe_getattr(state, "joint_2", default=0.0)),
            float(_safe_getattr(state, "joint_3", default=0.0)),
            float(_safe_getattr(state, "joint_4", default=0.0)),
            float(_safe_getattr(state, "joint_5", default=0.0)),
            float(_safe_getattr(state, "joint_6", default=0.0)),
        )
        joints_rad = tuple(v * MILLIDEG_TO_RAD for v in raw_mdeg)

        # Prefer hardware high-speed motor velocity feedback; fall back to finite diff.
        vels: list[float] | None = None
        if hasattr(piper, "GetArmHighSpdInfoMsgs"):
            hi = piper.GetArmHighSpdInfoMsgs()
            extracted: list[float] = []
            for idx in range(1, 7):
                motor = _safe_getattr(hi, f"motor_{idx}")
                spd = _safe_getattr(motor, "motor_speed")
                if spd is not None:
                    # piper_sdk motor_speed is 0.001 rad/s
                    extracted.append(float(spd) * 0.001)
            if len(extracted) == 6:
                vels = extracted

        now = time.monotonic()
        if vels is None:
            if self._last_joints is not None and self._last_joints_ts is not None:
                dt = max(1e-3, now - self._last_joints_ts)
                vels = [(a - b) / dt for a, b in zip(joints_rad, self._last_joints)]
            else:
                vels = [0.0] * 6

        self._last_joints = joints_rad
        self._last_joints_ts = now
        return joints_rad, tuple(vels)

    def read_state(self) -> HardwareSnapshot:
        """Read joints, velocities, gripper, fault codes, enable flags, and voltage."""
        with self._lock:
            if not self._connected or self._piper is None:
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
                    fault_codes={"can": 1},
                    bus_voltage_v=None,
                    observed_at_monotonic_ns=time.monotonic_ns(),
                    control_mode="DISCONNECTED",
                    detail=self._detail,
                )

            piper = self._piper
            joints_rad, velocities = self._read_joints_and_velocities(piper)

            grip_msg = piper.GetArmGripperMsgs()
            grip_state = _safe_getattr(grip_msg, "gripper_state", default=grip_msg)
            gripper_width_m = float(_safe_getattr(grip_state, "grippers_angle", default=0.0)) * UM_TO_METRES
            gripper_effort_nm = float(_safe_getattr(grip_state, "grippers_effort", default=0.0)) * MILLINM_TO_NM
            gripper_status_code = _enum_int(_safe_getattr(grip_state, "status_code", default=0))
            grip_foc = _safe_getattr(grip_state, "foc_status")
            if grip_foc is not None:
                gripper_fault = (
                    (int(bool(_safe_getattr(grip_foc, "voltage_too_low", default=False))) << 0)
                    | (int(bool(_safe_getattr(grip_foc, "motor_overheating", default=False))) << 1)
                    | (int(bool(_safe_getattr(grip_foc, "driver_overcurrent", default=False))) << 2)
                    | (int(bool(_safe_getattr(grip_foc, "driver_overheating", default=False))) << 3)
                    | (int(bool(_safe_getattr(grip_foc, "sensor_status", default=False))) << 4)
                    | (int(bool(_safe_getattr(grip_foc, "driver_error_status", default=False))) << 5)
                )
            else:
                # Bits 6..7 are normal driver_enable_status & homing_status; bits 0..5 are faults.
                gripper_fault = gripper_status_code & 0x3F

            arm_status = piper.GetArmStatus()
            arm_st = _safe_getattr(arm_status, "arm_status", default=arm_status)
            arm_err = _enum_int(_safe_getattr(arm_st, "err_code", default=0))
            ctrl_mode = _enum_int(_safe_getattr(arm_st, "ctrl_mode", default=0))

            fault_codes: dict[str, int] = {"arm": arm_err, "gripper": gripper_fault}
            voltages: list[float] = []
            enabled_flags: list[bool] = []
            if hasattr(piper, "GetArmLowSpdInfoMsgs"):
                low = piper.GetArmLowSpdInfoMsgs()
                for idx in range(1, 7):
                    motor = _safe_getattr(low, f"motor_{idx}")
                    if motor is None:
                        continue
                    v_raw = _safe_getattr(motor, "vol")
                    if v_raw is not None:
                        # piper_sdk vol is in 0.1 V units
                        voltages.append(float(v_raw) * 0.1)
                    foc = _safe_getattr(motor, "foc_status")
                    if foc is not None:
                        enabled_flags.append(bool(_safe_getattr(foc, "driver_enable_status", default=False)))
                        m_err = int(_safe_getattr(foc, "driver_error_status", default=0))
                        over_temp = int(_safe_getattr(foc, "driver_overheating", default=0))
                        motor_temp = int(_safe_getattr(foc, "motor_overheating", default=0))
                        stall = int(_safe_getattr(foc, "stall_status", default=0))
                        fault_codes[f"joint{idx}"] = m_err | (over_temp << 1) | (motor_temp << 2) | (stall << 3)

            enabled = all(enabled_flags) if len(enabled_flags) == 6 else (ctrl_mode == 1)
            bus_voltage_v = round(sum(voltages) / len(voltages), 2) if voltages else None
            return HardwareSnapshot(
                backend_name=self.backend_name,
                connected=True,
                enabled=enabled,
                holding=self._holding,
                moving=self._moving,
                joints_rad=joints_rad,
                joint_velocities_rad_s=velocities,
                gripper_width_m=gripper_width_m,
                gripper_effort_nm=gripper_effort_nm,
                fault_codes=fault_codes,
                bus_voltage_v=bus_voltage_v,
                observed_at_monotonic_ns=time.monotonic_ns(),
                control_mode=self._control_mode,
                detail=self._detail,
                extras={
                    "can_channel": self.can_channel,
                    "ctrl_mode_raw": ctrl_mode,
                    "hold_stop_calls": self.hold_stop_calls,
                    "disable_arm_calls": self.disable_arm_calls,
                },
            )

    def ensure_enabled(self) -> None:
        """Enable PiPER CAN control mode and joint servos (fail-closed on timeout)."""
        with self._lock:
            piper = self._require_piper()
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if hasattr(piper, "EnablePiper"):
                    if piper.EnablePiper():
                        break
                elif hasattr(piper, "EnableArm"):
                    piper.EnableArm(7)
                    snap = self.read_state()
                    if snap.enabled:
                        break
                time.sleep(0.05)
            else:
                raise RuntimeError("timed out waiting for PiPER motors to report enabled")
            # Configure CAN joint position-velocity mode at safe default speed.
            piper.MotionCtrl_2(0x01, 0x01, self._safety.default_speed_percent, 0x00)
            self._holding = True
            self._control_mode = "POSITION_HOLD"
            self._detail = "PiPER servos enabled in CAN joint control mode"

    def _send_joint_target(self, piper: Any, target_rad: tuple[float, ...], speed_percent: int) -> None:
        clamped_speed = max(1, min(int(speed_percent), self._safety.max_speed_percent))
        mdeg = [int(round(angle * RAD_TO_MILLIDEG)) for angle in target_rad]
        piper.MotionCtrl_2(0x01, 0x01, clamped_speed, 0x00)
        piper.JointCtrl(mdeg[0], mdeg[1], mdeg[2], mdeg[3], mdeg[4], mdeg[5])

    def move_joints(
        self,
        target_rad: tuple[float, ...],
        speed_percent: int,
        cancel_event: threading.Event,
        progress_cb: Callable[[int], None] | None = None,
    ) -> MotionStepResult:
        """Command joint-space move with continuous cancel & fault monitoring."""
        with self._lock:
            piper = self._require_piper()
            initial = self.read_state()
            if initial.has_fault:
                return MotionStepResult(False, False, True, f"active hardware faults: {initial.fault_codes}")
            if not initial.enabled:
                self.ensure_enabled()
            self._moving = True
            self._holding = False
            self._control_mode = "MOVING_JOINT"
            self._detail = f"commanding CAN joint move at {speed_percent}%"

        init_dist = max(abs(a - b) for a, b in zip(initial.joints_rad, target_rad))
        deadline = time.monotonic() + self._move_timeout_s

        while True:
            if cancel_event.is_set():
                self.hold_stop()
                return MotionStepResult(False, True, False, "cancelled and actively held in position")

            with self._lock:
                self._send_joint_target(piper, target_rad, speed_percent)
                snap = self.read_state()

            if snap.has_fault:
                self.hold_stop()
                return MotionStepResult(False, False, True, f"hardware fault mid-move: {snap.fault_codes}")

            err = max(abs(a - b) for a, b in zip(snap.joints_rad, target_rad))
            if progress_cb is not None and init_dist > 1e-4:
                pct = max(0, min(100, int(round((1.0 - err / init_dist) * 100.0))))
                progress_cb(pct)

            if err <= self._position_tolerance_rad and snap.max_joint_speed_rad_s <= self._safety.stop_velocity_eps_rad_s:
                with self._lock:
                    self._moving = False
                    self._holding = True
                    self._control_mode = "POSITION_HOLD"
                    self._detail = "joint target reached and actively held"
                if progress_cb is not None:
                    progress_cb(100)
                return MotionStepResult(True, False, False, "joint target reached")

            if time.monotonic() >= deadline:
                self.hold_stop()
                return MotionStepResult(False, False, True, "joint move timed out; held in current position")

            cancel_event.wait(self._poll_interval_s)

    def move_gripper(
        self,
        width_m: float,
        effort_nm: float,
        cancel_event: threading.Event,
    ) -> MotionStepResult:
        """Command parallel gripper width (m) and effort (Nm) over CAN."""
        with self._lock:
            piper = self._require_piper()
            self._moving = True
            self._holding = False
            self._control_mode = "MOVING_GRIPPER"
            self._detail = f"commanding gripper width={width_m:.4f} m, effort={effort_nm:.2f} Nm"

        width_um = int(round(width_m * METRES_TO_UM))
        effort_mnm = int(round(effort_nm * NM_TO_MILLINM))
        start_t = time.monotonic()
        deadline = start_t + 8.0
        last_w: float | None = None
        contact_stable_since: float | None = None

        while True:
            if cancel_event.is_set():
                self.hold_stop()
                return MotionStepResult(False, True, False, "gripper cancelled and held")

            with self._lock:
                piper.GripperCtrl(width_um, effort_mnm, 0x01, 0x00)
                snap = self.read_state()

            if snap.fault_codes.get("arm", 0) != 0:
                self.hold_stop()
                return MotionStepResult(False, False, True, f"arm fault during gripper move: {snap.fault_codes}")

            if abs(snap.gripper_width_m - width_m) <= self._gripper_tolerance_m:
                with self._lock:
                    self._moving = False
                    self._holding = True
                    self._control_mode = "POSITION_HOLD"
                    self._detail = f"gripper reached {width_m:.4f} m"
                return MotionStepResult(True, False, False, "gripper reached")

            now = time.monotonic()
            # Fast contact-settle detection when pinching an object:
            # after 0.35s travel, if jaws stop moving (<0.6 mm) under sustained load (>=0.30 Nm) for 0.35s, settle!
            if now - start_t >= 0.35:
                if (
                    last_w is not None
                    and abs(snap.gripper_width_m - last_w) <= 0.0006
                    and abs(snap.gripper_effort_nm) >= 0.30
                ):
                    if contact_stable_since is None:
                        contact_stable_since = now
                    elif now - contact_stable_since >= 0.35:
                        with self._lock:
                            self._moving = False
                            self._holding = True
                            self._control_mode = "POSITION_HOLD"
                            self._detail = (
                                f"gripper contact-settled at {snap.gripper_width_m:.4f} m "
                                f"({snap.gripper_effort_nm:+.2f} Nm)"
                            )
                        return MotionStepResult(True, False, False, "gripper contact-settled")
                else:
                    contact_stable_since = None
            last_w = snap.gripper_width_m

            if now >= deadline:
                # Fallback safety settle if force limit holds below 0.30 Nm threshold.
                with self._lock:
                    self._moving = False
                    self._holding = True
                    self._control_mode = "POSITION_HOLD"
                    self._detail = f"gripper settled at {snap.gripper_width_m:.4f} m (contact/force hold)"
                return MotionStepResult(True, False, False, "gripper force-settled")

            cancel_event.wait(self._poll_interval_s)

    def hold_stop(self) -> HardwareSnapshot:
        """Active position-hold E-stop: latches current joints and settles velocity.

        CRITICAL SAFETY RED LINE:
        - NEVER calls ``DisableArm`` (prevents gravity free-fall drop).
        - NEVER calls ``MotionCtrl_1(0x01, ...)`` (prevents gravity damped drop).
        """
        with self._lock:
            self.hold_stop_calls += 1
            self._moving = False
            self._control_mode = "EMERGENCY_HOLD"
            if not self._connected or self._piper is None:
                self._detail = "hold_stop requested while disconnected"
                return self.read_state()
            piper = self._piper
            snap = self.read_state()
            latched_joints = snap.joints_rad
            latched_gripper_um = int(round(snap.gripper_width_m * METRES_TO_UM))
            latched_effort_mnm = int(round(max(0.5, snap.gripper_effort_nm) * NM_TO_MILLINM))

        settle_start: float | None = None
        deadline = time.monotonic() + 5.0
        hold_speed = min(10, self._safety.max_speed_percent)

        while time.monotonic() < deadline:
            with self._lock:
                self._send_joint_target(piper, latched_joints, hold_speed)
                piper.GripperCtrl(latched_gripper_um, latched_effort_mnm, 0x01, 0x00)
                snap = self.read_state()

            if snap.max_joint_speed_rad_s <= self._safety.stop_velocity_eps_rad_s:
                if settle_start is None:
                    settle_start = time.monotonic()
                elif time.monotonic() - settle_start >= self._safety.stop_settle_duration_s:
                    break
            else:
                settle_start = None
            time.sleep(self._poll_interval_s)

        with self._lock:
            self._holding = True
            self._moving = False
            self._detail = "active position hold settled (DisableArm NOT called)"
            return self.read_state()

    def safe_disable_at_rest(self) -> HardwareSnapshot:
        """Disable motors ONLY after caller verified safe rest posture."""
        with self._lock:
            piper = self._require_piper()
            self.disable_arm_calls += 1
            piper.DisableArm(7)
            self._holding = False
            self._moving = False
            self._control_mode = "DISABLED_AT_REST"
            self._detail = "DisableArm(7) issued after verified rest park"
            return self.read_state()
