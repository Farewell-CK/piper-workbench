"""Fail-closed physical safety guard for AgileX PiPER manipulation commands.

Enforces all hardware red lines before any joint/gripper command can reach a
backend:
1. Shrunk joint soft limits derived from ``piper_with_gripper.urdf``.
2. Configurable physical gripper opening limit (default 0.070 m for standard
   AgileX parallel gripper, never exceeding URDF 0.100 m).
3. Tabletop ``z_min`` electronic geofence evaluated across elbow, wrist,
   flange, gripper base, and finger tip using exact URDF forward kinematics,
   including sampled intermediate waypoints along joint-space trajectories.
4. First-day speed ceiling (default ``<= 20%``, hard-clamped against a bounded
   configured ceiling).
5. Explicit safe-disable gate: ``DisableArm`` is forbidden during cancel or
   SafetyStop and is only permitted after the arm is verified settled at the
   configured ``rest`` pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .kinematics import JOINT_NAMES, LinkPositions, PiperKinematics


class SafetyViolationError(ValueError):
    """Raised when a commanded motion or state transition violates safety bounds."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


@dataclass(frozen=True)
class DropZoneConfig:
    """Optional off-desk 3-D handover zone where wrist/gripper may descend below tabletop z_min.

    While allowing controlled downward entry into an off-desk robot-dog cargo basket,
    this policy strictly preserves tabletop safety:
      - ``elbow(link3)`` is always kept >= ``elbow_z_min_m`` above ``base_link``.
      - All link points and forearm/gripper mid-segment samples are forbidden from
        entering the solid 3-D desk/cabinet exclusion box.
      - Any (x, y) outside ``[x_min_m, x_max_m] x [y_min_m, y_max_m]`` remains gated
        by the primary tabletop ``SafetyConfig.z_min_m``.
    """

    x_min_m: float = -0.30
    x_max_m: float = 0.36
    y_min_m: float = 0.35
    y_max_m: float = 0.66
    z_min_m: float = -0.22
    elbow_z_min_m: float = 0.040
    # Safety-inflated 3-D exclusion box for the white desk + under-desk cabinet.
    desk_box_x_min_m: float = -0.09
    desk_box_x_max_m: float = 0.75
    desk_box_y_min_m: float = -0.98
    desk_box_y_max_m: float = 0.315
    desk_box_z_max_m: float = 0.015

    def __post_init__(self) -> None:
        vals = (
            self.x_min_m,
            self.x_max_m,
            self.y_min_m,
            self.y_max_m,
            self.z_min_m,
            self.elbow_z_min_m,
            self.desk_box_x_min_m,
            self.desk_box_x_max_m,
            self.desk_box_y_min_m,
            self.desk_box_y_max_m,
            self.desk_box_z_max_m,
        )
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("drop_zone bounds must all be finite")
        if self.x_min_m >= self.x_max_m or self.y_min_m >= self.y_max_m:
            raise ValueError("drop_zone requires x_min_m < x_max_m and y_min_m < y_max_m")
        if self.z_min_m < -0.45:
            raise ValueError("drop_zone z_min_m cannot be below -0.45 m")

    def contains_xy(self, x: float, y: float) -> bool:
        return self.x_min_m <= x <= self.x_max_m and self.y_min_m <= y <= self.y_max_m

    def hits_desk_box(self, x: float, y: float, z: float) -> bool:
        return (
            self.desk_box_x_min_m <= x <= self.desk_box_x_max_m
            and self.desk_box_y_min_m <= y <= self.desk_box_y_max_m
            and z <= self.desk_box_z_max_m
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "x_m": [self.x_min_m, self.x_max_m],
            "y_m": [self.y_min_m, self.y_max_m],
            "z_min_m": self.z_min_m,
            "elbow_z_min_m": self.elbow_z_min_m,
            "desk_exclusion_box_m": {
                "x": [self.desk_box_x_min_m, self.desk_box_x_max_m],
                "y": [self.desk_box_y_min_m, self.desk_box_y_max_m],
                "z_max": self.desk_box_z_max_m,
            },
        }


@dataclass(frozen=True)
class SafetyConfig:
    """Explicitly bounded physical safety policy for AgileX PiPER."""

    # Inward margin shrunk from URDF joint limits (rad).
    soft_limit_margin_rad: float = 0.05
    # Configurable per-joint overrides: tuple of 6 (lower, upper) pairs if provided.
    custom_soft_limits: tuple[tuple[float, float], ...] | None = None
    # Physical gripper width bounds (metres). Standard PiPER gripper is 0..0.07 m.
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.070
    # Gripper force bounds (Newtons / SDK scaled effort percent/mN).
    gripper_effort_min_nm: float = 0.2
    gripper_effort_max_nm: float = 1.5
    # Tabletop electronic geofence: minimum Z (metres in base_link frame).
    z_min_m: float = 0.040
    # Optional off-desk 3-D drop zone (e.g. robot-dog cargo basket beside desk edge).
    drop_zone: DropZoneConfig | None = None
    # Maximum radial reach envelope (metres from base Z axis) to catch wild targets.
    max_reach_xy_m: float = 0.65
    # Default and maximum allowed motion speed percentage (1..100).
    # First-day bring-up strictly defaults to <= 20%.
    default_speed_percent: int = 15
    max_speed_percent: int = 20
    # Absolute safety ceiling to prevent misconfiguration above safe bring-up range
    # unless explicitly raised in config.
    hard_speed_ceiling_percent: int = 50
    # Number of linear interpolation samples checked for z_min along a move segment.
    trajectory_check_samples: int = 12
    # Velocity convergence threshold (rad/s) and dwell (s) for SafeState confirmation.
    stop_velocity_eps_rad_s: float = 0.02
    stop_settle_duration_s: float = 0.15
    # Tolerance (rad) required for each joint to be considered at `rest` before DisableArm.
    rest_pose_tolerance_rad: float = 0.08
    # Extra optional metadata tags (non-authoritative).
    profile_name: str = "day1-safe-bringup"
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not math.isfinite(self.soft_limit_margin_rad) or self.soft_limit_margin_rad < 0.0:
            raise ValueError("soft_limit_margin_rad must be finite and >= 0")
        if not (0.0 <= self.gripper_min_m < self.gripper_max_m <= 0.10):
            raise ValueError("gripper bounds must satisfy 0.0 <= min < max <= 0.10 m")
        if not (0.0 < self.gripper_effort_min_nm <= self.gripper_effort_max_nm <= 5.0):
            raise ValueError("gripper effort bounds must satisfy 0 < min <= max <= 5.0 Nm")
        if not math.isfinite(self.z_min_m):
            raise ValueError("z_min_m must be finite")
        if not (0.1 < self.max_reach_xy_m <= 0.85):
            raise ValueError("max_reach_xy_m must be within (0.1, 0.85] m")
        if not (1 <= self.hard_speed_ceiling_percent <= 100):
            raise ValueError("hard_speed_ceiling_percent must be in [1, 100]")
        if not (1 <= self.max_speed_percent <= self.hard_speed_ceiling_percent):
            raise ValueError(
                f"max_speed_percent ({self.max_speed_percent}) must be in [1, {self.hard_speed_ceiling_percent}]"
            )
        if not (1 <= self.default_speed_percent <= self.max_speed_percent):
            raise ValueError(
                f"default_speed_percent ({self.default_speed_percent}) must be in [1, {self.max_speed_percent}]"
            )
        if self.trajectory_check_samples < 2:
            raise ValueError("trajectory_check_samples must be >= 2")
        if self.stop_velocity_eps_rad_s <= 0.0 or self.stop_settle_duration_s <= 0.0:
            raise ValueError("stop settle parameters must be positive")
        if self.rest_pose_tolerance_rad <= 0.0:
            raise ValueError("rest_pose_tolerance_rad must be positive")


class SafetyGuard:
    """Fail-closed validator for all PiPER joint, gripper, speed, and disable requests."""

    def __init__(
        self,
        kinematics: PiperKinematics | None = None,
        config: SafetyConfig | None = None,
    ) -> None:
        self.kinematics = kinematics or PiperKinematics()
        self.config = config or SafetyConfig()
        self.soft_limits: tuple[tuple[float, float], ...] = self._compute_soft_limits()

    def _compute_soft_limits(self) -> tuple[tuple[float, float], ...]:
        urdf_limits = self.kinematics.urdf_joint_limits
        if self.config.custom_soft_limits is not None:
            if len(self.config.custom_soft_limits) != 6:
                raise ValueError("custom_soft_limits must contain 6 (lower, upper) pairs")
            validated: list[tuple[float, float]] = []
            for idx, (lo, hi) in enumerate(self.config.custom_soft_limits):
                ulo, uhi = urdf_limits[idx]
                if not (ulo <= lo < hi <= uhi):
                    raise ValueError(
                        f"custom soft limit for {JOINT_NAMES[idx]} [{lo}, {hi}] "
                        f"exceeds URDF hard limit [{ulo}, {uhi}]"
                    )
                validated.append((float(lo), float(hi)))
            return tuple(validated)

        margin = self.config.soft_limit_margin_rad
        computed: list[tuple[float, float]] = []
        for idx, (ulo, uhi) in enumerate(urdf_limits):
            lo = ulo + margin
            hi = uhi - margin
            if lo >= hi:
                raise ValueError(
                    f"soft_limit_margin_rad={margin} collapses joint {JOINT_NAMES[idx]} range [{ulo}, {uhi}]"
                )
            computed.append((lo, hi))
        return tuple(computed)

    def validate_speed(self, speed_percent: int | float | None) -> int:
        """Validate requested speed percentage; reject values exceeding configured cap."""
        if speed_percent is None:
            return self.config.default_speed_percent
        if isinstance(speed_percent, bool) or not isinstance(speed_percent, (int, float)):
            raise SafetyViolationError(
                "INVALID_SPEED", f"speed_percent must be numeric, got {speed_percent!r}"
            )
        if not math.isfinite(float(speed_percent)):
            raise SafetyViolationError("INVALID_SPEED", "speed_percent must be finite")
        speed_int = int(round(float(speed_percent)))
        if speed_int < 1:
            raise SafetyViolationError(
                "SPEED_TOO_LOW", f"speed_percent={speed_int} must be >= 1"
            )
        if speed_int > self.config.max_speed_percent:
            raise SafetyViolationError(
                "SPEED_LIMIT_EXCEEDED",
                f"requested speed_percent={speed_int}% exceeds safety cap "
                f"{self.config.max_speed_percent}% (profile={self.config.profile_name})",
            )
        return speed_int

    def validate_joints(self, joints_rad: Sequence[float]) -> tuple[tuple[float, ...], LinkPositions]:
        """Validate 6 joint angles against shrunk URDF soft limits and FK z_min geofence."""
        if not isinstance(joints_rad, (list, tuple)) or len(joints_rad) != 6:
            raise SafetyViolationError(
                "INVALID_JOINT_VECTOR",
                f"joint target must be a 6-element sequence, got {joints_rad!r}",
            )
        cleaned: list[float] = []
        for idx, raw in enumerate(joints_rad):
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise SafetyViolationError(
                    "NON_FINITE_JOINT",
                    f"{JOINT_NAMES[idx]} angle is invalid or non-finite: {raw!r}",
                )
            val = float(raw)
            lo, hi = self.soft_limits[idx]
            if val < lo or val > hi:
                raise SafetyViolationError(
                    "JOINT_SOFT_LIMIT_EXCEEDED",
                    f"{JOINT_NAMES[idx]}={val:.4f} rad is outside shrunk soft limit "
                    f"[{lo:.4f}, {hi:.4f}] rad",
                )
            cleaned.append(val)

        positions = self.kinematics.forward_kinematics(cleaned)
        self._check_geofence(positions, context="target pose")
        return tuple(cleaned), positions

    def validate_trajectory_segment(
        self,
        start_joints_rad: Sequence[float],
        target_joints_rad: Sequence[float],
    ) -> tuple[tuple[float, ...], LinkPositions]:
        """Validate target joints AND interpolated mid-motion waypoints against z_min."""
        validated_target, target_fk = self.validate_joints(target_joints_rad)
        if len(start_joints_rad) != 6 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
            for v in start_joints_rad
        ):
            raise SafetyViolationError(
                "INVALID_START_STATE",
                "current arm joint state is unavailable or non-finite; refusing motion",
            )
        start = tuple(float(v) for v in start_joints_rad)
        samples = self.config.trajectory_check_samples
        for step in range(1, samples):
            alpha = step / samples
            interp = tuple(
                start[i] + alpha * (validated_target[i] - start[i]) for i in range(6)
            )
            mid_fk = self.kinematics.forward_kinematics(interp)
            self._check_geofence(mid_fk, context=f"interpolated waypoint {step}/{samples}")
        return validated_target, target_fk

    def effective_z_min(self, x: float, y: float) -> float:
        """Return active Z floor (metres) at ``(x, y)`` under tabletop or off-desk drop-zone rules."""
        dz = self.config.drop_zone
        if dz is not None and dz.contains_xy(x, y):
            return min(self.config.z_min_m, dz.z_min_m)
        return self.config.z_min_m

    def compute_drop_zone_correction(
        self,
        x: float,
        y: float,
        z: float,
        *,
        safe_radius_m: float = 0.60,
        ideal_xy: tuple[float, float] = (0.05, 0.48),
    ) -> dict[str, object]:
        """Compute structured repositioning hints when an off-desk target (e.g. dog basket) is out of reach.

        Returns a JSON-serializable dict describing whether ``(x, y, z)`` falls inside the
        verified off-desk reach envelope, plus suggested base-frame deltas ``(dx_m, dy_m)``
        and human-readable instructions for moving a mobile carrier closer.
        """
        r = math.hypot(x, y)
        dz = self.config.drop_zone
        max_r = min(float(safe_radius_m), self.config.max_reach_xy_m)
        reasons: list[str] = []
        if r > max_r:
            reasons.append(f"radial distance {r:.3f}m exceeds verified drop reach {max_r:.2f}m")
        if dz is not None:
            if not dz.contains_xy(x, y):
                reasons.append(
                    f"xy=({x:+.3f},{y:+.3f})m outside drop_zone x=[{dz.x_min_m:+.2f},{dz.x_max_m:+.2f}] "
                    f"y=[{dz.y_min_m:+.2f},{dz.y_max_m:+.2f}]"
                )
            if z < dz.z_min_m:
                reasons.append(f"z={z:+.3f}m below drop_zone z_min={dz.z_min_m:+.2f}m")
        elif z < self.config.z_min_m:
            reasons.append(f"z={z:+.3f}m below tabletop z_min={self.config.z_min_m:+.2f}m (drop_zone disabled)")

        if not reasons:
            return {
                "in_drop_zone": True,
                "radial_m": round(r, 4),
                "max_safe_radial_m": round(max_r, 4),
                "dx_m": 0.0,
                "dy_m": 0.0,
                "hint": "target is inside verified off-desk drop reach",
            }

        # Compute minimal move toward the verified ideal drop sweet spot (ideal_xy)
        target_x = ideal_xy[0]
        target_y = ideal_xy[1]
        if dz is not None:
            target_x = max(dz.x_min_m + 0.05, min(dz.x_max_m - 0.06, x))
            target_y = max(dz.y_min_m + 0.08, min(dz.y_max_m - 0.10, y))
            if math.hypot(target_x, target_y) > max_r - 0.02:
                scale = (max_r - 0.04) / max(1e-6, math.hypot(target_x, target_y))
                target_x *= scale
                target_y = max(dz.y_min_m + 0.08, target_y * scale)
                if math.hypot(target_x, target_y) > max_r - 0.02:
                    target_x, target_y = ideal_xy
        dx = target_x - x
        dy = target_y - y

        actions: list[str] = []
        if abs(dx) >= 0.02:
            direction = "forward along desk (-x, toward arm base)" if dx < 0 else "backward along desk (+x)"
            actions.append(f"move {abs(dx):.2f}m {direction}")
        if abs(dy) >= 0.02:
            direction = "closer to desk right edge (-y)" if dy < 0 else "away from desk edge (+y)"
            actions.append(f"move {abs(dy):.2f}m {direction}")
        hint = "; ".join(reasons) + (f" -> suggested carrier adjustment: {', '.join(actions)}" if actions else "")
        return {
            "in_drop_zone": False,
            "radial_m": round(r, 4),
            "max_safe_radial_m": round(max_r, 4),
            "suggested_xy_m": [round(target_x, 3), round(target_y, 3)],
            "dx_m": round(dx, 3),
            "dy_m": round(dy, 3),
            "hint": hint,
        }

    def _check_geofence(self, positions: LinkPositions, *, context: str) -> None:
        checks = (
            ("elbow(link3)", positions.elbow_xyz),
            ("wrist(link4)", positions.wrist_xyz),
            ("flange", positions.flange_xyz),
            ("gripper_base", positions.gripper_base_xyz),
            ("gripper_tip", positions.gripper_tip_xyz),
        )
        dz = self.config.drop_zone
        if dz is None:
            for link_name, (x, y, z) in checks:
                if z < self.config.z_min_m:
                    raise SafetyViolationError(
                        "TABLE_Z_MIN_VIOLATION",
                        f"{context}: {link_name} z={z:.4f} m breaches tabletop geofence "
                        f"z_min={self.config.z_min_m:.4f} m",
                    )
                radial = math.hypot(x, y)
                if radial > self.config.max_reach_xy_m:
                    raise SafetyViolationError(
                        "RADIAL_ENVELOPE_VIOLATION",
                        f"{context}: {link_name} radial distance {radial:.4f} m exceeds "
                        f"max_reach_xy={self.config.max_reach_xy_m:.4f} m",
                    )
            return

        # Zoned 3-D geofence active:
        # 1) Keep elbow strictly above tabletop clearance.
        elbow_floor = max(self.config.z_min_m, dz.elbow_z_min_m)
        if positions.elbow_xyz[2] < elbow_floor:
            raise SafetyViolationError(
                "TABLE_Z_MIN_VIOLATION",
                f"{context}: elbow(link3) z={positions.elbow_xyz[2]:.4f} m breaches "
                f"elbow clearance floor {elbow_floor:.4f} m",
            )

        # 2) Validate radial envelope & zoned Z floor + 3-D desk collision on primary links.
        for link_name, (x, y, z) in checks:
            radial = math.hypot(x, y)
            if radial > self.config.max_reach_xy_m:
                raise SafetyViolationError(
                    "RADIAL_ENVELOPE_VIOLATION",
                    f"{context}: {link_name} radial distance {radial:.4f} m exceeds "
                    f"max_reach_xy={self.config.max_reach_xy_m:.4f} m",
                )
            if dz.hits_desk_box(x, y, z):
                raise SafetyViolationError(
                    "DESK_COLLISION_VIOLATION",
                    f"{context}: {link_name} ({x:.3f}, {y:.3f}, {z:.3f}) m intersects 3-D desk/cabinet exclusion box",
                )
            z_floor = self.effective_z_min(x, y)
            if z < z_floor:
                raise SafetyViolationError(
                    "TABLE_Z_MIN_VIOLATION",
                    f"{context}: {link_name} ({x:.3f}, {y:.3f}, z={z:.4f} m) breaches "
                    f"z_min={z_floor:.4f} m",
                )

        # 3) Sample forearm (elbow->wrist) and gripper (wrist->tip) segments against desk box.
        for seg_name, a, b in (
            ("forearm_segment", positions.elbow_xyz, positions.wrist_xyz),
            ("gripper_segment", positions.wrist_xyz, positions.gripper_tip_xyz),
        ):
            for frac in (0.25, 0.50, 0.75):
                sx = a[0] + frac * (b[0] - a[0])
                sy = a[1] + frac * (b[1] - a[1])
                sz = a[2] + frac * (b[2] - a[2])
                if dz.hits_desk_box(sx, sy, sz):
                    raise SafetyViolationError(
                        "DESK_COLLISION_VIOLATION",
                        f"{context}: {seg_name}@{int(frac * 100)}% ({sx:.3f}, {sy:.3f}, {sz:.3f}) m "
                        f"intersects 3-D desk/cabinet exclusion box",
                    )
                z_floor = self.effective_z_min(sx, sy)
                if sz < z_floor:
                    raise SafetyViolationError(
                        "TABLE_Z_MIN_VIOLATION",
                        f"{context}: {seg_name}@{int(frac * 100)}% ({sx:.3f}, {sy:.3f}, z={sz:.4f} m) "
                        f"breaches z_min={z_floor:.4f} m",
                    )

    def validate_gripper(
        self,
        width_m: float,
        effort_nm: float | None = None,
    ) -> tuple[float, float]:
        """Validate gripper target width (metres) and effort (N·m) fail-closed."""
        if isinstance(width_m, bool) or not isinstance(width_m, (int, float)) or not math.isfinite(float(width_m)):
            raise SafetyViolationError(
                "INVALID_GRIPPER_WIDTH", f"gripper width is non-finite: {width_m!r}"
            )
        w = float(width_m)
        urdf_lo, urdf_hi = self.kinematics.urdf_gripper_limit
        effective_lo = max(urdf_lo, self.config.gripper_min_m)
        effective_hi = min(urdf_hi, self.config.gripper_max_m)
        if w < effective_lo or w > effective_hi:
            raise SafetyViolationError(
                "GRIPPER_LIMIT_EXCEEDED",
                f"gripper width={w:.4f} m is outside physical limit "
                f"[{effective_lo:.4f}, {effective_hi:.4f}] m",
            )
        if effort_nm is None:
            e = min(0.8, self.config.gripper_effort_max_nm)
        else:
            if isinstance(effort_nm, bool) or not isinstance(effort_nm, (int, float)) or not math.isfinite(float(effort_nm)):
                raise SafetyViolationError(
                    "INVALID_GRIPPER_EFFORT", f"gripper effort is non-finite: {effort_nm!r}"
                )
            e = float(effort_nm)
            if e < self.config.gripper_effort_min_nm or e > self.config.gripper_effort_max_nm:
                raise SafetyViolationError(
                    "GRIPPER_EFFORT_EXCEEDED",
                    f"gripper effort={e:.3f} Nm is outside allowed range "
                    f"[{self.config.gripper_effort_min_nm:.3f}, {self.config.gripper_effort_max_nm:.3f}] Nm",
                )
        return w, e

    def verify_safe_to_disable(
        self,
        current_joints_rad: Sequence[float],
        current_velocities_rad_s: Sequence[float],
        rest_pose_rad: Sequence[float],
        *,
        explicit_request: bool,
    ) -> None:
        """Gate DisableArm: strictly forbidden unless explicitly requested AND settled at rest."""
        if not explicit_request:
            raise SafetyViolationError(
                "DISABLE_FORBIDDEN",
                "DisableArm is strictly forbidden outside the explicit safe-park workflow",
            )
        if len(current_joints_rad) != 6 or len(rest_pose_rad) != 6:
            raise SafetyViolationError(
                "INVALID_DISABLE_STATE",
                "cannot verify rest posture for DisableArm without valid 6-joint state",
            )
        max_vel = max((abs(float(v)) for v in current_velocities_rad_s), default=float("inf"))
        if not math.isfinite(max_vel) or max_vel > self.config.stop_velocity_eps_rad_s:
            raise SafetyViolationError(
                "ARM_NOT_SETTLED",
                f"refusing DisableArm while joints are moving (max |dq/dt|={max_vel:.4f} rad/s)",
            )
        diffs = [abs(float(a) - float(b)) for a, b in zip(current_joints_rad, rest_pose_rad)]
        max_diff = max(diffs)
        if max_diff > self.config.rest_pose_tolerance_rad:
            raise SafetyViolationError(
                "ARM_NOT_AT_REST_POSE",
                f"refusing DisableArm: arm is {max_diff:.4f} rad away from rest pose "
                f"(tolerance={self.config.rest_pose_tolerance_rad:.4f} rad); park at rest first",
            )

    def describe(self) -> dict[str, object]:
        """Return a JSON-serializable summary of active safety bounds."""
        return {
            "profile": self.config.profile_name,
            "max_speed_percent": self.config.max_speed_percent,
            "default_speed_percent": self.config.default_speed_percent,
            "z_min_m": self.config.z_min_m,
            "drop_zone": self.config.drop_zone.as_dict() if self.config.drop_zone is not None else None,
            "max_reach_xy_m": self.config.max_reach_xy_m,
            "gripper_bounds_m": [self.config.gripper_min_m, self.config.gripper_max_m],
            "joint_soft_limits_rad": {
                name: [round(lo, 6), round(hi, 6)]
                for name, (lo, hi) in zip(JOINT_NAMES, self.soft_limits)
            },
            "cancel_policy": "HOLD_POSITION_NEVER_DISABLE",
        }
