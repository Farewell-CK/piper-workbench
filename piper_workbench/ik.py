"""Exact 6-DoF Damped-Least-Squares (DLS) Inverse Kinematics for AgileX PiPER.

Pure-Python implementation built directly on :class:`PiperKinematics` and gated
by :class:`SafetyGuard`. Zero heavy C++ dependencies (no MoveIt 2, Pinocchio, or
SciPy required), so it runs identically on Windows, Linux x86_64, and aarch64
edge hosts (Moore Threads / Jetson) in a few milliseconds per solve.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .kinematics import LinkPositions, PiperKinematics
from .safety import SafetyGuard, SafetyViolationError

Rot3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


@dataclass(frozen=True)
class IKSolution:
    """Validated joint-space IK solution inside SafetyGuard soft limits & geofence."""

    joints_rad: tuple[float, ...]
    links: LinkPositions
    position_error_m: float
    orientation_error_rad: float
    iterations: int


@dataclass(frozen=True)
class TopDownGraspPlan:
    """Pre-validated two-stage vertical approach + grasp joint plan."""

    target_xyz: tuple[float, float, float]
    approach_xyz: tuple[float, float, float]
    yaw_rad: float
    pre_grasp: IKSolution
    grasp: IKSolution


def top_down_rotation(yaw_rad: float = 0.0, *, base_azimuth_rad: float = 0.0, radial_tilt_rad: float = 0.0) -> Rot3:
    """Build 3x3 rotation matrix with gripper +Z pointing downward (optionally tilted outward).

    Matches PiPER's natural zero-wrist-roll downward orientation ``Ry(pi) = diag(-1, 1, -1)``
    so ``joint6`` stays near 0 (comfortably inside its +-2.04 rad soft limit):
      - When ``radial_tilt_rad == 0``: gripper +Z = (0, 0, -1), ``Rz(yaw_rad) @ Ry(pi)``.
      - When ``radial_tilt_rad > 0``: tilts gripper +Z slightly outward along the arm's radial
        plane (``base_azimuth_rad``) by ``radial_tilt_rad``, which keeps ``joint5`` comfortably
        inside its physical +-1.22 rad URDF limit at high hover poses and extended radial reaches.
    """
    if abs(radial_tilt_rad) < 1e-9:
        c = math.cos(yaw_rad)
        s = math.sin(yaw_rad)
        return (
            (-c, -s, 0.0),
            (-s, c, 0.0),
            (0.0, 0.0, -1.0),
        )

    # Compose R = Rz(base_az) @ Ry(pi - radial_tilt) @ Rz(base_az - yaw_rad)
    # Check: when radial_tilt=0 -> Rz(base_az) @ Ry(pi) @ Rz(base_az - yaw) = Rz(yaw) @ Ry(pi)
    # And tip +Z = R[:,2] = [cos(az)*sin(tilt), sin(az)*sin(tilt), -cos(tilt)] (outward & down!)
    def _rz(a: float) -> list[list[float]]:
        ca, sa = math.cos(a), math.sin(a)
        return [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]

    def _ry(a: float) -> list[list[float]]:
        ca, sa = math.cos(a), math.sin(a)
        return [[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]]

    def _mm3(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    r = _mm3(_mm3(_rz(base_azimuth_rad), _ry(math.pi - radial_tilt_rad)), _rz(base_azimuth_rad - yaw_rad))
    return (
        (r[0][0], r[0][1], r[0][2]),
        (r[1][0], r[1][1], r[1][2]),
        (r[2][0], r[2][1], r[2][2]),
    )


def fold_parallel_gripper_yaw(desired_yaw_rad: float, base_azimuth_rad: float) -> float:
    """Fold parallel-gripper yaw modulo pi so wrist roll stays within [-pi/2, pi/2] of base."""
    delta = (desired_yaw_rad - base_azimuth_rad) % math.pi
    if delta > 0.5 * math.pi:
        delta -= math.pi
    return base_azimuth_rad + delta


def _cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _orientation_error(r_cur: Rot3, r_des: Rot3) -> tuple[float, float, float]:
    """Compute 3-vector rotation error in base_link frame driving ``r_cur -> r_des``.

    Uses exact axis-angle vector of ``R_err = R_des @ R_cur^T`` (accurate even for
    large orientation angles up to pi).
    """
    # R_err = R_des * R_cur^T
    re = [
        [
            r_des[i][0] * r_cur[j][0] + r_des[i][1] * r_cur[j][1] + r_des[i][2] * r_cur[j][2]
            for j in range(3)
        ]
        for i in range(3)
    ]
    trace = re[0][0] + re[1][1] + re[2][2]
    cos_theta = max(-1.0, min(1.0, 0.5 * (trace - 1.0)))
    theta = math.acos(cos_theta)

    if theta < 1e-6:
        return (
            0.5 * (re[2][1] - re[1][2]),
            0.5 * (re[0][2] - re[2][0]),
            0.5 * (re[1][0] - re[0][1]),
        )
    if theta > math.pi - 1e-4:
        # Near 180 deg: extract axis from largest diagonal entry of (R_err + I) / 2
        diag = [max(0.0, 0.5 * (re[i][i] + 1.0)) for i in range(3)]
        k = max(range(3), key=lambda idx: diag[idx])
        ak = math.sqrt(diag[k])
        axis = [0.0, 0.0, 0.0]
        if ak > 1e-8:
            axis[k] = ak
            for i in range(3):
                if i != k:
                    axis[i] = 0.5 * (re[i][k] + re[k][i]) / (2.0 * ak)
        else:
            axis = [1.0, 0.0, 0.0]
        return (theta * axis[0], theta * axis[1], theta * axis[2])

    scale = theta / (2.0 * math.sin(theta))
    return (
        scale * (re[2][1] - re[1][2]),
        scale * (re[0][2] - re[2][0]),
        scale * (re[1][0] - re[0][1]),
    )


def _solve_linear_6x6(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve 6x6 linear system ``A x = b`` via Gaussian elimination with partial pivoting."""
    n = 6
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            return [0.0] * n
        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for row in range(n):
            if row == col:
                continue
            factor = m[row][col]
            if factor == 0.0:
                continue
            for j in range(col, n + 1):
                m[row][j] -= factor * m[col][j]
    return [m[i][n] for i in range(n)]


def _solve_from_seed(
    kinematics: PiperKinematics,
    soft_limits: tuple[tuple[float, float], ...],
    seed: Sequence[float],
    target_xyz: tuple[float, float, float],
    target_rot: Rot3 | None,
    *,
    max_iters: int,
    pos_tol_m: float,
    ori_tol_rad: float,
    damping: float,
    ori_weight: float,
) -> tuple[tuple[float, ...], LinkPositions, float, float, int]:
    q = [max(lo, min(hi, float(v))) for v, (lo, hi) in zip(seed, soft_limits)]
    tx, ty, tz = target_xyz
    max_step = 0.25  # rad per iteration for smooth convergence

    pos_err = float("inf")
    ori_err = float("inf")
    state = kinematics.forward_kinematics_full(q)

    for it in range(1, max_iters + 1):
        state = kinematics.forward_kinematics_full(q)
        px, py, pz = state.tip_xyz
        ex, ey, ez = tx - px, ty - py, tz - pz
        pos_err = math.sqrt(ex * ex + ey * ey + ez * ez)

        if target_rot is not None:
            ox, oy, oz = _orientation_error(state.tip_rotation, target_rot)
            ori_err = math.sqrt(ox * ox + oy * oy + oz * oz)
        else:
            ox = oy = oz = 0.0
            ori_err = 0.0

        if pos_err <= pos_tol_m and ori_err <= ori_tol_rad:
            return tuple(q), state.links, pos_err, ori_err, it

        # Build 6x6 geometric Jacobian J (rows 0..2 linear, rows 3..5 angular*ori_weight)
        j_cols: list[list[float]] = []
        for idx in range(6):
            orig = state.joint_origins[idx]
            axis = state.joint_axes[idx]
            r_vec = (px - orig[0], py - orig[1], pz - orig[2])
            jv = _cross(axis, r_vec)
            if target_rot is not None:
                j_cols.append([jv[0], jv[1], jv[2], ori_weight * axis[0], ori_weight * axis[1], ori_weight * axis[2]])
            else:
                j_cols.append([jv[0], jv[1], jv[2], 0.0, 0.0, 0.0])

        err_vec = [ex, ey, ez, ori_weight * ox, ori_weight * oy, ori_weight * oz]

        # Normal equations: (J^T J + lambda^2 I) dq = J^T e
        # Adaptive damping: smaller near target for fast quadratic-like convergence
        lam = damping * (0.25 if pos_err < 0.02 else 1.0)
        lam2 = lam * lam
        jtj = [[0.0] * 6 for _ in range(6)]
        jte = [0.0] * 6
        for r in range(6):
            jte[r] = sum(j_cols[r][k] * err_vec[k] for k in range(6))
            for c in range(r, 6):
                val = sum(j_cols[r][k] * j_cols[c][k] for k in range(6))
                if r == c:
                    val += lam2
                jtj[r][c] = val
                jtj[c][r] = val

        dq = _solve_linear_6x6(jtj, jte)
        peak = max(abs(d) for d in dq)
        scale = min(1.0, max_step / peak) if peak > max_step else 1.0
        for idx in range(6):
            lo, hi = soft_limits[idx]
            q[idx] = max(lo, min(hi, q[idx] + scale * dq[idx]))

    state = kinematics.forward_kinematics_full(q)
    px, py, pz = state.tip_xyz
    pos_err = math.dist((px, py, pz), target_xyz)
    if target_rot is not None:
        ox, oy, oz = _orientation_error(state.tip_rotation, target_rot)
        ori_err = math.sqrt(ox * ox + oy * oy + oz * oz)
    else:
        ori_err = 0.0
    return tuple(q), state.links, pos_err, ori_err, max_iters


def solve_ik(
    kinematics: PiperKinematics,
    safety_guard: SafetyGuard,
    target_xyz: Sequence[float],
    *,
    target_rot: Rot3 | None = None,
    reference_joints: Sequence[float] | None = None,
    pos_tol_m: float = 0.0005,
    ori_tol_rad: float = 0.015,
    max_iters: int = 120,
    damping: float = 0.05,
    ori_weight: float = 0.25,
) -> IKSolution:
    """Solve 6-DoF IK with multi-seed search and strict :class:`SafetyGuard` verification.

    Raises :class:`SafetyViolationError` (fail-closed) if no reachable,
    soft-limit-compliant, geofence-safe solution exists.
    """
    if len(target_xyz) != 3 or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        for v in target_xyz
    ):
        raise SafetyViolationError("INVALID_CARTESIAN_TARGET", f"invalid target_xyz: {target_xyz!r}")

    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    z_floor = safety_guard.effective_z_min(tx, ty)
    if tz < z_floor:
        raise SafetyViolationError(
            "TABLE_Z_MIN_VIOLATION",
            f"Cartesian target ({tx:.3f}, {ty:.3f}, z={tz:.4f} m) breaches geofence z_min={z_floor:.4f} m",
        )
    if math.hypot(tx, ty) > safety_guard.config.max_reach_xy_m:
        raise SafetyViolationError(
            "RADIAL_ENVELOPE_VIOLATION",
            f"Cartesian target radial distance {math.hypot(tx, ty):.4f} m exceeds max_reach_xy={safety_guard.config.max_reach_xy_m:.4f} m",
        )

    base_yaw = math.atan2(ty, tx) if math.hypot(tx, ty) > 1e-4 else 0.0
    lo0, hi0 = safety_guard.soft_limits[0]
    yaw_clamped = max(lo0, min(hi0, base_yaw))

    seeds: list[tuple[float, ...]] = []
    if reference_joints is not None and len(reference_joints) == 6:
        seeds.append(tuple(float(v) for v in reference_joints))
    seeds.extend(
        [
            (yaw_clamped, 1.45, -1.15, 0.0, 0.85, 0.0),
            (yaw_clamped, 1.70, -1.25, 0.0, 0.95, 0.0),
            (yaw_clamped, 1.15, -1.05, 0.0, 0.55, 0.0),
            (yaw_clamped, 0.90, -1.40, 0.0, 1.00, 0.0),
            (yaw_clamped, 1.90, -1.60, 0.0, 0.80, 0.0),
        ]
    )

    best: tuple[float, IKSolution] | None = None
    ref = tuple(float(v) for v in reference_joints) if reference_joints is not None and len(reference_joints) == 6 else None
    best_unconverged_err = float("inf")

    for seed in seeds:
        q_sol, links, p_err, o_err, iters = _solve_from_seed(
            kinematics,
            safety_guard.soft_limits,
            seed,
            (tx, ty, tz),
            target_rot,
            max_iters=max_iters,
            pos_tol_m=pos_tol_m,
            ori_tol_rad=ori_tol_rad,
            damping=damping,
            ori_weight=ori_weight,
        )
        best_unconverged_err = min(best_unconverged_err, p_err)
        if p_err > pos_tol_m * 1.5 or (target_rot is not None and o_err > ori_tol_rad * 1.5):
            continue
        try:
            validated_q, validated_links = safety_guard.validate_joints(q_sol)
        except SafetyViolationError:
            continue

        # Score: prefer lowest joint displacement from reference + lowest residual
        disp = sum((a - b) ** 2 for a, b in zip(validated_q, ref)) if ref is not None else 0.0
        cost = disp + 100.0 * p_err + 5.0 * o_err
        sol = IKSolution(
            joints_rad=validated_q,
            links=validated_links,
            position_error_m=p_err,
            orientation_error_rad=o_err,
            iterations=iters,
        )
        if best is None or cost < best[0]:
            best = (cost, sol)

    if best is None:
        raise SafetyViolationError(
            "IK_UNREACHABLE",
            f"no safe IK solution found for target_xyz=({tx:.4f}, {ty:.4f}, {tz:.4f}) "
            f"(closest pos_err={best_unconverged_err:.4f} m)",
        )
    return best[1]


def solve_top_down_ik(
    kinematics: PiperKinematics,
    safety_guard: SafetyGuard,
    target_xyz: Sequence[float],
    *,
    grasp_yaw_rad: float = 0.0,
    reference_joints: Sequence[float] | None = None,
    max_radial_tilt_deg: float = 35.0,
) -> tuple[IKSolution, float, float]:
    """Solve top-down IK, gracefully relaxing wrist pitch outward if ``joint5`` hits its URDF ceiling.

    Returns ``(solution, effective_yaw_rad, chosen_tilt_deg)``.
    """
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    base_az = math.atan2(ty, tx) if math.hypot(tx, ty) > 1e-4 else 0.0
    effective_yaw = fold_parallel_gripper_yaw(float(grasp_yaw_rad), base_az)

    candidate_tilts = [0.0, 8.0, 16.0, 24.0, 32.0]
    candidate_tilts = [t for t in candidate_tilts if t <= max_radial_tilt_deg + 1e-6]
    if not candidate_tilts:
        candidate_tilts = [0.0]

    last_err: SafetyViolationError | None = None
    for tilt_deg in candidate_tilts:
        rot = top_down_rotation(
            effective_yaw,
            base_azimuth_rad=base_az,
            radial_tilt_rad=math.radians(tilt_deg),
        )
        try:
            sol = solve_ik(
                kinematics,
                safety_guard,
                (tx, ty, tz),
                target_rot=rot,
                reference_joints=reference_joints,
            )
            return sol, effective_yaw, tilt_deg
        except SafetyViolationError as exc:
            # Propagate hard geofence / envelope violations immediately without relaxing!
            if exc.code in {"TABLE_Z_MIN_VIOLATION", "RADIAL_ENVELOPE_VIOLATION", "INVALID_CARTESIAN_TARGET"}:
                raise
            last_err = exc

    assert last_err is not None
    raise last_err


def plan_top_down_grasp(
    kinematics: PiperKinematics,
    safety_guard: SafetyGuard,
    target_xyz: Sequence[float],
    *,
    grasp_yaw_rad: float = 0.0,
    approach_height_m: float = 0.09,
    start_joints: Sequence[float] | None = None,
    max_radial_tilt_deg: float = 35.0,
) -> TopDownGraspPlan:
    """Solve & pre-validate a smooth two-stage top-down approach + grasp trajectory."""
    if not math.isfinite(approach_height_m) or not (0.02 <= approach_height_m <= 0.25):
        raise SafetyViolationError(
            "INVALID_APPROACH_HEIGHT",
            f"approach_height_m must be within [0.02, 0.25] m, got {approach_height_m}",
        )
    tx, ty, tz = float(target_xyz[0]), float(target_xyz[1]), float(target_xyz[2])
    approach_xyz = (tx, ty, tz + approach_height_m)

    pre, effective_yaw, _ = solve_top_down_ik(
        kinematics,
        safety_guard,
        approach_xyz,
        grasp_yaw_rad=grasp_yaw_rad,
        reference_joints=start_joints,
        max_radial_tilt_deg=max_radial_tilt_deg,
    )
    grasp, _, _ = solve_top_down_ik(
        kinematics,
        safety_guard,
        (tx, ty, tz),
        grasp_yaw_rad=effective_yaw,
        reference_joints=pre.joints_rad,
        max_radial_tilt_deg=max_radial_tilt_deg,
    )

    # Pre-validate trajectory segments fail-closed!
    if start_joints is not None:
        safety_guard.validate_trajectory_segment(start_joints, pre.joints_rad)
    safety_guard.validate_trajectory_segment(pre.joints_rad, grasp.joints_rad)
    safety_guard.validate_trajectory_segment(grasp.joints_rad, pre.joints_rad)

    return TopDownGraspPlan(
        target_xyz=(tx, ty, tz),
        approach_xyz=approach_xyz,
        yaw_rad=effective_yaw,
        pre_grasp=pre,
        grasp=grasp,
    )
