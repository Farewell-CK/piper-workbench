"""Exact URDF-derived forward kinematics and joint limits for the AgileX PiPER arm.

All nominal geometry constants are derived directly from
``robot-agilex-piper-official/urdf/piper_with_gripper.urdf`` so safety checks
(joint limits and tabletop ``z_min`` geofence) work offline even when the URDF
file is not co-located on the edge box, while also supporting live parsing of
an explicit URDF path when supplied.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)


@dataclass(frozen=True)
class JointKinematics:
    """Single joint transform and URDF limit along the serial chain."""

    name: str
    joint_type: str  # "revolute" or "fixed"
    xyz: tuple[float, float, float]
    rpy: tuple[float, float, float]
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    lower: float | None = None
    upper: float | None = None
    velocity_limit: float | None = None


@dataclass(frozen=True)
class LinkPositions:
    """3-D link positions (metres in ``base_link`` frame) for geofence checks."""

    elbow_xyz: tuple[float, float, float]
    wrist_xyz: tuple[float, float, float]
    flange_xyz: tuple[float, float, float]
    gripper_base_xyz: tuple[float, float, float]
    gripper_tip_xyz: tuple[float, float, float]

    @property
    def min_z(self) -> float:
        """Return the lowest Z coordinate among all checked arm/gripper points."""
        return min(
            self.elbow_xyz[2],
            self.wrist_xyz[2],
            self.flange_xyz[2],
            self.gripper_base_xyz[2],
            self.gripper_tip_xyz[2],
        )

    def as_dict(self) -> dict[str, list[float]]:
        """Serialize link positions as JSON-safe rounded lists."""
        return {
            "elbow_xyz": [round(v, 5) for v in self.elbow_xyz],
            "wrist_xyz": [round(v, 5) for v in self.wrist_xyz],
            "flange_xyz": [round(v, 5) for v in self.flange_xyz],
            "gripper_base_xyz": [round(v, 5) for v in self.gripper_base_xyz],
            "gripper_tip_xyz": [round(v, 5) for v in self.gripper_tip_xyz],
        }


@dataclass(frozen=True)
class FullKinematicsState:
    """Complete forward kinematics including link positions, tip rotation, and Jacobian frames."""

    links: LinkPositions
    tip_rotation: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    joint_origins: tuple[tuple[float, float, float], ...]
    joint_axes: tuple[tuple[float, float, float], ...]

    @property
    def tip_xyz(self) -> tuple[float, float, float]:
        """Return end-effector gripper tip position in ``base_link`` frame (metres)."""
        return self.links.gripper_tip_xyz


# Exact chain extracted from robot-agilex-piper-official/urdf/piper_with_gripper.urdf
DEFAULT_PIPER_CHAIN: tuple[JointKinematics, ...] = (
    JointKinematics(
        name="joint1",
        joint_type="revolute",
        xyz=(0.0, 0.0, 0.123),
        rpy=(0.0, 0.0, 0.0),
        lower=-2.6179938,
        upper=2.6179938,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="joint2",
        joint_type="revolute",
        xyz=(0.0, 0.0, 0.0),
        rpy=(1.5707963, -0.1357866, -3.1415926),
        lower=0.0,
        upper=3.1415926,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="joint3",
        joint_type="revolute",
        xyz=(0.28503, 0.0, 0.0),
        rpy=(0.0, 0.0, -1.7938494),
        lower=-2.9670597,
        upper=0.0,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="joint4",
        joint_type="revolute",
        xyz=(-0.02198, -0.25075, 0.0),
        rpy=(1.5707963, 0.0, 0.0),
        lower=-1.7453292,
        upper=1.7453292,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="joint5",
        joint_type="revolute",
        xyz=(0.0, 0.0, 0.0),
        rpy=(-1.5707963, 0.0, 0.0),
        lower=-1.2217304,
        upper=1.2217304,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="joint6",
        joint_type="revolute",
        xyz=(8.8259e-05, -0.091, 0.0),
        rpy=(1.5707963, 0.0, 0.0),
        lower=-2.0943951,
        upper=2.0943951,
        velocity_limit=5.0,
    ),
    JointKinematics(
        name="flange_joint",
        joint_type="fixed",
        xyz=(0.0, 0.0, 0.0),
        rpy=(0.0, 0.0, 0.0),
    ),
    JointKinematics(
        name="gripper_base_joint",
        joint_type="fixed",
        xyz=(0.0, 0.0, 0.0045),
        rpy=(0.0, 0.0, 0.0),
    ),
)

# Gripper finger tip offset along gripper_base +Z (from gripper_joint1 origin xyz="0 0 0.138")
DEFAULT_GRIPPER_TIP_OFFSET_Z: float = 0.138
DEFAULT_URDF_GRIPPER_LIMIT: tuple[float, float] = (0.0, 0.1)


def _rot_rpy(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    """Compute URDF intrinsic XYZ / extrinsic ZYX rotation matrix Rz(y) * Ry(p) * Rx(r)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def _mat4_from_origin(
    xyz: tuple[float, float, float],
    rpy: tuple[float, float, float],
) -> list[list[float]]:
    """Build a 4x4 homogeneous transform matrix from URDF xyz and rpy."""
    r = _rot_rpy(*rpy)
    return [
        [r[0][0], r[0][1], r[0][2], xyz[0]],
        [r[1][0], r[1][1], r[1][2], xyz[1]],
        [r[2][0], r[2][1], r[2][2], xyz[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat4_rot_axis(axis: tuple[float, float, float], angle: float) -> list[list[float]]:
    """Build a 4x4 Rodrigues rotation matrix around an arbitrary unit axis."""
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm <= 0.0:
        raise ValueError("joint rotation axis cannot be zero")
    ux, uy, uz = ax / norm, ay / norm, az / norm
    c = math.cos(angle)
    s = math.sin(angle)
    t = 1.0 - c
    return [
        [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy, 0.0],
        [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux, 0.0],
        [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _matmul4(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Multiply two 4x4 homogeneous transform matrices."""
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)]
        for i in range(4)
    ]


def _parse_vec3(raw: str) -> tuple[float, float, float]:
    parts = [float(token) for token in raw.split()]
    if len(parts) != 3 or not all(math.isfinite(v) for v in parts):
        raise ValueError(f"invalid 3D vector in URDF: {raw!r}")
    return (parts[0], parts[1], parts[2])


class PiperKinematics:
    """Forward kinematics and URDF joint-limit container for AgileX PiPER."""

    def __init__(
        self,
        chain: Sequence[JointKinematics] = DEFAULT_PIPER_CHAIN,
        gripper_tip_offset_z: float = DEFAULT_GRIPPER_TIP_OFFSET_Z,
        urdf_gripper_limit: tuple[float, float] = DEFAULT_URDF_GRIPPER_LIMIT,
    ) -> None:
        self.chain: tuple[JointKinematics, ...] = tuple(chain)
        self.gripper_tip_offset_z = float(gripper_tip_offset_z)
        self.urdf_gripper_limit = (float(urdf_gripper_limit[0]), float(urdf_gripper_limit[1]))

        revolute = [j for j in self.chain if j.joint_type == "revolute"]
        if tuple(j.name for j in revolute) != JOINT_NAMES:
            raise ValueError(
                f"expected revolute joints {JOINT_NAMES}, got {tuple(j.name for j in revolute)}"
            )
        self.urdf_joint_limits: tuple[tuple[float, float], ...] = tuple(
            (float(j.lower), float(j.upper))
            for j in revolute
            if j.lower is not None and j.upper is not None
        )
        if len(self.urdf_joint_limits) != 6:
            raise ValueError("all 6 revolute joints must declare lower and upper URDF limits")

    @classmethod
    def from_urdf(cls, urdf_path: Path) -> PiperKinematics:
        """Parse joint transforms and limits directly from ``piper_with_gripper.urdf``."""
        tree = ET.parse(urdf_path)
        root = tree.getroot()
        joints_by_name: dict[str, ET.Element] = {
            elem.attrib["name"]: elem
            for elem in root.findall("joint")
            if "name" in elem.attrib
        }

        ordered_names = (
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
            "flange_joint",
            "gripper_base_joint",
        )
        chain: list[JointKinematics] = []
        for name in ordered_names:
            elem = joints_by_name.get(name)
            if elem is None:
                raise ValueError(f"URDF {urdf_path} is missing required joint `{name}`")
            jtype = elem.attrib.get("type", "fixed")
            origin = elem.find("origin")
            xyz = _parse_vec3(origin.attrib["xyz"]) if origin is not None and "xyz" in origin.attrib else (0.0, 0.0, 0.0)
            rpy = _parse_vec3(origin.attrib["rpy"]) if origin is not None and "rpy" in origin.attrib else (0.0, 0.0, 0.0)
            axis_el = elem.find("axis")
            axis = _parse_vec3(axis_el.attrib["xyz"]) if axis_el is not None and "xyz" in axis_el.attrib else (0.0, 0.0, 1.0)
            limit_el = elem.find("limit")
            lower = float(limit_el.attrib["lower"]) if limit_el is not None and "lower" in limit_el.attrib else None
            upper = float(limit_el.attrib["upper"]) if limit_el is not None and "upper" in limit_el.attrib else None
            vel = float(limit_el.attrib["velocity"]) if limit_el is not None and "velocity" in limit_el.attrib else None
            chain.append(
                JointKinematics(
                    name=name,
                    joint_type=jtype,
                    xyz=xyz,
                    rpy=rpy,
                    axis=axis,
                    lower=lower,
                    upper=upper,
                    velocity_limit=vel,
                )
            )

        tip_z = DEFAULT_GRIPPER_TIP_OFFSET_Z
        gripper_joint1 = joints_by_name.get("gripper_joint1")
        if gripper_joint1 is not None:
            origin = gripper_joint1.find("origin")
            if origin is not None and "xyz" in origin.attrib:
                tip_z = _parse_vec3(origin.attrib["xyz"])[2]

        gripper_limit = DEFAULT_URDF_GRIPPER_LIMIT
        gripper_el = joints_by_name.get("gripper")
        if gripper_el is not None:
            lim = gripper_el.find("limit")
            if lim is not None and "lower" in lim.attrib and "upper" in lim.attrib:
                gripper_limit = (float(lim.attrib["lower"]), float(lim.attrib["upper"]))

        return cls(chain=chain, gripper_tip_offset_z=tip_z, urdf_gripper_limit=gripper_limit)

    def forward_kinematics_full(self, joints_rad: Sequence[float]) -> FullKinematicsState:
        """Compute link positions, tip 3x3 rotation, and per-joint frames for Jacobian/IK."""
        if len(joints_rad) != 6:
            raise ValueError(f"expected 6 joint angles, got {len(joints_rad)}")
        for idx, value in enumerate(joints_rad):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                raise ValueError(f"joint{idx + 1} angle is not finite: {value!r}")

        transform = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        positions: dict[str, tuple[float, float, float]] = {}
        joint_origins: list[tuple[float, float, float]] = []
        joint_axes: list[tuple[float, float, float]] = []
        joint_idx = 0
        for joint in self.chain:
            transform = _matmul4(transform, _mat4_from_origin(joint.xyz, joint.rpy))
            if joint.joint_type == "revolute":
                # Record joint origin and unit rotation axis in base_link BEFORE joint rotation
                # (rotation around axis leaves axis invariant).
                origin_b = (transform[0][3], transform[1][3], transform[2][3])
                ax, ay, az = joint.axis
                axis_b = (
                    transform[0][0] * ax + transform[0][1] * ay + transform[0][2] * az,
                    transform[1][0] * ax + transform[1][1] * ay + transform[1][2] * az,
                    transform[2][0] * ax + transform[2][1] * ay + transform[2][2] * az,
                )
                joint_origins.append(origin_b)
                joint_axes.append(axis_b)
                transform = _matmul4(
                    transform,
                    _mat4_rot_axis(joint.axis, float(joints_rad[joint_idx])),
                )
                joint_idx += 1
            positions[joint.name] = (
                transform[0][3],
                transform[1][3],
                transform[2][3],
            )

        tip_transform = _matmul4(
            transform,
            _mat4_from_origin((0.0, 0.0, self.gripper_tip_offset_z), (0.0, 0.0, 0.0)),
        )
        tip_xyz = (tip_transform[0][3], tip_transform[1][3], tip_transform[2][3])
        tip_rot = (
            (tip_transform[0][0], tip_transform[0][1], tip_transform[0][2]),
            (tip_transform[1][0], tip_transform[1][1], tip_transform[1][2]),
            (tip_transform[2][0], tip_transform[2][1], tip_transform[2][2]),
        )

        links = LinkPositions(
            elbow_xyz=positions["joint3"],
            wrist_xyz=positions["joint4"],
            flange_xyz=positions["flange_joint"],
            gripper_base_xyz=positions["gripper_base_joint"],
            gripper_tip_xyz=tip_xyz,
        )
        return FullKinematicsState(
            links=links,
            tip_rotation=tip_rot,
            joint_origins=tuple(joint_origins),
            joint_axes=tuple(joint_axes),
        )

    def forward_kinematics(self, joints_rad: Sequence[float]) -> LinkPositions:
        """Compute exact 3-D positions of elbow, wrist, flange, gripper base, and finger tip."""
        return self.forward_kinematics_full(joints_rad).links
