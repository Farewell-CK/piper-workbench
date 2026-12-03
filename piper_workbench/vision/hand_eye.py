"""Eye-to-Hand / Eye-in-Hand rigid calibration (Kabsch SVD) for Gemini 336L + PiPER."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import yaml

Mat4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]


def _validate_rigid_mat4(mat: Sequence[Sequence[float]]) -> Mat4:
    if len(mat) != 4 or any(len(row) != 4 for row in mat):
        raise ValueError("hand-eye transform must be a 4x4 matrix")
    rows = tuple(tuple(float(v) for v in row) for row in mat)
    for row in rows:
        if not all(math.isfinite(v) for v in row):
            raise ValueError("hand-eye transform contains non-finite values")
    if (
        abs(rows[3][0]) > 1e-4
        or abs(rows[3][1]) > 1e-4
        or abs(rows[3][2]) > 1e-4
        or abs(rows[3][3] - 1.0) > 1e-4
    ):
        raise ValueError(f"invalid homogeneous bottom row: {rows[3]}")

    # Check R^T R == I and det(R) == +1
    r = [[rows[i][j] for j in range(3)] for i in range(3)]
    for i in range(3):
        for j in range(3):
            dot = sum(r[k][i] * r[k][j] for k in range(3))
            target = 1.0 if i == j else 0.0
            if abs(dot - target) > 2e-3:
                raise ValueError(f"rotation block is not orthonormal (R^T R[{i},{j}]={dot:.5f})")
    det = (
        r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
    )
    if abs(det - 1.0) > 2e-3:
        raise ValueError(f"rotation block determinant must be +1, got {det:.5f}")
    return rows  # type: ignore[return-value]


@dataclass(frozen=True)
class HandEyeCalibration:
    """Validated rigid transform mapping camera 3-D points into PiPER ``base_link``."""

    t_base_cam: Mat4
    mode: str = "eye_to_hand"
    camera_model: str = "orbbec-gemini-336l"
    rms_error_m: float = 0.0
    num_samples: int = 0
    created_at_utc: str = ""
    source_path: Path | None = None

    def __post_init__(self) -> None:
        if self.mode not in {"eye_to_hand", "eye_in_hand"}:
            raise ValueError(f"unsupported hand-eye mode: {self.mode}")
        _validate_rigid_mat4(self.t_base_cam)

    def cam_point_to_base(self, p_cam: Sequence[float]) -> tuple[float, float, float]:
        """Transform a 3-D point from camera optical frame into PiPER ``base_link`` (m)."""
        x, y, z = float(p_cam[0]), float(p_cam[1]), float(p_cam[2])
        t = self.t_base_cam
        return (
            t[0][0] * x + t[0][1] * y + t[0][2] * z + t[0][3],
            t[1][0] * x + t[1][1] * y + t[1][2] * z + t[1][3],
            t[2][0] * x + t[2][1] * y + t[2][2] * z + t[2][3],
        )

    def base_point_to_cam(self, p_base: Sequence[float]) -> tuple[float, float, float]:
        """Inverse rigid transform: ``base_link`` 3-D point -> camera optical frame (m)."""
        bx, by, bz = float(p_base[0]), float(p_base[1]), float(p_base[2])
        t = self.t_base_cam
        dx, dy, dz = bx - t[0][3], by - t[1][3], bz - t[2][3]
        # R^T * (p_base - t)
        return (
            t[0][0] * dx + t[1][0] * dy + t[2][0] * dz,
            t[0][1] * dx + t[1][1] * dy + t[2][1] * dz,
            t[0][2] * dx + t[1][2] * dy + t[2][2] * dz,
        )

    @classmethod
    def from_yaml(cls, path: Path) -> HandEyeCalibration:
        """Load and validate a calibrated ``hand_eye.yaml`` file fail-closed."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or "t_base_cam" not in raw:
            raise ValueError(f"hand-eye file {path} missing `t_base_cam` 4x4 matrix")
        mat = _validate_rigid_mat4(raw["t_base_cam"])
        return cls(
            t_base_cam=mat,
            mode=str(raw.get("mode", "eye_to_hand")),
            camera_model=str(raw.get("camera_model", "orbbec-gemini-336l")),
            rms_error_m=float(raw.get("rms_error_m", 0.0)),
            num_samples=int(raw.get("num_samples", 0)),
            created_at_utc=str(raw.get("created_at_utc", "")),
            source_path=path,
        )

    def to_yaml(self, path: Path) -> None:
        """Atomically persist hand-eye calibration to YAML."""
        doc = {
            "schema_version": "roboguide.piper-hand-eye/v0.1",
            "mode": self.mode,
            "camera_model": self.camera_model,
            "base_frame": "base_link",
            "camera_frame": "camera_color_optical_frame",
            "rms_error_m": round(self.rms_error_m, 6),
            "num_samples": self.num_samples,
            "created_at_utc": self.created_at_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "t_base_cam": [[round(v, 8) for v in row] for row in self.t_base_cam],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        tmp.replace(path)

    def as_dict(self) -> dict[str, object]:
        """Serialize calibration status for read-only HTTP telemetry."""
        return {
            "mode": self.mode,
            "camera_model": self.camera_model,
            "rms_error_mm": round(self.rms_error_m * 1000.0, 3),
            "num_samples": self.num_samples,
            "created_at_utc": self.created_at_utc,
            "source": str(self.source_path) if self.source_path else "in-memory",
            "camera_origin_in_base_m": [
                round(self.t_base_cam[0][3], 4),
                round(self.t_base_cam[1][3], 4),
                round(self.t_base_cam[2][3], 4),
            ],
        }


def default_mock_hand_eye() -> HandEyeCalibration:
    """Realistic overhead Eye-to-Hand Gemini 336L pose overlooking the workbench.

    Camera sits at ``(0.34, 0.0, 0.78)`` m in ``base_link`` looking straight down:
      - camera +X (image right) = base -Y
      - camera +Y (image down)  = base -X
      - camera +Z (optical fwd) = base -Z
    """
    mat = _validate_rigid_mat4(
        [
            [0.0, -1.0, 0.0, 0.34],
            [-1.0, 0.0, 0.0, 0.00],
            [0.0, 0.0, -1.0, 0.78],
            [0.0, 0.0, 0.0, 1.00],
        ]
    )
    return HandEyeCalibration(
        t_base_cam=mat,
        mode="eye_to_hand",
        camera_model="mock-orbbec-gemini-336l",
        rms_error_m=0.0,
        num_samples=0,
        created_at_utc="mock-default",
    )


def solve_rigid_transform_kabsch(
    pts_cam: Sequence[Sequence[float]],
    pts_base: Sequence[Sequence[float]],
) -> tuple[HandEyeCalibration, list[float]]:
    """Compute exact 3-D rigid transform ``T_base_cam`` from paired 3-D correspondences.

    Uses Kabsch SVD (``numpy.linalg.svd``) with proper-rotation reflection guard
    (``det(R) = +1``). Requires at least 4 non-coplanar / non-collinear 3-D pairs.
    """
    if len(pts_cam) != len(pts_base) or len(pts_cam) < 4:
        raise ValueError(f"Kabsch calibration requires >= 4 matched 3-D point pairs, got {len(pts_cam)}")

    import numpy as np  # type: ignore[import-not-found]

    a = np.asarray(pts_cam, dtype=np.float64)
    b = np.asarray(pts_base, dtype=np.float64)
    if a.shape != (len(pts_cam), 3) or b.shape != (len(pts_base), 3):
        raise ValueError("point clouds must have shape (N, 3)")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("calibration points contain NaN/Inf")

    centroid_a = a.mean(axis=0)
    centroid_b = b.mean(axis=0)
    aa = a - centroid_a
    bb = b - centroid_b

    # Guard against degenerate (collinear) sample sets
    sv_a = np.linalg.svd(aa, compute_uv=False)
    if sv_a[1] < 1e-3:
        raise ValueError("camera calibration points are nearly collinear; spread samples across X/Y/Z")

    cov = aa.T @ bb
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = centroid_b - r @ centroid_a

    mat_list = [
        [float(r[0, 0]), float(r[0, 1]), float(r[0, 2]), float(t[0])],
        [float(r[1, 0]), float(r[1, 1]), float(r[1, 2]), float(t[1])],
        [float(r[2, 0]), float(r[2, 1]), float(r[2, 2]), float(t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]
    mat4 = _validate_rigid_mat4(mat_list)

    pred = (r @ a.T).T + t
    errs = np.linalg.norm(pred - b, axis=1)
    rms = float(math.sqrt(float(np.mean(errs ** 2))))

    calib = HandEyeCalibration(
        t_base_cam=mat4,
        mode="eye_to_hand",
        camera_model="orbbec-gemini-336l",
        rms_error_m=rms,
        num_samples=len(pts_cam),
        created_at_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return calib, [float(e) for e in errs]
