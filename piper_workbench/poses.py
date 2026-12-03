"""Semantic named pose table loader and validator (``poses.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .safety import SafetyGuard, SafetyViolationError

REQUIRED_SEMANTIC_POSES: tuple[str, ...] = (
    "rest",
    "home",
    "ready",
    "pick_above",
    "pick",
    "place_above",
    "place",
)


@dataclass(frozen=True)
class NamedPose:
    """One validated semantic pose entry."""

    name: str
    joints_rad: tuple[float, ...]
    gripper_width_m: float | None = None
    description: str = ""

    def as_dict(self) -> dict[str, object]:
        """Serialize pose to a JSON-safe dictionary."""
        return {
            "name": self.name,
            "joints_rad": [round(v, 5) for v in self.joints_rad],
            "gripper_width_m": self.gripper_width_m,
            "description": self.description,
        }


class PoseLibrary:
    """In-memory named pose library validated against :class:`SafetyGuard`."""

    def __init__(self, poses: dict[str, NamedPose], source_path: Path | None = None) -> None:
        self._poses = dict(poses)
        self.source_path = source_path

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        safety_guard: SafetyGuard,
        *,
        require_defaults: bool = True,
    ) -> PoseLibrary:
        """Load ``poses.yaml`` and fail-closed validate every entry against safety limits."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("poses"), dict):
            raise ValueError(f"pose file {path} must define a top-level `poses` mapping")

        loaded: dict[str, NamedPose] = {}
        for name, entry in raw["poses"].items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("pose names must be non-empty strings")
            if not isinstance(entry, dict) or "joints_rad" not in entry:
                raise ValueError(f"pose `{name}` must specify `joints_rad`")
            try:
                joints, _ = safety_guard.validate_joints(entry["joints_rad"])
            except SafetyViolationError as exc:
                raise SafetyViolationError(
                    exc.code, f"pose `{name}` failed safety check: {exc.message}"
                ) from exc

            gripper_raw = entry.get("gripper_width_m")
            gripper_width: float | None = None
            if gripper_raw is not None:
                gripper_width, _ = safety_guard.validate_gripper(float(gripper_raw))

            description = str(entry.get("description", ""))
            loaded[name] = NamedPose(
                name=name,
                joints_rad=joints,
                gripper_width_m=gripper_width,
                description=description,
            )

        if require_defaults:
            missing = [p for p in REQUIRED_SEMANTIC_POSES if p not in loaded]
            if missing:
                raise ValueError(f"pose file {path} is missing required poses: {missing}")

        return cls(loaded, source_path=path)

    def get(self, name: str) -> NamedPose:
        """Fetch one named pose or raise :class:`SafetyViolationError`."""
        pose = self._poses.get(name)
        if pose is None:
            raise SafetyViolationError(
                "UNKNOWN_NAMED_POSE",
                f"named pose `{name}` is not defined; available={sorted(self._poses)}",
            )
        return pose

    def names(self) -> list[str]:
        """Return sorted available pose names."""
        return sorted(self._poses)

    def as_dict(self) -> dict[str, Any]:
        """Serialize the pose library for read-only HTTP inspection."""
        return {
            "source": str(self.source_path) if self.source_path is not None else "in-memory",
            "poses": {name: pose.as_dict() for name, pose in sorted(self._poses.items())},
        }
