"""Standalone AgileX PiPER 6-DoF hardware control, IK, safety, RGB-D vision, and read-only preview library.

This package owns all RoboGuide-agnostic robotic arm capabilities so they can evolve
independently of RoboGuide orchestration contracts (mirroring the ``robonix`` +
``integrations/robonix-task`` separation).
"""

from pathlib import Path

from .backends import ArmBackend, HardwareSnapshot, MockPiperBackend, MotionStepResult, PiperSdkBackend, RobonixPiperBackend
from .ik import IKSolution, TopDownGraspPlan, fold_parallel_gripper_yaw, plan_top_down_grasp, solve_top_down_ik
from .kinematics import DEFAULT_PIPER_CHAIN, JOINT_NAMES, LinkPositions, PiperKinematics
from .poses import NamedPose, PoseLibrary, REQUIRED_SEMANTIC_POSES
from .preview_server import DEFAULT_WORKSPACE_ZONES, PiperPreviewServer, PreviewRenderer, PreviewTarget, WorkspaceZone
from .safety import DropZoneConfig, SafetyConfig, SafetyGuard, SafetyViolationError

DEFAULT_POSES_PATH = Path(__file__).resolve().parent.parent / "poses.yaml"

__all__ = [
    "ArmBackend",
    "HardwareSnapshot",
    "DEFAULT_PIPER_CHAIN",
    "DEFAULT_POSES_PATH",
    "DEFAULT_WORKSPACE_ZONES",
    "DropZoneConfig",
    "IKSolution",
    "JOINT_NAMES",
    "LinkPositions",
    "MockPiperBackend",
    "MotionStepResult",
    "NamedPose",
    "PiperKinematics",
    "PiperPreviewServer",
    "PiperSdkBackend",
    "PoseLibrary",
    "PreviewRenderer",
    "PreviewTarget",
    "REQUIRED_SEMANTIC_POSES",
    "RobonixPiperBackend",
    "SafetyConfig",
    "SafetyGuard",
    "SafetyViolationError",
    "TopDownGraspPlan",
    "WorkspaceZone",
    "fold_parallel_gripper_yaw",
    "plan_top_down_grasp",
    "solve_top_down_ik",
]
