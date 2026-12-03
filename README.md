# `piper-workbench`

Standalone AgileX PiPER 6-DoF robotic arm hardware control, pure-Python 6-DoF DLS inverse kinematics, fail-closed 3-D zoned safety geofence, Orbbec Gemini 336L RGB-D + open-vocabulary VLM / ArUco vision pipeline, calibration utilities, and strictly read-only 720p@30fps H.264 browser preview server.

> **RoboGuide-agnostic core**: This repository owns all robotic-arm-side perception, motion safety, calibration, and hardware drivers so they can evolve independently without bloating RoboGuide. RoboGuide integration lives separately in `RoboGuide/integrations/piper-arm-adapter/` + `RoboGuide/scenarios/piper-arm-f5/`.

## Highlights

- **Exact URDF Kinematics & 6-DoF DLS IK** (`piper_workbench/kinematics.py`, `ik.py`): Pure Python (no MoveIt 2 / Pinocchio / SciPy required), hardware-verified `0.2–1.5 mm` tracking accuracy across tabletop and off-desk drop trajectories.
- **Fail-Closed 3-D Zoned Safety Geofence** (`piper_workbench/safety.py`):
  - Shrunk URDF joint soft limits (`0.05 rad` inward margin) and physical gripper width/effort clamps (`0–95 mm`, `0.2–1.5 Nm`).
  - Tabletop `z_min` protection + optional off-desk `DropZoneConfig` (allows controlled descent down to `-0.22 m` in the verified off-desk drop crescent while keeping `elbow >= +0.04 m` and enforcing a 3-D solid exclusion box around the white desk and under-desk cabinet).
  - Structured carrier repositioning hints (`compute_drop_zone_correction`) when a mobile robot's cargo basket parks outside verified reach.
  - Hard red line: `cancel` / `SafetyStop` latches active `HOLD` and **never** calls `DisableArm`.
- **RGB-D + Open-Vocabulary VLM + ArUco Vision** (`piper_workbench/vision/`):
  - Thread-safe 30 fps Orbbec Gemini 336L capture (`1280x720 RGB` aligned with `848x480 Y16` D2C depth).
  - Kabsch SVD Eye-to-Hand calibration (`RMS = 4.28 mm` verified on real workbench).
  - Composite detector routing `aruco:<id>` to millisecond ArUco detection and natural-language queries to any OpenAI-compatible VLM endpoint (`OpenAICompatVlmDetector`) or HSV fallback (`ColorBlobDetector`).
- **Strictly Read-Only Live Preview** (`piper_workbench/preview_server.py`):
  - Serves `GET /`, `GET /status`, `GET /frame.jpg`, and on-demand `GET /stream.mp4` (`ffmpeg libx264` 720p@30fps with browser MSE live-edge chasing).
  - Projects calibrated 3-D curved reachable zones (`DESK USABLE ZONE`, `OFF-DESK DROP`, `DOG PARKING BAY`, `BASE <14cm` dead zone) directly onto the live video; rejects all mutating HTTP verbs (`POST`/`PUT`/`DELETE`/`PATCH`) with `405`.

## Install & Test

```bash
pip install -e ".[vision,dev]"
pytest -v
```

## Calibration & Hardware Utilities (`scripts/`)

- `scripts/setup_can.sh` — Bring up SocketCAN `can0` at `1 Mbps`.
- `scripts/piper_probe.py` — Strictly read-only CAN telemetry & safety-envelope probe (verified read-only via AST audit).
- `scripts/camera_probe.py` — Verify Gemini 336L aligned RGB-D stream and dry-run 3-D localization.
- `scripts/web_calibrate_hand_eye.py` / `scripts/calibrate_hand_eye.py` — Eye-to-Hand Kabsch SVD calibration tools (read-only CAN).
- `scripts/record_poses.py` — Record `poses.yaml` semantic poses safely.
