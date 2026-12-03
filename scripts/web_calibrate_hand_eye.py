#!/usr/bin/env python3
"""Low-latency Gemini 336L RGB-D preview + interactive Eye-to-Hand calibration Web UI.

STRICTLY READ-ONLY ON PiPER CAN BUS:
  - Uses ``C_PiperInterface_V2(can_name=...).ConnectPort(piper_init=False)``.
  - NEVER calls EnableArm, DisableArm, MotionCtrl_*, JointCtrl, or GripperCtrl.
  - Zero-backlog frame capture (15 fps + non-blocking queue drain) and single-flight
    ``/frame.jpg`` browser polling eliminate MJPEG TCP buffering lag.
  - Auto-persists captured samples to a JSON sidecar so restarts never lose points.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import socket
import sys
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ADAPTER_ROOT = Path(__file__).resolve().parent.parent
if str(ADAPTER_ROOT) not in sys.path:
    sys.path.insert(0, str(ADAPTER_ROOT))

from piper_workbench.kinematics import PiperKinematics  # noqa: E402
from piper_workbench.vision import (  # noqa: E402
    HandEyeCalibration,
    OrbbecGeminiCamera,
    deproject_pixel_to_3d,
    solve_rigid_transform_kabsch,
)

MILLIDEG_TO_RAD = (math.pi / 180.0) / 1000.0


@dataclass
class SampleRecord:
    """One paired calibration observation."""

    joints_rad: tuple[float, ...] | None
    p_base_override_m: tuple[float, float, float] | None
    p_cam_m: tuple[float, float, float]
    captured_at: str


def _compute_marker_in_base(
    kinematics: PiperKinematics,
    joints_rad: tuple[float, ...],
    tip_offset_m: tuple[float, float, float],
) -> tuple[float, float, float]:
    state = kinematics.forward_kinematics_full(joints_rad)
    tx, ty, tz = state.tip_xyz
    ox, oy, oz = tip_offset_m
    r = state.tip_rotation
    return (
        tx + r[0][0] * ox + r[0][1] * oy + r[0][2] * oz,
        ty + r[1][0] * ox + r[1][1] * oy + r[1][2] * oz,
        tz + r[2][0] * ox + r[2][1] * oy + r[2][2] * oz,
    )


class CalibrationWebState:
    """Thread-safe low-latency camera capture, passive CAN reader, and Kabsch calibration state."""

    def __init__(
        self,
        *,
        can_channel: str,
        marker_id: int,
        output_path: Path,
        samples_file: Path,
        max_rms_mm: float = 15.0,
    ) -> None:
        self.can_channel = can_channel
        self.marker_id = int(marker_id)
        self.output_path = output_path
        self.samples_file = samples_file
        self.max_rms_mm = float(max_rms_mm)
        self.kinematics = PiperKinematics()

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        # 15 fps eliminates internal SDK queue backlog while keeping live UI silky smooth
        self._cam = OrbbecGeminiCamera(width=640, height=480, fps=15, warmup_frames=12, timeout_ms=4000)
        self._piper: Any = None
        self._can_error: str | None = None

        self._tip_offset_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._samples: list[SampleRecord] = []
        self._calib: HandEyeCalibration | None = None
        self._sample_errors_mm: list[float] = []
        self._calib_error: str | None = None
        self._saved_path: str | None = None

        self._latest_jpeg: bytes | None = None
        self._latest_frame_seq: int = 0
        self._latest_markers: dict[int, dict[str, Any]] = {}
        self._latest_joints_rad: tuple[float, ...] | None = None
        self._latest_fk_tip_m: tuple[float, float, float] | None = None
        self._latest_gripper_mm: float | None = None
        self._fps: float = 0.0
        self._cam_error: str | None = None
        self._thread: threading.Thread | None = None

        if output_path.exists():
            try:
                self._calib = HandEyeCalibration.from_yaml(output_path)
                self._saved_path = str(output_path)
            except Exception:  # noqa: BLE001
                pass
        self._load_persisted_samples()

    def _load_persisted_samples(self) -> None:
        if not self.samples_file.exists():
            return
        try:
            raw = json.loads(self.samples_file.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    if not isinstance(item, dict) or "p_cam_m" not in item:
                        continue
                    jr = item.get("joints_rad")
                    pb = item.get("p_base_m")
                    self._samples.append(
                        SampleRecord(
                            joints_rad=tuple(float(v) for v in jr) if isinstance(jr, list) and len(jr) == 6 else None,
                            p_base_override_m=tuple(float(v) for v in pb) if isinstance(pb, list) and len(pb) == 3 else None,
                            p_cam_m=tuple(float(v) for v in item["p_cam_m"]),
                            captured_at=str(item.get("captured_at", "")),
                        )
                    )
                self._recompute_locked()
        except Exception:  # noqa: BLE001
            pass

    def _persist_samples_locked(self) -> None:
        tip_off = tuple(v / 1000.0 for v in self._tip_offset_mm)
        payload = []
        for s in self._samples:
            pb = self._sample_p_base(s, tip_off)
            payload.append(
                {
                    "joints_rad": list(s.joints_rad) if s.joints_rad is not None else None,
                    "p_base_m": [round(x, 6) for x in pb],
                    "p_cam_m": [round(x, 6) for x in s.p_cam_m],
                    "captured_at": s.captured_at,
                }
            )
        try:
            self.samples_file.parent.mkdir(parents=True, exist_ok=True)
            self.samples_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except OSError:
            pass

    def _sample_p_base(self, s: SampleRecord, tip_off: tuple[float, float, float]) -> tuple[float, float, float]:
        if s.joints_rad is not None:
            return _compute_marker_in_base(self.kinematics, s.joints_rad, tip_off)
        assert s.p_base_override_m is not None
        return s.p_base_override_m

    def start(self) -> None:
        # Strictly passive CAN listen (piper_init=False -> ZERO CAN TX!)
        try:
            from piper_sdk import C_PiperInterface_V2  # type: ignore[import-not-found]

            piper = C_PiperInterface_V2(can_name=self.can_channel)
            piper.ConnectPort(piper_init=False)
            self._piper = piper
            self._can_error = None
        except Exception as exc:  # noqa: BLE001
            self._piper = None
            self._can_error = str(exc)

        self._cam.connect()
        self._thread = threading.Thread(target=self._capture_loop, name="gemini-preview", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._cam.close()

    def _read_can_passive(self) -> tuple[tuple[float, ...] | None, float | None]:
        if self._piper is None:
            return None, None
        try:
            msg = self._piper.GetArmJointMsgs()
            js = msg.joint_state
            joints = (
                float(js.joint_1) * MILLIDEG_TO_RAD,
                float(js.joint_2) * MILLIDEG_TO_RAD,
                float(js.joint_3) * MILLIDEG_TO_RAD,
                float(js.joint_4) * MILLIDEG_TO_RAD,
                float(js.joint_5) * MILLIDEG_TO_RAD,
                float(js.joint_6) * MILLIDEG_TO_RAD,
            )
            g_mm: float | None = None
            try:
                gmsg = self._piper.GetArmGripperMsgs()
                g_mm = float(gmsg.gripper_state.grippers_angle) / 1000.0
            except Exception:  # noqa: BLE001
                pass
            return joints, g_mm
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self._can_error = str(exc)
            return None, None

    def _drain_and_capture_latest(self) -> Any:
        """Drain any stale queued frames from pyorbbecsdk so latency stays near zero."""
        pipeline = self._cam._pipeline  # noqa: SLF001
        if pipeline is not None:
            for _ in range(4):
                stale = pipeline.wait_for_frames(1)
                if stale is None:
                    break
        return self._cam.capture()

    def _capture_loop(self) -> None:
        import cv2  # type: ignore[import-not-found]

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
        prev_t = time.monotonic()

        while not self._stop_event.is_set():
            try:
                frame = self._drain_and_capture_latest()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._cam_error = str(exc)
                time.sleep(0.05)
                continue

            joints, g_mm = self._read_can_passive()
            with self._lock:
                tip_off = tuple(v / 1000.0 for v in self._tip_offset_mm)
                calib = self._calib
                n_samples = len(self._samples)
                target_id = self.marker_id

            fk_tip = _compute_marker_in_base(self.kinematics, joints, tip_off) if joints is not None else None
            img = frame.rgb_bgr.copy()
            corners, ids, _ = detector.detectMarkers(img)
            markers: dict[int, dict[str, Any]] = {}

            if ids is not None:
                for idx, raw_id in enumerate(ids.flatten()):
                    mid = int(raw_id)
                    pts = corners[idx][0]
                    u = float(pts[:, 0].mean())
                    v = float(pts[:, 1].mean())
                    p_cam: tuple[float, float, float] | None = None
                    try:
                        p_cam = deproject_pixel_to_3d(u, v, frame.depth_m, frame.intrinsics, window_px=7)
                    except ValueError:
                        p_cam = None

                    p_base_est = calib.cam_point_to_base(p_cam) if (calib is not None and p_cam is not None) else None
                    markers[mid] = {
                        "id": mid,
                        "pixel": [round(u, 1), round(v, 1)],
                        "p_cam_m": [round(x, 5) for x in p_cam] if p_cam is not None else None,
                        "p_base_est_m": [round(x, 4) for x in p_base_est] if p_base_est is not None else None,
                    }

                    color = (0, 255, 0) if mid == target_id else (255, 220, 0)
                    cv2.polylines(img, [pts.astype(int)], True, color, 2)
                    cv2.drawMarker(img, (int(round(u)), int(round(v))), (0, 255, 255), cv2.MARKER_CROSS, 12, 2)
                    lbl = f"ID:{mid}" + (f" Z={p_cam[2]:.3f}m" if p_cam is not None else " NO_DEPTH")
                    cv2.putText(img, lbl, (max(5, int(u) - 45), max(22, int(v) - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
                    if p_base_est is not None:
                        blbl = f"B({p_base_est[0]:+.3f},{p_base_est[1]:+.3f},{p_base_est[2]:+.3f})"
                        cv2.putText(img, blbl, (max(5, int(u) - 70), min(img.shape[0] - 8, int(v) + 26)), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 220, 255), 2)

            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now
            fps = 0.80 * self._fps + 0.20 * (1.0 / dt) if self._fps > 0 else 1.0 / dt

            cv2.rectangle(img, (0, 0), (img.shape[1], 30), (20, 24, 30), -1)
            target_ok = target_id in markers and markers[target_id]["p_cam_m"] is not None
            hud_color = (80, 240, 120) if target_ok else (80, 140, 255)
            hud = f"Gemini336L {fps:.1f}fps | Target ID:{target_id} {'LOCKED' if target_ok else 'SEARCHING'} | Samples:{n_samples}"
            if calib is not None and n_samples >= 4:
                hud += f" | RMS:{calib.rms_error_m * 1000.0:.2f}mm"
            cv2.putText(img, hud, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, hud_color, 1, cv2.LINE_AA)

            # Quality 68 keeps JPEG ~18-24 KB for instant zero-lag Wi-Fi delivery
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 68])
            with self._lock:
                self._fps = fps
                self._cam_error = None
                self._latest_markers = markers
                self._latest_joints_rad = joints
                self._latest_fk_tip_m = fk_tip
                self._latest_gripper_mm = g_mm
                if ok:
                    self._latest_jpeg = enc.tobytes()
                    self._latest_frame_seq += 1

    def _recompute_locked(self) -> None:
        if len(self._samples) < 4:
            self._sample_errors_mm = []
            self._calib_error = None
            return
        tip_off = tuple(v / 1000.0 for v in self._tip_offset_mm)
        pts_cam = [s.p_cam_m for s in self._samples]
        pts_base = [self._sample_p_base(s, tip_off) for s in self._samples]
        try:
            calib, errs = solve_rigid_transform_kabsch(pts_cam, pts_base)
            self._calib = calib
            self._sample_errors_mm = [round(e * 1000.0, 2) for e in errs]
            self._calib_error = None
        except Exception as exc:  # noqa: BLE001
            self._sample_errors_mm = []
            self._calib_error = str(exc)

    def get_jpeg(self) -> tuple[bytes | None, int]:
        with self._lock:
            return self._latest_jpeg, self._latest_frame_seq

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            tip_off = tuple(v / 1000.0 for v in self._tip_offset_mm)
            samples_view = []
            for idx, s in enumerate(self._samples):
                pb = self._sample_p_base(s, tip_off)
                samples_view.append(
                    {
                        "index": idx + 1,
                        "captured_at": s.captured_at,
                        "p_base_m": [round(x, 4) for x in pb],
                        "p_cam_m": [round(x, 4) for x in s.p_cam_m],
                        "error_mm": self._sample_errors_mm[idx] if idx < len(self._sample_errors_mm) else None,
                    }
                )
            return {
                "read_only_can": True,
                "fps": round(self._fps, 1),
                "marker_id": self.marker_id,
                "output_path": str(self.output_path),
                "saved_path": self._saved_path,
                "max_rms_mm": self.max_rms_mm,
                "tip_offset_mm": list(self._tip_offset_mm),
                "can_error": self._can_error,
                "cam_error": self._cam_error,
                "joints_deg": [round(math.degrees(j), 2) for j in self._latest_joints_rad] if self._latest_joints_rad else None,
                "fk_tip_m": [round(x, 4) for x in self._latest_fk_tip_m] if self._latest_fk_tip_m else None,
                "gripper_mm": round(self._latest_gripper_mm, 1) if self._latest_gripper_mm is not None else None,
                "markers": self._latest_markers,
                "samples": samples_view,
                "calib": self._calib.as_dict() if self._calib is not None else None,
                "calib_error": self._calib_error,
            }

    def set_config(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "marker_id" in payload:
                self.marker_id = int(payload["marker_id"])
            if "tip_offset_mm" in payload:
                vals = payload["tip_offset_mm"]
                if isinstance(vals, list) and len(vals) == 3:
                    self._tip_offset_mm = (float(vals[0]), float(vals[1]), float(vals[2]))
                    self._recompute_locked()
        return self.get_status()

    def capture_sample(self) -> dict[str, Any]:
        cam_pts: list[tuple[float, float, float]] = []
        joints_snap: tuple[float, ...] | None = None
        last_seq = -1
        deadline = time.monotonic() + 1.2
        while len(cam_pts) < 3 and time.monotonic() < deadline:
            with self._lock:
                seq = self._latest_frame_seq
                m = self._latest_markers.get(self.marker_id)
                j = self._latest_joints_rad
            if seq != last_seq:
                last_seq = seq
                if m is not None and m["p_cam_m"] is not None:
                    pc = m["p_cam_m"]
                    cam_pts.append((float(pc[0]), float(pc[1]), float(pc[2])))
                if j is not None:
                    joints_snap = j
            time.sleep(0.02)

        if joints_snap is None:
            raise ValueError(f"PiPER CAN ({self.can_channel}) 鏈鍒板叧鑺傛暟鎹? {self._can_error}")
        if not cam_pts:
            raise ValueError(f"鐢婚潰涓湭妫€娴嬪埌 ArUco ID:{self.marker_id} 鎴栧叾娣卞害鏃犳晥锛岃璋冩暣鏈濆悜鍚庡啀閲?)

        # Stability guard: reject shaky captures if depth jumps > 20 mm across 3 frames
        zs = [p[2] for p in cam_pts]
        if max(zs) - min(zs) > 0.020:
            raise ValueError(f"閲囩偣鏃舵繁搴︽姈鍔ㄨ繃澶?({(max(zs) - min(zs)) * 1000:.1f} mm)锛岃鎵剁ǔ鏈烘鑷傚悗鍐嶉噰")

        avg_cam = (
            sum(p[0] for p in cam_pts) / len(cam_pts),
            sum(p[1] for p in cam_pts) / len(cam_pts),
            sum(p[2] for p in cam_pts) / len(cam_pts),
        )
        with self._lock:
            self._samples.append(
                SampleRecord(
                    joints_rad=joints_snap,
                    p_base_override_m=None,
                    p_cam_m=avg_cam,
                    captured_at=time.strftime("%H:%M:%S"),
                )
            )
            self._recompute_locked()
            self._persist_samples_locked()
        return self.get_status()

    def undo_sample(self) -> dict[str, Any]:
        with self._lock:
            if self._samples:
                self._samples.pop()
                self._recompute_locked()
                self._persist_samples_locked()
        return self.get_status()

    def delete_sample(self, index_1based: int) -> dict[str, Any]:
        with self._lock:
            idx = int(index_1based) - 1
            if 0 <= idx < len(self._samples):
                self._samples.pop(idx)
                self._recompute_locked()
                self._persist_samples_locked()
        return self.get_status()

    def clear_samples(self) -> dict[str, Any]:
        with self._lock:
            self._samples.clear()
            self._sample_errors_mm = []
            self._calib_error = None
            self._persist_samples_locked()
        return self.get_status()

    def save_calibration(self, *, allow_high_rms: bool = False) -> dict[str, Any]:
        with self._lock:
            if len(self._samples) < 4:
                raise ValueError(f"鑷冲皯闇€瑕侀噰闆?4 涓珛浣撳垎甯冪偣锛堟帹鑽?8~10 涓級锛屽綋鍓嶄粎 {len(self._samples)} 涓?)
            self._recompute_locked()
            if self._calib is None:
                raise ValueError(f"鏍囧畾姹傝В澶辫触: {self._calib_error}")
            rms_mm = self._calib.rms_error_m * 1000.0
            if rms_mm > self.max_rms_mm and not allow_high_rms:
                raise ValueError(
                    f"RMS 璇樊 {rms_mm:.2f} mm 瓒呰繃涓婇檺 {self.max_rms_mm:.1f} mm锛涜鍒犻櫎寮傚父鐐规垨琛ュ厖绔嬩綋鍒嗗竷鏍锋湰"
                )
            self._calib.to_yaml(self.output_path)
            self._saved_path = str(self.output_path)
        return self.get_status()


INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Gemini 336L 浣庡欢杩熷疄鏃剁敾闈?& PiPER 鐪煎湪鎵嬪鏍囧畾</title>
<style>
  :root { --bg:#0f1419; --card:#18202a; --border:#2a3646; --text:#e6edf3; --muted:#93a4b8; --green:#2ecc71; --blue:#3b82f6; --amber:#f59e0b; --red:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:12px 18px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#121922; }
  header h1 { margin:0; font-size:17px; }
  .badge { font-size:12px; padding:3px 9px; border-radius:999px; background:#143624; color:var(--green); border:1px solid #1e5b3a; }
  .layout { display:grid; grid-template-columns: minmax(480px, 1.35fr) minmax(340px, 1fr); gap:14px; padding:14px; max-width:1440px; margin:0 auto; }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .video-wrap { position:relative; background:#000; border-radius:8px; overflow:hidden; min-height:360px; }
  .video-wrap img { width:100%; display:block; }
  .tip { font-size:12px; color:var(--muted); margin-top:8px; line-height:1.5; }
  .kv { display:grid; grid-template-columns: 115px 1fr; gap:6px 10px; font-size:13px; margin-bottom:10px; }
  .k { color:var(--muted); }
  .v { font-family:ui-monospace,Consolas,monospace; word-break:break-all; }
  .btns { display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }
  button { border:0; border-radius:7px; padding:9px 14px; font-size:13px; font-weight:600; cursor:pointer; color:#fff; }
  .btn-primary { background:var(--blue); flex:1; }
  .btn-save { background:#16a34a; flex:1; }
  .btn-warn { background:#475569; }
  .btn-danger { background:#b91c1c; }
  .msg { min-height:22px; font-size:13px; margin:6px 0; padding:6px 10px; border-radius:6px; background:#10161e; border:1px solid var(--border); }
  .msg.ok { color:var(--green); border-color:#1e5b3a; }
  .msg.err { color:#fca5a5; border-color:#7f1d1d; }
  table { width:100%; border-collapse:collapse; font-size:12px; font-family:ui-monospace,Consolas,monospace; margin-top:8px; }
  th, td { padding:5px 6px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-family:inherit; }
  .err-high { color:var(--red); font-weight:700; }
  .err-mid { color:var(--amber); font-weight:700; }
  .err-low { color:var(--green); }
  .del-btn { background:transparent; color:var(--muted); border:1px solid var(--border); padding:2px 6px; font-size:11px; }
  .offset-row { display:flex; gap:6px; align-items:center; font-size:12px; color:var(--muted); margin-top:8px; }
  .offset-row input { width:68px; background:#0f1419; color:var(--text); border:1px solid var(--border); border-radius:5px; padding:4px 6px; font-family:monospace; }
</style>
</head>
<body>
<header>
  <h1>Orbbec Gemini 336L 浣庡欢杩熷疄鏃堕瑙?&amp; PiPER 鐪煎湪鎵嬪鏍囧畾</h1>
  <span class="badge">READ-ONLY CAN锛堥浂缂撳啿浣庡欢杩燂級</span>
</header>
<div class="layout">
  <div class="card">
    <div class="video-wrap"><img id="stream" alt="Gemini 336L Live Stream" /></div>
    <div class="tip">
      <b>閲囩偣瑕佺偣锛?~10 涓珛浣撶偣锛屽凡鑷姩寮€鍚浂缂撳啿瀹炴椂鎷夋祦锛夛細</b><br/>
      1. 鏈烘鑷傚浜庢嫋鍔ㄧず鏁?澶辫兘鎬侊紝澶圭埅绋冲浐澶逛綇 <b>ArUco ID:0</b>锛岃鐮佹闈㈡湞鍚戠浉鏈轰笖涓嶈鏈烘鑷傞伄鎸°€?br/>
      2. 瑕嗙洊宸ヤ綔绌洪棿 <b>宸?鍙炽€佽繎/杩溿€佷綆/涓?楂?/b>锛堝挨鍏惰ˉ鍑犱釜闈犺繎妗岄潰鐨勪綆浣嶇偣涓庡乏鍙充袱渚х偣锛夈€?br/>
      3. 鍋滅ǔ鍚庣偣鍙充晶 <b>閲囬泦褰撳墠鐐?/b>锛堟垨鎸夐敭鐩?<b>绌烘牸閿?/b>锛夈€傝嫢鏌愮偣娈嬪樊寮傚父澶х洿鎺ョ偣 脳 鍒犻櫎銆?br/>
      4. 婊℃剰鍚庣偣缁胯壊鎸夐挳淇濆瓨 <code>hand_eye.yaml</code>锛屽苟瀵圭収妗岄潰 <b>ID:1</b> 鐨勫疄鏃?<code>B(x,y,z)</code> 楠岃瘉 <code>z 鈮?0.00~0.02 m</code>锛?    </div>
  </div>
  <div class="card">
    <div class="kv">
      <div class="k">鐩爣鐮?ID:0</div><div class="v" id="m0">-</div>
      <div class="k">妗岄潰鐮?ID:1</div><div class="v" id="m1">-</div>
      <div class="k">PiPER 鎸囧皷 FK</div><div class="v" id="fk">-</div>
      <div class="k">鍏宠妭瑙?(deg)</div><div class="v" id="joints">-</div>
      <div class="k">澶圭埅褰撳墠瀹藉害</div><div class="v" id="grip">-</div>
      <div class="k">瀹炴椂 RMS 璇樊</div><div class="v" id="rms">闇€鑷冲皯 4 鐐?/div>
      <div class="k">鐩告満搴曞骇浣嶇疆</div><div class="v" id="cam_orig">-</div>
      <div class="k">淇濆瓨璺緞</div><div class="v" id="out_path">-</div>
    </div>

    <div class="offset-row">
      <span>鐮佺浉瀵规寚灏栧亸绉?mm) X/Y/Z:</span>
      <input id="ox" type="number" step="1" value="0" />
      <input id="oy" type="number" step="1" value="0" />
      <input id="oz" type="number" step="1" value="0" />
      <button class="btn-warn" style="padding:5px 9px;font-size:12px" onclick="applyOffset()">搴旂敤</button>
    </div>

    <div class="btns">
      <button class="btn-primary" id="btnCap" onclick="captureSample()">閲囬泦褰撳墠鐐?(Space)</button>
      <button class="btn-save" id="btnSave" onclick="saveCalib()">淇濆瓨 hand_eye.yaml</button>
    </div>
    <div class="btns" style="margin-top:0">
      <button class="btn-warn" onclick="undoSample()">鎾ら攢涓婁竴鐐?/button>
      <button class="btn-danger" onclick="clearSamples()">娓呯┖閲嶆潵</button>
    </div>
    <div class="msg" id="msg">灏辩华锛氭嫋鍔ㄦ満姊拌噦鍋滅ǔ鍚庣偣鍑烩€滈噰闆嗗綋鍓嶇偣鈥?/div>

    <table>
      <thead><tr><th>#</th><th>p_base (m)</th><th>p_cam (m)</th><th>娈嬪樊</th><th></th></tr></thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
</div>

<script>
// Zero-buffer single-flight frame fetcher: never queues stale TCP MJPEG frames!
const imgEl = document.getElementById('stream');
let prevObjUrl = null;
async function frameLoop() {
  while (true) {
    try {
      const resp = await fetch('/frame.jpg?t=' + Date.now(), {cache: 'no-store'});
      if (resp.ok) {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        await new Promise((resolve) => {
          imgEl.onload = resolve;
          imgEl.onerror = resolve;
          imgEl.src = url;
        });
        if (prevObjUrl) URL.revokeObjectURL(prevObjUrl);
        prevObjUrl = url;
      } else {
        await new Promise(r => setTimeout(r, 80));
      }
    } catch (e) {
      await new Promise(r => setTimeout(r, 150));
    }
  }
}
frameLoop();

let offsetLoaded = false;
function setMsg(text, cls) {
  const el = document.getElementById('msg');
  el.textContent = text;
  el.className = 'msg ' + (cls || '');
}
async function postJson(url, body) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body || {})});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || ('HTTP ' + r.status));
  return j;
}
function render(st) {
  const m0 = st.markers && st.markers[String(st.marker_id)];
  const m1 = st.markers && st.markers['1'];
  document.getElementById('m0').textContent = m0 && m0.p_cam_m
    ? `OK  cam=(${m0.p_cam_m.map(x=>x.toFixed(3)).join(', ')})m` + (m0.p_base_est_m ? `  base=(${m0.p_base_est_m.map(x=>x.toFixed(3)).join(', ')})m` : '')
    : '鏈娴嬪埌鎴栨繁搴︽棤鏁?;
  document.getElementById('m1').textContent = m1 && m1.p_cam_m
    ? `cam=(${m1.p_cam_m.map(x=>x.toFixed(3)).join(', ')})m` + (m1.p_base_est_m ? ` -> base=(${m1.p_base_est_m.map(x=>x.toFixed(3)).join(', ')})m` : '')
    : '-';
  document.getElementById('fk').textContent = st.fk_tip_m ? `(${st.fk_tip_m.map(x=>x.toFixed(4)).join(', ')}) m` : (st.can_error || 'CAN 鏃犳暟鎹?);
  document.getElementById('joints').textContent = st.joints_deg ? st.joints_deg.join(', ') : '-';
  document.getElementById('grip').textContent = st.gripper_mm !== null ? `${st.gripper_mm} mm` : '-';
  document.getElementById('out_path').textContent = st.saved_path ? `${st.saved_path} (宸蹭繚瀛?` : st.output_path;

  if (!offsetLoaded && st.tip_offset_mm) {
    document.getElementById('ox').value = st.tip_offset_mm[0];
    document.getElementById('oy').value = st.tip_offset_mm[1];
    document.getElementById('oz').value = st.tip_offset_mm[2];
    offsetLoaded = true;
  }

  const rmsEl = document.getElementById('rms');
  if (st.calib_error) {
    rmsEl.textContent = '鏃犳硶姹傝В: ' + st.calib_error;
    rmsEl.className = 'v err-high';
  } else if (st.calib && st.samples.length >= 4) {
    const r = st.calib.rms_error_mm;
    rmsEl.textContent = `${r.toFixed(2)} mm (鏍锋湰 ${st.samples.length} 涓紝闃堝€?<= ${st.max_rms_mm} mm)`;
    rmsEl.className = 'v ' + (r <= 8 ? 'err-low' : (r <= st.max_rms_mm ? 'err-mid' : 'err-high'));
  } else if (st.calib) {
    rmsEl.textContent = `宸插姞杞藉巻鍙叉爣瀹?(RMS ${st.calib.rms_error_mm.toFixed(2)} mm)`;
    rmsEl.className = 'v err-low';
  } else {
    rmsEl.textContent = `褰撳墠 ${st.samples.length} 鐐癸紙闇€ >= 4 鐐癸紝鎺ㄨ崘 8~10 鐐癸級`;
    rmsEl.className = 'v';
  }

  document.getElementById('cam_orig').textContent = st.calib && st.calib.camera_origin_in_base_m
    ? `(${st.calib.camera_origin_in_base_m.map(x=>x.toFixed(3)).join(', ')}) m` : '-';

  const tb = document.getElementById('tbody');
  tb.innerHTML = '';
  for (const s of st.samples) {
    const tr = document.createElement('tr');
    let cls = '';
    if (s.error_mm !== null) cls = s.error_mm > 12 ? 'err-high' : (s.error_mm > 7 ? 'err-mid' : 'err-low');
    tr.innerHTML = `<td>${s.index}</td><td>(${s.p_base_m.map(x=>x.toFixed(3)).join(',')})</td>` +
      `<td>(${s.p_cam_m.map(x=>x.toFixed(3)).join(',')})</td>` +
      `<td class="${cls}">${s.error_mm !== null ? s.error_mm.toFixed(1)+'mm' : '-'}</td>` +
      `<td><button class="del-btn" onclick="delSample(${s.index})">脳</button></td>`;
    tb.appendChild(tr);
  }
}
async function poll() {
  try {
    const r = await fetch('/api/status', {cache: 'no-store'});
    render(await r.json());
  } catch (e) {}
}
async function captureSample() {
  try {
    setMsg('姝ｅ湪閲囬泦 3 甯у潎鍊?..', '');
    const st = await postJson('/api/capture');
    render(st);
    setMsg(`宸查噰闆嗙 ${st.samples.length} 涓偣锛乣, 'ok');
  } catch (e) { setMsg('閲囬泦澶辫触: ' + e.message, 'err'); }
}
async function undoSample() {
  try { render(await postJson('/api/undo')); setMsg('宸叉挙閿€涓婁竴鐐?, ''); }
  catch (e) { setMsg(e.message, 'err'); }
}
async function delSample(idx) {
  try { render(await postJson('/api/delete', {index: idx})); setMsg(`宸插垹闄ょ ${idx} 鐐筦, ''); }
  catch (e) { setMsg(e.message, 'err'); }
}
async function clearSamples() {
  if (!confirm('纭娓呯┖鍏ㄩ儴宸查噰鏍锋湰锛?)) return;
  try { render(await postJson('/api/clear')); setMsg('宸叉竻绌烘墍鏈夋牱鏈?, ''); }
  catch (e) { setMsg(e.message, 'err'); }
}
async function applyOffset() {
  const vals = [parseFloat(ox.value)||0, parseFloat(oy.value)||0, parseFloat(oz.value)||0];
  try { render(await postJson('/api/config', {tip_offset_mm: vals})); setMsg(`宸插簲鐢ㄥ亸绉?(${vals.join(', ')}) mm`, 'ok'); }
  catch (e) { setMsg(e.message, 'err'); }
}
async function saveCalib() {
  try {
    const st = await postJson('/api/save', {});
    render(st);
    setMsg(`鏍囧畾宸蹭繚瀛樿嚦 ${st.saved_path} (RMS=${st.calib.rms_error_mm.toFixed(2)} mm)`, 'ok');
  } catch (e) { setMsg('淇濆瓨澶辫触: ' + e.message, 'err'); }
}
document.addEventListener('keydown', (ev) => {
  if (ev.code === 'Space' && ev.target.tagName !== 'INPUT') {
    ev.preventDefault();
    captureSample();
  }
});
setInterval(poll, 300);
poll();
</script>
</body>
</html>
"""


class WebCalibServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], state: CalibrationWebState) -> None:
        self.state = state
        super().__init__(addr, WebCalibHandler)


class WebCalibHandler(BaseHTTPRequestHandler):
    server: WebCalibServer

    def setup(self) -> None:
        super().setup()
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, code: HTTPStatus, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(int(code))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            body = INDEX_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.server.state.get_status())
            return
        if path == "/frame.jpg":
            jpg, _ = self.server.state.get_jpeg()
            if jpg is None:
                self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "camera warming up")
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(jpg)
            return
        if path == "/stream.mjpg":
            self.send_response(HTTPStatus.OK)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_seq = -1
            try:
                while True:
                    jpg, seq = self.server.state.get_jpeg()
                    if jpg is not None and seq != last_seq:
                        last_seq = seq
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode("ascii")
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                        self.wfile.flush()
                    else:
                        time.sleep(0.015)
            except (BrokenPipeError, ConnectionResetError, OSError):
                return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = self._read_json()
            if path == "/api/capture":
                self._send_json(HTTPStatus.OK, self.server.state.capture_sample())
                return
            if path == "/api/undo":
                self._send_json(HTTPStatus.OK, self.server.state.undo_sample())
                return
            if path == "/api/delete":
                self._send_json(HTTPStatus.OK, self.server.state.delete_sample(int(body.get("index", 0))))
                return
            if path == "/api/clear":
                self._send_json(HTTPStatus.OK, self.server.state.clear_samples())
                return
            if path == "/api/config":
                self._send_json(HTTPStatus.OK, self.server.state.set_config(body))
                return
            if path == "/api/save":
                self._send_json(
                    HTTPStatus.OK,
                    self.server.state.save_calibration(allow_high_rms=bool(body.get("allow_high_rms", False))),
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"unknown path: {path}"})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Low-latency Gemini 336L preview & Eye-to-Hand calibration Web UI.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    parser.add_argument("--can-channel", default="can0")
    parser.add_argument("--marker-id", type=int, default=0)
    parser.add_argument("--max-rms-mm", type=float, default=15.0)
    parser.add_argument("--output", type=Path, default=Path.home() / "roboguide-piper" / "hand_eye.yaml")
    parser.add_argument("--samples-file", type=Path, default=Path("/tmp/web_calibrate_samples.json"))
    args = parser.parse_args(argv)

    state = CalibrationWebState(
        can_channel=args.can_channel,
        marker_id=args.marker_id,
        output_path=args.output,
        samples_file=args.samples_file,
        max_rms_mm=args.max_rms_mm,
    )
    state.start()
    server = WebCalibServer((args.host, args.port), state)

    def _handle_sig(_signum: int, _frame: object) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _handle_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_sig)

    print(f"Low-latency preview & calibration UI running at http://{args.host}:{args.port}/ (output={args.output})", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        state.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
