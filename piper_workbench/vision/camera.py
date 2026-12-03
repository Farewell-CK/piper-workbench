"""RGB-D camera abstractions for Orbbec Gemini 336L (``pyorbbecsdk2``) and Mock testing."""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Protocol

from .hand_eye import HandEyeCalibration, default_mock_hand_eye

LOG = logging.getLogger("roboguide.piper_camera")


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole RGB-aligned depth camera intrinsics (pixels)."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    def project(self, p_cam: tuple[float, float, float]) -> tuple[float, float]:
        """Project 3-D camera point ``(Xc, Yc, Zc)`` (m) to pixel ``(u, v)``."""
        xc, yc, zc = p_cam
        if zc <= 1e-6:
            raise ValueError(f"cannot project point behind camera (Zc={zc})")
        return (self.fx * (xc / zc) + self.cx, self.fy * (yc / zc) + self.cy)

    def deproject(self, u_px: float, v_px: float, depth_m: float) -> tuple[float, float, float]:
        """Back-project pixel ``(u, v)`` and metric depth ``Z`` (m) to ``(Xc, Yc, Zc)``."""
        if not math.isfinite(depth_m) or depth_m <= 0.0:
            raise ValueError(f"invalid metric depth: {depth_m}")
        xc = (float(u_px) - self.cx) * depth_m / self.fx
        yc = (float(v_px) - self.cy) * depth_m / self.fy
        return (xc, yc, float(depth_m))

    def as_dict(self) -> dict[str, object]:
        """Serialize intrinsics to JSON-safe dict."""
        return {
            "fx": round(self.fx, 3),
            "fy": round(self.fy, 3),
            "cx": round(self.cx, 3),
            "cy": round(self.cy, 3),
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class RgbdFrame:
    """Synchronized, pixel-aligned RGB (BGR uint8 HxWx3) + Depth (float32 metres HxW)."""

    rgb_bgr: Any  # numpy ndarray (H, W, 3) uint8
    depth_m: Any  # numpy ndarray (H, W) float32
    intrinsics: CameraIntrinsics
    timestamp_ns: int
    source: str


def deproject_pixel_to_3d(
    u_px: float,
    v_px: float,
    depth_m: Any,
    intrinsics: CameraIntrinsics,
    *,
    window_px: int = 5,
    min_depth_m: float = 0.12,
    max_depth_m: float = 2.0,
) -> tuple[float, float, float]:
    """Robustly sample median metric depth around ``(u, v)`` and deproject to camera 3-D.

    Rejects zero/NaN/out-of-range Gemini 336L depth holes fail-closed.
    """
    h = int(intrinsics.height)
    w = int(intrinsics.width)
    u_i = int(round(u_px))
    v_i = int(round(v_px))
    if not (0 <= u_i < w and 0 <= v_i < h):
        raise ValueError(f"pixel ({u_px:.1f}, {v_px:.1f}) outside image bounds {w}x{h}")

    half = max(0, int(window_px) // 2)
    y0, y1 = max(0, v_i - half), min(h, v_i + half + 1)
    x0, x1 = max(0, u_i - half), min(w, u_i + half + 1)

    valid: list[float] = []
    for yy in range(y0, y1):
        row = depth_m[yy]
        for xx in range(x0, x1):
            val = float(row[xx])
            if math.isfinite(val) and min_depth_m <= val <= max_depth_m:
                valid.append(val)

    if not valid:
        raise ValueError(
            f"no valid depth pixels in {window_px}x{window_px} window around ({u_i}, {v_i}) "
            f"within [{min_depth_m}, {max_depth_m}] m"
        )
    valid.sort()
    median_z = valid[len(valid) // 2]
    return intrinsics.deproject(u_px, v_px, median_z)


class CameraSource(Protocol):
    """Uniform RGB-D camera source consumed by :class:`VisionGraspPipeline`."""

    source_name: str

    def connect(self) -> None:
        """Open camera stream and verify frame availability."""

    def close(self) -> None:
        """Release camera device cleanly."""

    def is_connected(self) -> bool:
        """Return True if camera pipeline is ready to capture."""

    def capture(self) -> RgbdFrame:
        """Capture one pixel-aligned RGB + metric Depth frame."""


class OrbbecGeminiCamera:
    """Real Orbbec Gemini 336L RGB-D camera driver via ``pyorbbecsdk2``.

    Configures hardware/software Depth-to-Color alignment (``AlignFilter``) so
    every RGB pixel ``(u, v)`` indexes directly into the metric depth image.
    """

    source_name: str = "orbbec-gemini-336l"

    def __init__(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        warmup_frames: int = 14,
        timeout_ms: int = 4000,
        background_stream: bool = False,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.warmup_frames = int(warmup_frames)
        self.timeout_ms = int(timeout_ms)
        self.background_stream = bool(background_stream)
        self._pipeline: Any = None
        self._align_filter: Any = None
        self._intrinsics: CameraIntrinsics | None = None
        self._connected = False

        self._frame_lock = threading.Lock()
        self._latest_frame: RgbdFrame | None = None
        self._latest_seq: int = 0
        self._measured_fps: float = 0.0
        self._last_grab_error: str | None = None
        self._stop_event = threading.Event()
        self._grab_thread: threading.Thread | None = None

    def is_connected(self) -> bool:
        return self._connected and self._pipeline is not None

    def _select_color_profile(self, ob: Any, color_profiles: Any) -> Any:
        candidates = (
            (self.width, self.height, ob.OBFormat.RGB, self.fps),
            (self.width, self.height, ob.OBFormat.MJPG, self.fps),
            (self.width, self.height, ob.OBFormat.RGB, 30),
            (self.width, self.height, ob.OBFormat.MJPG, 30),
            (self.width, self.height, ob.OBFormat.RGB, 15),
            (self.width, self.height, ob.OBFormat.MJPG, 15),
            (848, 480, ob.OBFormat.RGB, 30),
            (640, 480, ob.OBFormat.RGB, 30),
            (640, 480, ob.OBFormat.RGB, 15),
        )
        for w, h, fmt, fps in candidates:
            try:
                return color_profiles.get_video_stream_profile(w, h, fmt, fps)
            except Exception:  # noqa: BLE001
                continue
        return color_profiles.get_default_video_stream_profile()

    def _select_depth_profile(self, ob: Any, depth_profiles: Any, *, match_fps: int) -> Any:
        # Prefer Gemini 336L native 848x480 Y16 (16:9, cleanly D2C-aligns to both 1280x720 and 848x480 Color)
        # strictly matching the selected Color FPS so enable_frame_sync() never stalls.
        preferred_res = (
            [(640, 480), (848, 480)]
            if (self.width <= 640 and self.height <= 480)
            else [(848, 480), (640, 480), (self.width, self.height)]
        )
        for fps in (match_fps, 15, 30):
            for w, h in preferred_res:
                try:
                    return depth_profiles.get_video_stream_profile(w, h, ob.OBFormat.Y16, fps)
                except Exception:  # noqa: BLE001
                    continue
        return depth_profiles.get_default_video_stream_profile()

    def connect(self) -> None:
        """Initialize Orbbec Gemini 336L synchronized Color + Depth pipeline."""
        try:
            import pyorbbecsdk as ob  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "pyorbbecsdk2 is not installed; install via `pip install pyorbbecsdk2` "
                "on the edge host or run with --camera mock"
            ) from exc

        pipeline = ob.Pipeline()
        config = ob.Config()

        color_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        color_profile = self._select_color_profile(ob, color_profiles)
        config.enable_stream(color_profile)

        depth_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        depth_profile = self._select_depth_profile(ob, depth_profiles, match_fps=int(color_profile.get_fps()))
        config.enable_stream(depth_profile)

        pipeline.enable_frame_sync()
        pipeline.start(config)

        align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)

        # Extract exact color camera intrinsics from device calibration
        cam_param = pipeline.get_camera_param()
        rgb_int = cam_param.rgb_intrinsic
        intrinsics = CameraIntrinsics(
            fx=float(rgb_int.fx),
            fy=float(rgb_int.fy),
            cx=float(rgb_int.cx),
            cy=float(rgb_int.cy),
            width=int(rgb_int.width),
            height=int(rgb_int.height),
        )

        self._pipeline = pipeline
        self._align_filter = align_filter
        self._intrinsics = intrinsics
        self._connected = True
        self._stop_event.clear()

        # Discard initial frames so auto-exposure and depth filter stabilize
        for _ in range(self.warmup_frames):
            try:
                pipeline.wait_for_frames(300)
            except Exception:  # noqa: BLE001
                break

        if self.background_stream:
            self._grab_thread = threading.Thread(
                target=self._background_grab_loop,
                name="gemini336l-grabber",
                daemon=True,
            )
            self._grab_thread.start()
            # Wait briefly for initial aligned frame so readiness reflects live frames
            deadline = time.monotonic() + (self.timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                with self._frame_lock:
                    if self._latest_frame is not None:
                        break
                time.sleep(0.03)

        LOG.info(
            "Connected Orbbec Gemini 336L (%dx%d@%dfps fx=%.1f fy=%.1f bg_cache=%s)",
            intrinsics.width,
            intrinsics.height,
            self.fps,
            intrinsics.fx,
            intrinsics.fy,
            self.background_stream,
        )

    def close(self) -> None:
        """Stop background grabber (if active) and Orbbec pipeline cleanly."""
        self._stop_event.set()
        self._connected = False
        if self._grab_thread is not None and self._grab_thread.is_alive():
            self._grab_thread.join(timeout=3.0)
        self._grab_thread = None
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except Exception:  # noqa: BLE001
                LOG.warning("Orbbec pipeline stop raised", exc_info=True)
            self._pipeline = None

    def _background_grab_loop(self) -> None:
        prev_t = time.monotonic()
        while not self._stop_event.is_set() and self._pipeline is not None:
            try:
                frame = self._capture_aligned_once(drain_stale=True)
            except Exception as exc:  # noqa: BLE001
                with self._frame_lock:
                    self._last_grab_error = str(exc)
                time.sleep(0.05)
                continue

            now = time.monotonic()
            dt = max(1e-3, now - prev_t)
            prev_t = now
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_seq += 1
                self._measured_fps = (
                    0.80 * self._measured_fps + 0.20 * (1.0 / dt)
                    if self._measured_fps > 0.0
                    else 1.0 / dt
                )
                self._last_grab_error = None

    def latest_frame(self) -> tuple[RgbdFrame | None, int, float]:
        """Return ``(latest_aligned_frame, sequence_number, measured_fps)`` without blocking."""
        with self._frame_lock:
            return self._latest_frame, self._latest_seq, self._measured_fps

    def _capture_aligned_once(self, *, drain_stale: bool) -> RgbdFrame:
        if self._pipeline is None or self._intrinsics is None:
            raise RuntimeError("OrbbecGeminiCamera is not connected")

        import numpy as np  # type: ignore[import-not-found]
        import pyorbbecsdk as ob  # type: ignore[import-not-found]

        # Non-blocking drain of stale queued frames so capture latency stays minimal
        if drain_stale:
            for _ in range(4):
                stale = self._pipeline.wait_for_frames(1)
                if stale is None:
                    break

        deadline = time.monotonic() + (self.timeout_ms / 1000.0)
        while time.monotonic() < deadline and not self._stop_event.is_set():
            frames = self._pipeline.wait_for_frames(250)
            if frames is None:
                continue
            if frames.get_color_frame() is None or frames.get_depth_frame() is None:
                continue
            aligned = self._align_filter.process(frames)
            if aligned is None:
                continue
            aligned_set = aligned.as_frame_set()
            color_frame = aligned_set.get_color_frame()
            depth_frame = aligned_set.get_depth_frame()
            if color_frame is None or depth_frame is None:
                continue

            cw, ch = color_frame.get_width(), color_frame.get_height()
            fmt = color_frame.get_format()
            raw_c = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
            if fmt == ob.OBFormat.RGB:
                rgb = raw_c.reshape((ch, cw, 3))
                rgb_bgr = rgb[:, :, ::-1].copy()
            elif fmt == ob.OBFormat.BGR:
                rgb_bgr = raw_c.reshape((ch, cw, 3)).copy()
            elif fmt == ob.OBFormat.MJPG:
                import cv2  # type: ignore[import-not-found]

                decoded = cv2.imdecode(raw_c, cv2.IMREAD_COLOR)
                if decoded is None:
                    continue
                rgb_bgr = decoded
            else:
                import cv2  # type: ignore[import-not-found]

                if fmt in (ob.OBFormat.YUYV, getattr(ob.OBFormat, "YUY2", ob.OBFormat.YUYV)):
                    rgb_bgr = cv2.cvtColor(raw_c.reshape((ch, cw, 2)), cv2.COLOR_YUV2BGR_YUY2)
                else:
                    raise RuntimeError(f"unsupported Orbbec color format: {fmt}")

            dw, dh = depth_frame.get_width(), depth_frame.get_height()
            depth_scale = float(depth_frame.get_depth_scale())
            unit_to_m = depth_scale * 0.001 if depth_scale >= 0.05 else depth_scale
            depth_raw = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((dh, dw))
            depth_m = depth_raw.astype(np.float32) * float(unit_to_m)

            intr = self._intrinsics
            if intr.width != cw or intr.height != ch:
                sx = cw / max(1, intr.width)
                sy = ch / max(1, intr.height)
                intr = CameraIntrinsics(
                    fx=intr.fx * sx,
                    fy=intr.fy * sy,
                    cx=intr.cx * sx,
                    cy=intr.cy * sy,
                    width=cw,
                    height=ch,
                )

            return RgbdFrame(
                rgb_bgr=rgb_bgr,
                depth_m=depth_m,
                intrinsics=intr,
                timestamp_ns=time.monotonic_ns(),
                source=self.source_name,
            )

        raise TimeoutError(f"timed out after {self.timeout_ms}ms waiting for aligned Gemini 336L frame")

    def capture(self) -> RgbdFrame:
        """Return latest aligned RGB-D frame (zero-copy from live cache when background_stream=True)."""
        if not self.is_connected() or self._intrinsics is None:
            raise RuntimeError("OrbbecGeminiCamera is not connected")
        if self.background_stream:
            deadline = time.monotonic() + (self.timeout_ms / 1000.0)
            while time.monotonic() < deadline:
                with self._frame_lock:
                    frame = self._latest_frame
                    err = self._last_grab_error
                if frame is not None:
                    age_s = (time.monotonic_ns() - frame.timestamp_ns) / 1e9
                    if age_s <= 3.0:
                        return frame
                time.sleep(0.02)
            raise TimeoutError(f"stale/missing Gemini 336L live cache frame (last_err={err})")
        return self._capture_aligned_once(drain_stale=True)


class MockRgbdCamera:
    """Synthetic RGB-D camera that projects known ``base_link`` tabletop objects.

    Exercises the exact same pixel-deprojection + hand-eye transform + IK math
    as the real Gemini 336L without requiring physical USB hardware.
    """

    source_name: str = "mock-gemini-336l"

    def __init__(
        self,
        *,
        hand_eye: HandEyeCalibration | None = None,
        scene_objects: dict[str, dict[str, Any]] | None = None,
        width: int = 640,
        height: int = 480,
    ) -> None:
        self.hand_eye = hand_eye or default_mock_hand_eye()
        self.intrinsics = CameraIntrinsics(
            fx=600.0,
            fy=600.0,
            cx=width / 2.0,
            cy=height / 2.0,
            width=width,
            height=height,
        )
        self.scene_objects: dict[str, dict[str, Any]] = scene_objects or {
            "red cube": {
                "xyz_base": (0.33, 0.10, 0.075),
                "color_bgr": (30, 30, 230),
                "width_m": 0.035,
                "yaw_rad": 0.25,
            },
            "blue bottle": {
                "xyz_base": (0.30, -0.12, 0.090),
                "color_bgr": (230, 60, 30),
                "width_m": 0.055,
                "yaw_rad": -0.40,
            },
            "green block": {
                "xyz_base": (0.36, 0.02, 0.070),
                "color_bgr": (40, 210, 40),
                "width_m": 0.030,
                "yaw_rad": 0.0,
            },
        }
        self._connected = False
        self._frame_lock = threading.Lock()
        self._latest_frame: RgbdFrame | None = None
        self._latest_seq: int = 0

    def connect(self) -> None:
        self._connected = True
        with self._frame_lock:
            self._latest_frame = self.capture()
            self._latest_seq += 1

    def close(self) -> None:
        self._connected = False
        with self._frame_lock:
            self._latest_frame = None

    def is_connected(self) -> bool:
        return self._connected

    def latest_frame(self) -> tuple[RgbdFrame | None, int, float]:
        """Return cached synthetic RGB-D frame for read-only preview tests."""
        if not self._connected:
            return None, 0, 0.0
        with self._frame_lock:
            if self._latest_frame is None:
                self._latest_frame = self.capture()
                self._latest_seq += 1
            return self._latest_frame, self._latest_seq, 15.0

    def capture(self) -> RgbdFrame:
        """Render a synthetic RGB-D image with exact projected object depths."""
        if not self._connected:
            raise RuntimeError("MockRgbdCamera is not connected")

        w, h = self.intrinsics.width, self.intrinsics.height
        try:
            import numpy as np  # type: ignore[import-not-found]

            # Neutral light gray tabletop background at z_table = 0.0 m -> cam Z ~ 0.78 m
            rgb = np.full((h, w, 3), 180, dtype=np.uint8)
            depth = np.full((h, w), 0.78, dtype=np.float32)
            for obj in self.scene_objects.values():
                p_cam = self.hand_eye.base_point_to_cam(obj["xyz_base"])
                u, v = self.intrinsics.project(p_cam)
                ui, vi = int(round(u)), int(round(v))
                rad = max(8, int(round((obj.get("width_m", 0.04) * self.intrinsics.fx) / (2.0 * p_cam[2]))))
                y0, y1 = max(0, vi - rad), min(h, vi + rad + 1)
                x0, x1 = max(0, ui - rad), min(w, ui + rad + 1)
                if y0 < y1 and x0 < x1:
                    rgb[y0:y1, x0:x1] = obj.get("color_bgr", (30, 30, 230))
                    depth[y0:y1, x0:x1] = float(p_cam[2])
            return RgbdFrame(
                rgb_bgr=rgb,
                depth_m=depth,
                intrinsics=self.intrinsics,
                timestamp_ns=time.monotonic_ns(),
                source=self.source_name,
            )
        except ImportError:
            # Pure-Python fallback when numpy is absent
            depth_grid = [[0.78] * w for _ in range(h)]
            for obj in self.scene_objects.values():
                p_cam = self.hand_eye.base_point_to_cam(obj["xyz_base"])
                u, v = self.intrinsics.project(p_cam)
                ui, vi = int(round(u)), int(round(v))
                for yy in range(max(0, vi - 6), min(h, vi + 7)):
                    for xx in range(max(0, ui - 6), min(w, ui + 7)):
                        depth_grid[yy][xx] = float(p_cam[2])
            return RgbdFrame(
                rgb_bgr=None,
                depth_m=depth_grid,
                intrinsics=self.intrinsics,
                timestamp_ns=time.monotonic_ns(),
                source=self.source_name,
            )
