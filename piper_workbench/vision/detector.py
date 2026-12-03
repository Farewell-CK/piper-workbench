"""Pluggable 2-D object detectors (OpenAI-compat VLM, HSV color blob, ArUco, Mock)."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol

from .camera import MockRgbdCamera, RgbdFrame


@dataclass(frozen=True)
class Detection2D:
    """Single localized target in RGB image pixel coordinates."""

    label: str
    u_px: float
    v_px: float
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    yaw_rad: float = 0.0
    estimated_width_m: float | None = None
    source: str = "unknown"

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "u_px": round(self.u_px, 2),
            "v_px": round(self.v_px, 2),
            "bbox_xyxy": [round(v, 2) for v in self.bbox_xyxy],
            "confidence": round(self.confidence, 4),
            "yaw_rad": round(self.yaw_rad, 4),
            "estimated_width_m": round(self.estimated_width_m, 4) if self.estimated_width_m is not None else None,
            "source": self.source,
        }


class ObjectDetector(Protocol):
    """Protocol for 2-D target localization from an aligned :class:`RgbdFrame`."""

    detector_name: str

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        """Locate ``target_query`` in ``frame``, returning None if absent/low confidence."""


class MockObjectDetector:
    """Deterministic detector paired with :class:`MockRgbdCamera` for offline E2E."""

    detector_name: str = "mock"

    def __init__(self, mock_camera: MockRgbdCamera) -> None:
        self._camera = mock_camera

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        q = target_query.strip().lower()
        for name, obj in self._camera.scene_objects.items():
            if q == name.lower() or q in name.lower() or name.lower() in q:
                p_cam = self._camera.hand_eye.base_point_to_cam(obj["xyz_base"])
                u, v = frame.intrinsics.project(p_cam)
                half_px = max(8.0, (obj.get("width_m", 0.04) * frame.intrinsics.fx) / (2.0 * p_cam[2]))
                return Detection2D(
                    label=name,
                    u_px=u,
                    v_px=v,
                    bbox_xyxy=(u - half_px, v - half_px, u + half_px, v + half_px),
                    confidence=0.98,
                    yaw_rad=float(obj.get("yaw_rad", 0.0)),
                    estimated_width_m=float(obj.get("width_m", 0.04)),
                    source=self.detector_name,
                )
        return None


class ArucoMarkerDetector:
    """Detect ``aruco:<id>`` markers using OpenCV ``DICT_4X4_50`` (hand-eye & tray handover)."""

    detector_name: str = "aruco"

    def __init__(self, *, dictionary_name: str = "DICT_4X4_50") -> None:
        self.dictionary_name = dictionary_name

    def detect_marker_id(self, frame: RgbdFrame, marker_id: int) -> Detection2D | None:
        if frame.rgb_bgr is None:
            return None
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("opencv-python-headless is required for ArUco detection") from exc

        dict_const = getattr(cv2.aruco, self.dictionary_name, cv2.aruco.DICT_4X4_50)
        aruco_dict = cv2.aruco.getPredefinedDictionary(dict_const)
        params = cv2.aruco.DetectorParameters()
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            corners, ids, _ = detector.detectMarkers(frame.rgb_bgr)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(frame.rgb_bgr, aruco_dict, parameters=params)

        if ids is None:
            return None
        for idx, found_id in enumerate(ids.flatten()):
            if int(found_id) == int(marker_id):
                pts = corners[idx][0]  # shape (4, 2)
                u = float(pts[:, 0].mean())
                v = float(pts[:, 1].mean())
                x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
                x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())
                dx = float(pts[1][0] - pts[0][0])
                dy = float(pts[1][1] - pts[0][1])
                yaw = math.atan2(dy, dx)
                return Detection2D(
                    label=f"aruco:{marker_id}",
                    u_px=u,
                    v_px=v,
                    bbox_xyxy=(x1, y1, x2, y2),
                    confidence=0.99,
                    yaw_rad=yaw,
                    estimated_width_m=None,
                    source=self.detector_name,
                )
        return None

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        m = re.fullmatch(r"aruco[:_#-](\d+)", target_query.strip().lower())
        if not m:
            return None
        return self.detect_marker_id(frame, int(m.group(1)))


# Default HSV ranges (OpenCV H in [0..179], S,V in [0..255]) for Day-1 color-block testing.
_COLOR_HSV_RANGES: dict[str, list[tuple[tuple[int, int, int], tuple[int, int, int]]]] = {
    "red": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (179, 255, 255))],
    "orange": [((11, 140, 100), (26, 255, 255))],
    "yellow": [((25, 90, 80), (35, 255, 255))],
    "green": [((36, 70, 60), (85, 255, 255))],
    "blue": [((95, 90, 60), (130, 255, 255))],
}

_CN_COLOR_ALIASES: dict[str, str] = {
    "红": "red",
    "橙": "orange",
    "黄": "yellow",
    "绿": "green",
    "蓝": "blue",
}


class ColorBlobDetector:
    """Fast (<5ms), 100% offline HSV color-blob detector for Day-1 tabletop grasping tests."""

    detector_name: str = "color_blob"

    def __init__(self, *, min_area_px: int = 180) -> None:
        self.min_area_px = int(min_area_px)

    def _match_color_key(self, target_query: str) -> str | None:
        q = target_query.strip().lower()
        for key in _COLOR_HSV_RANGES:
            if key in q:
                return key
        for cn, key in _CN_COLOR_ALIASES.items():
            if cn in q:
                return key
        return None

    def detect_candidates(self, frame: RgbdFrame, target_query: str, *, max_candidates: int = 8) -> list[Detection2D]:
        if frame.rgb_bgr is None:
            return []
        color_key = self._match_color_key(target_query)
        if color_key is None:
            return []

        import cv2  # type: ignore[import-not-found]
        import numpy as np  # type: ignore[import-not-found]

        hsv = cv2.cvtColor(frame.rgb_bgr, cv2.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in _COLOR_HSV_RANGES[color_key]:
            part = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            mask = cv2.bitwise_or(mask, part)

        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []

        ranked = sorted(contours, key=cv2.contourArea, reverse=True)
        out: list[Detection2D] = []
        for cnt in ranked:
            area = float(cv2.contourArea(cnt))
            if area < self.min_area_px:
                break
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), angle_deg = rect
            x, y, bw, bh = cv2.boundingRect(cnt)
            yaw_rad = math.radians(angle_deg) if rw < rh else math.radians(angle_deg + 90.0)
            out.append(
                Detection2D(
                    label=target_query,
                    u_px=float(cx),
                    v_px=float(cy),
                    bbox_xyxy=(float(x), float(y), float(x + bw), float(y + bh)),
                    confidence=min(0.95, 0.65 + min(0.30, area / 4000.0)),
                    yaw_rad=yaw_rad,
                    estimated_width_m=None,
                    source=f"{self.detector_name}:{color_key}",
                )
            )
            if len(out) >= max_candidates:
                break
        return out

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        cands = self.detect_candidates(frame, target_query, max_candidates=1)
        return cands[0] if cands else None


def _encode_bgr_to_jpeg_base64(rgb_bgr: Any, *, max_side: int = 768) -> tuple[str, int, int]:
    """Encode BGR numpy image to compact base64 JPEG (prefers PIL or cv2)."""
    try:
        from PIL import Image  # type: ignore[import-not-found]

        rgb = rgb_bgr[:, :, ::-1]
        img = Image.fromarray(rgb)
        w, h = img.size
        if max(w, h) > max_side:
            scale = max_side / float(max(w, h))
            img = img.resize((int(round(w * scale)), int(round(h * scale))))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii"), w, h
    except ImportError:
        import cv2  # type: ignore[import-not-found]

        h, w = rgb_bgr.shape[:2]
        ok, encoded = cv2.imencode(".jpg", rgb_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("failed to JPEG-encode frame for VLM")
        return base64.b64encode(encoded.tobytes()).decode("ascii"), w, h


def _extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("VLM response did not decode to a JSON object")
    return parsed


class OpenAICompatVlmDetector:
    """Open-vocabulary VLM detector compatible with Qwen3-VL / OpenAI Chat Completions."""

    detector_name: str = "vlm_http"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 45.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout_s = float(timeout_s)

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        if frame.rgb_bgr is None:
            return None
        b64, orig_w, orig_h = _encode_bgr_to_jpeg_base64(frame.rgb_bgr)

        prompt = (
            f"Locate the exact object described as: '{target_query}'. "
            "Return ONLY a single JSON object (no markdown, no explanation) with keys: "
            '{"found": true, "bbox_1000": [xmin, ymin, xmax, ymax], "yaw_deg": 0.0, "confidence": 0.95}. '
            "IMPORTANT: bbox_1000 must be a tight box around ONLY the target object using "
            "[xmin, ymin, xmax, ymax] (horizontal X first, vertical Y second), each in [0, 1000] "
            "where (0,0) is top-left and (1000,1000) is bottom-right. "
            "yaw_deg (in [-90, 90]) is the angle of the NARROW pinch axis connecting the two opposite "
            "long sides where parallel gripper fingers should close: "
            "0 = horizontal left-right, +45 = bottom-left to top-right, "
            "-45 = top-left to bottom-right, 90 = vertical top-bottom (0 if round). "
            'If the object is not visible, return {"found": false}.'
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 500,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        api_key = os.environ.get(self.api_key_env, "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        url = f"{self.base_url}/chat/completions" if not self.base_url.endswith("/chat/completions") else self.base_url
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"VLM endpoint {url} request failed: {exc}") from exc

        content = body["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        parsed = _extract_json_object(str(content))
        if not parsed.get("found"):
            return None

        box = parsed.get("bbox_1000") or parsed.get("bbox")
        if not isinstance(box, list) or len(box) != 4:
            return None
        bx1, by1, bx2, by2 = (float(v) for v in box)
        # Auto-handle [0..1] vs [0..1000] normalization
        scale_x = float(orig_w) if max(bx1, bx2) <= 1.05 else float(orig_w) / 1000.0
        scale_y = float(orig_h) if max(by1, by2) <= 1.05 else float(orig_h) / 1000.0
        x1, x2 = max(0.0, bx1 * scale_x), min(float(orig_w - 1), bx2 * scale_x)
        y1, y2 = max(0.0, by1 * scale_y), min(float(orig_h - 1), by2 * scale_y)
        if x2 <= x1 or y2 <= y1:
            return None

        return Detection2D(
            label=target_query,
            u_px=0.5 * (x1 + x2),
            v_px=0.5 * (y1 + y2),
            bbox_xyxy=(x1, y1, x2, y2),
            confidence=float(parsed.get("confidence", 0.85)),
            yaw_rad=math.radians(float(parsed.get("yaw_deg", 0.0))),
            estimated_width_m=None,
            source=f"{self.detector_name}:{self.model}",
        )


class CompositeDetector:
    """Routes ``aruco:<id>`` to ArUco detector and semantic labels to primary detector."""

    def __init__(
        self,
        primary: ObjectDetector,
        *,
        aruco: ArucoMarkerDetector | None = None,
    ) -> None:
        self.primary = primary
        self.aruco = aruco or ArucoMarkerDetector()
        self.detector_name = f"composite({primary.detector_name}+aruco)"

    def detect(self, frame: RgbdFrame, target_query: str) -> Detection2D | None:
        if target_query.strip().lower().startswith("aruco"):
            return self.aruco.detect(frame, target_query)
        return self.primary.detect(frame, target_query)

    def detect_candidates(self, frame: RgbdFrame, target_query: str, *, max_candidates: int = 8) -> list[Detection2D]:
        if target_query.strip().lower().startswith("aruco"):
            d = self.aruco.detect(frame, target_query)
            return [d] if d is not None else []
        fn = getattr(self.primary, "detect_candidates", None)
        if callable(fn):
            return list(fn(frame, target_query, max_candidates=max_candidates))
        d = self.primary.detect(frame, target_query)
        return [d] if d is not None else []
