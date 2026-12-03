"""Strictly read-only live preview HTTP server sharing ``PiperAdapter``'s camera instance.

Security & Control-Plane Isolation:
  - Bound separately via ``--preview-host`` / ``--preview-port`` while the control-plane
    API remains strictly on ``127.0.0.1:18210``.
  - Serves ONLY ``GET /``, ``GET /index.html``, ``GET /frame.jpg``, and ``GET /status``.
  - Rejects all mutating HTTP verbs (``POST``, ``PUT``, ``DELETE``, ``PATCH``) with 405.
  - Encodes annotated JPEG frames on demand (zero CPU cost when no viewer is connected).
"""

from __future__ import annotations

import io
import json
import logging
import math
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Protocol
from urllib.parse import parse_qs, urlsplit

from .kinematics import JOINT_NAMES
from .vision.camera import deproject_pixel_to_3d


class PreviewTarget(Protocol):
    """Minimal read-only interface required by ``PiperPreviewServer`` (RoboGuide-agnostic)."""

    vision: Any

    def state(self) -> dict[str, Any]: ...

    def vision_status(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class WorkspaceZone:
    """Metric 3-D planar polygon or arc in PiPER ``base_link`` projected onto the live preview."""

    zone_id: str
    label: str
    points_base: tuple[tuple[float, float, float], ...]
    color_bgr: tuple[int, int, int]
    thickness: int = 2
    fill_alpha: float = 0.0
    closed: bool = True
    outline_dark: bool = False
    label_anchor_base: tuple[float, float, float] | None = None
    label_offset_px: tuple[int, int] = (0, 0)
    label_scale_factor: float = 0.85

    def as_dict(self) -> dict[str, Any]:
        xs = [p[0] for p in self.points_base]
        ys = [p[1] for p in self.points_base]
        zs = [p[2] for p in self.points_base]
        return {
            "id": self.zone_id,
            "label": self.label,
            "x_m": [round(min(xs), 3), round(max(xs), 3)],
            "y_m": [round(min(ys), 3), round(max(ys), 3)],
            "z_plane_m": round(zs[0], 3) if zs else 0.0,
            "num_vertices": len(self.points_base),
            "closed": self.closed,
        }


def _build_default_workspace_zones() -> tuple[WorkspaceZone, ...]:
    """Build real-hardware-verified curved reachable zones in PiPER ``base_link``."""
    j1_lim = math.radians(147.0)

    # 1) Subtle 60 cm physical arm reach outer ring (+/-147 deg joint1 soft limits)
    full_ring = tuple(
        (0.60 * math.cos(a), 0.60 * math.sin(a), -0.012)
        for a in (-j1_lim + 2.0 * j1_lim * (i / 72.0) for i in range(73))
    )

    # 2) Inner wrist-fold dead zone around base (r < 14 cm)
    inner_dead = tuple(
        (0.14 * math.cos(a), 0.14 * math.sin(a), -0.012)
        for a in (-j1_lim + 2.0 * j1_lim * (i / 48.0) for i in range(49))
    )

    # 3) Verified tabletop usable sector (r: 14..56 cm, clear of left monitor/cables & right edge)
    a_right = math.asin(0.25 / 0.56)
    a_left = math.asin(-0.36 / 0.56)
    desk_sector = (
        tuple(
            (0.56 * math.cos(a), 0.56 * math.sin(a), -0.012)
            for a in (a_right + (a_left - a_right) * (i / 36.0) for i in range(37))
        )
        + ((0.16, -0.36, -0.012), (0.16, 0.25, -0.012))
    )

    # 4) Verified off-desk dog-basket crescent at z = -0.17 m (r <= 60 cm, y >= 0.40 m, 0 desk collision)
    y_front_out = math.sqrt(0.60**2 - 0.34**2)
    y_rear_out = math.sqrt(0.60**2 - 0.28**2)
    a_start = math.atan2(y_front_out, 0.34)
    a_end = math.atan2(y_rear_out, -0.28)
    off_desk_crescent = (
        ((0.34, 0.40, -0.17),)
        + tuple(
            (0.60 * math.cos(a), 0.60 * math.sin(a), -0.17)
            for a in (a_start + (a_end - a_start) * (i / 36.0) for i in range(37))
        )
        + ((-0.28, 0.40, -0.17),)
    )

    # 5) Generous outer dog parking guide box along desk right edge (z = -0.27 m)
    dog_bay = (
        (-0.32, 0.36, -0.27),
        (-0.32, 0.78, -0.27),
        (0.52, 0.78, -0.27),
        (0.52, 0.36, -0.27),
    )

    return (
        WorkspaceZone(
            zone_id="full_reach_ring",
            label="",
            points_base=full_ring,
            color_bgr=(170, 185, 200),
            thickness=1,
            fill_alpha=0.0,
            closed=False,
        ),
        WorkspaceZone(
            zone_id="inner_dead_zone",
            label="BASE (<14cm)",
            points_base=inner_dead,
            color_bgr=(80, 90, 255),
            thickness=2,
            fill_alpha=0.0,
            closed=False,
            label_anchor_base=(0.0, 0.0, 0.0),
            label_offset_px=(-52, -12),
            label_scale_factor=0.70,
        ),
        WorkspaceZone(
            zone_id="desk_usable_zone",
            label="DESK USABLE ZONE (14-56cm)",
            points_base=desk_sector,
            color_bgr=(245, 225, 50),
            thickness=2,
            fill_alpha=0.14,
            closed=True,
            outline_dark=True,
            label_anchor_base=(0.22, -0.05, -0.012),
            label_offset_px=(-130, 8),
            label_scale_factor=0.80,
        ),
        WorkspaceZone(
            zone_id="dog_parking_zone",
            label="DOG PARKING BAY",
            points_base=dog_bay,
            color_bgr=(30, 165, 255),
            thickness=2,
            fill_alpha=0.0,
            closed=True,
            outline_dark=False,
            label_anchor_base=(0.52, 0.56, -0.27),
            label_offset_px=(-75, -10),
            label_scale_factor=0.78,
        ),
        WorkspaceZone(
            zone_id="off_desk_drop_zone",
            label="OFF-DESK DROP (r<=60cm, z=-17cm)",
            points_base=off_desk_crescent,
            color_bgr=(70, 245, 130),
            thickness=2,
            fill_alpha=0.16,
            closed=True,
            outline_dark=True,
            label_anchor_base=(-0.28, 0.42, -0.17),
            label_offset_px=(-58, -12),
            label_scale_factor=0.74,
        ),
    )


DEFAULT_WORKSPACE_ZONES: tuple[WorkspaceZone, ...] = _build_default_workspace_zones()

LOG = logging.getLogger("roboguide.piper_preview")

PREVIEW_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PiPER + Gemini 336L 实时监控（只读）</title>
<style>
  :root { --bg:#0d1218; --card:#151d27; --border:#263344; --text:#e6edf3; --muted:#91a4ba; --green:#22c55e; --blue:#38bdf8; --amber:#f59e0b; --red:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { padding:10px 16px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:12px; background:#101720; flex-wrap:wrap; }
  header h1 { margin:0; font-size:16px; }
  .badges { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .badge { font-size:12px; padding:3px 9px; border-radius:999px; background:#143624; color:var(--green); border:1px solid #1e5b3a; font-weight:600; }
  .badge.warn { background:#3b260b; color:var(--amber); border-color:#784a10; }
  .badge.err { background:#3f1215; color:#fca5a5; border-color:#7f1d1d; }
  .q-sel { background:#0d1218; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:3px 8px; font-size:12px; }
  .layout { display:grid; grid-template-columns: minmax(520px, 1.65fr) minmax(300px, 1fr); gap:12px; padding:12px; max-width:1680px; margin:0 auto; }
  @media (max-width: 980px) { .layout { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px; }
  .video-wrap { background:#000; border-radius:8px; overflow:hidden; min-height:360px; display:flex; align-items:center; justify-content:center; }
  .video-wrap img, .video-wrap video { width:100%; height:auto; display:block; }
  .meta-bar { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:8px; font-family:ui-monospace,Consolas,monospace; }
  h2 { margin:0 0 8px 0; font-size:13px; color:var(--blue); text-transform:uppercase; letter-spacing:0.04em; border-bottom:1px solid var(--border); padding-bottom:5px; }
  .kv { display:grid; grid-template-columns: 105px 1fr; gap:5px 8px; font-size:12.5px; margin-bottom:12px; }
  .k { color:var(--muted); }
  .v { font-family:ui-monospace,Consolas,monospace; word-break:break-word; }
  .pill { display:inline-block; padding:1px 7px; border-radius:5px; font-weight:700; font-size:12px; }
  .pill-hold { background:#143624; color:var(--green); }
  .pill-move { background:#102c46; color:var(--blue); }
  .pill-idle { background:#27303c; color:#cbd5e1; }
  .pill-fault { background:#451215; color:#fca5a5; }
  table { width:100%; border-collapse:collapse; font-size:12px; font-family:ui-monospace,Consolas,monospace; }
  th, td { padding:4px 5px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-family:inherit; }
</style>
</head>
<body>
<header>
  <h1>AgileX PiPER + Orbbec Gemini 336L 实时监控</h1>
  <div class="badges">
    <span class="badge">STRICT READ-ONLY（无运动控制接口）</span>
    <span class="badge" id="armBadge">CONNECTING</span>
    <label style="font-size:12px;color:#91a4ba">模式:
      <select class="q-sel" id="modeSel">
        <option value="h264" selected>H.264 30fps高清流</option>
        <option value="jpg">单帧JPEG抓拍</option>
      </select>
    </label>
    <label style="font-size:12px;color:#91a4ba;display:flex;align-items:center;gap:4px">
      <input type="checkbox" id="zonesChk" checked /> 显示工作分区
    </label>
    <label style="font-size:12px;color:#91a4ba;display:flex;align-items:center;gap:4px">
      <input type="checkbox" id="arucoChk" /> 叠加ArUco
    </label>
    <label style="font-size:12px;color:#91a4ba">画质:
      <select class="q-sel" id="qSel">
        <option value="low">流畅 (1.5M / Q80)</option>
        <option value="med" selected>高清 (4M / Q88)</option>
        <option value="high">超清 (6M / Q95)</option>
      </select>
    </label>
  </div>
</header>
<div class="layout">
  <div class="card">
    <div class="video-wrap">
      <video id="vid" autoplay muted playsinline style="display:block"></video>
      <img id="stream" alt="Gemini 336L Live View" style="display:none" />
    </div>
    <div class="meta-bar">
      <span id="resMeta">分辨率: -</span>
      <span id="latMeta">正在连接 H.264 高清流...</span>
    </div>
  </div>
  <div class="card">
    <h2>机械臂实时状态</h2>
    <div class="kv">
      <div class="k">节点 / 后端</div><div class="v" id="nodeInfo">-</div>
      <div class="k">控制模式</div><div class="v" id="ctrlMode">-</div>
      <div class="k">当前执行</div><div class="v" id="execInfo">IDLE</div>
      <div class="k">夹爪宽度</div><div class="v" id="gripperInfo">-</div>
      <div class="k">指尖 FK (m)</div><div class="v" id="fkInfo">-</div>
      <div class="k">关节角 (deg)</div><div class="v" id="jointsInfo">-</div>
      <div class="k">电压 / 故障</div><div class="v" id="healthInfo">-</div>
    </div>

    <h2>最近一次视觉定位</h2>
    <div class="kv">
      <div class="k">目标 / 置信度</div><div class="v" id="detLabel">-</div>
      <div class="k">base_link (m)</div><div class="v" id="detBase">-</div>
      <div class="k">估计宽度</div><div class="v" id="detWidth">-</div>
      <div class="k">手眼标定 RMS</div><div class="v" id="calibInfo">-</div>
    </div>

    <div id="arucoSection" style="display:none">
      <h2>画面实时 ArUco 码</h2>
      <table>
        <thead><tr><th>ID</th><th>cam Z (m)</th><th>base_link (x, y, z) m</th></tr></thead>
        <tbody id="arucoBody"><tr><td colspan="3" style="color:#91a4ba">未检测到 ArUco 码</td></tr></tbody>
      </table>
    </div>

    <h2>画面工作区图例 (实机验证)</h2>
    <div class="kv" style="margin-bottom:0">
      <div class="k" style="color:#38dcf0">青色扇形</div><div class="v">桌面稳抓可用区 (r=14..56cm, 避开左侧线缆)</div>
      <div class="k" style="color:#46f582">绿色月牙</div><div class="v">桌外狗背小盒可达区 (r≤60cm @ z=-17cm, 实测通过)</div>
      <div class="k" style="color:#ffa51e">橙色外框</div><div class="v">机器狗宽裕停放区 (x:-0.32..0.52, y:0.36..0.78 m)</div>
      <div class="k" style="color:#ff5a50">红圈 / 灰环</div><div class="v">底座内盲区 (&lt;14cm) / 物理外限 (60cm, ±147°)</div>
    </div>
  </div>
</div>

<script>
const vidEl = document.getElementById('vid');
const imgEl = document.getElementById('stream');
const modeSel = document.getElementById('modeSel');
const qSel = document.getElementById('qSel');
const zonesChk = document.getElementById('zonesChk');
const arucoChk = document.getElementById('arucoChk');
const latMeta = document.getElementById('latMeta');

let activeMode = 'h264';
let h264Abort = null;
let jpgAbort = false;
let prevUrl = null;
let smoothMs = 0;

function stopStreams() {
  jpgAbort = true;
  if (h264Abort) { try { h264Abort.abort(); } catch (e) {} h264Abort = null; }
  vidEl.pause();
  vidEl.removeAttribute('src');
  vidEl.load();
}

async function startH264() {
  const mimes = [
    'video/mp4; codecs="avc1.4D401F"',
    'video/mp4; codecs="avc1.64001F"',
    'video/mp4; codecs="avc1.42E01F"',
  ];
  const mime = window.MediaSource ? mimes.find(m => MediaSource.isTypeSupported(m)) : null;
  if (!mime) {
    modeSel.value = 'jpg';
    startMode('jpg');
    return;
  }
  vidEl.style.display = 'block';
  imgEl.style.display = 'none';
  latMeta.textContent = '连接 H.264 30fps 高清流...';

  const ctrl = new AbortController();
  h264Abort = ctrl;
  const ms = new MediaSource();
  vidEl.src = URL.createObjectURL(ms);

  ms.addEventListener('sourceopen', async () => {
    let sb;
    try {
      sb = ms.addSourceBuffer(mime);
      sb.mode = 'segments';
    } catch (e) {
      modeSel.value = 'jpg';
      startMode('jpg');
      return;
    }
    const queue = [];
    let bytesThisSec = 0;
    let rateT0 = performance.now();

    function pump() {
      if (ctrl.signal.aborted || sb.updating || queue.length === 0) return;
      try {
        sb.appendBuffer(queue.shift());
      } catch (e) {}
    }
    sb.addEventListener('updateend', () => {
      try {
        if (vidEl.buffered.length > 0) {
          const start = vidEl.buffered.start(0);
          const end = vidEl.buffered.end(vidEl.buffered.length - 1);
          const lag = end - vidEl.currentTime;
          // Auto-chase live edge so Wi-Fi jitter never accumulates delay
          if (lag > 0.45 || vidEl.currentTime < start) {
            vidEl.currentTime = Math.max(start, end - 0.08);
          }
          if (!sb.updating && end - start > 6.0) {
            sb.remove(start, end - 3.0);
            return;
          }
          const now = performance.now();
          if (now - rateT0 >= 1000) {
            const kbps = (bytesThisSec * 8) / (now - rateT0);
            bytesThisSec = 0;
            rateT0 = now;
            const q = vidEl.getVideoPlaybackQuality ? vidEl.getVideoPlaybackQuality() : null;
            latMeta.textContent = `H.264 实时流 | 码率: ${kbps.toFixed(0)} kbps | 缓冲滞后: ${(Math.max(0, lag)*1000).toFixed(0)} ms` + (q ? ` | 已播帧: ${q.totalVideoFrames}` : '');
          }
        }
      } catch (e) {}
      pump();
    });

    try {
      const ar = arucoChk.checked ? '1' : '0';
      const zn = zonesChk.checked ? '1' : '0';
      const tier = qSel.value || 'med';
      const resp = await fetch(`/stream.mp4?tier=${tier}&aruco=${ar}&zones=${zn}&t=${Date.now()}`, {signal: ctrl.signal, cache: 'no-store'});
      if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);
      vidEl.play().catch(() => {});
      const reader = resp.body.getReader();
      while (!ctrl.signal.aborted) {
        const {value, done} = await reader.read();
        if (done) break;
        if (value && value.byteLength) {
          bytesThisSec += value.byteLength;
          queue.push(value);
          if (queue.length > 16) queue.splice(0, queue.length - 4);
          pump();
        }
      }
    } catch (e) {
      if (!ctrl.signal.aborted && activeMode === 'h264') {
        latMeta.textContent = 'H.264 流中断，1秒后自动重连...';
        setTimeout(() => { if (activeMode === 'h264') startMode('h264'); }, 1000);
      }
    }
  });
}

async function startJpgLoop() {
  vidEl.style.display = 'none';
  imgEl.style.display = 'block';
  jpgAbort = false;
  let dispFrames = 0, dispFps = 0, dispT0 = performance.now();
  while (!jpgAbort) {
    const t0 = performance.now();
    try {
      const qMap = {low: '80', med: '88', high: '95'};
      const q = qMap[qSel.value] || '88';
      const ar = arucoChk.checked ? '1' : '0';
      const zn = zonesChk.checked ? '1' : '0';
      const resp = await fetch(`/frame.jpg?q=${q}&aruco=${ar}&zones=${zn}&t=${Date.now()}`, {cache: 'no-store'});
      if (resp.ok) {
        const blob = await resp.blob();
        const url = URL.createObjectURL(blob);
        await new Promise((resolve) => { imgEl.onload = resolve; imgEl.onerror = resolve; imgEl.src = url; });
        if (prevUrl) URL.revokeObjectURL(prevUrl);
        prevUrl = url;
        const dt = performance.now() - t0;
        smoothMs = smoothMs ? (0.80 * smoothMs + 0.20 * dt) : dt;
        dispFrames += 1;
        const now = performance.now();
        if (now - dispT0 >= 1000) { dispFps = dispFrames * 1000 / (now - dispT0); dispFrames = 0; dispT0 = now; }
        latMeta.textContent = `JPEG 抓拍: ${dispFps.toFixed(1)} fps | 往返: ${smoothMs.toFixed(0)} ms (${(blob.size/1024).toFixed(0)} KB)`;
      } else {
        await new Promise(r => setTimeout(r, 80));
      }
    } catch (e) {
      await new Promise(r => setTimeout(r, 150));
    }
  }
}

function startMode(mode) {
  stopStreams();
  activeMode = mode;
  if (mode === 'h264') startH264();
  else startJpgLoop();
}
modeSel.addEventListener('change', () => startMode(modeSel.value));
qSel.addEventListener('change', () => { if (activeMode === 'h264') startMode('h264'); });
zonesChk.addEventListener('change', () => { if (activeMode === 'h264') startMode('h264'); });
arucoChk.addEventListener('change', () => {
  document.getElementById('arucoSection').style.display = arucoChk.checked ? 'block' : 'none';
  if (activeMode === 'h264') startMode('h264');
});
startMode(modeSel.value);

function renderStatus(st) {
  const arm = st.arm || {};
  const vis = st.vision || {};
  const badge = document.getElementById('armBadge');
  if (arm.has_fault) {
    badge.textContent = 'FAULT';
    badge.className = 'badge err';
  } else if (arm.moving) {
    badge.textContent = 'MOVING';
    badge.className = 'badge warn';
  } else if (arm.holding && arm.enabled) {
    badge.textContent = 'HOLD (已使能保位)';
    badge.className = 'badge';
  } else {
    badge.textContent = arm.control_mode || 'IDLE';
    badge.className = 'badge warn';
  }

  document.getElementById('resMeta').textContent = st.camera
    ? `${st.camera.source} | ${st.camera.width}x${st.camera.height} @ ${st.camera.fps} fps`
    : '相机未连接';
  document.getElementById('nodeInfo').textContent = `${arm.node_id || '-'} / ${arm.backend || '-'}`;

  const pillCls = arm.has_fault ? 'pill-fault' : (arm.moving ? 'pill-move' : (arm.holding ? 'pill-hold' : 'pill-idle'));
  document.getElementById('ctrlMode').innerHTML = `<span class="pill ${pillCls}">${arm.control_mode || '-'}</span> (enabled=${arm.enabled})`;

  const ex = arm.active_execution;
  document.getElementById('execInfo').textContent = ex
    ? `${ex.operation} [${ex.state}] ${ex.detail || ''}`
    : 'IDLE（空闲）';

  if (arm.gripper) {
    document.getElementById('gripperInfo').textContent = `${(arm.gripper.width_m * 1000).toFixed(1)} mm (${arm.gripper.effort_nm.toFixed(2)} Nm)`;
  }
  if (arm.fk_tip_m) {
    document.getElementById('fkInfo').textContent = `(${arm.fk_tip_m.map(x => x.toFixed(4)).join(', ')})`;
  }
  if (arm.joints_deg) {
    document.getElementById('jointsInfo').textContent = arm.joints_deg.map(x => x.toFixed(1)).join(', ');
  }
  document.getElementById('healthInfo').textContent = `${arm.bus_voltage_v ?? '-'} V | fault=${arm.has_fault} | disable_calls=${arm.disable_arm_calls ?? 0}`;

  const last = vis.last_localization;
  if (last && last.detection) {
    document.getElementById('detLabel').textContent = `${last.target_object} (${(last.detection.confidence * 100).toFixed(0)}%, ${last.detection.source})`;
    document.getElementById('detBase').textContent = `(${last.p_base_m.map(x => x.toFixed(4)).join(', ')})`;
    document.getElementById('detWidth').textContent = last.estimated_width_m != null ? `${(last.estimated_width_m * 1000).toFixed(1)} mm` : '-';
  } else {
    document.getElementById('detLabel').textContent = '暂无检测记录';
    document.getElementById('detBase').textContent = '-';
    document.getElementById('detWidth').textContent = '-';
  }
  const he = vis.pipeline && vis.pipeline.hand_eye;
  document.getElementById('calibInfo').textContent = he ? `${he.rms_error_mm} mm (${he.num_samples} pts)` : '-';

  const tbody = document.getElementById('arucoBody');
  const markers = st.live_aruco || [];
  if (!markers.length) {
    tbody.innerHTML = '<tr><td colspan="3" style="color:#91a4ba">当前画面未检测到 ArUco 码</td></tr>';
  } else {
    tbody.innerHTML = markers.map(m =>
      `<tr><td>ID:${m.id}</td><td>${m.p_cam_m ? m.p_cam_m[2].toFixed(3) : '-'}</td>` +
      `<td>${m.p_base_m ? '(' + m.p_base_m.map(v => v.toFixed(3)).join(', ') + ')' : '-'}</td></tr>`
    ).join('');
  }
}

async function pollStatus() {
  try {
    const ar = arucoChk.checked ? '1' : '0';
    const r = await fetch(`/status?aruco=${ar}`, {cache: 'no-store'});
    if (r.ok) renderStatus(await r.json());
  } catch (e) {}
}
setInterval(pollStatus, 350);
pollStatus();
</script>
</body>
</html>
"""


class PreviewRenderer:
    """On-demand HUD renderer & JPEG cache shared across preview HTTP worker threads."""

    def __init__(
        self,
        adapter: PreviewTarget,
        *,
        default_jpeg_quality: int = 88,
        workspace_zones: tuple[WorkspaceZone, ...] = DEFAULT_WORKSPACE_ZONES,
    ) -> None:
        self.adapter = adapter
        self.default_jpeg_quality = max(50, min(98, int(default_jpeg_quality)))
        self.workspace_zones = workspace_zones
        self._lock = threading.Lock()
        self._aruco_detector: Any = None
        self._aruco_initialized = False
        self._last_aruco_seq: int = -1
        self._last_aruco_markers: list[dict[str, Any]] = []
        self._cached_key: tuple[int, int, str] | None = None
        self._cached_jpeg: bytes | None = None
        self._zone_poly_cache_key: tuple[Any, ...] | None = None
        self._zone_poly_cache: list[tuple[WorkspaceZone, Any, tuple[int, int] | None]] = []

    def _detect_aruco_on_demand(self, frame: Any, seq: int) -> list[dict[str, Any]]:
        if seq == self._last_aruco_seq and seq > 0:
            return self._last_aruco_markers
        if frame is None or frame.rgb_bgr is None:
            return []
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return []

        if not self._aruco_initialized:
            aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
            params = cv2.aruco.DetectorParameters()
            if hasattr(cv2.aruco, "ArucoDetector"):
                self._aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            else:
                self._aruco_detector = (aruco_dict, params)
            self._aruco_initialized = True

        if isinstance(self._aruco_detector, tuple):
            aruco_dict, params = self._aruco_detector
            corners, ids, _ = cv2.aruco.detectMarkers(frame.rgb_bgr, aruco_dict, parameters=params)
        else:
            corners, ids, _ = self._aruco_detector.detectMarkers(frame.rgb_bgr)

        hand_eye = self.adapter.vision.hand_eye if self.adapter.vision is not None else None
        results: list[dict[str, Any]] = []
        if ids is not None:
            for idx, raw_id in enumerate(ids.flatten()):
                mid = int(raw_id)
                pts = corners[idx][0]
                u = float(pts[:, 0].mean())
                v = float(pts[:, 1].mean())
                p_cam: tuple[float, float, float] | None = None
                p_base: tuple[float, float, float] | None = None
                try:
                    p_cam = deproject_pixel_to_3d(u, v, frame.depth_m, frame.intrinsics, window_px=7)
                    if hand_eye is not None:
                        p_base = hand_eye.cam_point_to_base(p_cam)
                except ValueError:
                    pass
                results.append(
                    {
                        "id": mid,
                        "u_px": round(u, 1),
                        "v_px": round(v, 1),
                        "corners": [[int(round(x)), int(round(y))] for x, y in pts],
                        "p_cam_m": [round(x, 4) for x in p_cam] if p_cam is not None else None,
                        "p_base_m": [round(x, 4) for x in p_base] if p_base is not None else None,
                    }
                )
        results.sort(key=lambda m: m["id"])
        self._last_aruco_seq = seq
        self._last_aruco_markers = results
        return results

    def build_status(self, *, include_aruco: bool = False) -> dict[str, Any]:
        """Return strictly read-only status payload for ``GET /status``."""
        state = self.adapter.state()
        vision_stat = state.get("vision") if isinstance(state.get("vision"), dict) else self.adapter.vision_status()
        joints_map = state.get("joints_rad")
        joints_deg = (
            [round(math.degrees(float(joints_map[name])), 2) for name in JOINT_NAMES]
            if isinstance(joints_map, dict)
            else None
        )
        fk_map = state.get("forward_kinematics_m")
        fk_tip = fk_map.get("gripper_tip_xyz") if isinstance(fk_map, dict) else None
        extras = state.get("extras") if isinstance(state.get("extras"), dict) else {}

        cam_info: dict[str, Any] | None = None
        live_aruco: list[dict[str, Any]] = []
        if self.adapter.vision is not None and self.adapter.vision.is_ready():
            frame, seq, fps = self.adapter.vision.latest_frame()
            if frame is not None:
                cam_info = {
                    "source": frame.source,
                    "width": frame.intrinsics.width,
                    "height": frame.intrinsics.height,
                    "fps": round(fps, 1),
                    "seq": seq,
                }
                if include_aruco:
                    with self._lock:
                        live_aruco = [
                            {k: v for k, v in m.items() if k != "corners"}
                            for m in self._detect_aruco_on_demand(frame, seq)
                        ]

        return {
            "read_only": True,
            "camera": cam_info,
            "arm": {
                "node_id": state.get("node_id"),
                "backend": state.get("backend"),
                "connected": state.get("connected"),
                "enabled": state.get("enabled"),
                "holding": state.get("holding"),
                "moving": state.get("moving"),
                "control_mode": state.get("control_mode"),
                "has_fault": state.get("has_fault"),
                "bus_voltage_v": state.get("bus_voltage_v"),
                "gripper": state.get("gripper"),
                "fk_tip_m": fk_tip,
                "joints_deg": joints_deg,
                "active_execution": state.get("active_execution"),
                "disable_arm_calls": extras.get("disable_arm_calls", 0),
            },
            "vision": vision_stat,
            "live_aruco": live_aruco,
            "workspace_zones": [z.as_dict() for z in self.workspace_zones],
        }

    def _projected_zone_polygons(
        self,
        frame: Any,
    ) -> list[tuple[WorkspaceZone, Any, tuple[int, int] | None]]:
        """Project 3-D base_link workspace polygons/arcs into image pixels (cached)."""
        if not self.workspace_zones or self.adapter.vision is None:
            return []
        hand_eye = getattr(self.adapter.vision, "hand_eye", None)
        intr = getattr(frame, "intrinsics", None)
        if hand_eye is None or intr is None:
            return []
        cache_key = (
            id(hand_eye),
            int(intr.width),
            int(intr.height),
            round(float(intr.fx), 3),
            round(float(intr.fy), 3),
            round(float(intr.cx), 3),
            round(float(intr.cy), 3),
        )
        if self._zone_poly_cache_key == cache_key:
            return self._zone_poly_cache
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError:
            return []

        def _proj_pt(p_base: tuple[float, float, float]) -> tuple[int, int] | None:
            xc, yc, zc = hand_eye.base_point_to_cam(p_base)
            if zc <= 0.05:
                return None
            return (
                int(round(float(intr.fx) * (xc / zc) + float(intr.cx))),
                int(round(float(intr.fy) * (yc / zc) + float(intr.cy))),
            )

        projected: list[tuple[WorkspaceZone, Any, tuple[int, int] | None]] = []
        for zone in self.workspace_zones:
            pts: list[list[int]] = []
            for p_base in zone.points_base:
                uv = _proj_pt(p_base)
                if uv is not None:
                    pts.append([uv[0], uv[1]])
            if len(pts) >= 2:
                us = [p[0] for p in pts]
                vs = [p[1] for p in pts]
                if max(us) >= 0 and min(us) < int(intr.width) and max(vs) >= 0 and min(vs) < int(intr.height):
                    anchor_uv = _proj_pt(zone.label_anchor_base) if zone.label_anchor_base is not None else (pts[0][0], pts[0][1])
                    projected.append((zone, np.array(pts, dtype=np.int32), anchor_uv))

        self._zone_poly_cache_key = cache_key
        self._zone_poly_cache = projected
        return projected

    def render_jpeg(
        self,
        *,
        quality: int | None = None,
        include_aruco: bool = False,
        include_zones: bool = True,
    ) -> bytes | None:
        """Render annotated JPEG on demand from the shared latest RGB-D frame."""
        if self.adapter.vision is None or not self.adapter.vision.is_ready():
            return None
        frame, seq, fps = self.adapter.vision.latest_frame()
        if frame is None or frame.rgb_bgr is None:
            return None

        q = max(50, min(98, int(quality if quality is not None else self.default_jpeg_quality)))
        state = self.adapter.state()
        active = state.get("active_execution")
        active_sig = (
            f"{active.get('operation')}:{active.get('state')}:{active.get('detail')}"
            if isinstance(active, dict)
            else "IDLE"
        )
        gripper = state.get("gripper") if isinstance(state.get("gripper"), dict) else {}
        g_mm = float(gripper.get("width_m", 0.0)) * 1000.0
        arm_mode = "MOVING" if state.get("moving") else ("HOLD" if (state.get("holding") and state.get("enabled")) else str(state.get("control_mode", "IDLE")))
        vis = state.get("vision") if isinstance(state.get("vision"), dict) else {}
        last_loc = vis.get("last_localization") if isinstance(vis.get("last_localization"), dict) else None
        loc_sig = json.dumps(last_loc.get("p_base_m")) if last_loc else "none"
        cache_key = (seq, q, f"{int(include_aruco)}|{int(include_zones)}|{arm_mode}|{g_mm:.1f}|{active_sig}|{loc_sig}")

        with self._lock:
            if self._cached_key == cache_key and self._cached_jpeg is not None:
                return self._cached_jpeg

            markers = self._detect_aruco_on_demand(frame, seq) if include_aruco else []
            zone_polys = self._projected_zone_polygons(frame) if include_zones else []
            jpg = self._encode_annotated(
                frame=frame,
                fps=fps,
                arm_mode=arm_mode,
                g_mm=g_mm,
                active=active if isinstance(active, dict) else None,
                last_loc=last_loc,
                markers=markers,
                zone_polys=zone_polys,
                quality=q,
            )
            self._cached_key = cache_key
            self._cached_jpeg = jpg
            return jpg

    def render_bgr(
        self,
        *,
        include_aruco: bool = False,
        include_zones: bool = True,
    ) -> tuple[Any, int] | None:
        """Render annotated BGR ndarray on demand for H.264 streaming or JPEG encoding."""
        if self.adapter.vision is None or not self.adapter.vision.is_ready():
            return None
        frame, seq, fps = self.adapter.vision.latest_frame()
        if frame is None or frame.rgb_bgr is None:
            return None

        state = self.adapter.state()
        active = state.get("active_execution")
        gripper = state.get("gripper") if isinstance(state.get("gripper"), dict) else {}
        g_mm = float(gripper.get("width_m", 0.0)) * 1000.0
        arm_mode = "MOVING" if state.get("moving") else ("HOLD" if (state.get("holding") and state.get("enabled")) else str(state.get("control_mode", "IDLE")))
        vis = state.get("vision") if isinstance(state.get("vision"), dict) else {}
        last_loc = vis.get("last_localization") if isinstance(vis.get("last_localization"), dict) else None

        with self._lock:
            markers = self._detect_aruco_on_demand(frame, seq) if include_aruco else []
            zone_polys = self._projected_zone_polygons(frame) if include_zones else []

        img = self._draw_overlays_bgr(
            frame=frame,
            fps=fps,
            arm_mode=arm_mode,
            g_mm=g_mm,
            active=active if isinstance(active, dict) else None,
            last_loc=last_loc,
            markers=markers,
            zone_polys=zone_polys,
        )
        return img, seq

    def _draw_overlays_bgr(
        self,
        *,
        frame: Any,
        fps: float,
        arm_mode: str,
        g_mm: float,
        active: dict[str, Any] | None,
        last_loc: dict[str, Any] | None,
        markers: list[dict[str, Any]],
        zone_polys: list[tuple[WorkspaceZone, Any, tuple[int, int] | None]] | None = None,
    ) -> Any:
        try:
            import cv2  # type: ignore[import-not-found]
            import numpy as np  # type: ignore[import-not-found]

            img = frame.rgb_bgr.copy()
            h, w = img.shape[:2]
            font_scale = max(0.48, min(0.75, w / 1280.0 * 0.70))

            if zone_polys:
                fill_zones = [(z, pts) for z, pts, _ in zone_polys if z.closed and z.fill_alpha > 0.0 and len(pts) >= 3]
                if fill_zones:
                    tint = img.copy()
                    for z, pts in fill_zones:
                        cv2.fillPoly(tint, [pts], z.color_bgr)
                    alpha = max(z.fill_alpha for z, _ in fill_zones)
                    cv2.addWeighted(tint, alpha, img, 1.0 - alpha, 0.0, img)
                for z, pts, anchor_uv in zone_polys:
                    if z.outline_dark:
                        cv2.polylines(img, [pts], z.closed, (0, 0, 0), z.thickness + 2, cv2.LINE_AA)
                    cv2.polylines(img, [pts], z.closed, z.color_bgr, z.thickness, cv2.LINE_AA)
                    if z.label and anchor_uv is not None:
                        lbl_scale = font_scale * z.label_scale_factor
                        tx = max(8, min(w - 280, anchor_uv[0] + z.label_offset_px[0]))
                        ty = max(56, min(h - 10, anchor_uv[1] + z.label_offset_px[1]))
                        cv2.putText(img, z.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, (0, 0, 0), 4, cv2.LINE_AA)
                        cv2.putText(img, z.label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, lbl_scale, z.color_bgr, 2, cv2.LINE_AA)

            for m in markers:
                pts = np.array(m["corners"], dtype=np.int32)
                cv2.polylines(img, [pts], True, (255, 220, 0), 2, cv2.LINE_AA)
                u, v = int(round(m["u_px"])), int(round(m["v_px"]))
                cv2.drawMarker(img, (u, v), (0, 255, 255), cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
                lbl = f"ID:{m['id']}" + (f" Z={m['p_cam_m'][2]:.3f}m" if m["p_cam_m"] else "")
                cv2.putText(img, lbl, (max(6, u - 45), max(38, v - 14)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 220, 0), 2, cv2.LINE_AA)
                if m["p_base_m"] is not None:
                    bx, by, bz = m["p_base_m"]
                    blbl = f"B({bx:+.3f},{by:+.3f},{bz:+.3f})"
                    cv2.putText(img, blbl, (max(6, u - 70), min(h - 10, v + 24)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (0, 220, 255), 2, cv2.LINE_AA)

            if last_loc and isinstance(last_loc.get("detection"), dict):
                det = last_loc["detection"]
                box = det.get("bbox_xyxy")
                if isinstance(box, list) and len(box) == 4:
                    x1, y1, x2, y2 = (int(round(float(v))) for v in box)
                    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
                    x2, y2 = max(0, min(w - 1, x2)), max(0, min(h - 1, y2))
                    if x2 > x1 and y2 > y1:
                        cv2.rectangle(img, (x1, y1), (x2, y2), (40, 235, 90), 2, cv2.LINE_AA)
                        u = int(round(float(det.get("u_px", 0.5 * (x1 + x2)))))
                        v = int(round(float(det.get("v_px", 0.5 * (y1 + y2)))))
                        cv2.drawMarker(img, (u, v), (40, 235, 90), cv2.MARKER_CROSS, 16, 2, cv2.LINE_AA)
                        raw_target = str(last_loc.get("target_object", "")).strip()
                        ascii_target = raw_target if (raw_target and raw_target.isascii()) else "VLM target"
                        d_lbl = f"{ascii_target} ({float(det.get('confidence', 0.0)):.2f})"
                        cv2.putText(img, d_lbl, (x1, max(40, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (40, 235, 90), 2, cv2.LINE_AA)
                        pb = last_loc.get("p_base_m")
                        if isinstance(pb, list) and len(pb) == 3:
                            p_lbl = f"p_base=({pb[0]:+.3f},{pb[1]:+.3f},{pb[2]:+.3f})m"
                            cv2.putText(img, p_lbl, (x1, min(h - 10, y2 + 22)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (120, 255, 160), 2, cv2.LINE_AA)

            bar_h = 34 if w <= 700 else 40
            overlay = img.copy()
            cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 20, 28), -1)
            cv2.addWeighted(overlay, 0.72, img, 0.28, 0.0, img)

            exec_txt = "IDLE"
            if active is not None:
                raw_detail = str(active.get("detail", active.get("state", "")))
                safe_detail = raw_detail if raw_detail.isascii() else str(active.get("state", "RUNNING"))
                exec_txt = f"{active.get('operation', '')} | {safe_detail}"
            hud = f"{frame.source} {w}x{h} {fps:.1f}fps | ARM:{arm_mode} | Gripper:{g_mm:.1f}mm | {exec_txt}"
            hud_color = (70, 235, 120) if arm_mode == "HOLD" else ((60, 200, 255) if arm_mode == "MOVING" else (210, 220, 230))
            cv2.putText(img, hud[:120], (10, int(bar_h * 0.68)), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.92, hud_color, 1, cv2.LINE_AA)
            return img
        except ImportError:
            return frame.rgb_bgr

    def _encode_annotated(
        self,
        *,
        frame: Any,
        fps: float,
        arm_mode: str,
        g_mm: float,
        active: dict[str, Any] | None,
        last_loc: dict[str, Any] | None,
        markers: list[dict[str, Any]],
        zone_polys: list[tuple[WorkspaceZone, Any, tuple[int, int] | None]] | None = None,
        quality: int,
    ) -> bytes:
        img = self._draw_overlays_bgr(
            frame=frame,
            fps=fps,
            arm_mode=arm_mode,
            g_mm=g_mm,
            active=active,
            last_loc=last_loc,
            markers=markers,
            zone_polys=zone_polys,
        )
        try:
            import cv2  # type: ignore[import-not-found]

            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if not ok:
                raise RuntimeError("cv2.imencode(.jpg) failed")
            return enc.tobytes()
        except ImportError:
            from PIL import Image  # type: ignore[import-not-found]

            rgb = img[:, :, ::-1]
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
            return buf.getvalue()


class PiperPreviewServer(ThreadingHTTPServer):
    """Independent strictly read-only HTTP server for browser live view."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        adapter: PreviewTarget,
        *,
        default_jpeg_quality: int = 88,
    ) -> None:
        self.renderer = PreviewRenderer(adapter, default_jpeg_quality=default_jpeg_quality)
        super().__init__(address, PiperPreviewHandler)


class PiperPreviewHandler(BaseHTTPRequestHandler):
    """Serves ONLY GET /, GET /frame.jpg, and GET /status (zero mutation/control routes)."""

    protocol_version = "HTTP/1.1"
    server: PiperPreviewServer

    def setup(self) -> None:
        super().setup()
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _reject_mutation(self) -> None:
        body = json.dumps({"error": "preview server is strictly read-only"}).encode("utf-8")
        self.send_response(HTTPStatus.METHOD_NOT_ALLOWED)
        self.send_header("Allow", "GET")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        self._reject_mutation()

    def do_PUT(self) -> None:
        self._reject_mutation()

    def do_DELETE(self) -> None:
        self._reject_mutation()

    def do_PATCH(self) -> None:
        self._reject_mutation()

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            body = PREVIEW_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/status":
            qs = parse_qs(parsed.query)
            inc_aruco = qs.get("aruco", ["0"])[0] in {"1", "true", "yes"}
            payload = json.dumps(
                self.server.renderer.build_status(include_aruco=inc_aruco),
                ensure_ascii=False,
            ).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)
            return

        if path == "/frame.jpg":
            qs = parse_qs(parsed.query)
            quality: int | None = None
            if "q" in qs and qs["q"]:
                try:
                    quality = int(qs["q"][0])
                except ValueError:
                    quality = None
            inc_aruco = qs.get("aruco", ["0"])[0] in {"1", "true", "yes"}
            inc_zones = qs.get("zones", ["1"])[0] not in {"0", "false", "no"}
            jpg = self.server.renderer.render_jpeg(
                quality=quality,
                include_aruco=inc_aruco,
                include_zones=inc_zones,
            )
            if jpg is None:
                body = json.dumps({"error": "camera frame unavailable"}).encode("utf-8")
                self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(jpg)
            return

        if path == "/stream.mp4":
            self._serve_h264_fmp4(parsed.query)
            return

        body = json.dumps({"error": f"route not found on read-only preview server: {path}"}).encode("utf-8")
        self.send_response(HTTPStatus.NOT_FOUND)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_h264_fmp4(self, raw_query: str) -> None:
        """Stream low-latency fragmented H.264 MP4 on demand via ffmpeg libx264."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            body = json.dumps({"error": "ffmpeg not installed on host; use /frame.jpg"}).encode("utf-8")
            self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        qs = parse_qs(raw_query)
        inc_aruco = qs.get("aruco", ["0"])[0] in {"1", "true", "yes"}
        inc_zones = qs.get("zones", ["1"])[0] not in {"0", "false", "no"}
        tier = qs.get("tier", ["med"])[0]
        tier_cfg = {
            "low": ("23", "1500k", "600k"),
            "med": ("18", "4000k", "1500k"),
            "high": ("15", "6500k", "2500k"),
        }.get(tier, ("18", "4000k", "1500k"))
        crf_val, maxrate_val, bufsize_val = tier_cfg

        first = self.server.renderer.render_bgr(include_aruco=inc_aruco, include_zones=inc_zones)
        if first is None:
            body = json.dumps({"error": "camera frame unavailable"}).encode("utf-8")
            self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        first_img, _ = first
        h, w = int(first_img.shape[0]), int(first_img.shape[1])
        cmd = [
            ffmpeg_bin,
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            "30",
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-profile:v",
            "main",
            "-level",
            "3.1",
            "-pix_fmt",
            "yuv420p",
            "-g",
            "60",
            "-keyint_min",
            "30",
            "-bf",
            "0",
            "-crf",
            crf_val,
            "-maxrate",
            maxrate_val,
            "-bufsize",
            bufsize_val,
            "-frag_duration",
            "100000",
            "-movflags",
            "frag_keyframe+empty_moov+default_base_moof",
            "-f",
            "mp4",
            "pipe:1",
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        stop_feed = threading.Event()

        def _feeder() -> None:
            assert proc.stdin is not None
            next_t = time.monotonic()
            period = 1.0 / 30.0
            try:
                while not stop_feed.is_set() and proc.poll() is None:
                    res = self.server.renderer.render_bgr(include_aruco=inc_aruco, include_zones=inc_zones)
                    if res is not None:
                        bgr, _ = res
                        if bgr.shape[0] == h and bgr.shape[1] == w:
                            proc.stdin.write(bgr.tobytes())
                    next_t += period
                    sleep_s = next_t - time.monotonic()
                    if sleep_s > 0:
                        stop_feed.wait(sleep_s)
                    else:
                        next_t = time.monotonic()
            except (BrokenPipeError, OSError, ValueError):
                pass
            finally:
                try:
                    proc.stdin.close()
                except OSError:
                    pass

        feeder = threading.Thread(target=_feeder, name="h264-feeder", daemon=True)
        feeder.start()

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()

        assert proc.stdout is not None
        try:
            while True:
                chunk = proc.stdout.read(16384)
                if not chunk:
                    break
                self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            stop_feed.set()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
            feeder.join(timeout=2.0)
