#!/usr/bin/env bash
# Configure Linux SocketCAN interface for AgileX PiPER (1 Mbps, gs_usb).
#
# Usage:
#   sudo bash scripts/setup_can.sh [can0] [1000000]
#   bash scripts/setup_can.sh --dry-run [can0] [1000000]
#
# Notes:
#   - Does NOT send any CAN frames to the arm.
#   - Prints persistent udev binding hints so multiple USB-CAN dongles never swap names.

set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
  shift
fi

CAN_IFACE="${1:-can0}"
BITRATE="${2:-1000000}"
TXQUEUELEN="${TXQUEUELEN:-1000}"

run_cmd() {
  if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[DRY-RUN] $*"
  else
    echo "[EXEC]    $*"
    "$@"
  fi
}

echo "=== AgileX PiPER SocketCAN Bring-up (iface=${CAN_IFACE}, bitrate=${BITRATE}) ==="

if [[ "${DRY_RUN}" -eq 0 && "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Please run with sudo (or pass --dry-run to preview commands)." >&2
  exit 1
fi

# 1. Load required CAN kernel modules
for mod in can can_raw gs_usb; do
  if modinfo "${mod}" >/dev/null 2>&1 || grep -qE "^${mod}[[:space:]]" /proc/modules 2>/dev/null; then
    run_cmd modprobe "${mod}"
  else
    echo "[ERROR] Kernel module '${mod}' is unavailable. Run scripts/host_preflight.sh for remediation." >&2
    exit 1
  fi
done

# 2. Verify interface exists (unless dry-run)
if [[ "${DRY_RUN}" -eq 0 ]] && ! ip link show "${CAN_IFACE}" >/dev/null 2>&1; then
  echo "[ERROR] CAN interface '${CAN_IFACE}' not found!" >&2
  echo "Detected USB devices:" >&2
  lsusb 2>/dev/null | sed 's/^/  /' >&2 || true
  echo "Detected CAN interfaces:" >&2
  ip -br link show type can 2>/dev/null | sed 's/^/  /' >&2 || true
  exit 1
fi

# 3. Reset and configure bitrate = 1 Mbps + auto bus-off recovery
run_cmd ip link set "${CAN_IFACE}" down || true
run_cmd ip link set "${CAN_IFACE}" type can bitrate "${BITRATE}" restart-ms 100
run_cmd ip link set "${CAN_IFACE}" txqueuelen "${TXQUEUELEN}"
run_cmd ip link set "${CAN_IFACE}" up

if [[ "${DRY_RUN}" -eq 0 ]]; then
  echo ""
  echo "=== Active Interface Status ==="
  ip -details -statistics link show "${CAN_IFACE}"
fi

# 4. Print persistent udev device-binding guidance
echo ""
echo "=== Persistent USB-CAN Binding Tip (udev) ==="
USB_BUS_INFO=""
if command -v ethtool >/dev/null 2>&1 && [[ -e "/sys/class/net/${CAN_IFACE}" ]]; then
  USB_BUS_INFO="$(ethtool -i "${CAN_IFACE}" 2>/dev/null | awk '/bus-info:/{print $2}' || true)"
fi
if [[ -n "${USB_BUS_INFO}" ]]; then
  echo "Detected ${CAN_IFACE} USB bus-info: ${USB_BUS_INFO}"
fi
cat <<EOF
To pin this specific USB-CAN dongle permanently to '${CAN_IFACE}' (or 'can_piper'):
  1. Inspect USB serial / physical port path:
       udevadm info -a -p /sys/class/net/${CAN_IFACE} | grep -E "ATTRS\\{idVendor\\}|ATTRS\\{idProduct\\}|ATTRS\\{serial\\}|KERNELS" | head -n 12
  2. Create /etc/udev/rules.d/99-agilex-piper-can.rules:
       SUBSYSTEM=="net", ACTION=="add", DRIVERS=="gs_usb", ATTRS{serial}=="<YOUR_DONGLE_SERIAL>", NAME="${CAN_IFACE}"
     (Or bind by physical USB port if serial is blank: KERNELS=="${USB_BUS_INFO:-1-2.1:1.0}")
  3. Reload rules:
       sudo udevadm control --reload-rules && sudo udevadm trigger

Next step (Stage 0 strictly read-only probe):
  python3 scripts/piper_probe.py --can-channel ${CAN_IFACE}
EOF
