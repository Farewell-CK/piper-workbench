#!/usr/bin/env bash
# Strictly READ-ONLY preflight check for AgileX PiPER edge host (Jetson aarch64 / Moore Threads / Linux).
# Makes ZERO kernel, CAN, systemd, or hardware state changes.
#
# Usage:
#   bash scripts/host_preflight.sh [--thinkpad-host <IP_OR_HOST>] [--grpc-port 50051] [--http-port 8080] [--artifact-port 8090]

set -u

THINKPAD_HOST="${THINKPAD_HOST:-}"
GRPC_PORT="${GRPC_PORT:-50051}"
HTTP_PORT="${HTTP_PORT:-8080}"
ARTIFACT_PORT="${ARTIFACT_PORT:-8090}"
MAX_SKEW_WARN_MS=500

while [[ $# -gt 0 ]]; do
  case "$1" in
    --thinkpad-host) THINKPAD_HOST="$2"; shift 2 ;;
    --grpc-port)     GRPC_PORT="$2"; shift 2 ;;
    --http-port)     HTTP_PORT="$2"; shift 2 ;;
    --artifact-port) ARTIFACT_PORT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0
      ;;
    *)
      echo "[WARN] Ignoring unknown option: $1"
      shift
      ;;
  esac
done

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

ok()   { echo "  [OK]   $*"; PASS_COUNT=$((PASS_COUNT + 1)); }
warn() { echo "  [WARN] $*"; WARN_COUNT=$((WARN_COUNT + 1)); }
fail() { echo "  [FAIL] $*"; FAIL_COUNT=$((FAIL_COUNT + 1)); }

echo "================================================================"
echo " AgileX PiPER Edge-Host Read-Only Preflight (RoboGuide F5)"
echo " Timestamp (UTC): $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
echo "================================================================"

echo ""
echo "[1/4] Host Architecture, OS, Kernel & Python"
ARCH="$(uname -m 2>/dev/null || echo unknown)"
KERNEL="$(uname -r 2>/dev/null || echo unknown)"
OS_PRETTY="unknown"
if [[ -r /etc/os-release ]]; then
  OS_PRETTY="$(. /etc/os-release && echo "${PRETTY_NAME:-unknown}")"
fi
echo "  Hostname : $(hostname 2>/dev/null || echo unknown)"
echo "  Arch     : ${ARCH}"
echo "  OS       : ${OS_PRETTY}"
echo "  Kernel   : ${KERNEL}"
if [[ -r /etc/nv_tegra_release ]]; then
  echo "  Jetson   : $(head -n 1 /etc/nv_tegra_release)"
fi

if command -v python3 >/dev/null 2>&1; then
  PY_VER="$(python3 --version 2>&1)"
  ok "Python found: ${PY_VER}"
  for mod in yaml can piper_sdk; do
    if python3 -c "import ${mod}" >/dev/null 2>&1; then
      ok "Python module '${mod}' is importable"
    else
      if [[ "${mod}" == "yaml" ]]; then
        fail "Python module 'PyYAML' missing -> pip install PyYAML"
      else
        warn "Python module '${mod}' not installed yet (needed before Stage 1 hardware control)"
      fi
    fi
  done
else
  fail "python3 not found in PATH"
fi

if command -v roboguide-node >/dev/null 2>&1; then
  ok "roboguide-node binary found: $(command -v roboguide-node)"
else
  warn "roboguide-node not in PATH (cross-compile or build for ${ARCH} before Stage 3)"
fi

echo ""
echo "[2/4] Kernel CAN Support (can / can_raw / gs_usb) & can-utils (Read-Only)"
check_kernel_module() {
  local mod="$1"
  local builtin_file="/lib/modules/${KERNEL}/modules.builtin"
  if [[ -r /proc/modules ]] && grep -qE "^${mod}[[:space:]]" /proc/modules; then
    ok "Kernel module '${mod}' is currently LOADED"
    return 0
  fi
  if [[ -r "${builtin_file}" ]] && grep -qE "/${mod}\.ko(\.|$)" "${builtin_file}"; then
    ok "Kernel module '${mod}' is BUILT-IN to kernel ${KERNEL}"
    return 0
  fi
  if command -v modinfo >/dev/null 2>&1 && modinfo "${mod}" >/dev/null 2>&1; then
    ok "Kernel module '${mod}' is AVAILABLE (loadable via modprobe ${mod})"
    return 0
  fi
  if command -v modprobe >/dev/null 2>&1 && modprobe -n "${mod}" >/dev/null 2>&1; then
    ok "Kernel module '${mod}' passed dry-run modprobe"
    return 0
  fi
  return 1
}

GS_USB_MISSING=0
for mod in can can_raw gs_usb; do
  if ! check_kernel_module "${mod}"; then
    if [[ "${mod}" == "gs_usb" ]]; then
      GS_USB_MISSING=1
      fail "Kernel module 'gs_usb' NOT found in ${KERNEL}!"
    else
      fail "Kernel module '${mod}' NOT found in ${KERNEL}!"
    fi
  fi
done

if [[ "${GS_USB_MISSING}" -eq 1 ]]; then
  cat <<'EOF'
  --- Remediation for missing gs_usb ---
  * Generic Ubuntu/Debian (x86_64 or arm64, e.g. Moore Threads / desktop Linux):
      sudo apt-get update
      sudo apt-get install -y "linux-modules-extra-$(uname -r)" can-utils iproute2
      sudo modprobe can can_raw gs_usb
  * NVIDIA Jetson (L4T / JetPack aarch64 where stock kernel omits gs_usb):
      1. Confirm L4T version: cat /etc/nv_tegra_release
      2. Install kernel headers or download matching Jetson Linux Kernel Sources.
      3. Enable CONFIG_CAN_GS_USB=m in kernel config and build drivers/net/can/usb/gs_usb.ko:
           make M=drivers/net/can/usb modules
           sudo cp drivers/net/can/usb/gs_usb.ko /lib/modules/$(uname -r)/kernel/drivers/net/can/usb/
           sudo depmod -a && sudo modprobe gs_usb
      4. Alternative if native Jetson MTTCAN header is wired: use mttcan instead of USB-CAN.
  --------------------------------------
EOF
fi

for tool in ip candump cansend ethtool lsusb; do
  if command -v "${tool}" >/dev/null 2>&1; then
    ok "CLI tool '${tool}' present ($(command -v "${tool}"))"
  else
    if [[ "${tool}" == "ip" || "${tool}" == "candump" ]]; then
      warn "CLI tool '${tool}' missing -> sudo apt-get install -y iproute2 can-utils"
    else
      warn "Optional CLI tool '${tool}' missing"
    fi
  fi
done

echo "  Current CAN interfaces:"
if command -v ip >/dev/null 2>&1; then
  CAN_LINES="$(ip -br link show type can 2>/dev/null || true)"
  if [[ -n "${CAN_LINES}" ]]; then
    echo "${CAN_LINES}" | sed 's/^/    /'
  else
    echo "    (none detected right now - expected if USB-CAN dongle is not plugged in yet)"
  fi
fi

echo ""
echo "[3/4] Local NTP / Time Sync Status"
if command -v timedatectl >/dev/null 2>&1; then
  NTP_SYNC="$(timedatectl show -p NTPSynchronized --value 2>/dev/null || echo unknown)"
  if [[ "${NTP_SYNC}" == "yes" ]]; then
    ok "systemd timedatectl reports NTPSynchronized=yes"
  else
    warn "NTPSynchronized=${NTP_SYNC} (sync clock before Stage 3 so state_exports TTL will not look stale)"
  fi
fi
if command -v chronyc >/dev/null 2>&1; then
  chronyc tracking 2>/dev/null | grep -E "System time|Last offset|Leap status" | sed 's/^/    /' || true
fi

echo ""
echo "[4/4] ThinkPad Controller Connectivity & Clock Skew"
if [[ -z "${THINKPAD_HOST}" ]]; then
  warn "No --thinkpad-host provided; skipping remote reachability & clock skew check."
  echo "    Re-run with: bash $0 --thinkpad-host <THINKPAD_LAN_OR_TAILSCALE_IP>"
else
  echo "  Target ThinkPad host: ${THINKPAD_HOST} (gRPC :${GRPC_PORT}, HTTP :${HTTP_PORT}, Artifact :${ARTIFACT_PORT})"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "${THINKPAD_HOST}" "${GRPC_PORT}" "${HTTP_PORT}" "${ARTIFACT_PORT}" "${MAX_SKEW_WARN_MS}" <<'PY'
import email.utils
import http.client
import json
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request

host, grpc_port, http_port, art_port, max_skew_ms = (
    sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
)

tls_ports = set()
for label, port in (("Controller gRPC", grpc_port), ("Controller HTTP", http_port), ("Artifact HTTP", art_port)):
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=2.5) as raw_sock:
            rtt_ms = (time.monotonic() - t0) * 1000.0
            proto_note = "TCP"
            try:
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
                    proto_note = f"TLS ({tls_sock.version()})"
                    tls_ports.add(port)
            except (ssl.SSLError, OSError):
                proto_note = "plaintext TCP"
            print(f"  [OK]   {label} {host}:{port} reachable ({proto_note}, connect={rtt_ms:.1f} ms)")
    except OSError as exc:
        print(f"  [FAIL] {label} {host}:{port} UNREACHABLE: {exc}")

scheme = "https" if http_port in tls_ports else "http"
ssl_ctx = None
if scheme == "https":
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE
    print(f"  [INFO] Controller ports use TLS/mTLS -> configure https://{host}:{grpc_port} and Node mTLS client certs for Stage 3.")

# Check HTTP(S) /healthz and measure exact millisecond wall-clock skew via Controller /v1/inventory observed_at_ms.
health_url = f"{scheme}://{host}:{http_port}/healthz"
try:
    with urllib.request.urlopen(urllib.request.Request(health_url, method="GET"), timeout=2.5, context=ssl_ctx) as resp:
        body = resp.read().decode("utf-8", errors="replace").strip()
        print(f"  [OK]   GET {health_url} -> {resp.status} ({body[:120]})")
except (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, OSError) as exc:
    print(f"  [WARN] Could not query {health_url} without client cert (expected if mTLS enforced): {exc}")

inv_url = f"{scheme}://{host}:{http_port}/v1/inventory"
try:
    t_before_ms = time.time() * 1000.0
    with urllib.request.urlopen(urllib.request.Request(inv_url, method="GET"), timeout=2.5, context=ssl_ctx) as resp:
        t_after_ms = time.time() * 1000.0
        rtt_ms = t_after_ms - t_before_ms
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        remote_ms = payload.get("observed_at_ms")
        date_hdr = resp.headers.get("Date")
        if isinstance(remote_ms, (int, float)) and remote_ms > 0:
            local_mid_ms = 0.5 * (t_before_ms + t_after_ms)
            skew_ms = local_mid_ms - float(remote_ms)
            print(
                f"  [INFO] Exact clock skew vs ThinkPad Controller (/v1/inventory): "
                f"local - thinkpad = {skew_ms:+.1f} ms (RTT={rtt_ms:.1f} ms)"
            )
            if abs(skew_ms) > max_skew_ms:
                print(
                    f"  [FAIL] Clock skew {skew_ms:+.1f} ms exceeds threshold ±{max_skew_ms} ms! "
                    "Sync both hosts via chrony/NTP before Stage 3 so state_exports will not appear stale."
                )
            else:
                print(f"  [OK]   Clock skew within ±{max_skew_ms} ms tolerance ({skew_ms:+.1f} ms)")
        elif date_hdr:
            remote_ts = email.utils.parsedate_to_datetime(date_hdr).timestamp()
            local_mid = 0.5 * (t_before_ms + t_after_ms) / 1000.0
            raw_skew_ms = (local_mid - remote_ts) * 1000.0
            print(f"  [INFO] Clock comparison via HTTP Date: local - remote = {raw_skew_ms:+.0f} ms")
        else:
            print("  [WARN] /v1/inventory returned no observed_at_ms; compare `date -u +%s.%3N` manually.")
except (urllib.error.URLError, http.client.HTTPException, ssl.SSLError, OSError, ValueError) as exc:
    print(f"  [INFO] Unauthenticated {inv_url} unavailable ({exc}); verify both hosts have NTPSynchronized=yes.")
PY
  else
    warn "python3 unavailable; skipping TCP/HTTP clock skew probe"
  fi
fi

echo ""
echo "================================================================"
echo " Summary: OK=${PASS_COUNT}, WARN=${WARN_COUNT}, FAIL=${FAIL_COUNT}"
echo "================================================================"
if [[ "${FAIL_COUNT}" -gt 0 ]]; then
  exit 1
fi
exit 0
