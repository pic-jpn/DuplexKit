#!/usr/bin/env bash
# DuplexKit Reference Implementation Launcher (Linux)
# Starts speech.cpp (:7860) + Standalone Web UI (:3000) + OpenAI-Compatible API Server (:8000),
# waits until all servers are ready, then displays the Web UI URL.
#
# Usage:
#   ./scripts/start.sh
#   ./scripts/start.sh --mock
#   ./scripts/start.sh --config ./config.toml

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

CONFIG_PATH=""
API_PORT="${DUPLEX_API_PORT:-8000}"
UI_PORT="${DUPLEX_UI_PORT:-3000}"
SPEECH_PORT="${DUPLEX_SPEECH_PORT:-7860}"
MODEL_PATH=""
REF_WAV=""
ASR_MODEL="${DUPLEX_ASR_MODEL:-cohere-transcribe-2.0-nano}"
MOCK=0
KEEP_SERVICES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG_PATH="$2"; shift 2 ;;
    --api-port) API_PORT="$2"; shift 2 ;;
    --ui-port) UI_PORT="$2"; shift 2 ;;
    --speech-port) SPEECH_PORT="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    --ref-wav) REF_WAV="$2"; shift 2 ;;
    --asr-model) ASR_MODEL="$2"; shift 2 ;;
    --mock) MOCK=1; shift ;;
    --keep-services) KEEP_SERVICES=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--mock] [--config config.toml] [--api-port 8000] [--ui-port 3000] [--speech-port 7860] [--model path.gguf] [--ref-wav voice.wav]"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${PYTHON_BIN:-}" && -x "$ROOT_DIR/.venv/bin/python" ]]; then
  PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
fi
PYTHON_BIN="${PYTHON_BIN:-python3}"
export DUPLEX_UI_PORT="$UI_PORT"
export DUPLEX_ASR_MODEL="$ASR_MODEL"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

UI_PID=""
SRV_PID=""
cleanup() {
  if [[ -n "${SRV_PID}" ]] && kill -0 "${SRV_PID}" 2>/dev/null; then
    kill "${SRV_PID}" 2>/dev/null || true
  fi
  if [[ -n "${UI_PID}" ]] && kill -0 "${UI_PID}" 2>/dev/null; then
    kill "${UI_PID}" 2>/dev/null || true
  fi
  if [[ "${MOCK}" -eq 0 && "${KEEP_SERVICES}" -eq 0 ]]; then
    echo "=== Stopping speech.cpp server ==="
    "${SCRIPT_DIR}/manage_speech_cpp.sh" stop --port "${SPEECH_PORT}" || true
  fi
}
trap cleanup EXIT INT TERM

if [[ "${MOCK}" -eq 0 ]]; then
  echo "=== [1/3] Starting speech.cpp ASR+TTS Server (:${SPEECH_PORT}) ==="
  SPEECH_ARGS=(start --port "${SPEECH_PORT}" --asr-model "${ASR_MODEL}")
  if [[ -n "${REF_WAV}" ]]; then
    SPEECH_ARGS+=(--ref-wav "${REF_WAV}")
  fi
  "${SCRIPT_DIR}/manage_speech_cpp.sh" "${SPEECH_ARGS[@]}"
fi

echo "=== [2/3] Starting Standalone Web UI (:${UI_PORT}) ==="
UI_ARGS=(-u -m ui --port "${UI_PORT}" --api-url "http://127.0.0.1:${API_PORT}")
if [[ -n "${CONFIG_PATH}" ]]; then
  UI_ARGS+=(--config "${CONFIG_PATH}")
fi
"${PYTHON_BIN}" "${UI_ARGS[@]}" &
UI_PID=$!

echo "=== [3/3] Starting DuplexKit API Server (:${API_PORT}) and loading model... ==="
SRV_ARGS=(-u -m server --port "${API_PORT}")
if [[ -n "${CONFIG_PATH}" ]]; then SRV_ARGS+=(--config "${CONFIG_PATH}"); fi
if [[ -n "${MODEL_PATH}" ]]; then SRV_ARGS+=(--model "${MODEL_PATH}"); fi
if [[ -n "${REF_WAV}" ]]; then SRV_ARGS+=(--ref-wav "${REF_WAV}"); fi
if [[ "${MOCK}" -eq 1 ]]; then SRV_ARGS+=(--mock); fi
"${PYTHON_BIN}" "${SRV_ARGS[@]}" &
SRV_PID=$!

API_READY=0
UI_READY=0
for _ in $(seq 1 240); do
  if ! kill -0 "${SRV_PID}" 2>/dev/null; then
    echo "ERROR: DuplexKit API Server exited unexpectedly." >&2
    exit 1
  fi
  if ! kill -0 "${UI_PID}" 2>/dev/null; then
    echo "ERROR: DuplexKit Web UI exited unexpectedly." >&2
    exit 1
  fi
  if [[ "${API_READY}" -eq 0 ]] && curl -sf "http://127.0.0.1:${API_PORT}/health" >/dev/null 2>&1; then
    API_READY=1
  fi
  if [[ "${UI_READY}" -eq 0 ]] && curl -sf "http://127.0.0.1:${UI_PORT}/ui-config.json" >/dev/null 2>&1; then
    UI_READY=1
  fi
  if [[ "${API_READY}" -eq 1 && "${UI_READY}" -eq 1 ]]; then
    break
  fi
  sleep 0.5
done

if [[ "${API_READY}" -ne 1 || "${UI_READY}" -ne 1 ]]; then
  echo "ERROR: Timed out waiting for DuplexKit servers to become ready." >&2
  exit 1
fi

echo ""
echo "============================================================"
echo "  DuplexKit is READY!"
echo "  Web UI : http://127.0.0.1:${UI_PORT}"
echo "  API    : http://127.0.0.1:${API_PORT}  (WS: ws://127.0.0.1:${API_PORT}/v1/realtime)"
echo "  Press Ctrl+C to stop all servers."
echo "============================================================"
echo ""

wait "${SRV_PID}"
