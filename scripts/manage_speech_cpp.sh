#!/usr/bin/env bash
# Manage Linux speech.cpp ASR+TTS server (irodori-tts-v5-pdd2 + Cohere Nano ASR).
#
# Usage:
#   ./scripts/manage_speech_cpp.sh start [--port 7860] [--asr-model ...] [--ref-wav ...]
#   ./scripts/manage_speech_cpp.sh stop  [--port 7860]
#   ./scripts/manage_speech_cpp.sh status [--port 7860]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

ACTION="${1:-status}"
shift || true

PORT="${DUPLEX_SPEECH_PORT:-7860}"
MODEL="${DUPLEX_TTS_MODEL:-irodori-tts-v5-pdd2}"
CODEC_DECODER="${DUPLEX_TTS_CODEC:-w384-48k}"
ASR_MODEL="${DUPLEX_ASR_MODEL:-cohere-transcribe-2.0-nano}"
ASR_LANG="${DUPLEX_ASR_LANG:-ja}"
VOICE_NAME="${DUPLEX_TTS_VOICE:-sample_voice}"
REF_WAV="${ROOT_DIR}/voice/sample_voice.wav"
SPEECH_DIR="${DUPLEX_SPEECH_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/duplexkit/speech-cpp}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --codec-decoder) CODEC_DECODER="$2"; shift 2 ;;
    --asr-model) ASR_MODEL="$2"; shift 2 ;;
    --asr-lang) ASR_LANG="$2"; shift 2 ;;
    --voice) VOICE_NAME="$2"; shift 2 ;;
    --ref-wav) REF_WAV="$2"; shift 2 ;;
    --speech-dir) SPEECH_DIR="$2"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

SPEECH_BIN="${SPEECH_BIN:-${SPEECH_DIR}/speech}"
if [[ ! -x "${SPEECH_BIN}" ]] && command -v speech >/dev/null 2>&1; then
  SPEECH_BIN="$(command -v speech)"
fi

PID_FILE="${SPEECH_DIR}/speech_${PORT}.pid"
VOICES_DIR="${SPEECH_DIR}/voices"
LOG_FILE="${SPEECH_DIR}/speech_${PORT}.log"
BASE_URL="http://127.0.0.1:${PORT}"

is_ready() {
  curl -sf "${BASE_URL}/v1/models" >/dev/null 2>&1
}

stop_server() {
  if [[ -f "${PID_FILE}" ]]; then
    local pid
    pid="$(cat "${PID_FILE}")"
    if kill -0 "${pid}" 2>/dev/null; then
      kill "${pid}" 2>/dev/null || true
      sleep 0.3
      kill -9 "${pid}" 2>/dev/null || true
    fi
    rm -f "${PID_FILE}"
  fi
}

start_server() {
  if is_ready; then
    if [[ -n "${ASR_MODEL}" ]] && ! curl -fsS "${BASE_URL}/v1/models" | python3 -c '
import json, sys
expected = sys.argv[1].split(":")[0].lower()
sys.exit(not any(m["id"].split(":")[0].lower() == expected
                 for m in json.load(sys.stdin)["data"]))
' "${ASR_MODEL}"; then
      echo "ASR model mismatch at ${BASE_URL}. Restart speech.cpp with ${ASR_MODEL}." >&2
      return 1
    fi
    echo "[OK] speech.cpp already ready at ${BASE_URL}"
    return 0
  fi
  if [[ ! -x "${SPEECH_BIN}" ]]; then
    echo "ERROR: speech binary not found at ${SPEECH_BIN} (set SPEECH_BIN or DUPLEX_SPEECH_DIR)" >&2
    exit 1
  fi
  mkdir -p "${VOICES_DIR}"

  local args=(serve "${MODEL}")
  if [[ -n "${ASR_MODEL}" ]]; then
    args+=("${ASR_MODEL}" --language "${ASR_LANG}")
  fi
  args+=(--host 127.0.0.1 --port "${PORT}")

  if [[ -f "${REF_WAV}" ]]; then
    local hash out_voice
    hash="$(sha256sum "${REF_WAV}" | cut -c1-12)"
    out_voice="${VOICES_DIR}/${VOICE_NAME}_${MODEL}_${hash}.voice.gguf"
    if [[ ! -f "${out_voice}" ]]; then
      echo "Encoding voice '${VOICE_NAME}' from ${REF_WAV} ..."
      "${SPEECH_BIN}" voice "${MODEL}" "${REF_WAV}" "${out_voice}"
    fi
    args+=(--add-voice "${VOICE_NAME}=${out_voice}")
  fi
  if [[ -n "${CODEC_DECODER}" ]]; then
    args+=(--codec-decoder "${CODEC_DECODER}")
  fi

  nohup "${SPEECH_BIN}" "${args[@]}" >"${LOG_FILE}" 2>&1 &
  echo $! >"${PID_FILE}"

  for _ in $(seq 1 60); do
    if is_ready; then
      echo "[OK] speech.cpp ready at ${BASE_URL}"
      return 0
    fi
    sleep 0.5
  done
  echo "ERROR: speech.cpp failed to start; see ${LOG_FILE}" >&2
  exit 1
}

case "${ACTION}" in
  start) start_server ;;
  stop) stop_server; echo "speech.cpp stopped." ;;
  restart) stop_server; start_server ;;
  status)
    if is_ready; then
      echo "speech.cpp READY at ${BASE_URL}"
      exit 0
    else
      echo "speech.cpp NOT running at ${BASE_URL}"
      exit 1
    fi
    ;;
  *) echo "Unknown action: ${ACTION} (expected start|stop|restart|status)" >&2; exit 1 ;;
esac
