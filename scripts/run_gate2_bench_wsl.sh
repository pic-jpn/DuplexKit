#!/usr/bin/env bash
set -euo pipefail

export HOME="/home/ayame"
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="${SCRIPT_DIR}/bench_gate2_streaming_ear.py"

echo "=== [1/4] Running sherpa-onnx candidates (gate2_venv) ==="
/home/ayame/universal_moshi_workspace/gate2_venv/bin/python -u "${SCRIPT}" --part sherpa --threads 4

echo "=== [2/4] Running baseline ROCmGPUWhisperEngine (Irodori-TTS/.venv) ==="
/home/ayame/Irodori-TTS/.venv/bin/python -u "${SCRIPT}" --part whisper

echo "=== [3/4] Running YAMNet audio event classifier (qwen3-asr/.venv) ==="
/home/ayame/qwen3-asr/.venv/bin/python -u "${SCRIPT}" --part yamnet

echo "=== [4/4] Merging Gate 2 report ==="
/home/ayame/universal_moshi_workspace/gate2_venv/bin/python -u "${SCRIPT}" --part merge
