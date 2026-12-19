#!/usr/bin/env bash
set -euo pipefail

export HOME="/home/ayame"
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

exec /home/ayame/maai_talk_workspace/.venv/bin/python -u \
    "${SCRIPT_DIR}/bench_gate1_turn_predictor.py"
