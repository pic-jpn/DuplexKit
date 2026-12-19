#!/usr/bin/env bash
set -euo pipefail

export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_ALLOC_CONF="max_split_size_mb:128"
export PYTORCH_HIP_ALLOC_CONF="max_split_size_mb:128"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}"

exec /home/ayame/Irodori-TTS/.venv/bin/python -u \
    "${SCRIPT_DIR}/web_server.py" "$@"
