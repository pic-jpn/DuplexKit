#!/usr/bin/env bash
set -euo pipefail

export HOME="/home/ayame"
export TORCH_HOME="/home/ayame/.cache/torch"
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export MIOPEN_FIND_MODE=FAST
export MIOPEN_LOG_LEVEL=3
export PYTORCH_ALLOC_CONF="max_split_size_mb:128"
export PYTORCH_HIP_ALLOC_CONF="max_split_size_mb:128"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAAI_PY="/home/ayame/maai_talk_workspace/.venv/bin/python"
GATE2_PY="/home/ayame/universal_moshi_workspace/gate2_venv/bin/python"

if [[ "${1:-}" != "--from-miotts" ]]; then
    echo "=== [1/4] Gate 3b Qwen3-TTS-0.6B (Kanji vs Partial Kana vs Full Kana vs Bi-stream) ==="
    "${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3b_qwen3_kana.py"
fi

echo "=== [2/4] Gate 3b MioTTS-0.6B + MioCodec-25Hz-24kHz ==="
"${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3b_miotts.py"

echo "=== [3/4] Speaker Cosine Sim + faster-whisper-small Kana ASR ==="
"${MAAI_PY}" -u "${SCRIPTS_DIR}/score_gate3b_and_merge.py" --part spk_and_whisper

echo "=== [4/4] SenseVoiceSmall INT8 CER + Report Merge ==="
"${GATE2_PY}" -u "${SCRIPTS_DIR}/score_gate3b_and_merge.py" --part sensevoice_and_merge
