#!/usr/bin/env bash
set -euo pipefail

export HOME="/home/ayame"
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
COSY_PP="/home/ayame/tts_eval_sandbox/CosyVoice:/home/ayame/tts_eval_sandbox/CosyVoice/third_party/Matcha-TTS:/home/ayame/tts_eval_sandbox/cosy_deps"

if [[ "${1:-}" == "--smoke" ]]; then
    echo "=== [SMOKE] Qwen3-TTS-12Hz-0.6B-Base ==="
    exec "${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3_qwen3_tts.py" --smoke
fi

if [[ "${1:-}" != "--from-cosy" ]]; then
    echo "=== [1/4] Qwen3-TTS-12Hz-0.6B-Base (Suites Q1, Q2, Q3) ==="
    "${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3_qwen3_tts.py"
fi

echo "=== [2/4] Fun-CosyVoice3-0.5B-2512 (Suites C1, C2) ==="
PYTHONPATH="${COSY_PP}:${PYTHONPATH:-}" "${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3_cosyvoice3.py"

echo "=== [3/4] Speaker Cosine Similarity (ECAPA-TDNN) ==="
"${MAAI_PY}" -u "${SCRIPTS_DIR}/bench_gate3_qwen3_tts.py" --compute-spk-sim

echo "=== [4/4] SenseVoiceSmall INT8 CER Scoring + Final Report Merge ==="
"${GATE2_PY}" -u "${SCRIPTS_DIR}/score_gate3_cer_and_merge.py"
