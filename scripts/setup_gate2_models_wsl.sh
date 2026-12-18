#!/usr/bin/env bash
set -euo pipefail

export HOME="/home/ayame"
unset HF_HUB_OFFLINE || true
unset TRANSFORMERS_OFFLINE || true

WS="/home/ayame/universal_moshi_workspace"
VENV="${WS}/gate2_venv"
MODELS="${WS}/gate2_models"
mkdir -p "${MODELS}"

if [ ! -x "${VENV}/bin/python" ]; then
    echo "[Setup] Creating venv at ${VENV}..."
    PY_BIN="/home/ayame/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3"
    if [ ! -x "${PY_BIN}" ]; then
        PY_BIN="python3"
    fi
    if command -v uv >/dev/null 2>&1; then
        uv venv "${VENV}" --python "${PY_BIN}"
    else
        "${PY_BIN}" -m venv "${VENV}"
    fi
fi

echo "[Setup] Installing sherpa-onnx, numpy, soundfile, huggingface_hub..."
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV}/bin/python" -U sherpa-onnx numpy soundfile huggingface_hub
else
    "${VENV}/bin/pip" install -U pip sherpa-onnx numpy soundfile huggingface_hub
fi

echo "[Setup] Checking sherpa_onnx API..."
"${VENV}/bin/python" -c "import sherpa_onnx; print('sherpa_onnx:', sherpa_onnx.__version__); print('OnlineRecognizer.from_transducer:', hasattr(sherpa_onnx.OnlineRecognizer, 'from_transducer')); print('OfflineRecognizer.from_sense_voice:', hasattr(sherpa_onnx.OfflineRecognizer, 'from_sense_voice')); print('OfflineRecognizer.from_moonshine_v2:', hasattr(sherpa_onnx.OfflineRecognizer, 'from_moonshine_v2')); print('OfflineRecognizer.from_moonshine:', hasattr(sherpa_onnx.OfflineRecognizer, 'from_moonshine'))"

cd "${MODELS}"

# 1. Streaming Zipformer Multilingual
ZIP_DIR="${MODELS}/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10"
if [ ! -d "${ZIP_DIR}" ]; then
    echo "[Download] Streaming Zipformer..."
    curl -fL --retry 3 -o zipformer.tar.bz2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10.tar.bz2"
    tar -xjf zipformer.tar.bz2
    rm -f zipformer.tar.bz2
fi

# 2. SenseVoiceSmall INT8
SV_DIR="${MODELS}/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
if [ ! -d "${SV_DIR}" ]; then
    echo "[Download] SenseVoiceSmall INT8..."
    curl -fL --retry 3 -o sensevoice.tar.bz2 "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2"
    tar -xjf sensevoice.tar.bz2
    rm -f sensevoice.tar.bz2
fi

# 3. Moonshine Base JA Quantized
MS_DIR="${MODELS}/moonshine-base-ja"
if [ ! -f "${MS_DIR}/tokens.txt" ]; then
    echo "[Download] Moonshine Base JA Quantized..."
    "${VENV}/bin/python" -c "from huggingface_hub import snapshot_download; snapshot_download('csukuangfj2/sherpa-onnx-moonshine-base-ja-quantized-2026-02-27', local_dir='${MS_DIR}')"
fi

echo "=== Extracted Model Files ==="
ls -la "${ZIP_DIR}"
echo "---"
ls -la "${SV_DIR}"
echo "---"
ls -la "${MS_DIR}"
