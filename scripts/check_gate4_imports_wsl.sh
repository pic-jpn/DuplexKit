#!/usr/bin/env bash
set -euo pipefail
export HOME="/home/ayame"
export TORCH_HOME="/home/ayame/.cache/torch"
export HSA_ENABLE_DXG_DETECTION=1
export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export MIOPEN_FIND_MODE=FAST
export MIOPEN_LOG_LEVEL=3
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONPATH="/mnt/d/Google Drive/DuplexKit"

/home/ayame/maai_talk_workspace/.venv/bin/python - <<'PY'
import sys
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.audio.sensevoice_ear import SenseVoiceASRExtractor, YamnetAudioGate
from duplex_kit.runtime.acoustic_turn import AcousticTurnPredictor
from duplex_kit.tts.miotts_backend import MioTTSZeroShotTTSBackend
from duplex_kit.runtime.engine import RealtimeFullDuplexEngine

c_def = DuplexKitConfig()
c_l1 = DuplexKitConfig.preset_nextgen_l1()
assert c_def.tts_backend == "wsl_irodori", c_def.tts_backend
assert c_def.asr_backend == "whisper", c_def.asr_backend
assert c_def.turn_predictor_backend == "legacy_vad", c_def.turn_predictor_backend
assert c_def.enable_yamnet_gate is False
assert c_l1.tts_backend == "local_miotts", c_l1.tts_backend
assert c_l1.asr_backend == "sensevoice", c_l1.asr_backend
assert c_l1.turn_predictor_backend == "vap_smart_turn", c_l1.turn_predictor_backend
assert c_l1.enable_yamnet_gate is True
assert c_l1.enable_kana_reading_assist is True
assert c_l1.enable_llm_kv_prefill is True
assert c_l1.enable_system1_turn_gate is False
print("IMPORT_SANITY_OK python=" + sys.version.split()[0])
PY
