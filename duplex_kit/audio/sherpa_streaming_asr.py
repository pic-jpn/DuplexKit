"""
Lightweight CPU Streaming ASR wrapper (sherpa-onnx) for DuplexKit TEXT_ONLY mode
(Streaming ASR -> Incremental Text KV).

Supports both:
  1. Moonshine Base JA quantized (Japanese-specialized, preferred when present)
     - `encoder_model.ort` + `decoder_model_merged.ort` + `tokens.txt`
  2. SenseVoiceSmall INT8 (multilingual fallback)
     - `model*.onnx` + `tokens.txt`

No PyTorch dependency: uses only numpy + sherpa_onnx so it can run safely
inside `streaming_kv_server.py` alongside `duplex.dll`.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
import time
from typing import Optional, Tuple

import numpy as np

_LOCAL_APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "DuplexKit"
DEFAULT_MOONSHINE_JA_DIR = str(_LOCAL_APP_DATA / "asr-models" / "moonshine-base-ja")
DEFAULT_SENSEVOICE_DIR = str(
    _LOCAL_APP_DATA / "asr-models" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
)
ENV_ASR_MODEL_DIR = os.environ.get("DUPLEX_ASR_MODEL_DIR", "").strip()

_TAG_RE = re.compile(r"<\|[^|>]+\|>")
_CJK_SPACE_RE = re.compile(r"(?<=[\u3000-\u9fff\uff00-\uffef])\s+(?=[\u3000-\u9fff\uff00-\uffef])")


def _detect_asr_kind(directory: Path) -> Optional[str]:
    if not directory.is_dir() or not (directory / "tokens.txt").is_file():
        return None
    if (directory / "encoder_model.ort").is_file() and (directory / "decoder_model_merged.ort").is_file():
        return "moonshine_v2"
    if any(directory.glob("model*.onnx")):
        return "sense_voice"
    return None


def find_default_asr_model_dir(explicit_dir: str = "") -> Optional[Path]:
    """Return the best available sherpa-onnx ASR directory (Moonshine JA preferred, else SenseVoice)."""
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    if ENV_ASR_MODEL_DIR:
        candidates.append(Path(ENV_ASR_MODEL_DIR))
    candidates.append(Path(DEFAULT_MOONSHINE_JA_DIR))
    candidates.append(Path(DEFAULT_SENSEVOICE_DIR))

    for cand in candidates:
        if _detect_asr_kind(cand) is not None:
            return cand
    return None


class SherpaSenseVoiceASR:
    """
    Fast CPU Japanese ASR using sherpa-onnx (auto-selects Moonshine Base JA v2 or SenseVoiceSmall INT8).

    Callable signature matches `_TextTurnInputFeeder`'s `asr_transcribe_fn(pcm_f32_bytes, sample_rate) -> str`.
    """

    def __init__(
        self,
        model_dir: str = "",
        language: str = "ja",
        use_itn: bool = True,
        num_threads: int = 4,
        rms_silence_threshold: float = 0.004,
        max_window_sec: float = 18.0,
    ):
        resolved = find_default_asr_model_dir(model_dir)
        if resolved is None:
            raise FileNotFoundError(
                f"No sherpa-onnx ASR model found (checked: {model_dir or DEFAULT_MOONSHINE_JA_DIR})"
            )
        kind = _detect_asr_kind(resolved)
        if kind is None:
            raise FileNotFoundError(f"Unsupported ASR model directory: {resolved}")

        self.model_dir = resolved
        self.asr_kind = kind
        self.language = str(language or "ja")
        self.use_itn = bool(use_itn)
        self.num_threads = int(num_threads)
        self.rms_silence_threshold = float(rms_silence_threshold)
        self.max_window_sec = float(max_window_sec)
        self._lock = threading.Lock()
        self.last_latency_ms: float = 0.0

        import sherpa_onnx

        tokens_txt = self.model_dir / "tokens.txt"
        if self.asr_kind == "moonshine_v2":
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
                encoder=str(self.model_dir / "encoder_model.ort"),
                decoder=str(self.model_dir / "decoder_model_merged.ort"),
                tokens=str(tokens_txt),
                num_threads=self.num_threads,
                provider="cpu",
                debug=False,
            )
        else:
            model_onnx = sorted(self.model_dir.glob("model*.onnx"))[0]
            self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model_onnx),
                tokens=str(tokens_txt),
                num_threads=self.num_threads,
                language=self.language,
                use_itn=self.use_itn,
                provider="cpu",
                debug=False,
            )
        self._warmup()
        print(f"[SherpaASR] ready: kind={self.asr_kind} dir={self.model_dir.name}", flush=True)

    def _warmup(self) -> None:
        zeros = np.zeros(int(16000 * 0.3), dtype=np.float32)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, zeros)
        self._recognizer.decode_stream(stream)

    def transcribe_pcm_f32(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_f32_bytes:
            return ""
        sr = int(sample_rate or 16000)
        wav = np.frombuffer(pcm_f32_bytes, dtype=np.float32)
        if wav.size < int(sr * 0.12):
            return ""

        # Cap window for very long monologues so CPU ASR stays bounded
        max_samples = int(sr * self.max_window_sec)
        if wav.size > max_samples:
            wav = wav[-max_samples:]

        rms = float(np.sqrt(np.mean(np.square(wav), dtype=np.float64)))
        if rms < self.rms_silence_threshold:
            return ""

        t0 = time.perf_counter()
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sr, wav)
            self._recognizer.decode_stream(stream)
            raw_text = str(getattr(stream.result, "text", "") or "")
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        clean = _TAG_RE.sub("", raw_text).strip()
        if self.asr_kind == "moonshine_v2" and clean:
            clean = _CJK_SPACE_RE.sub("", clean)
        return clean

    def __call__(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> str:
        return self.transcribe_pcm_f32(pcm_f32_bytes, sample_rate=sample_rate)
