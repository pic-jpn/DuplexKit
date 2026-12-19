"""
Lightweight CPU Streaming ASR wrapper (sherpa-onnx SenseVoiceSmall INT8)
for DuplexKit TEXT_ONLY mode (Streaming ASR -> Incremental Text KV).

No PyTorch dependency: uses only numpy + sherpa_onnx so it can run safely
inside `streaming_kv_server.py` alongside `duplex.dll` without OpenMP conflicts.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import threading
import time
from typing import Optional

import numpy as np

_LOCAL_APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "DuplexKit"
DEFAULT_SENSEVOICE_DIR = os.environ.get(
    "DUPLEX_ASR_MODEL_DIR",
    str(_LOCAL_APP_DATA / "asr-models" / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"),
)

_TAG_RE = re.compile(r"<\|[^|>]+\|>")


def find_default_asr_model_dir(explicit_dir: str = "") -> Optional[Path]:
    """Return a valid SenseVoice ONNX directory if present, else None."""
    candidates = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    candidates.append(Path(DEFAULT_SENSEVOICE_DIR))
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("model*.onnx")) and (cand / "tokens.txt").is_file():
            return cand
    return None


class SherpaSenseVoiceASR:
    """
    Fast CPU INT8 Japanese/Multilingual ASR using sherpa-onnx SenseVoiceSmall.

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
                f"SenseVoice ONNX model not found (checked: {model_dir or DEFAULT_SENSEVOICE_DIR})"
            )
        self.model_dir = resolved
        self.language = str(language or "ja")
        self.use_itn = bool(use_itn)
        self.num_threads = int(num_threads)
        self.rms_silence_threshold = float(rms_silence_threshold)
        self.max_window_sec = float(max_window_sec)
        self._lock = threading.Lock()
        self.last_latency_ms: float = 0.0

        import sherpa_onnx

        model_onnx = sorted(self.model_dir.glob("model*.onnx"))[0]
        tokens_txt = self.model_dir / "tokens.txt"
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
        return clean

    def __call__(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> str:
        return self.transcribe_pcm_f32(pcm_f32_bytes, sample_rate=sample_rate)
