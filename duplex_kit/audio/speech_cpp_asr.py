"""
GPU Streaming ASR client backed by Windows-native Vulkan `speech.cpp` HTTP server
(`POST /v1/audio/transcriptions`), compatible with DuplexKit TEXT_ONLY mode
(Streaming ASR -> LCP Incremental Text KV).

Default model: `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` (DeNA AI FastConformer,
0.68 GB Q8_0 on Vulkan GPU). Also works transparently with any `speech.cpp` recognition
model (`qwen3-asr-1.7b`, `parakeet-tdt_ctc-0.6b-ja-dialogue`, `reazonspeech-v2`, etc.).

No PyTorch dependency: uses only stdlib (`http.client`, `wave`, `json`) + `numpy` so it
runs safely inside `streaming_kv_server.py` without DLL conflicts with `llama-rocm`.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import socket
import threading
import time
from typing import Optional
from urllib.parse import urlparse
import wave

import numpy as np

DEFAULT_SPEECH_CPP_ASR_ENDPOINT = (
    os.environ.get("DUPLEX_ASR_ENDPOINT", "").strip()
    or "http://127.0.0.1:7860/v1/audio/transcriptions"
)
DEFAULT_SPEECH_CPP_ASR_MODEL = (
    os.environ.get("DUPLEX_ASR_MODEL", "").strip()
    or "nemotron-3.5-asr-streaming-0.6b-ja-dialogue"
)


def _parse_endpoint(endpoint_url: str) -> tuple[str, int, str]:
    parsed = urlparse(endpoint_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    path = parsed.path or "/v1/audio/transcriptions"
    return host, port, path


def detect_speech_cpp_asr(
    endpoint_url: str = DEFAULT_SPEECH_CPP_ASR_ENDPOINT,
    timeout: float = 1.5,
) -> Optional[str]:
    """
    Query `GET /v1/models` on the speech.cpp server and return the loaded recognition
    model ID if an ASR model is currently served, else None.
    """
    host, port, _ = _parse_endpoint(endpoint_url)
    conn: Optional[http.client.HTTPConnection] = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=float(timeout))
        conn.request("GET", "/v1/models", headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        payload = json.loads(raw.decode("utf-8"))
        for item in payload.get("data", []):
            speech_meta = item.get("speech") or {}
            if str(speech_meta.get("task", "")).lower() == "recognition":
                return str(item.get("id") or speech_meta.get("name") or "speech_cpp_asr")
        return None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


class SpeechCppASR:
    """
    Fast Vulkan GPU Japanese ASR via `speech.cpp` (`POST /v1/audio/transcriptions`).

    Callable signature matches `_TextTurnInputFeeder`'s `asr_transcribe_fn(pcm_f32_bytes, sample_rate) -> str`.
    """

    def __init__(
        self,
        endpoint_url: str = DEFAULT_SPEECH_CPP_ASR_ENDPOINT,
        language: str = "ja",
        model_name: str = "",
        timeout_sec: float = 10.0,
        rms_silence_threshold: float = 0.010,
        active_frame_rms_threshold: float = 0.013,
        min_active_ms: float = 100.0,
        min_peak_threshold: float = 0.030,
        max_window_sec: float = 24.0,
    ):
        self.endpoint_url = str(endpoint_url or DEFAULT_SPEECH_CPP_ASR_ENDPOINT).strip()
        self.host, self.port, self.path = _parse_endpoint(self.endpoint_url)
        self.language = str(language or "ja")
        # Leave model_name empty unless explicitly requested so speech.cpp automatically
        # routes to whichever recognition model is loaded (avoids case-mismatch 404s).
        self.model_name = str(model_name or "").strip()
        self.timeout_sec = float(timeout_sec)
        self.rms_silence_threshold = float(rms_silence_threshold)
        self.active_frame_rms_threshold = float(active_frame_rms_threshold)
        self.min_active_ms = float(min_active_ms)
        self.min_peak_threshold = float(min_peak_threshold)
        self.max_window_sec = float(max_window_sec)

        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._last_trimmed_digest: str = ""
        self._last_trimmed_len: int = 0
        self._last_transcript: str = ""
        self.last_latency_ms: float = 0.0
        self.asr_kind: str = "speech_cpp"
        self.detected_model: str = detect_speech_cpp_asr(self.endpoint_url, timeout=1.5) or (
            self.model_name or DEFAULT_SPEECH_CPP_ASR_MODEL
        )
        print(
            f"[SpeechCppASR] ready: endpoint={self.endpoint_url} model={self.detected_model}",
            flush=True,
        )

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass
            self._conn = conn
        return self._conn

    def _reset_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    @staticmethod
    def _encode_wav_bytes(wav_f32: np.ndarray, sample_rate: int) -> bytes:
        pcm16 = (np.clip(wav_f32, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.writeframes(pcm16)
        return buf.getvalue()

    def _post_wav(self, wav_bytes: bytes) -> str:
        boundary = "----DuplexKitSpeechCppASR"
        parts = []
        if self.model_name:
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="model"\r\n\r\n'
                    f"{self.model_name}\r\n"
                ).encode("utf-8")
            )
        if self.language:
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="language"\r\n\r\n'
                    f"{self.language}\r\n"
                ).encode("utf-8")
            )
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
                f"Content-Type: audio/wav\r\n\r\n"
            ).encode("utf-8")
        )
        parts.append(wav_bytes)
        parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        headers = {
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }

        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                conn = self._get_conn()
                conn.request("POST", self.path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200:
                    raise RuntimeError(
                        f"speech.cpp ASR HTTP {resp.status}: {raw.decode('utf-8', errors='replace')}"
                    )
                data = json.loads(raw.decode("utf-8"))
                return str(data.get("text", "") or "").strip()
            except Exception as exc:
                last_exc = exc
                self._reset_conn()
                if attempt == 0:
                    continue
        if last_exc is not None:
            raise last_exc
        return ""

    def transcribe_pcm_f32(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> str:
        if not pcm_f32_bytes:
            return ""
        sr = int(sample_rate or 16000)
        wav = np.frombuffer(pcm_f32_bytes, dtype=np.float32)
        if wav.size < int(sr * 0.12):
            return ""

        max_samples = int(sr * self.max_window_sec)
        if wav.size > max_samples:
            wav = wav[-max_samples:]

        # Energy & active-speech gate + leading/trailing silence trim (160ms padding).
        # Skips pure silence in 0ms and prevents hallucinations on LLM-based ASR models
        # (e.g. qwen3-asr-1.7b) while preserving soft onset fillers ("あっ", "ねー").
        peak = float(np.max(np.abs(wav)))
        if peak < self.min_peak_threshold:
            return ""

        frame_len = max(1, int(sr * 0.02))  # 20ms frames
        n_frames = wav.size // frame_len
        if n_frames <= 0:
            return ""
        frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        active_idx = np.flatnonzero(frame_rms >= self.active_frame_rms_threshold)
        min_active_frames = max(1, int(round(self.min_active_ms / 20.0)))
        if active_idx.size < min_active_frames:
            return ""

        # 120ms (6 frames) trailing pad preserves soft sentence-final Japanese morae ("〜くらい？")
        # while still stabilizing by sil=2 (160ms) so subsequent silence probes hit the 0.02ms cache!
        lead_pad_frames = 6  # 120ms leading pad (preserves soft consonant onsets)
        tail_pad_frames = 6  # 120ms trailing pad
        start_f = max(0, int(active_idx[0]) - lead_pad_frames)
        end_f = min(n_frames, int(active_idx[-1]) + 1 + tail_pad_frames)
        wav_trimmed = wav[start_f * frame_len : end_f * frame_len]

        rms = float(np.sqrt(np.mean(np.square(wav_trimmed), dtype=np.float64)))
        if rms < self.rms_silence_threshold:
            return ""

        # Fast 0.02ms cache hit during trailing silence: once active speech ends, wav_trimmed is
        # identical across subsequent silence probes, freeing speech.cpp (:7860) 100% for TTS!
        raw_view = wav_trimmed.tobytes()
        digest = hashlib.blake2b(raw_view, digest_size=12).hexdigest()
        if len(raw_view) == self._last_trimmed_len and digest == self._last_trimmed_digest:
            self.last_latency_ms = 0.0
            return self._last_transcript

        wav_bytes = self._encode_wav_bytes(wav_trimmed, sr)
        t0 = time.perf_counter()
        with self._lock:
            text = self._post_wav(wav_bytes)
            self._last_trimmed_len = len(raw_view)
            self._last_trimmed_digest = digest
            self._last_transcript = text
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return text

    def close(self) -> None:
        with self._lock:
            self._reset_conn()

    def __call__(self, pcm_f32_bytes: bytes, sample_rate: int = 16000) -> str:
        return self.transcribe_pcm_f32(pcm_f32_bytes, sample_rate=sample_rate)
