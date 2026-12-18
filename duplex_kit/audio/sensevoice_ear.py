"""
Plan 1 (L1) 次世代ストリーミング耳モジュール:
  - SenseVoiceASRExtractor : CPU INT8 (sherpa-onnx) による超低遅延日英韓中 ASR + 感情/音響イベントタグ
  - YamnetAudioGate        : CPU YAMNet (AudioSet 521クラス) による非言語音 (キーボード/クリック/雑音/無音) フィルタ
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from duplex_kit.audio.streaming_ear import AlignedSegment, AudioNormalizer


def _find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No match for {pattern} in {directory}")
    return matches[0]


def _ensure_torch_audioset_importable() -> bool:
    """Pure-Python の torch_audioset だけを Python 3.12 venv から安全に解決する."""
    try:
        import torch_audioset  # noqa: F401
        return True
    except ImportError:
        pass

    pkg_dir = Path("/home/ayame/qwen3-asr/.venv/lib/python3.12/site-packages/torch_audioset")
    init_py = pkg_dir / "__init__.py"
    if not init_py.is_file():
        return False

    try:
        spec = importlib.util.spec_from_file_location(
            "torch_audioset",
            str(init_py),
            submodule_search_locations=[str(pkg_dir)],
        )
        if spec is None or spec.loader is None:
            return False
        mod = importlib.util.module_from_spec(spec)
        sys.modules["torch_audioset"] = mod
        spec.loader.exec_module(mod)
        return True
    except Exception:
        sys.modules.pop("torch_audioset", None)
        return False


class SenseVoiceASRExtractor:
    """
    `WhisperTimestampExtractor` と互換インターフェースを持つ CPU SenseVoiceSmall INT8 ASR.
    純粋無音チャンクで発生する「こ。」ハルシネーションを RMS 閾値で抑止する.
    """

    def __init__(
        self,
        model_dir: str = "/home/ayame/universal_moshi_workspace/gate2_models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        num_threads: int = 4,
        language: str = "ja",
        use_itn: bool = True,
        rms_silence_threshold: float = 0.004,
        sensevoice_site_packages: str = "/home/ayame/universal_moshi_workspace/gate2_venv/lib/python3.10/site-packages",
    ):
        self.model_dir = Path(model_dir)
        self.num_threads = int(num_threads)
        self.language = str(language or "ja")
        self.use_itn = bool(use_itn)
        self.rms_silence_threshold = float(rms_silence_threshold)
        self._sensevoice_site_packages = sensevoice_site_packages
        self._normalizer_16k = AudioNormalizer(target_sr=16000)
        self._infer_lock = threading.Lock()
        self._recognizer: Optional[Any] = None

        self.last_emotion: str = ""
        self.last_event: str = ""
        self.last_lang: str = ""
        self.last_latency_ms: float = 0.0

        self._load_recognizer()
        self.warm_up()

    def _load_recognizer(self) -> None:
        if os.path.isdir(self._sensevoice_site_packages) and self._sensevoice_site_packages not in sys.path:
            sys.path.append(self._sensevoice_site_packages)
        import sherpa_onnx

        model_onnx = _find_one(self.model_dir, "model*.onnx")
        tokens_txt = _find_one(self.model_dir, "tokens.txt")
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_onnx),
            tokens=str(tokens_txt),
            num_threads=self.num_threads,
            language=self.language,
            use_itn=self.use_itn,
            provider="cpu",
        )

    def warm_up(self) -> None:
        if self._recognizer is None:
            return
        dummy = (np.random.default_rng(0).standard_normal(4800).astype(np.float32) * 0.01)
        _ = self.transcribe_np_with_metadata(dummy)

    def transcribe_np_with_metadata(self, wav_16k: np.ndarray) -> Dict[str, Any]:
        if self._recognizer is None:
            return {"text": "", "emotion": "", "event": "", "lang": "", "latency_ms": 0.0}
        arr = np.ascontiguousarray(wav_16k, dtype=np.float32).reshape(-1)
        dur = float(len(arr)) / 16000.0
        rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) > 0 else 0.0
        if dur < 0.16 or rms < self.rms_silence_threshold:
            self.last_emotion = ""
            self.last_event = ""
            self.last_lang = ""
            self.last_latency_ms = 0.0
            return {"text": "", "emotion": "", "event": "", "lang": "", "latency_ms": 0.0}

        t0 = time.perf_counter()
        with self._infer_lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(16000, arr)
            self._recognizer.decode_stream(stream)
            res = stream.result
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = str(getattr(res, "text", "") or "").strip()
        emotion = str(getattr(res, "emotion", "") or "")
        event = str(getattr(res, "event", "") or "")
        lang = str(getattr(res, "lang", "") or "")

        self.last_emotion = emotion
        self.last_event = event
        self.last_lang = lang
        self.last_latency_ms = latency_ms
        return {
            "text": text,
            "emotion": emotion,
            "event": event,
            "lang": lang,
            "latency_ms": latency_ms,
        }

    def transcribe_waveform_with_confidence(
        self,
        waveform_24k: torch.Tensor,
        sample_rate: int = 24000,
        min_avg_logprob: float = -1.15,
    ) -> Tuple[str, List[AlignedSegment], float]:
        del min_avg_logprob
        wav_1d = waveform_24k.detach().cpu().float().view(-1)
        dur = float(wav_1d.numel()) / float(max(1, sample_rate))
        if dur < 0.16:
            return "", [], -9.0
        rms = float(torch.sqrt(torch.mean(wav_1d ** 2)).item())
        if rms < self.rms_silence_threshold:
            return "", [], -9.0

        wav_16k = self._normalizer_16k.resample(wav_1d.unsqueeze(0), orig_sr=sample_rate, target_sr=16000)
        audio_np = wav_16k.view(-1).numpy()
        meta = self.transcribe_np_with_metadata(audio_np)
        text = str(meta["text"] or "").strip()
        if not text:
            return "", [], -9.0
        segs = [AlignedSegment(text=text, start_sec=0.0, end_sec=round(dur, 3))]
        return text, segs, -0.10

    def transcribe_waveform(
        self,
        waveform_24k: torch.Tensor,
        sample_rate: int = 24000,
    ) -> Tuple[str, List[AlignedSegment]]:
        text, segs, _ = self.transcribe_waveform_with_confidence(
            waveform_24k=waveform_24k,
            sample_rate=sample_rate,
        )
        return text, segs


class YamnetAudioGate:
    """
    CPU YAMNet 非言語イベントフィルタ.
    キーボード打鍵音・クリック音・室内ノイズ・無音で LLM や Barge-in が誤起動するのを防ぐ.
    """

    def __init__(
        self,
        model_path: str = "/home/ayame/qwen3-asr/models/yamnet.pth",
        labels_path: str = "/home/ayame/qwen3-asr/models/yamnet_labels.txt",
        speech_threshold: float = 0.20,
        device: str = "cpu",
    ):
        self.model_path = model_path
        self.labels_path = labels_path
        self.speech_threshold = float(speech_threshold)
        self.device = device
        self._normalizer_16k = AudioNormalizer(target_sr=16000)
        self._classifier: Optional[Any] = None
        self._speech_labels: Tuple[str, ...] = ()
        self.backend_name: str = "fallback_rms"

        self._try_load_yamnet()

    def _try_load_yamnet(self) -> None:
        qwen_dir = "/home/ayame/qwen3-asr"
        if os.path.isdir(qwen_dir) and qwen_dir not in sys.path:
            sys.path.append(qwen_dir)

        if not _ensure_torch_audioset_importable():
            return

        try:
            os.environ.setdefault("QWEN3_AUDIO_EVENT_SPEECH_THRESHOLD", f"{self.speech_threshold:.2f}")
            from audio_events import SPEECH_LABELS, YamnetAudioClassifier

            if not Path(self.model_path).is_file() or not Path(self.labels_path).is_file():
                return
            clf = YamnetAudioClassifier(
                model_path=self.model_path,
                labels_path=self.labels_path,
                device=self.device,
            )
            clf._speech_threshold = self.speech_threshold
            clf.warm_up()
            self._classifier = clf
            self._speech_labels = tuple(SPEECH_LABELS)
            self.backend_name = "yamnet_cpu"
        except Exception:
            self._classifier = None
            self.backend_name = "fallback_rms"

    def classify_waveform_24k(
        self,
        waveform_24k: torch.Tensor,
        sample_rate: int = 24000,
    ) -> Dict[str, Any]:
        wav_1d = waveform_24k.detach().cpu().float().view(-1)
        if wav_1d.numel() == 0:
            return {
                "is_speech": False,
                "kind": "silence",
                "confidence": 1.0,
                "speech_score": 0.0,
                "events": [],
                "backend": self.backend_name,
            }

        rms = float(torch.sqrt(torch.mean(wav_1d ** 2)).item())
        if rms < 0.003:
            return {
                "is_speech": False,
                "kind": "silence",
                "confidence": 1.0,
                "speech_score": 0.0,
                "events": [],
                "backend": self.backend_name,
            }

        wav_16k = self._normalizer_16k.resample(wav_1d.unsqueeze(0), orig_sr=sample_rate, target_sr=16000)
        arr = wav_16k.view(-1).numpy()

        if self._classifier is not None:
            pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
            pred = self._classifier.classify_pcm_s16le(pcm16, sample_rate=16000)
            payload = pred.as_payload()
            events = payload.get("events") or []
            top_speech = 0.0
            for label, score in events:
                if label in self._speech_labels:
                    top_speech = max(top_speech, float(score))
            kind = str(payload.get("kind") or "noise")
            is_speech = (kind == "speech") or (top_speech >= self.speech_threshold)
            return {
                "is_speech": bool(is_speech),
                "kind": kind,
                "confidence": float(payload.get("confidence", 0.0)),
                "speech_score": round(top_speech, 4),
                "events": events,
                "inference_ms": float(payload.get("inference_ms", 0.0)),
                "backend": self.backend_name,
            }

        # Fallback: 急峻なクリック音・インパルス雑音を Crest factor で弾く
        peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
        crest = peak / max(rms, 1e-6)
        is_click = crest > 9.5 and rms < 0.08
        return {
            "is_speech": (not is_click) and rms >= 0.006,
            "kind": "noise" if is_click else "speech",
            "confidence": 0.7 if not is_click else 0.85,
            "speech_score": 0.65 if not is_click else 0.05,
            "events": [("Speech", 0.65)] if not is_click else [("Click", 0.85)],
            "backend": "fallback_rms",
        }
