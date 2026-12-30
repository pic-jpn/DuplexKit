"""
Lightweight Pure-NumPy Real-Time Prosody & Cadence Analyzer (< 0.3ms per chunk).

Designed to run safely inside `streaming_kv_server.py` alongside `duplex.dll` / `llama-rocm`
with ZERO PyTorch dependency, bridging paralinguistic cues (pitch drop, vowel stretch /
hesitation, rising question intonation, and speaker-relative vocal energy/pitch) into
`TEXT_ONLY` / `speech.cpp` ASR Streaming KV sessions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional

import numpy as np


@dataclass
class ProsodySnapshot:
    """Per-step acoustic & prosodic state extracted from 16kHz PCM."""

    voiced_ms: float = 0.0
    tail_silence_ms: float = 0.0
    rms: float = 0.0
    f0_hz: float = 0.0
    f0_delta_st: float = 0.0
    tail_slope_st: float = 0.0
    energy_taper: float = 1.0
    clause_cadence_drop: bool = False
    vowel_stretch: bool = False
    rising_intonation: bool = False
    tone_hint: str = ""
    tension_score: float = 0.0   # -1.0 (very calm/low) .. 0.0 (mid) .. +1.0 (very excited/high)
    tension_level: str = "mid"   # "low" | "mid" | "high"
    emotion_code: str = ""       # SenseVoice / fused code: HAPPY, SAD, ANGRY, SURPRISED, FEARFUL, DISGUSTED, NEUTRAL
    emotion_ja: str = ""         # Japanese label: 嬉しい, 悲しそう, 怒っている, 驚いている, 不安そう, 平常

    @property
    def tension_ja(self) -> str:
        if self.tension_level == "high":
            return "高"
        if self.tension_level == "low":
            return "低"
        return "中"

    def fuse_emotion(self, emotion_code: str = "", emotion_ja: str = "") -> "ProsodySnapshot":
        """Fuse parallel SER/SenseVoice emotion label with real-time acoustic tension."""
        code = (emotion_code or "").strip().upper()
        ja = (emotion_ja or "").strip()
        if code and ja:
            self.emotion_code = code
            self.emotion_ja = ja
        elif not self.emotion_ja:
            # Acoustic fallback when SenseVoice returns UNKNOWN or is unavailable
            if self.tension_score >= 0.45 and self.f0_delta_st >= 1.5:
                self.emotion_code = "HAPPY"
                self.emotion_ja = "楽しそう"
            elif self.tension_score <= -0.45:
                self.emotion_code = "CALM_LOW"
                self.emotion_ja = "落ち着き・控えめ"
            elif self.voiced_ms >= 200.0:
                self.emotion_code = "NEUTRAL"
                self.emotion_ja = "平常"
        return self

    def to_emotion_commit_tag(self) -> str:
        """
        Compact turn-final annotation committed at the tail of finalized user turns so
        both `seq_id=0` and Thinker `seq_id=2` can track emotional flow across turns
        without ever invalidating streaming LCP KV prefixes.
        """
        if not self.emotion_ja and self.tension_level == "mid":
            return ""
        emo = self.emotion_ja or "平常"
        return f"（感情:{emo} / テンション:{self.tension_ja}）"

    def to_contour_probe_note(self, silence_ms: int = 0) -> str:
        """
        Minimal, silence-timer-free paralinguistic contour cue (~3-6 tokens) for `seq_id=0`
        logit probes in `TEXT_ONLY` mode. Conveys ONLY acoustic contours that raw ASR text
        drops (active vowel stretch / hesitation or rising question intonation), avoiding
        explicit silence-duration or sentence-drop strings that could over-trigger `[S]`.
        """
        eff_sil_ms = max(int(silence_ms), int(round(self.tail_silence_ms)))
        if self.vowel_stretch and eff_sil_ms < 200:
            return "（語尾伸び継続中）"
        if self.rising_intonation:
            return "（語尾上昇・疑問調）"
        return ""

    def to_ephemeral_note(
        self,
        silence_ms: int = 0,
        emitted_bcs: Optional[List[str]] = None,
    ) -> str:
        """
        Build a compact ephemeral cue string (~6-18 tokens) appended transiently
        at probe time and immediately rolled back via `seq_rm` so LCP text KV stays clean.
        """
        cues: List[str] = []
        if self.emotion_ja:
            cues.append(f"感情:{self.emotion_ja}")
        if self.tension_level != "mid":
            cues.append(f"テンション:{self.tension_ja}")
        elif self.tone_hint and not self.emotion_ja:
            cues.append(f"声:{self.tone_hint}")

        eff_sil_ms = max(int(silence_ms), int(round(self.tail_silence_ms)))
        if self.vowel_stretch and eff_sil_ms < 200:
            cues.append("語尾伸び継続中")
        elif self.rising_intonation:
            cues.append("語尾上昇・疑問調")
        elif self.clause_cadence_drop:
            cues.append("語尾ピッチ下降")

        if eff_sil_ms >= 160:
            cues.append(f"無音{min(3.0, eff_sil_ms / 1000.0):.2f}秒")

        if emitted_bcs:
            recent = "→".join(x for x in emitted_bcs[-3:] if x)
            if recent:
                cues.append(f"相槌済:{recent}")

        if not cues:
            return ""
        return "（" + " / ".join(cues) + "）"


class StreamingProsodyTracker:
    """
    Stateful per-session prosody tracker with speaker-adaptive baseline F0 & RMS.
    Operates on 16kHz float32 PCM chunks (~160-480ms per push).
    """

    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = int(sample_rate or 16000)
        self.frame_len = max(160, int(round(self.sample_rate * 0.040)))  # 40ms
        self.hop_len = max(80, int(round(self.sample_rate * 0.020)))     # 20ms
        self.min_lag = max(1, int(round(self.sample_rate / 420.0)))
        self.max_lag = max(self.min_lag + 2, int(round(self.sample_rate / 80.0)))
        self._window = np.hanning(self.frame_len).astype(np.float32)

        # Speaker-adaptive baseline (persists across turns within a session)
        self.baseline_f0_hz: float = 0.0
        self.baseline_rms: float = 0.045
        self._calibrated_frames: int = 0

        # Per-turn rolling frame history (up to last ~2.0s = 100 hops @ 20ms)
        self._turn_f0: List[float] = []
        self._turn_conf: List[float] = []
        self._turn_rms: List[float] = []
        self._residual = np.zeros(0, dtype=np.float32)
        self._turn_peak_tension_score: float = 0.0
        self.last_snapshot = ProsodySnapshot()

    def reset_session(self) -> None:
        self.baseline_f0_hz = 0.0
        self.baseline_rms = 0.045
        self._calibrated_frames = 0
        self.reset_turn()

    def reset_turn(self) -> None:
        self._turn_f0.clear()
        self._turn_conf.clear()
        self._turn_rms.clear()
        self._residual = np.zeros(0, dtype=np.float32)
        self._turn_peak_tension_score = 0.0
        self.last_snapshot = ProsodySnapshot()

    def _estimate_frame_f0(self, frame: np.ndarray) -> tuple[float, float]:
        """Fast FFT autocorrelation pitch estimate -> (f0_hz, periodicity_conf)."""
        x = (frame - float(np.mean(frame))) * self._window
        n_fft = 1 << (self.frame_len * 2 - 1).bit_length()
        spec = np.fft.rfft(x, n=n_fft)
        power = spec.real * spec.real + spec.imag * spec.imag
        ac = np.fft.irfft(power, n=n_fft)
        ac0 = float(ac[0]) + 1e-12
        if ac0 <= 1e-9 or self.max_lag >= ac.size:
            return 0.0, 0.0
        region = ac[self.min_lag : self.max_lag + 1] / ac0
        if region.size == 0:
            return 0.0, 0.0
        rel_idx = int(np.argmax(region))
        peak_conf = float(region[rel_idx])
        if peak_conf < 0.30:
            return 0.0, peak_conf
        lag = self.min_lag + rel_idx
        f0 = float(self.sample_rate) / float(lag)
        return f0, peak_conf

    def update(self, pcm_f32_bytes: bytes) -> ProsodySnapshot:
        if not pcm_f32_bytes:
            return self.last_snapshot
        chunk = np.frombuffer(pcm_f32_bytes, dtype=np.float32)
        if chunk.size == 0:
            return self.last_snapshot

        wav = np.concatenate([self._residual, chunk]) if self._residual.size > 0 else chunk
        if wav.size < self.frame_len:
            self._residual = wav.copy()
            return self.last_snapshot

        n_hops = 1 + (wav.size - self.frame_len) // self.hop_len
        consumed = n_hops * self.hop_len
        self._residual = wav[consumed:].copy()

        voice_rms_thr = max(0.010, self.baseline_rms * 0.24)
        for i in range(n_hops):
            s = i * self.hop_len
            fr = wav[s : s + self.frame_len]
            rms = float(np.sqrt(np.mean(np.square(fr, dtype=np.float64)) + 1e-12))
            if rms >= voice_rms_thr:
                f0, conf = self._estimate_frame_f0(fr)
            else:
                f0, conf = 0.0, 0.0

            self._turn_rms.append(rms)
            self._turn_f0.append(f0)
            self._turn_conf.append(conf)

            # Update speaker baseline slowly on clean voiced frames
            if f0 >= 80.0 and conf >= 0.42 and rms >= 0.014:
                if self._calibrated_frames == 0:
                    self.baseline_f0_hz = f0
                    self.baseline_rms = rms
                else:
                    alpha = 0.06 if self._calibrated_frames < 30 else 0.02
                    self.baseline_f0_hz = (1.0 - alpha) * self.baseline_f0_hz + alpha * f0
                    self.baseline_rms = (1.0 - alpha) * self.baseline_rms + alpha * rms
                self._calibrated_frames += 1

        # Cap rolling turn history to last 100 frames (~2.0 seconds)
        if len(self._turn_rms) > 100:
            self._turn_rms = self._turn_rms[-100:]
            self._turn_f0 = self._turn_f0[-100:]
            self._turn_conf = self._turn_conf[-100:]

        rms_arr = np.asarray(self._turn_rms, dtype=np.float32)
        f0_arr = np.asarray(self._turn_f0, dtype=np.float32)
        conf_arr = np.asarray(self._turn_conf, dtype=np.float32)

        voiced_mask = (f0_arr >= 80.0) & (conf_arr >= 0.32) & (rms_arr >= voice_rms_thr)
        voiced_count = int(np.count_nonzero(voiced_mask))
        voiced_ms = voiced_count * 20.0

        # Trailing silence duration at end of rolling buffer
        tail_sil_frames = 0
        for r in reversed(self._turn_rms):
            if r < voice_rms_thr:
                tail_sil_frames += 1
            else:
                break
        tail_silence_ms = tail_sil_frames * 20.0

        if voiced_count < 3:
            snap = ProsodySnapshot(voiced_ms=voiced_ms, tail_silence_ms=tail_silence_ms)
            self.last_snapshot = snap
            return snap

        voiced_f0s = f0_arr[voiced_mask]
        voiced_rms = rms_arr[voiced_mask]
        recent_f0 = float(np.median(voiced_f0s[-min(12, voiced_f0s.size) :]))
        recent_rms = float(np.mean(voiced_rms[-min(12, voiced_rms.size) :]))

        f0_delta_st = 0.0
        if self.baseline_f0_hz >= 80.0 and recent_f0 >= 80.0:
            f0_delta_st = 12.0 * math.log2(recent_f0 / self.baseline_f0_hz)

        # Pitch slope across the most recent voiced segment (head vs tail in semitones)
        tail_slope_st = 0.0
        if voiced_f0s.size >= 5:
            win_v = voiced_f0s[-min(14, voiced_f0s.size) :]
            half = max(2, win_v.size // 3)
            head_med = float(np.median(win_v[:half]))
            tail_med = float(np.median(win_v[-half:]))
            if head_med >= 80.0 and tail_med >= 80.0:
                tail_slope_st = 12.0 * math.log2(tail_med / head_med)

        # Energy taper at end of active speech (detects soft mora landing before full silence)
        peak_recent_rms = float(np.max(voiced_rms[-min(20, voiced_rms.size) :]))
        last_active_rms = float(np.mean(rms_arr[-min(3, rms_arr.size) :]))
        energy_taper = last_active_rms / max(1e-6, peak_recent_rms)

        # Vowel stretch / hesitation filler ("えーっとー", "〜でぇ", "〜けどぉ"):
        # Sustained steady periodicity over last >= 8 frames (160ms) with flat F0 and non-dropping energy
        vowel_stretch = False
        if conf_arr.size >= 8 and tail_sil_frames <= 1:
            tail_c = conf_arr[-8:]
            tail_f = f0_arr[-8:]
            if int(np.count_nonzero(tail_c >= 0.50)) >= 7 and np.all(tail_f[tail_f > 0] >= 80.0):
                valid_f = tail_f[tail_f >= 80.0]
                if valid_f.size >= 6:
                    st_std = float(np.std(12.0 * np.log2(valid_f / float(np.median(valid_f)))))
                    if st_std <= 0.65 and energy_taper >= 0.62:
                        vowel_stretch = True

        rising_intonation = bool(tail_slope_st >= 1.85 and not vowel_stretch)
        clause_cadence_drop = bool(
            not vowel_stretch
            and not rising_intonation
            and (
                tail_slope_st <= -1.25
                or (f0_delta_st <= -1.35 and energy_taper <= 0.68)
                or (voiced_count >= 6 and energy_taper <= 0.45)
            )
        )

        # Relative speaker tone hint & continuous tension score (-1.0 .. +1.0)
        rms_ratio = recent_rms / max(0.015, self.baseline_rms)
        tone_hint = ""
        tension_score = 0.0
        tension_level = "mid"
        if self._calibrated_frames >= 6:
            # Combine speaker-relative F0 shift, loudness ratio, and pitch expressiveness
            f0_term = max(-1.0, min(1.0, f0_delta_st / 3.2))
            rms_term = max(-1.0, min(1.0, (rms_ratio - 1.0) / 0.45))
            pitch_var_term = 0.0
            if voiced_f0s.size >= 6:
                st_vals = 12.0 * np.log2(voiced_f0s[-min(20, voiced_f0s.size) :] / max(80.0, recent_f0))
                st_iqr = float(np.percentile(st_vals, 85) - np.percentile(st_vals, 15))
                pitch_var_term = max(-0.25, min(0.35, (st_iqr - 2.2) / 6.0))
            tension_score = max(-1.0, min(1.0, 0.48 * f0_term + 0.42 * rms_term + 0.25 * pitch_var_term))
            # Preserve strongest non-neutral tension across the turn so trailing silence taper doesn't flatten it
            if abs(tension_score) > abs(self._turn_peak_tension_score):
                self._turn_peak_tension_score = tension_score
            elif tail_silence_ms >= 120.0 and abs(self._turn_peak_tension_score) >= 0.25:
                tension_score = 0.75 * self._turn_peak_tension_score + 0.25 * tension_score
            if tension_score >= 0.24:
                tension_level = "high"
            elif tension_score <= -0.24:
                tension_level = "low"

        if self._calibrated_frames >= 8:
            if f0_delta_st >= 1.8 and rms_ratio >= 1.12:
                tone_hint = "明るく高め"
            elif f0_delta_st <= -1.6 and rms_ratio <= 0.88:
                tone_hint = "落ち着いた低め"
            elif rms_ratio <= 0.72:
                tone_hint = "控えめ・静か"
            elif rms_ratio >= 1.32:
                tone_hint = "熱量高め"

        snap = ProsodySnapshot(
            voiced_ms=round(voiced_ms, 1),
            tail_silence_ms=round(tail_silence_ms, 1),
            rms=round(recent_rms, 4),
            f0_hz=round(recent_f0, 1),
            f0_delta_st=round(f0_delta_st, 2),
            tail_slope_st=round(tail_slope_st, 2),
            energy_taper=round(energy_taper, 3),
            clause_cadence_drop=clause_cadence_drop,
            vowel_stretch=vowel_stretch,
            rising_intonation=rising_intonation,
            tone_hint=tone_hint,
            tension_score=round(tension_score, 3),
            tension_level=tension_level,
        )
        self.last_snapshot = snap
        return snap
