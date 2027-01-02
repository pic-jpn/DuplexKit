"""Base types, VAD, session context, and TTS clause-streaming helpers for DuplexKit."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from queue import Queue
from threading import Lock, Thread
import time
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

import torch

from ..audio.tts_timing import ClauseTiming
from ..config import DuplexKitConfig
from ..llm.clause_parser import LLMStreamEvent, SpeechStyleDirective, strip_thinking_blocks
from ..tts.zero_shot_tts import (
    BaseZeroShotTTSBackend,
    SpeakerProfile,
    StreamingVocalCordBuffer,
    create_tts_backend,
)


class _SimpleAudioVAD:
    """80ms voiced-speech VAD using 100-3800Hz voice-band energy ratio + pitch autocorrelation."""

    def __init__(
        self,
        sample_rate: int = 24000,
        vad_rms_threshold: float = 0.010,
        barge_in_rms_threshold: float = 0.018,
    ):
        self.sample_rate = sample_rate
        self.base_vad_rms = max(0.006, float(vad_rms_threshold))
        self.base_barge_in_rms = max(0.013, float(barge_in_rms_threshold))
        self.noise_floor_rms = 0.003
        self.primary_speaker_rms = 0.045
        self.primary_speaker_voiced_frames = 0
        self._n_fft = 2048
        freqs = torch.fft.rfftfreq(self._n_fft, d=1.0 / float(sample_rate))
        self._voice_band_mask = (freqs >= 100.0) & (freqs <= 3800.0)
        self._min_lag = int(float(sample_rate) / 420.0)
        self._max_lag = int(float(sample_rate) / 80.0)
        self.preroll: Deque[torch.Tensor] = deque(maxlen=3)
        self.buffer: List[torch.Tensor] = []
        self.active_speech_frames: int = 0
        self.voiced_speech_frames: int = 0
        self.consecutive_silence_frames: int = 0
        self.in_speech: bool = False

    def reset_buffer(self) -> None:
        self.buffer.clear()
        self.active_speech_frames = 0
        self.voiced_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.in_speech = False

    def _analyze_frame(self, f: torch.Tensor) -> Tuple[float, bool, float]:
        x = f - f.mean()
        rms = float(torch.sqrt(torch.mean(x * x) + 1e-12).item())
        if rms < 0.004:
            return rms, False, 0.0
        spec = torch.fft.rfft(x, n=self._n_fft)
        power = spec.real * spec.real + spec.imag * spec.imag
        total_p = float(power.sum().item()) + 1e-12
        voice_ratio = float(power[self._voice_band_mask].sum().item()) / total_p
        if voice_ratio < 0.45:
            return rms, False, voice_ratio
        ac = torch.fft.irfft(power, n=self._n_fft)
        ac0 = float(ac[0].item()) + 1e-12
        search = ac[self._min_lag : self._max_lag + 1] / ac0
        peak_val = float(search.max().item()) if search.numel() > 0 else 0.0
        is_voiced = (peak_val >= 0.28) and (voice_ratio >= 0.50)
        return rms, is_voiced, voice_ratio

    def step(self, frame_1d: torch.Tensor, ai_speaking: bool) -> Tuple[bool, float]:
        f = frame_1d.detach().cpu().float().view(-1)
        rms, is_voiced, voice_ratio = self._analyze_frame(f)
        if ai_speaking:
            thr = max(self.base_barge_in_rms, self.noise_floor_rms * 2.8)
            is_speech = (rms >= thr) and (is_voiced or (voice_ratio >= 0.55 and rms >= thr * 1.6))
        else:
            thr = max(self.base_vad_rms, self.noise_floor_rms * 2.6)
            is_speech = (rms >= thr) and (
                is_voiced
                or (self.voiced_speech_frames > 0 and voice_ratio >= 0.50 and rms >= thr * 1.15)
            )

        if not is_speech and rms < 0.025:
            self.noise_floor_rms = float(min(0.015, max(0.0018, 0.95 * self.noise_floor_rms + 0.05 * rms)))
        elif (not ai_speaking) and is_speech and is_voiced and rms >= max(0.015, self.noise_floor_rms * 3.5):
            if self.primary_speaker_voiced_frames == 0:
                self.primary_speaker_rms = float(min(0.35, max(0.018, rms)))
            else:
                self.primary_speaker_rms = float(
                    min(0.35, max(0.018, 0.92 * self.primary_speaker_rms + 0.08 * rms))
                )
            self.primary_speaker_voiced_frames += 1

        if is_speech:
            if not self.in_speech:
                self.in_speech = True
                for pre in self.preroll:
                    self.buffer.append(pre)
            self.buffer.append(f)
            self.active_speech_frames += 1
            if is_voiced:
                self.voiced_speech_frames += 1
            self.consecutive_silence_frames = 0
            if len(self.buffer) > 250:
                self.buffer = self.buffer[-250:]
        else:
            self.preroll.append(f)
            if self.in_speech:
                self.buffer.append(f)
                self.consecutive_silence_frames += 1

        return is_speech, rms

    def snapshot_audio(self) -> Optional[torch.Tensor]:
        if not self.buffer:
            return None
        return torch.cat(self.buffer, dim=0)


@dataclass
class DuplexSessionContext:
    """Per-session full-duplex state."""

    persona_prompt: str
    speaker_profile: SpeakerProfile
    vocal_buffer: StreamingVocalCordBuffer
    vad: _SimpleAudioVAD
    messages: List[Dict[str, Any]] = field(default_factory=list)
    frame_index: int = 0
    generation_epoch: int = 0
    active_gen_thread: Optional[Thread] = None
    agent_revision: int = 0
    voice_screen: bool = False
    agent_enabled: bool = False
    agent_web: bool = False
    agent_images: bool = False
    panel_open: bool = False
    prev_ai_turn_active: bool = False
    steer_cooldown_until_frame: int = 0
    last_bc_frame: int = -100
    recent_backchannels: List[str] = field(default_factory=list)
    hold_started_frame: int = -1
    state_lock: Lock = field(default_factory=Lock)
    pending_events: "Queue[Dict[str, Any]]" = field(default_factory=Queue)
    turn_latency_logs: List[Dict[str, float]] = field(default_factory=list)
    overlap_events: List[Dict[str, Any]] = field(default_factory=list)
    current_planned_assistant_text: str = ""
    closed: bool = False

    def close(self) -> None:
        with self.state_lock:
            self.closed = True
            self.generation_epoch += 1
        self.vocal_buffer.reset()
        self.vad.reset_buffer()


@dataclass
class FrameStepResult:
    """Output of one 80ms full-duplex step."""

    frame_index: int
    ai_pcm_frame: torch.Tensor
    text_piece: str
    is_muted: bool
    is_backchannel_frame: bool = False
    barge_in_triggered: bool = False
    backchannel_triggered: bool = False
    backchannel_text: Optional[str] = None
    user_backchannel_text: Optional[str] = None
    recognized_user_text: Optional[str] = None
    screen_requested: bool = False
    panel_action: str = ""
    user_asr_partial: Optional[str] = None
    ai_style_directive: Optional[SpeechStyleDirective] = None
    thought_board: Optional[Dict[str, Any]] = None
    tts_timing: Optional[ClauseTiming] = None


class BaseDuplexEngine:
    """Common session lifecycle, TTS clause coalescing/synthesis, and mock response support."""

    def __init__(
        self,
        config: DuplexKitConfig,
        tts_backend: Optional[BaseZeroShotTTSBackend] = None,
    ):
        self.config = config
        self.tts_backend = tts_backend or create_tts_backend(config)
        self.is_mock = bool(config.mock)
        self.frame_duration_sec = config.frame_duration_sec
        self.samples_per_frame = config.samples_per_frame
        self.provisional_duck_gain = float(config.barge_in_provisional_duck_gain)
        self.clause_batch_chars = int(config.clause_batch_chars)
        self.second_clause_min_comma_len = int(config.second_clause_min_comma_len)
        self.hold_auto_resume_silence_frames = 8
        self.min_voiced_frames_for_turn = 2
        self.min_speech_frames_for_turn = 3
        self.eot_silence_frames = 4
        self.enable_listening_backchannel = True

    def start_session(
        self,
        persona_prompt: str,
        speaker_id: Optional[str] = None,
        ref_wav_path: Optional[str] = None,
        ref_waveform: Optional[torch.Tensor] = None,
    ) -> DuplexSessionContext:
        spk_profile = SpeakerProfile.from_reference(
            speaker_id=speaker_id or self.config.default_speaker_id,
            ref_wav_path=ref_wav_path,
            ref_waveform=ref_waveform,
            sample_rate=self.config.sample_rate,
        )
        vocal_buf = StreamingVocalCordBuffer(config=self.config)
        vad = _SimpleAudioVAD(
            sample_rate=self.config.sample_rate,
            vad_rms_threshold=self.config.vad_rms_threshold,
            barge_in_rms_threshold=self.config.barge_in_rms_threshold,
        )
        return DuplexSessionContext(
            persona_prompt=persona_prompt,
            speaker_profile=spk_profile,
            vocal_buffer=vocal_buf,
            vad=vad,
            messages=[{"role": "system", "content": persona_prompt}],
        )

    @staticmethod
    def _compute_natural_pause_sec(text: str, style: SpeechStyleDirective, is_last_sub: bool = True) -> float:
        s = (text or "").strip()
        if not s:
            return 0.20
        if not is_last_sub:
            return 0.22
        if getattr(style, "explicit_pause", False):
            return round(max(0.18, min(0.85, float(style.pause_after_sec))), 3)
        jitter = ((sum(ord(c) for c in s) % 8) - 3) * 0.012
        last_ch = s[-1]
        if last_ch in ("、", "，"):
            base = 0.16 + min(0.05, len(s) * 0.002)
            return round(max(0.14, min(0.24, base + jitter * 0.5)), 3)
        if last_ch in ("！", "!"):
            base = 0.34 + min(0.06, len(s) * 0.0018)
            return round(max(0.28, min(0.44, base + jitter)), 3)
        if last_ch in ("？", "?"):
            base = 0.38 + min(0.06, len(s) * 0.0018)
            return round(max(0.32, min(0.48, base + jitter)), 3)
        style_bias = 0.04 if style.style in ("gentle", "empathetic") else (-0.03 if style.style == "cheerful" else 0.0)
        base = 0.35 + min(0.09, len(s) * 0.002) + style_bias
        return round(max(0.30, min(0.48, base + jitter)), 3)

    @staticmethod
    def _coalesce_post_first_clauses(
        ev_iter: Iterator[LLMStreamEvent],
        max_batch_chars: int = 48,
        split_on_sentence_end: bool = True,
    ) -> Iterator[LLMStreamEvent]:
        sentence_end_chars = ("。", "！", "？", "!", "?")
        first_emitted = False
        buf_text = ""
        buf_style: Optional[SpeechStyleDirective] = None

        def _ends_sentence(txt: str) -> bool:
            s = txt.rstrip()
            return bool(s) and s[-1] in sentence_end_chars

        def _flush_buf() -> Optional[LLMStreamEvent]:
            nonlocal buf_text, buf_style
            if buf_text and buf_style is not None:
                ev_out = LLMStreamEvent(kind="clause", text=buf_text, style=buf_style)
                buf_text = ""
                buf_style = None
                return ev_out
            return None

        for ev in ev_iter:
            if ev.kind != "clause" or not ev.text:
                flushed = _flush_buf()
                if flushed is not None:
                    yield flushed
                yield ev
                continue

            if not first_emitted:
                first_emitted = True
                yield ev
                continue

            if buf_style is None:
                buf_text = ev.text
                buf_style = ev.style
                if (
                    getattr(ev.style, "explicit_pause", False)
                    or len(buf_text) >= max_batch_chars
                    or (split_on_sentence_end and _ends_sentence(buf_text))
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed
                continue

            same_tone = ev.style.style == buf_style.style
            if same_tone and (len(buf_text) + len(ev.text) <= max_batch_chars):
                buf_text += ev.text
                buf_style = ev.style
                if getattr(ev.style, "explicit_pause", False) or (
                    split_on_sentence_end and _ends_sentence(buf_text)
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed
            else:
                flushed = _flush_buf()
                if flushed is not None:
                    yield flushed
                buf_text = ev.text
                buf_style = ev.style
                if (
                    getattr(ev.style, "explicit_pause", False)
                    or len(buf_text) >= max_batch_chars
                    or (split_on_sentence_end and _ends_sentence(buf_text))
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed

        flushed = _flush_buf()
        if flushed is not None:
            yield flushed

    @staticmethod
    def _split_long_clause_for_tts(text: str, max_chars: int = 110) -> List[str]:
        def _char_class(ch: str) -> str:
            code = ord(ch)
            if 0x4E00 <= code <= 0x9FFF or ch == "々":
                return "kanji"
            if 0x30A0 <= code <= 0x30FF or ch == "ー":
                return "kata"
            if 0x3040 <= code <= 0x309F:
                return "hira"
            if ch.isascii() and ch.isalnum():
                return "ascii"
            return "other"

        s = (text or "").strip()
        if len(s) <= max_chars:
            return [s] if s else []
        out: List[str] = []
        while len(s) > max_chars:
            cut = -1
            hi = min(max_chars, len(s) - 4)
            # 1. Prefer natural punctuation
            for idx in range(hi, 10, -1):
                if s[idx - 1] in ("、", "，", "。", "！", "？", "!", "?"):
                    cut = idx
                    break
            # 2. Prefer particle followed by kanji/katakana/alnum (true bunsetsu boundary)
            if cut == -1:
                for idx in range(hi, 12, -1):
                    if s[idx - 1] in ("て", "で", "が", "は", "を", "に", "と", "も", "ね", "よ"):
                        if _char_class(s[idx]) in ("kanji", "kata", "ascii"):
                            cut = idx
                            break
            # 3. Avoid cutting inside a contiguous kanji/katakana/alnum word
            if cut == -1:
                for idx in range(hi, 12, -1):
                    c_prev = _char_class(s[idx - 1])
                    c_next = _char_class(s[idx])
                    if c_prev != c_next or c_prev == "other":
                        cut = idx
                        break
            if cut == -1:
                cut = max_chars
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
        return [c for c in out if c]

    def _synthesize_and_enqueue_clauses(
        self,
        session: DuplexSessionContext,
        epoch: int,
        clause_iter: Iterator[LLMStreamEvent],
        t_start: float,
        initial_prefix: str = "",
        mode: str = "streaming_kv",
        assistant_msg_idx: int = -1,
    ) -> None:
        first_clause_ms = 0.0
        tts_first_ms = 0.0
        collected_text = initial_prefix
        clause_idx = 0
        try:
            clause_stream = self._coalesce_post_first_clauses(
                clause_iter,
                max_batch_chars=self.clause_batch_chars,
                split_on_sentence_end=(not self.is_mock),
            )
            for ev in clause_stream:
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch:
                        return
                if ev.kind != "clause" or not ev.text:
                    continue
                if first_clause_ms == 0.0:
                    first_clause_ms = (time.perf_counter() - t_start) * 1000.0
                sub_clauses = self._split_long_clause_for_tts(ev.text, max_chars=max(36, self.clause_batch_chars + 12))
                for sub_idx, sub_text in enumerate(sub_clauses):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    t_tts0 = time.perf_counter()
                    is_last_sub = sub_idx == len(sub_clauses) - 1
                    pause_s = self._compute_natural_pause_sec(sub_text, ev.style, is_last_sub=is_last_sub)

                    def _is_cancelled() -> bool:
                        with session.state_lock:
                            return session.closed or session.generation_epoch != epoch

                    emitted_first_part = False
                    for part_idx, (part_wav, is_last_part) in enumerate(
                        self.tts_backend.stream_clause(
                            text=sub_text,
                            speaker=session.speaker_profile,
                            style=ev.style,
                            num_steps=2,
                            use_cache=False,
                            cancel_fn=_is_cancelled,
                        )
                    ):
                        if _is_cancelled():
                            return
                        if tts_first_ms == 0.0 and part_wav.numel() > 0:
                            tts_first_ms = (time.perf_counter() - t_tts0) * 1000.0
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.vocal_buffer.enqueue_clause_waveform(
                                waveform_24k=part_wav,
                                text=(sub_text if not emitted_first_part else ""),
                                pause_after_sec=(pause_s if is_last_part else 0.0),
                                seam_already_crossfaded=((not is_last_part) or (part_idx > 0)),
                            )
                            if not emitted_first_part:
                                emitted_first_part = True
                                collected_text += sub_text
                                session.current_planned_assistant_text = collected_text
                        if clause_idx == 0 and sub_idx == 0 and tts_first_ms > 0.0 and emitted_first_part:
                            if not any(log.get("_logged_epoch") == epoch for log in session.turn_latency_logs[-2:]):
                                total_ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                                session.turn_latency_logs.append(
                                    {
                                        "mode": mode,
                                        "_logged_epoch": epoch,
                                        "llm_first_clause_ms": round(first_clause_ms, 1),
                                        "tts_first_clause_ms": round(tts_first_ms, 1),
                                        "total_ttfa_ms": round(total_ttfa_ms, 1),
                                    }
                                )
                clause_idx += 1

            with session.state_lock:
                clean_collected = strip_thinking_blocks(collected_text)
                if not session.closed and session.generation_epoch == epoch and clean_collected:
                    if 0 <= assistant_msg_idx < len(session.messages) and session.messages[assistant_msg_idx].get("role") == "assistant":
                        session.messages[assistant_msg_idx]["content"] = clean_collected
                    elif session.messages and session.messages[-1].get("role") == "assistant":
                        session.messages[-1]["content"] = clean_collected
                    else:
                        session.messages.append({"role": "assistant", "content": clean_collected})
        except Exception as exc:
            session.pending_events.put({"type": "error", "message": str(exc)})
        finally:
            if hasattr(clause_iter, "close"):
                try:
                    clause_iter.close()
                except Exception:
                    pass

    def _step_mock_frame(self, session: DuplexSessionContext, user_pcm_frame: torch.Tensor) -> FrameStepResult:
        """Lightweight mock full-duplex loop for UI / OpenAI Realtime API testing without GPU."""
        session.frame_index += 1
        frame_idx = session.frame_index
        ai_speaking = session.vocal_buffer.is_speaking_turn
        is_speech, _ = session.vad.step(user_pcm_frame, ai_speaking=ai_speaking)

        barge_in_triggered = False
        recognized_user_text: Optional[str] = None
        thought_board_dict: Optional[Dict[str, Any]] = None

        if ai_speaking and is_speech and session.vad.active_speech_frames >= 3:
            barge_in_triggered = True
            with session.state_lock:
                session.generation_epoch += 1
            fade_frame, _ = session.vocal_buffer.interrupt_barge_in()
            return FrameStepResult(
                frame_index=frame_idx,
                ai_pcm_frame=fade_frame,
                text_piece="",
                is_muted=True,
                barge_in_triggered=True,
            )

        if (
            not ai_speaking
            and session.vad.in_speech
            and session.vad.active_speech_frames >= self.min_speech_frames_for_turn
            and session.vad.consecutive_silence_frames >= self.eot_silence_frames
        ):
            session.vad.reset_buffer()
            with session.state_lock:
                session.generation_epoch += 1
                epoch = session.generation_epoch
            recognized_user_text = "（モック音声入力）"
            thought_board_dict = {
                "epoch": epoch,
                "turn_id": epoch,
                "revision": 1,
                "is_provisional": False,
                "transcript": recognized_user_text,
                "acoustic": "平常",
                "summary": "モックモードで全二重音声対話を確認中。",
                "intent": "動作確認 (high)",
                "intent_confidence": "high",
                "facts": "NONE",
                "steer": "明るく簡潔に応答する",
                "has_active_steer": True,
                "gen_ms": 12.0,
                "model_name": "mock",
            }
            t0 = time.perf_counter()

            def _mock_worker() -> None:
                ev_iter = iter(
                    [
                        LLMStreamEvent(
                            kind="clause",
                            text="こんにちは！モックモードでリアルタイム全二重APIの動作を確認しています。",
                            style=SpeechStyleDirective.from_name("cheerful"),
                        ),
                        LLMStreamEvent(kind="done"),
                    ]
                )
                self._synthesize_and_enqueue_clauses(
                    session=session,
                    epoch=epoch,
                    clause_iter=ev_iter,
                    t_start=t0,
                    mode="mock",
                )

            Thread(target=_mock_worker, daemon=True).start()

        out_frame, text_piece, is_muted, is_bc = session.vocal_buffer.pop_next_frame()
        return FrameStepResult(
            frame_index=frame_idx,
            ai_pcm_frame=out_frame,
            text_piece=text_piece,
            is_muted=is_muted,
            is_backchannel_frame=is_bc,
            barge_in_triggered=barge_in_triggered,
            recognized_user_text=recognized_user_text,
            thought_board=thought_board_dict,
        )
