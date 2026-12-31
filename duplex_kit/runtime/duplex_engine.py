"""
Streaming KV Continuous-Context Full-Duplex Runtime.

Drives `StreamingKVBrain` (in-process Single-Model Multi-Seq TextKV) +
`StreamingVocalCordBuffer` + Zero-Shot TTS (`speech.cpp` / `Irodori-TTS`)
on the 80ms real-time full-duplex loop.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import json
from queue import Empty
import re
import threading
from threading import Thread
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

import torch

from duplex_kit.audio.audio_utils import (
    resample_24k_to_16k_antialias as _resample_24k_to_16k_antialias,
)
from duplex_kit.audio.prosody_lite import StreamingProsodyTracker
from duplex_kit.audio.speech_cpp_asr import SpeechCppASR
from duplex_kit.audio.tts_timing import current_timing, profile_clause, TurnTiming
from duplex_kit.config import DuplexKitConfig
from duplex_kit.llm.clause_parser import ClauseStreamParser, LLMStreamEvent, SpeechStyleDirective
from duplex_kit.llm.streaming_kv_brain import StreamingKVBrain
from duplex_kit.llm.thought_board import SplitBrainThinker, ThoughtBoard
from duplex_kit.runtime.duplex_base import (
    BaseDuplexEngine as NativeAudioDuplexEngine,
    DuplexSessionContext as NativeAudioSessionContext,
    FrameStepResult as NativeFrameStepResult,
)
from duplex_kit.runtime.text_cues import IncrementalTranscript, StopProbe, extract_new_segment, is_explicit_stop
from duplex_kit.llm.listener import parse_listener_output
from duplex_kit.runtime.conversation import ConversationState, reaction_kind, reaction_plan
from duplex_kit.runtime.turn_policy import (
    EagernessProfile,
    TurnPolicy,
    TurnProbeInput,
    normalize_eagerness,
)
from duplex_kit.tts.zero_shot_tts import BaseZeroShotTTSBackend


def _pcm_24k_to_16k_f32_bytes(wav_24k_1d: torch.Tensor, gain: float = 1.0) -> bytes:
    """Fast 24kHz -> 16kHz Float32 PCM antialias resample + DC removal + safe gain."""
    if wav_24k_1d.numel() == 0:
        return b""
    x = wav_24k_1d.detach().to(dtype=torch.float32, device="cpu").view(-1)
    x = x - x.mean()
    if gain != 1.0:
        x = x * float(gain)
    peak = float(x.abs().max().item())
    if peak > 0.95:
        x = x * (0.95 / peak)
    y = _resample_24k_to_16k_antialias(x)
    y = torch.clamp(y, -1.0, 1.0).contiguous()
    return y.numpy().astype("<f4", copy=False).tobytes()


class InProcessKVBrainClient:
    """Zero-overhead in-process adapter wrapping `StreamingKVBrain` directly (no HTTP / base64)."""

    def __init__(self, brain: Any):
        self.brain = brain

    def get_profile(self) -> Dict[str, Any]:
        return self.brain.get_profile_info()

    def reset(
        self,
        persona_prompt: str,
        step_ms: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        return self.brain.reset_session(persona_prompt=persona_prompt, step_ms=step_ms, tools=tools)

    def turn_push_probe(
        self,
        pcm_f32_b64: str = "",
        generate_bc: bool = False,
        pcm_f32_bytes: Optional[bytes] = None,
        text: Optional[str] = None,
        silence_ms: int = 0,
        bc_min_prob: float = 0.08,
        avoid_last_bc: str = "",
        avoid_words: Optional[List[str]] = None,
        emitted_bcs: Optional[List[str]] = None,
        bc_tier: str = "auto",
    ) -> Dict[str, Any]:
        raw = pcm_f32_bytes if pcm_f32_bytes is not None else (base64.b64decode(pcm_f32_b64) if pcm_f32_b64 else b"")
        return self.brain.turn_push_probe(
            pcm_f32_bytes=raw,
            generate_bc=generate_bc,
            text=text,
            silence_ms=int(silence_ms),
            bc_min_prob=float(bc_min_prob),
            avoid_last_bc=avoid_last_bc or "",
            avoid_words=avoid_words,
            emitted_bcs=emitted_bcs,
            bc_tier=bc_tier or "auto",
        )

    def turn_generate_backchannel(
        self,
        avoid_words: Optional[List[str]] = None,
        bc_tier: str = "empathy",
        silence_ms: int = 240,
        emitted_bcs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self.brain.turn_generate_backchannel(
            avoid_words=avoid_words,
            bc_tier=bc_tier or "empathy",
            silence_ms=int(silence_ms),
            emitted_bcs=emitted_bcs,
        )

    def turn_think_bridge(
        self,
        max_tokens: int = 28,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        return self.brain.turn_think_bridge(max_tokens=max_tokens, temperature=temperature)

    def turn_prefetch_first_clause(
        self,
        recent_bc: Optional[List[str]] = None,
        temperature: float = 0.35,
        steer_memo: str = "",
    ) -> Dict[str, Any]:
        return self.brain.turn_prefetch_first_clause(
            recent_bc=recent_bc, temperature=temperature, steer_memo=steer_memo
        )

    def memo_inject(self, memo_text: str) -> Dict[str, Any]:
        return self.brain.turn_memo_inject(memo_text=memo_text)

    def board_sync(
        self,
        summary: str = "",
        intent: str = "",
        user_transcript: str = "",
        steer: str = "",
    ) -> Dict[str, Any]:
        return self.brain.turn_board_sync(
            summary=summary, intent=intent, user_transcript=user_transcript, steer=steer
        )

    def turn_cancel(self) -> Dict[str, Any]:
        return self.brain.turn_cancel()

    def turn_sync_interrupt(
        self,
        action: str,
        spoken_text: str = "",
        steered_text: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        return self.brain.turn_sync_interrupt(
            action=action,
            spoken_text=spoken_text,
            steered_text=steered_text,
            user_note=user_note,
        )

    def turn_speak_stream(
        self,
        max_tokens: int = 180,
        temperature: float = 0.35,
        recent_bc: Optional[List[str]] = None,
        prefill_text: str = "",
        prefill_is_complete: bool = False,
        steer_memo: str = "",
        throttle_fn: Optional[Any] = None,
        fallback_user_text: str = "",
        initial_style_tag: str = "",
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_speak_stream(
            max_tokens=max_tokens,
            temperature=temperature,
            recent_bc=recent_bc,
            prefill_text=prefill_text,
            prefill_is_complete=prefill_is_complete,
            steer_memo=steer_memo,
            throttle_fn=throttle_fn,
            fallback_user_text=fallback_user_text,
            initial_style_tag=initial_style_tag,
        )

    def turn_reaction_bridge(
        self,
        spoken_text: str,
        user_reaction: str,
        unplayed_text: str = "",
        onset_spoken_text: str = "",
        max_tokens: int = 36,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        return self.brain.turn_reaction_bridge(
            spoken_text=spoken_text,
            user_reaction=user_reaction,
            unplayed_text=unplayed_text,
            onset_spoken_text=onset_spoken_text,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def turn_plan_continue_stream(
        self,
        user_reaction: str,
        bridge_text: str = "",
        plan_directive: str = "",
        unplayed_text: str = "",
        spoken_text: Optional[str] = None,
        max_tokens: int = 220,
        temperature: float = 0.35,
        throttle_fn: Optional[Any] = None,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_plan_continue_stream(
            user_reaction=user_reaction,
            bridge_text=bridge_text,
            plan_directive=plan_directive,
            unplayed_text=unplayed_text,
            spoken_text=spoken_text,
            max_tokens=max_tokens,
            temperature=temperature,
            throttle_fn=throttle_fn,
        )

    def turn_tool_result_stream(
        self,
        tool_name: str,
        result_json: str,
        max_tokens: int = 160,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_tool_result_stream(
            tool_name=tool_name,
            result_json=result_json,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def overlap_begin(self, ai_spoken: str, ai_remaining: str) -> Dict[str, Any]:
        return self.brain.overlap_begin(ai_spoken=ai_spoken, ai_remaining=ai_remaining)

    def overlap_push_probe(
        self,
        pcm_f32_b64: str = "",
        pcm_f32_bytes: Optional[bytes] = None,
        text: Optional[str] = None,
        user_finished: bool = False,
    ) -> Dict[str, Any]:
        raw = pcm_f32_bytes if pcm_f32_bytes is not None else (base64.b64decode(pcm_f32_b64) if pcm_f32_b64 else b"")
        return self.brain.overlap_push_probe(pcm_f32_bytes=raw, text=text, user_finished=bool(user_finished))

    def overlap_steer_stream(self, max_tokens: int = 120, temperature: float = 0.35) -> Iterator[Dict[str, Any]]:
        return self.brain.overlap_steer_stream(max_tokens=max_tokens, temperature=temperature)

    def overlap_end(self) -> Dict[str, Any]:
        return self.brain.overlap_end()


@dataclass
class _StreamingKVState:
    conversation: ConversationState = field(default_factory=ConversationState)
    """Per-session streaming KV tracking state (attached onto NativeAudioSessionContext)."""

    turn_active: bool = False
    turn_start_frame: int = 0
    turn_voiced_frames: int = 0
    turn_chunk_frames: List[torch.Tensor] = field(default_factory=list)
    turn_probe_in_flight: bool = False
    turn_consec_speak_hits: int = 0
    turn_silence_frames: int = 0
    turn_eos_flushed: bool = False
    turn_last_p_w: float = 0.0
    turn_last_p_b: float = 0.0
    turn_last_p_s: float = 0.0
    turn_last_p_i: float = 0.0
    stop_requested: bool = False
    stop_resumed: bool = False
    last_asr_text: str = ""
    last_bc_asr_tail: str = ""
    last_user_tension: str = "mid"
    last_user_emotion: str = ""
    turn_bc_texts: List[str] = field(default_factory=list)
    session_recent_bcs: List[str] = field(default_factory=list)
    persona_neutral_bcs: List[str] = field(
        default_factory=lambda: ["はい", "ええ", "なるほど", "そうですね"]
    )
    last_bc_tier: str = "neutral"
    bc_in_flight: bool = False
    last_bc_frame: int = -100
    last_frame_idx: int = 0
    trace: TurnTiming = field(default_factory=TurnTiming)
    voiced_ns: int = 0
    prefetch_wait_frame: int = -1
    prefetch_wait_voiced: int = -1
    prefetch_attempt_frame: int = -1
    spec_prefetch_epoch: int = 0
    spec_prefetch_in_flight: bool = False
    spec_prefetch_voiced_frames: int = 0
    spec_prefetch_asr_text: str = ""
    spec_first_clause: Optional[Dict[str, Any]] = None  # {raw_text, spoken_text, wav, style, is_complete}

    overlap_active: bool = False
    stop_probe: StopProbe = field(default_factory=StopProbe)
    overlap_chunk_frames: List[torch.Tensor] = field(default_factory=list)
    overlap_pcm_history: List[torch.Tensor] = field(default_factory=list)
    overlap_start_frame: int = 0
    overlap_voiced_frames: int = 0
    overlap_hold_frames: int = 0
    overlap_last_asr_text: str = ""
    overlap_probe_in_flight: bool = False
    overlap_sync_in_flight: bool = False
    overlap_silence_frames: int = 0
    overlap_consec_steer: int = 0
    overlap_consec_yield: int = 0
    overlap_last_action: str = ""
    overlap_final_probed: bool = False
    overlap_onset_spoken_text: str = ""
    overlap_onset_ts: float = 0.0
    last_ai_turn_user_bcs: List[str] = field(default_factory=list)
    active_reaction_directive: str = ""

    speak_in_flight: bool = False
    last_user_activity_ts: float = 0.0

    # Split-Brain background thinker bridge state (zero VRAM CPU ASR + prosody)
    sb_pcm_16k: bytearray = field(default_factory=bytearray)
    sb_last_transcript: str = ""
    provisional_asr: IncrementalTranscript = field(default_factory=IncrementalTranscript)
    sb_last_acoustic: str = ""
    sb_last_prov_voiced: int = 0
    sb_pause_prov_fired: bool = False
    sb_asr_in_flight: bool = False
    sb_turn_started: bool = False


class StreamingKVDuplexEngine(NativeAudioDuplexEngine):
    """
    Streaming KV Full-Duplex Engine (Route-B) with optional `-SplitBrain` independent Thinker model.
    - No silence-duration EoT timer: context & prosody logits P(W)/P(B)/P(S) drive turn-taking.
    - Backchannels driven by relative lB - lW logit spikes without degrading P(S).
    - AI-speaking overlap driven by persistent seq_id=1 continuous 400ms probes (C/H/Y/T).
    - Optional Split-Brain mode: runs an independent Thinker LLM (:8081) in parallel for
      mid-utterance intent/steer cues (`[memo: ...]`) and post-turn memory distillation.
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        tts_backend: Optional[BaseZeroShotTTSBackend] = None,
        kv_brain: Optional[StreamingKVBrain] = None,
        streaming_kv_url: Optional[str] = None,
        enable_split_brain: Optional[bool] = None,
        thinker_enable_thinking: Optional[bool] = None,
    ):
        super().__init__(config=config, tts_backend=tts_backend)
        self.kv_brain: Optional[StreamingKVBrain] = kv_brain
        if kv_brain is not None:
            self.kv_client: Any = InProcessKVBrainClient(kv_brain)
        else:
            self.kv_client = None

        think_enabled = config.thinker.enabled if enable_split_brain is None else bool(enable_split_brain)
        self.split_brain_enabled: bool = bool(think_enabled and not self.is_mock)
        self.thinker: Optional[SplitBrainThinker] = None
        self._sb_asr: Any = None
        self._sb_prosody = StreamingProsodyTracker(sample_rate=16000)
        self._sb_active_session: Optional[NativeAudioSessionContext] = None
        self.tool_executor: Optional[Any] = None

        if self.split_brain_enabled:
            eff_thinking = (
                config.thinker.enable_thinking
                if thinker_enable_thinking is None
                else bool(thinker_enable_thinking)
            )
            self.thinker = SplitBrainThinker(
                model_name=str(getattr(kv_brain, "model_name", "") or "thinker"),
                enable_thinking=eff_thinking,
                provisional_think_tokens=config.thinker.provisional_think_tokens,
                committed_think_tokens=config.thinker.committed_think_tokens,
                system_prompt=config.prompts.load_thinker_system(),
                in_process_brain=kv_brain,
                on_provisional=self._on_thinker_provisional,
                on_committed=self._on_thinker_committed,
                on_plan=self._on_thinker_plan,
            )

        # Load duplex tuning defaults from TOML config (refined by active model profile on reset)
        d = config.duplex
        self.chunk_frames = int(d.chunk_frames)
        self.turn_eagerness = self._normalize_eagerness(getattr(d, "turn_eagerness", "medium"))
        self.speak_prob_threshold = float(d.speak_prob_threshold)
        self.speak_prob_paused_threshold = float(d.speak_prob_paused_threshold)
        self.short_turn_frames = int(d.short_turn_frames)
        self.bc_min_turn_frames = int(d.bc_min_turn_frames)
        self.bc_cooldown_frames = int(d.bc_cooldown_frames)
        self.bc_delta_abs_min = float(d.bc_delta_abs_min)
        self.bc_delta_spike_min = float(d.bc_delta_spike_min)
        self.overlap_start_voiced_frames = int(d.overlap_start_voiced_frames)
        self.overlap_int_threshold = float(d.overlap_int_threshold)
        self.overlap_max_hold_frames = int(d.overlap_max_hold_frames)
        self.overlap_yield_voiced_frames = int(d.overlap_yield_voiced_frames)
        self.overlap_duck_gain = max(0.35, float(getattr(self, "provisional_duck_gain", 0.55)))
        self.mic_target_rms = float(d.mic_target_rms)
        self.mic_max_gain = float(d.mic_max_gain)
        self.tts_max_clause_chars = max(16, int(d.tts_max_clause_chars))
        self.lookahead_throttle_sec = max(0.0, float(getattr(d, "lookahead_throttle_sec", 1.4)))
        self.enable_listening_backchannel = bool(getattr(d, "enable_listening_backchannel", True))
        self.enable_reaction_bridge = bool(getattr(d, "enable_reaction_bridge", False))
        self.active_profile_name = "default"
        self.active_input_mode = "text_only"
        self.supports_vision = False
        self.enable_listening_backchannel = bool(getattr(d, "enable_listening_backchannel", True))
        self.enable_reaction_bridge = bool(getattr(d, "enable_reaction_bridge", False))
        self.turn_policy = TurnPolicy(
            speak_prob_paused_threshold=self.speak_prob_paused_threshold,
            bc_cooldown_floor_frames=self.bc_cooldown_frames,
        )
        self.vap_detector = None
        if not self.is_mock and bool(getattr(config.audio, "enable_vap", True)):
            from duplex_kit.audio.maai_vap import MaAIVAPDetector

            det = MaAIVAPDetector(lang="jp", device="cpu")
            if det.available:
                self.vap_detector = det
        if not self.is_mock and self.kv_client is not None:
            try:
                prof = self.kv_client.get_profile()
                self._apply_profile_calibration(prof)
            except Exception:
                pass
        # Always let explicit config / active model preset take precedence over generic profile defaults.
        self.apply_runtime_config()

    def _apply_profile_calibration(self, info: Dict[str, Any]) -> None:
        if not isinstance(info, dict):
            return
        if info.get("profile"):
            self.active_profile_name = str(info["profile"])
        if info.get("input_mode"):
            self.active_input_mode = str(info["input_mode"])
        if "supports_vision" in info:
            self.supports_vision = bool(info["supports_vision"])
        cal = info.get("calibration")
        if isinstance(cal, dict):
            if "speak_prob_threshold" in cal:
                self.speak_prob_threshold = float(cal["speak_prob_threshold"])
            if "speak_prob_paused_threshold" in cal:
                self.speak_prob_paused_threshold = float(cal["speak_prob_paused_threshold"])
                self.turn_policy.speak_prob_paused_threshold = self.speak_prob_paused_threshold
            if "bc_delta_abs_min" in cal:
                self.bc_delta_abs_min = float(cal["bc_delta_abs_min"])
            if "bc_delta_spike_min" in cal:
                self.bc_delta_spike_min = float(cal["bc_delta_spike_min"])
            if "overlap_int_threshold" in cal:
                self.overlap_int_threshold = float(cal["overlap_int_threshold"])
            if "mic_target_rms" in cal:
                self.mic_target_rms = float(cal["mic_target_rms"])
            if "mic_max_gain" in cal:
                self.mic_max_gain = float(cal["mic_max_gain"])
        step_ms = info.get("step_ms")
        if step_ms and int(step_ms) >= 160:
            self.chunk_frames = max(2, int(round(int(step_ms) / 80.0)))

    def _compute_mic_gain(self, session: NativeAudioSessionContext, chunk_24k: torch.Tensor) -> float:
        """Compute safe adaptive gain matching the active model profile's target RMS."""
        rms = float(torch.sqrt(torch.mean(chunk_24k * chunk_24k)).item()) if chunk_24k.numel() > 0 else 0.0
        ref_rms = max(rms, float(getattr(session.vad, "primary_speaker_rms", 0.0) or 0.0))
        if ref_rms < 0.005:
            return 1.0
        # In TEXT_ONLY + ASR mode, keep gain conservative to avoid chunk-boundary volume jumps
        max_g = min(self.mic_max_gain, 1.8) if self.active_input_mode == "text_only" else self.mic_max_gain
        return min(max_g, max(1.0, self.mic_target_rms / ref_rms))

    def _get_kv_state(self, session: NativeAudioSessionContext) -> _StreamingKVState:
        st = getattr(session, "_streaming_kv_state", None)
        if st is None:
            st = _StreamingKVState()
            setattr(session, "_streaming_kv_state", st)
        return st

    def start_session(self, persona_prompt: str, speaker_id: Optional[str] = None, ref_wav_path: Optional[str] = None, **kwargs):
        session = super().start_session(
            persona_prompt=persona_prompt,
            speaker_id=speaker_id,
            ref_wav_path=ref_wav_path,
            **kwargs,
        )
        setattr(session, "_streaming_kv_state", _StreamingKVState())
        self._sb_active_session = session
        if self.thinker is not None:
            self.thinker.reset_session()
            self._sb_prosody.reset_session()
        if self.vap_detector is not None:
            self.vap_detector.reset()
        if not self.is_mock:
            bc_patterns: Optional[Dict[str, List[str]]] = None
            try:
                tool_schemas = self.tool_executor.get_tool_schemas() if self.tool_executor is not None else []
                res = self.kv_client.reset(persona_prompt=persona_prompt, tools=tool_schemas)
                self._apply_profile_calibration(res)
                if isinstance(res, dict) and isinstance(res.get("backchannel_patterns"), dict):
                    bc_patterns = res["backchannel_patterns"]
            except Exception as exc:
                print(f"[StreamingKVDuplexEngine] warning: reset failed: {exc}")
            # Asynchronously pre-warm persona-specific continuers into TTS LRU cache for 0ms overlap backchannels
            self._prewarm_session_continuers_async(session, persona_prompt, backchannel_patterns=bc_patterns)
        return session

    def _prewarm_session_continuers_async(
        self,
        session: NativeAudioSessionContext,
        persona_prompt: str,
        backchannel_patterns: Optional[Dict[str, List[str]]] = None,
    ) -> None:
        del persona_prompt
        phrases_list: List[str] = []
        neutral_list: List[str] = []
        if isinstance(backchannel_patterns, dict):
            for w in backchannel_patterns.get("neutral") or []:
                s = str(w or "").strip()
                if s and s not in neutral_list:
                    neutral_list.append(s)
            for key in ("neutral", "empathy"):
                for w in backchannel_patterns.get(key) or []:
                    s = str(w or "").strip()
                    if s and s not in phrases_list:
                        phrases_list.append(s)
        if not neutral_list:
            neutral_list = ["はい", "ええ", "なるほど", "そうですね"]
        st = self._get_kv_state(session)
        st.persona_neutral_bcs = list(neutral_list)
        if not phrases_list:
            phrases_list = ["はい", "ええ", "なるほど", "そうですね", "いいですね"]
        phrases = tuple(dict.fromkeys(phrases_list))

        def _warm() -> None:
            for ph in phrases:
                if session.closed:
                    return
                try:
                    self._synthesize_backchannel_wav(session, ph, style_name="natural")
                except Exception:
                    return

        Thread(target=_warm, daemon=True).start()

    # ------------------------------------------------------------------
    # Split-Brain Thinker Callbacks & CPU ASR/Prosody Bridge
    # ------------------------------------------------------------------
    def _on_thinker_provisional(self, board: ThoughtBoard) -> None:
        sess = self._sb_active_session
        if sess is not None and not sess.closed:
            sess.pending_events.put({"type": "thought_board", "board": board.to_ui_dict()})
        plan_log = f" plan={board.plan.replace(chr(10), ' / ')!r}" if board.has_active_plan else ""
        print(
            f"[SplitBrain] 🧠 PROVISIONAL rev={board.revision} ({board.gen_ms:.0f}ms) "
            f"intent={board.intent!r} steer={board.steer!r}{plan_log}",
            flush=True,
        )

    def _on_thinker_plan(self, board: ThoughtBoard) -> None:
        sess = self._sb_active_session
        if sess is not None and not sess.closed:
            sess.pending_events.put({"type": "thought_board", "board": board.to_ui_dict()})
        tag = "REPLAN" if board.board_mode == "replan" else "PLAN"
        print(
            f"[SplitBrain] 📋 {tag} rev={board.revision} ({board.gen_ms:.0f}ms) "
            f"steer={board.steer!r} plan={board.plan.replace(chr(10), ' / ')!r}",
            flush=True,
        )

    def _make_lookahead_throttle_fn(self, session: NativeAudioSessionContext, epoch: int):
        """Throttle Talker generation to ~1-2 clauses ahead so rollback waste is minimal and Planner gets GPU slices."""
        limit_sec = float(self.lookahead_throttle_sec)
        if limit_sec <= 0.0:
            return None

        def _should_throttle() -> bool:
            if session.closed or session.generation_epoch != epoch:
                return False
            state = self._get_kv_state(session)
            horizon = state.conversation.horizon(limit_sec, state.last_frame_idx, state.overlap_active)
            return session.vocal_buffer.buffered_turn_seconds >= horizon

        return _should_throttle

    def _on_thinker_committed(self, board: ThoughtBoard) -> None:
        sess = self._sb_active_session
        if sess is not None and not sess.closed:
            sess.pending_events.put({"type": "thought_board", "board": board.to_ui_dict()})
        print(
            f"[SplitBrain] 🧠 COMMITTED epoch={board.epoch} ({board.gen_ms:.0f}ms) "
            f"summary={board.summary.replace(chr(10), ' / ')!r} steer={board.steer!r}",
            flush=True,
        )
        try:
            self.kv_client.board_sync(
                summary=board.summary,
                intent=board.intent,
                user_transcript=board.transcript,
                steer=board.steer,
            )
        except Exception as exc:
            print(f"[SplitBrain] board_sync warning: {exc}", flush=True)

    def _observe_speech(self, session, st, epoch, text, *, overlap=False):
        """Shared input path for KV text and background ASR. Caller holds state_lock."""
        state = st.conversation
        start = st.overlap_start_frame if overlap else st.turn_start_frame
        stable = state.observe((overlap, start), text)
        if overlap:
            if (len(stable) >= 5 and st.last_frame_idx - state.last_thought >= 12
                    and self.split_brain_enabled and self.thinker is not None
                    and not st.stop_probe.pending):
                state.last_thought = st.last_frame_idx
                self.thinker.submit_provisional(
                    user_transcript=stable, acoustic_hint="AI発話中の反応",
                    source_voiced_frames=st.overlap_voiced_frames, idle_only=True)
            return
        context = state.transcript.previous
        if (not self.enable_listening_backchannel or not self.split_brain_enabled
                or self.thinker is None or not st.turn_active or st.speak_in_flight
                or st.bc_in_flight or state.reacted or len(context) < 6
                or context == state.listener_text or st.turn_silence_frames >= 6):
            return
        source, frame = state.source, st.last_frame_idx

        def receive(raw):
            proposal = parse_listener_output(raw)
            with session.state_lock:
                if (session.closed or session.generation_epoch != epoch or not st.turn_active
                        or st.turn_start_frame != start or st.speak_in_flight):
                    return
                decision = raw[:1] if raw[:1] in ("R", "C", "Q", "W") else "invalid"
                print(f"[Listener] frame={frame}->{st.last_frame_idx} sil={st.turn_silence_frames} "
                      f"chars={len(context)} decision={decision} output_chars={len(raw)} "
                      f"valid={bool(proposal) or raw.strip() == 'W'}", flush=True)
                if not proposal or not state.current(source, context, st.last_frame_idx):
                    state.listener_frame = -100
                    return
                tag, phrase = proposal
                level = self._session_eagerness(session, st)
                if level == "low" and tag != "R":
                    return
                self._offer_interjection(session, st, epoch, level, tag, phrase)

        # Preserve the ASR's punctuation for inference. Only revision checks
        # use the normalized prefix, so a trailing marker cannot invalidate speech.
        if self.thinker.submit_listener(text.strip()[-160:], receive):
            state.listener_text = context
            state.listener_frame = frame

    def _offer_interjection(self, session, st, epoch, level, reason, phrase):
        profile = self.turn_policy.profile(level)
        if (st.turn_voiced_frames >= profile.bc_min_voiced_frames
                and len(st.turn_bc_texts) < profile.bc_max_per_turn
                and st.last_frame_idx - st.last_bc_frame >= (
                    self.turn_policy.effective_bc_cooldown(level) + max(0, round(st.conversation.pause_average - 3))
                )):
            self._launch_kv_backchannel(session, st, epoch, reason=reason, pregenerated_text=phrase)

    def _trigger_split_brain_provisional(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
    ) -> None:
        if st.sb_asr_in_flight:
            return
        pcm_snap = bytes(st.sb_pcm_16k)
        revisions = st.provisional_asr
        known_asr = (st.last_asr_text or st.sb_last_transcript or "").strip()
        acoustic_hint = st.sb_last_acoustic or "特記なし"
        voiced_snap = int(st.turn_voiced_frames)
        st.sb_asr_in_flight = True

        def _bg() -> None:
            try:
                transcript = known_asr
                incremental = self.active_input_mode != "text_only" and self._sb_asr is not None and len(pcm_snap) >= 3200
                if incremental:
                    transcript = (self._sb_asr.transcribe_pcm_f32(pcm_snap, 16000) or "").strip()
                with session.state_lock:
                    if (session.closed or session.generation_epoch != epoch or not st.turn_active
                            or st.provisional_asr is not revisions):
                        return
                    if incremental:
                        self._observe_speech(session, st, epoch, transcript)
                        transcript = revisions.update(transcript)
                        if not transcript or transcript == st.sb_last_transcript:
                            return
                    if transcript:
                        st.sb_last_transcript = transcript
                if (transcript and self.split_brain_enabled and self.thinker is not None
                        and getattr(self.thinker, '_in_process_brain', None) is None):
                    self.thinker.submit_provisional(
                        user_transcript=transcript,
                        acoustic_hint=acoustic_hint,
                        source_voiced_frames=voiced_snap, idle_only=True,
                    )
            except Exception as exc:
                print(f"[SplitBrain] provisional bridge error: {exc}", flush=True)
            finally:
                with session.state_lock:
                    st.sb_asr_in_flight = False

        Thread(target=_bg, daemon=True).start()

    def _launch_kv_turn_probe(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        chunk_24k: torch.Tensor,
        epoch: int,
        turn_age_frames: int,
        frame_idx: int,
    ) -> None:
        gain = self._compute_mic_gain(session, chunk_24k)
        pcm_bytes = _pcm_24k_to_16k_f32_bytes(chunk_24k, gain=gain)
        chunk_rms = float(torch.sqrt(torch.mean(chunk_24k * chunk_24k)).item()) if chunk_24k.numel() > 0 else 0.0
        # Caller (step_waveform) already holds session.state_lock.
        trace = st.trace
        probe_voiced = st.turn_voiced_frames
        trace.emit("probe", frame=frame_idx, silence=st.turn_silence_frames)
        cur_sil_ms = int(st.turn_silence_frames * 80)
        recent_avoid = list(st.session_recent_bcs[-4:])
        last_bc_word = recent_avoid[-1] if recent_avoid else ""
        emitted_turn_bcs = list(st.turn_bc_texts)
        is_text_only = self.active_input_mode == "text_only"
        eff_eagerness = self._session_eagerness(session, st)
        eag_prof: EagernessProfile = self.turn_policy.profile(eff_eagerness)
        eff_bc_cooldown = self.turn_policy.effective_bc_cooldown(eff_eagerness)
        can_bc_window = (
            self.enable_listening_backchannel
            and 2 <= st.turn_silence_frames <= 15
            and turn_age_frames >= eag_prof.bc_min_age_frames
            and st.turn_voiced_frames >= eag_prof.bc_min_voiced_frames
            and len(st.turn_bc_texts) < eag_prof.bc_max_per_turn
            and (frame_idx - st.last_bc_frame) >= eff_bc_cooldown
        )
        # Two-tier backchannel policy:
        #   - Layer 1 ("neutral"): 0ms pre-cached continuer ("はい" / "ええ" / "なるほど") for normal breath pauses
        #   - Layer 2 ("empathy"): LLM contextual assessment ONLY on clear high vocal excitement or explicit
        #     emotional inflection (never on calm narration or mere pause length, avoiding generic "いいですね！" spam).
        _strong_emotions = ("喜び", "高揚", "驚き", "悲しみ", "困惑", "興奮")
        use_empathy_bc = bool(
            can_bc_window
            and st.last_bc_tier != "empathy"
            and (
                st.last_user_tension == "high"
                or (st.last_user_emotion and any(em in st.last_user_emotion for em in _strong_emotions))
            )
        )
        chosen_bc_tier = "empathy" if use_empathy_bc else "neutral"
        want_inline_bc = bool(can_bc_window and chosen_bc_tier == "empathy")

        def _worker() -> None:
            try:
                res = self.kv_client.turn_push_probe(
                    pcm_f32_bytes=pcm_bytes,
                    generate_bc=want_inline_bc,
                    silence_ms=cur_sil_ms,
                    bc_min_prob=eag_prof.bc_pb_threshold,
                    avoid_last_bc=last_bc_word,
                    avoid_words=recent_avoid,
                    emitted_bcs=emitted_turn_bcs,
                    bc_tier=chosen_bc_tier,
                )
                if not res.get("probed"):
                    return
                inline_bc = str(res.get("bc_text", "") or "").strip()
                inline_bc_style = str(res.get("bc_style", "natural") or "natural")
                prosody_meta = res.get("prosody") if isinstance(res.get("prosody"), dict) else {}
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.turn_active:
                        return
                    st.prefetch_wait_frame = -1
                    p_w = float(res.get("p_w", 0.0))
                    p_b = float(res.get("p_b", 0.0))
                    p_s = float(res.get("p_s", 0.0))
                    p_i = float(res.get("p_i", 0.0))
                    st.turn_last_p_w = p_w
                    st.turn_last_p_b = p_b
                    st.turn_last_p_s = p_s
                    st.turn_last_p_i = p_i
                    t_lvl = str(prosody_meta.get("tension_level", "") or "").strip().lower()
                    if t_lvl in ("low", "mid", "high"):
                        st.last_user_tension = t_lvl
                    emo_ja = str(prosody_meta.get("emotion_ja", "") or "").strip()
                    if emo_ja:
                        st.last_user_emotion = emo_ja
                    step_ms = float(res.get("step_ms", 0.0))
                    asr_text = str(res.get("asr_text", "") or "").strip()
                    if asr_text:
                        self._observe_speech(session, st, epoch, asr_text)
                    if asr_text and asr_text != st.last_asr_text:
                        st.last_asr_text = asr_text
                        session.pending_events.put({"type": "asr_partial", "text": asr_text})
                        norm_new_asr = re.sub(r"[\s、。，・！？!?…ー〜.,]+", "", asr_text)
                        norm_pf_asr = re.sub(
                            r"[\s、。，・！？!?…ー〜.,]+", "", st.spec_prefetch_asr_text or ""
                        )
                        if (
                            (st.spec_first_clause is not None or st.spec_prefetch_in_flight)
                            and norm_pf_asr
                            and norm_new_asr != norm_pf_asr
                        ):
                            st.trace.emit("invalidate", spec=st.spec_prefetch_epoch, reason="asr")
                            st.spec_first_clause = None
                            st.spec_prefetch_epoch += 1

                    # 2-stage turn-taking decision: MaAI (Acoustic VAP) x LLM (Semantic)
                    eff_asr = asr_text or st.last_asr_text
                    clean_asr = re.sub(r"\s+", "", eff_asr)
                    new_asr_seg = extract_new_segment(st.last_bc_asr_tail, clean_asr)
                    has_fresh_seg = (not clean_asr) or (len(new_asr_seg) >= 5)
                    vap_p_now, vap_p_fut, vap_ready = (
                        self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
                    )
                    decision = self.turn_policy.decide_listening_turn(
                        TurnProbeInput(
                            p_w=p_w,
                            p_b=p_b,
                            p_s=p_s,
                            p_i=p_i,
                            vap_p_now=vap_p_now,
                            vap_ready=vap_ready,
                            voiced_frames=st.turn_voiced_frames,
                            silence_frames=st.turn_silence_frames,
                            turn_age_frames=turn_age_frames,
                            audio_stream=self.active_input_mode == "audio_stream",
                            has_asr_text=bool(clean_asr),
                            has_fresh_bc_segment=has_fresh_seg,
                            bc_count=len(st.turn_bc_texts),
                            frames_since_last_bc=frame_idx - st.last_bc_frame,
                            kv_near_full=bool(res.get("kv_near_full", False)),
                            enable_backchannel=self.enable_listening_backchannel,
                            vowel_stretch=bool(prosody_meta.get("vowel_stretch", False)),
                            vap_p_fut=vap_p_fut,
                        ),
                        eagerness=eff_eagerness,
                    )

                    asr_log = f" asr={asr_text!r}" if asr_text else ""
                    vap_log = f" vap={vap_p_now:.2f}/{vap_p_fut:.2f}" if vap_ready else ""
                    print(
                        f"[StreamingKV] t={turn_age_frames*0.08:.2f}s rms={chunk_rms:.4f} (x{gain:.1f}) "
                        f"P(W)={p_w:.2f} P(B)={p_b:.2f} P(S)={p_s:.2f} P(I)={p_i:.2f} "
                        f"sil={st.turn_silence_frames}{vap_log} -> "
                        f"{decision.action}({decision.reason}) ({step_ms:.0f}ms){asr_log}",
                        flush=True,
                    )

                    trace.emit("decision", frame=frame_idx, action=decision.action, reason=decision.reason,
                               silence=st.turn_silence_frames, p_s=float(p_s), step_ms=step_ms)
                    if decision.action == "SPEAK":
                        if st.conversation.defer_reply(st.turn_start_frame, st.last_frame_idx, st.turn_silence_frames):
                            return
                        final_asr = st.last_asr_text
                        st.last_asr_text = ""
                        st.last_bc_asr_tail = ""
                        if final_asr:
                            session.pending_events.put({"type": "asr_final", "text": final_asr})
                        recent_bc_copy = list(st.turn_bc_texts)
                        spec_ready = st.spec_first_clause
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                        st.turn_active = False
                        st.speak_in_flight = True
                        st.last_user_activity_ts = time.monotonic()
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        sil_frames_at_commit = int(st.turn_silence_frames)
                        self._launch_kv_speak_stream(
                            session,
                            epoch,
                            probe_ms=step_ms,
                            recent_bc=recent_bc_copy,
                            prefetched=spec_ready,
                            silence_frames=sil_frames_at_commit,
                            user_transcript=final_asr,
                        )
                        return

                    if decision.action == "CANCEL":
                        st.turn_active = False
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        st.last_bc_asr_tail = ""
                        try:
                            self.kv_client.turn_cancel()
                        except Exception:
                            pass
                        return

                    if decision.action == "BACKCHANNEL":
                        avoid = list(st.session_recent_bcs[-4:])
                        if chosen_bc_tier == "neutral":
                            fast_bc = self._pick_cached_neutral_bc(st)
                            self._launch_kv_backchannel(
                                session,
                                st,
                                epoch,
                                reason=f"{decision.reason}/fast_neutral",
                                avoid_words=avoid,
                                pregenerated_text=fast_bc,
                                pregenerated_style="natural",
                                bc_tier="neutral",
                                silence_ms=cur_sil_ms,
                            )
                        else:
                            self._launch_kv_backchannel(
                                session,
                                st,
                                epoch,
                                reason=decision.reason,
                                avoid_words=avoid,
                                pregenerated_text=inline_bc or None,
                                pregenerated_style=inline_bc_style,
                                bc_tier="empathy",
                                silence_ms=cur_sil_ms,
                            )
                        return

                    if decision.action == "WAIT" and self.active_input_mode == "audio_stream":
                        st.prefetch_wait_frame = frame_idx
                        st.prefetch_wait_voiced = probe_voiced
                    self._maybe_prefetch_locked(session, st, epoch, vap_p_fut, vap_ready,
                                                is_text_only, eff_asr, source="probe")
            except Exception as exc:
                print(f"[StreamingKV] turn probe error: {exc}")
            finally:
                with session.state_lock:
                    st.turn_probe_in_flight = False

        Thread(target=_worker, daemon=True).start()

    def _synthesize_backchannel_wav(
        self,
        session: NativeAudioSessionContext,
        bc_text: str,
        style_name: str = "natural",
    ) -> Optional[torch.Tensor]:
        """Synthesize a backchannel using speaker reference + context-appropriate vocal tone & user tension."""
        tts_text = re.sub(r"^\s*\[[CHXGEANchxgean]\]\s*", "", bc_text or "").strip()
        if not tts_text:
            return None
        st = self._get_kv_state(session)
        style_dir = SpeechStyleDirective.from_name(
            style_name or "natural",
            user_tension=st.last_user_tension,
        )
        try:
            return self.tts_backend.synthesize_clause(
                tts_text,
                session.speaker_profile,
                style=style_dir,
                background=True,
            )
        except TypeError:
            return self.tts_backend.synthesize_clause(
                tts_text,
                session.speaker_profile,
                style=style_dir,
            )

    def _launch_kv_backchannel(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        reason: str = "bc",
        avoid_words: Optional[List[str]] = None,
        pregenerated_text: Optional[str] = None,
        pregenerated_style: str = "natural",
        bc_tier: str = "empathy",
        silence_ms: int = 240,
    ) -> None:
        # Caller (`step_waveform` or `_launch_kv_turn_probe`) already holds `session.state_lock`;
        # copying `st.turn_bc_texts` directly avoids a re-entrant `Lock` self-deadlock.
        if st.bc_in_flight or session.vocal_buffer.is_speaking:
            return
        st.bc_in_flight = True
        candidate_frame = st.last_frame_idx
        candidate_turn = st.turn_start_frame
        listener = reason in ("R", "C", "Q")
        candidate_text = st.conversation.listener_text
        if listener:
            st.conversation.synthesizing = True
            st.conversation.listener_frame = candidate_frame
        voiced = st.turn_voiced_frames
        emitted_copy = list(st.turn_bc_texts)

        def _bc_worker() -> None:
            try:
                if pregenerated_text:
                    bc_text = pregenerated_text.strip()
                    bc_style = pregenerated_style or "natural"
                    gen_ms = 0.0
                else:
                    res = self.kv_client.turn_generate_backchannel(
                        avoid_words=avoid_words,
                        bc_tier=bc_tier,
                        silence_ms=silence_ms,
                        emitted_bcs=emitted_copy,
                    )
                    bc_text = str(res.get("bc_text", "")).strip()
                    bc_style = str(res.get("bc_style", "natural") or "natural")
                    gen_ms = float(res.get("gen_ms", 0.0) or 0.0)
                if not bc_text or len(bc_text) > 16:
                    return
                wav = self._synthesize_backchannel_wav(session, bc_text, style_name=bc_style)
                if wav is None or wav.numel() == 0:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.generation_epoch != epoch
                        or not st.turn_active
                        or st.speak_in_flight
                        or session.vocal_buffer.is_speaking
                        or st.turn_start_frame != candidate_turn
                        or (not listener and st.last_frame_idx - candidate_frame > 4)
                        or (listener and not st.conversation.current(
                            (False, candidate_turn), candidate_text, st.last_frame_idx))
                        or (not listener and (
                            st.turn_voiced_frames != voiced or not st.turn_silence_frames))
                    ):
                        return
                    if self.vap_detector is not None:
                        now, future, ready = self.vap_detector.snapshot()
                        if reason == "acoustic_pause":
                            if not ready or not self.turn_policy.narrative_boundary(
                                st.turn_last_p_s, st.turn_last_p_i, now, future
                            ):
                                return
                        elif not listener and ready and future >= 0.52:
                            return
                    # 同一相槌の連続発火を防止
                    if (st.turn_bc_texts and st.turn_bc_texts[-1] == bc_text) or (
                        st.session_recent_bcs and st.session_recent_bcs[-1] == bc_text
                    ):
                        return
                    if st.last_asr_text:
                        clean_cur = re.sub(r"\s+", "", st.last_asr_text)
                        st.last_bc_asr_tail = clean_cur[-14:] if len(clean_cur) > 14 else clean_cur
                    session.vocal_buffer.enqueue_clause_waveform(
                        wav * float(self.config.backchannel_gain),
                        text=bc_text,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    if listener:
                        st.conversation.reacted = True
                        if reason == "Q":
                            st.conversation.clarification = bc_text
                        st.conversation.listener_frame = st.last_frame_idx
                    st.last_bc_frame = st.last_frame_idx
                    st.last_bc_tier = bc_tier
                    st.turn_bc_texts.append(bc_text)
                    st.session_recent_bcs.append(bc_text)
                    st.session_recent_bcs = st.session_recent_bcs[-8:]
                    session.pending_events.put({"type": "backchannel", "text": bc_text})
                print(
                    f"[StreamingKV] ★ BACKCHANNEL ({reason}/{bc_style}, {gen_ms:.0f}ms) -> 「{bc_text}」",
                    flush=True,
                )
            except Exception as exc:
                print(f"[StreamingKV] backchannel error: {exc}")
            finally:
                with session.state_lock:
                    st.bc_in_flight = False
                    if listener and st.conversation.source == (False, candidate_turn):
                        st.conversation.synthesizing = False
                        if not st.conversation.reacted:
                            st.conversation.listener_frame = -100

        Thread(target=_bc_worker, daemon=True).start()

    @staticmethod
    def _pick_cached_neutral_bc(st: _StreamingKVState) -> str:
        """Select a rotating pre-cached neutral continuer (0ms TTS cache hit, zero repetition)."""
        pool = st.persona_neutral_bcs or ["はい", "ええ", "なるほど", "そうですね"]
        recent_block = set(st.session_recent_bcs[-3:] + st.turn_bc_texts[-2:])
        for cand in pool:
            if cand not in recent_block:
                return cand
        last_used = st.session_recent_bcs[-1] if st.session_recent_bcs else ""
        for cand in pool:
            if cand != last_used:
                return cand
        return pool[0]

    @staticmethod
    def _is_duplicate_bc_phrase(phrase: str, recent_bcs: Optional[List[str]]) -> bool:
        """Return True if a short leading interjection duplicates a backchannel just uttered while listening."""
        if not phrase or not recent_bcs:
            return False
        norm_p = re.sub(r"[\s、，,。！？!?…ー〜「」『』\[\]CHXGEANchxgean]+", "", phrase).strip()
        if not (2 <= len(norm_p) <= 13):
            return False
        core_p = re.sub(r"^(?:わあ|わぁ|ああ|あぁ|おお|おぉ|へえ|へぇ|あ|お|うん)+", "", norm_p) or norm_p
        for bc in recent_bcs[-3:]:
            norm_b = re.sub(r"[\s、，,。！？!?…ー〜「」『』\[\]CHXGEANchxgean]+", "", bc or "").strip()
            if not norm_b:
                continue
            core_b = re.sub(r"^(?:わあ|わぁ|ああ|あぁ|おお|おぉ|へえ|へぇ|あ|お|うん)+", "", norm_b) or norm_b
            if norm_p == norm_b or core_p == core_b:
                return True
            if len(core_b) >= 3 and (norm_p.endswith(core_b) or core_p == core_b):
                return True
        return False

    @classmethod
    def _strip_duplicate_bc_opener(cls, text: str, recent_bcs: Optional[List[str]]) -> str:
        """Strip a redundant leading opener (e.g. `わあ、いいですね！`) when already uttered as a backchannel."""
        if not text or not recent_bcs:
            return text
        s = text.strip()
        # Try short sentence-ending opener first (allows one internal comma, e.g. "わあ、いいですね！")
        for pat in (
            r"^([^。！？!?]{2,16}[。！？!?])\s*(.+)$",
            r"^([^。！？!?、，,]{2,14}[、，,])\s*(.+)$",
        ):
            m = re.match(pat, s)
            if m:
                head, rest = m.group(1).strip(), m.group(2).strip()
                if len(rest) >= 4 and cls._is_duplicate_bc_phrase(head, recent_bcs):
                    return rest
        return text

    @staticmethod
    def _strip_stage_directions(text: str) -> str:
        """Remove parenthetical stage directions / meta-notes (e.g. `（話題変更の確認）`) before TTS."""
        if not text:
            return ""
        cleaned = re.sub(
            r"[（(][^）)]{1,24}(?:確認|話題|補足|注釈|ト書き|うなず|頷|笑|苦笑|沈黙|間|小声|ため息|咳払い|思考|メモ|応答|待機)[^）)]{0,12}[）)]",
            "",
            text,
        )
        return cleaned.strip()

    def _parse_prefetched_clause(
        self,
        raw_clause: str,
        recent_bc: Optional[List[str]],
        user_tension: str = "mid",
    ) -> Tuple[str, SpeechStyleDirective]:
        """Extract inline `[C/H/X/G/E/A/N]` & `[p:s/m/l]` tags from a prefetched 1st clause into `SpeechStyleDirective`."""
        txt = raw_clause.strip()
        style_name = "natural"
        m_tone = re.match(r"^\s*\[([CHXGEANchxgean])\]\s*", txt)
        if m_tone:
            style_name = {
                "C": "cheerful",
                "H": "excited",
                "X": "surprised",
                "G": "gentle",
                "E": "empathetic",
                "A": "apologetic",
                "N": "natural",
            }.get(m_tone.group(1).upper(), "natural")
            txt = txt[m_tone.end() :].strip()

        explicit_pause: Optional[float] = None
        m_pause = re.search(r"\[p:(s|m|l)\]", txt, flags=re.IGNORECASE)
        if m_pause:
            explicit_pause = {"s": 0.24, "m": 0.48, "l": 0.72}.get(m_pause.group(1).lower(), 0.24)
            txt = (txt[: m_pause.start()] + txt[m_pause.end() :]).strip()

        txt = re.sub(r"\[[CHXGEANchxgean]\]", "", txt).strip()
        spoken = self._strip_duplicate_bc_opener(self._strip_stage_directions(txt), recent_bc)
        style_dir = SpeechStyleDirective.from_name(style_name, user_tension=user_tension)
        if explicit_pause is not None:
            pause_sec = explicit_pause
        elif spoken.endswith(("、", "，", ",")):
            pause_sec = float(self.config.comma_pause_after_sec)
        else:
            pause_sec = 0.20
        style_dir = SpeechStyleDirective(
            style=style_dir.style,
            duration_scale=style_dir.duration_scale,
            pause_after_sec=pause_sec,
            gain=style_dir.gain,
            cfg_scale_text=style_dir.cfg_scale_text,
            cfg_scale_speaker=style_dir.cfg_scale_speaker,
            explicit_pause=explicit_pause is not None,
            user_tension=style_dir.user_tension,
            preserve_exclamation=style_dir.preserve_exclamation,
        )
        return spoken, style_dir

    def _check_frame_prefetch_locked(self, session, st: _StreamingKVState, epoch: int) -> None:
        """Re-evaluate WAIT on the 80 ms clock, including pushes without new encoder rows."""
        # At most one encoder interval plus two frames for probe processing.
        if (not st.turn_active or st.speak_in_flight or st.overlap_sync_in_flight
                or st.turn_probe_in_flight or st.stop_requested or not st.turn_silence_frames
                or st.prefetch_wait_frame < st.turn_start_frame
                or not 0 < st.last_frame_idx - st.prefetch_wait_frame <= 8
                or st.prefetch_wait_voiced != st.turn_voiced_frames
                or st.spec_first_clause is not None or st.spec_prefetch_in_flight):
            return
        _, future, ready = (
            self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
        )
        self._maybe_prefetch_locked(session, st, epoch, future, ready, False,
                                    st.last_asr_text, source="frame")

    def _maybe_prefetch_locked(self, session, st: _StreamingKVState, epoch: int,
                               future: float, ready: bool, text_only: bool, asr: str, *, source: str) -> None:
        """Both callers hold session.state_lock. Only a new probe can retry a failed attempt."""
        if (st.spec_first_clause is not None or st.spec_prefetch_in_flight or st.stop_requested
                or (source == "frame" and st.prefetch_attempt_frame == st.prefetch_wait_frame)):
            return
        if st.conversation.defer_reply(st.turn_start_frame, st.last_frame_idx, st.turn_silence_frames):
            return
        if not self.turn_policy.should_prefetch_first_clause(
            voiced_frames=st.turn_voiced_frames, silence_frames=st.turn_silence_frames,
            p_w=st.turn_last_p_w, p_b=st.turn_last_p_b, p_s=st.turn_last_p_s,
            is_text_only=text_only, vap_p_fut=future, vap_ready=ready,
        ):
            return
        st.prefetch_attempt_frame = st.prefetch_wait_frame
        st.spec_prefetch_in_flight = True
        st.spec_prefetch_epoch += 1
        st.spec_prefetch_voiced_frames = st.turn_voiced_frames
        st.spec_prefetch_asr_text = asr
        st.trace.emit("attempt", spec=st.spec_prefetch_epoch, silence=st.turn_silence_frames,
                      source=source, probe_age_frames=st.last_frame_idx - st.prefetch_wait_frame)
        self._launch_kv_prefetch_first_clause(
            session, st, epoch=epoch, spec_epoch=st.spec_prefetch_epoch, recent_bc=list(st.turn_bc_texts),
        )

    def _try_commit_after_prefetch_locked(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
    ) -> None:
        """Called with session.state_lock held right after a speculative 1st clause becomes ready."""
        if not st.turn_active or st.speak_in_flight or st.spec_first_clause is None:
            return
        eff_eagerness = self._session_eagerness(session, st)
        vap_p_now, vap_p_fut, vap_ready = (
            self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
        )
        decision = self.turn_policy.decide_listening_turn(
            TurnProbeInput(
                p_w=st.turn_last_p_w,
                p_b=st.turn_last_p_b,
                p_s=st.turn_last_p_s,
                p_i=st.turn_last_p_i,
                vap_p_now=vap_p_now,
                vap_ready=vap_ready,
                voiced_frames=st.turn_voiced_frames,
                silence_frames=st.turn_silence_frames,
                turn_age_frames=0,
                audio_stream=self.active_input_mode == "audio_stream",
                has_asr_text=bool(st.last_asr_text.strip()),
                has_fresh_bc_segment=False,
                bc_count=len(st.turn_bc_texts),
                frames_since_last_bc=0,
                enable_backchannel=False,
                vap_p_fut=vap_p_fut,
            ),
            eagerness=eff_eagerness,
        )
        st.trace.emit("recheck", action=decision.action, reason=decision.reason,
                      silence=st.turn_silence_frames, spec=st.spec_prefetch_epoch)
        if decision.action != "SPEAK" or st.conversation.defer_reply(
                st.turn_start_frame, st.last_frame_idx, st.turn_silence_frames):
            return
        print(
            f"[StreamingKV] ⚡ COMMIT-ON-PREFETCH P(S)={st.turn_last_p_s:.2f} sil={st.turn_silence_frames} "
            f"vap={vap_p_now:.2f}/{vap_p_fut:.2f} -> SPEAK({decision.reason})",
            flush=True,
        )
        final_asr = st.last_asr_text
        st.last_asr_text = ""
        st.last_bc_asr_tail = ""
        if final_asr:
            session.pending_events.put({"type": "asr_final", "text": final_asr})
        recent_bc_copy = list(st.turn_bc_texts)
        spec_ready = st.spec_first_clause
        st.spec_first_clause = None
        st.spec_prefetch_epoch += 1
        st.turn_active = False
        st.speak_in_flight = True
        st.last_user_activity_ts = time.monotonic()
        st.turn_chunk_frames.clear()
        st.turn_bc_texts.clear()
        self._launch_kv_speak_stream(
            session,
            epoch,
            probe_ms=0.0,
            recent_bc=recent_bc_copy,
            prefetched=spec_ready,
            silence_frames=int(st.turn_silence_frames),
            user_transcript=final_asr,
        )

    def _launch_kv_prefetch_first_clause(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        spec_epoch: int,
        recent_bc: Optional[List[str]] = None,
    ) -> None:
        trace = st.trace

        @profile_clause("prefetch")
        def _pf_worker() -> None:
            try:
                t0 = time.perf_counter()
                steer_memo = (
                    self.thinker.get_ready_steer_memo(current_voiced_frames=st.turn_voiced_frames)
                    if self.thinker is not None
                    else ""
                )
                if st.last_ai_turn_user_bcs:
                    bc_note = f"直前のAI発話中にユーザーは「{'」「'.join(st.last_ai_turn_user_bcs[-3:])}」と相槌・反応していた"
                    steer_memo = f"{bc_note} / {steer_memo}" if steer_memo else bc_note
                res = self.kv_client.turn_prefetch_first_clause(
                    recent_bc=recent_bc,
                    temperature=self.config.llm_temperature,
                    steer_memo=st.conversation.response_memo(st.turn_start_frame, steer_memo),
                )
                raw_clause = str(res.get("first_clause", "")).strip()
                trace.emit("generated", spec=spec_epoch, chars=len(raw_clause))
                if not raw_clause:
                    return
                spoken_clause, clause_style = self._parse_prefetched_clause(
                    raw_clause, recent_bc, user_tension=st.last_user_tension
                )
                if not spoken_clause:
                    return
                with session.state_lock:
                    if (session.closed or session.generation_epoch != epoch or not st.turn_active
                            or st.spec_prefetch_epoch != spec_epoch):
                        return
                trace.emit("candidate", spec=spec_epoch, chars=len(spoken_clause))
                tts_start = time.perf_counter()
                wav = self.tts_backend.synthesize_clause(
                    spoken_clause,
                    session.speaker_profile,
                    style=clause_style,
                )
                tts_end = time.perf_counter()
                if wav is None or wav.numel() == 0:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.generation_epoch != epoch
                        or not st.turn_active
                        or st.spec_prefetch_epoch != spec_epoch
                    ):
                        return
                    trace.emit("ready", spec=spec_epoch)
                    st.spec_first_clause = {
                        "spec": spec_epoch,
                        "timing": current_timing(),
                        "prefetch_clause_ms": round((tts_start - t0) * 1000, 1),
                        "prefetch_tts_ms": round((tts_end - tts_start) * 1000, 1),
                        "raw_text": raw_clause,
                        "spoken_text": spoken_clause,
                        "style": clause_style,
                        "wav": wav,
                        "is_complete": bool(res.get("is_complete", False)),
                    }
                    print(
                        f"[StreamingKV] ⚡ PREFETCH READY ({(time.perf_counter()-t0)*1000:.0f}ms, {clause_style.style}) -> 「{spoken_clause}」",
                        flush=True,
                    )
                    # The prefetch occupied the GPU, so turn probes were stalled behind it. Re-evaluate the
                    # turn decision right now with the latest LLM probs + fresh MaAI snapshot (CPU) and the
                    # current silence count, and commit immediately with the ready clause if decisive.
                    self._try_commit_after_prefetch_locked(session, st, epoch)
            except Exception as exc:
                print(f"[StreamingKV] prefetch error: {exc}")
            finally:
                with session.state_lock:
                    st.spec_prefetch_in_flight = False
                trace.emit("attempt_end", spec=spec_epoch)

        Thread(target=_pf_worker, daemon=True).start()

    @profile_clause("stream")
    def _stream_clause_to_vocal_buffer(
        self,
        session: NativeAudioSessionContext,
        text: str,
        style: SpeechStyleDirective,
        pause_after_sec: float,
        cancel_fn: Any,
        on_first_chunk: Optional[Any] = None,
        first_clause: bool = False,
        trace: Optional[TurnTiming] = None,
    ) -> Tuple[float, bool]:
        """Stream 80ms PCM chunks into vocal_buffer with progressive mora-weighted text tracking."""
        with session.state_lock:
            st = self._get_kv_state(session)
            live = st.conversation
            if live.style and live.style_clauses and st.last_frame_idx - live.feedback_frame < 40:
                live.style_clauses -= 1
                style = SpeechStyleDirective.from_name(live.style, user_tension=style.user_tension)
                if pause_after_sec > 0:
                    pause_after_sec *= 1.25 if live.style == "gentle" else 0.8
        clean_t = text.strip()
        if clean_t:
            print(f"[TTS-Clause] text={clean_t!r} pause={pause_after_sec:.2f}s", flush=True)
        char_weights: List[float] = []
        for ch in clean_t:
            code = ord(ch)
            if ch in "「」『』（）()【】":
                w = 0.15
            elif ch in "、，,":
                w = 1.8
            elif ch in "。！？!?…":
                w = 2.0
            elif ch in "ゃゅょぁぃぅぇぉャュョァィゥェォ":
                w = 0.5
            elif 0x4E00 <= code <= 0x9FFF:
                w = 1.8
            else:
                w = 1.0
            char_weights.append(w)

        char_pos = 0
        mora_accum = 0.0
        mora_per_frame = 0.60  # ~7.5 morae/sec @ 12.5 Hz (80ms/frame)

        t_tts0 = time.perf_counter()
        first_tts_ms = 0.0
        first_chunk = True
        any_enqueued = False

        for chunk, is_final in self.tts_backend.stream_clause(
            text,
            session.speaker_profile,
            style=style,
            cancel_fn=cancel_fn,
        ):
            if cancel_fn():
                return first_tts_ms, any_enqueued
            if chunk is None or (chunk.numel() == 0 and not (is_final and any_enqueued)):
                continue

            if first_chunk and is_final:
                # Single-shot (e.g. cache hit or WAV fallback): hand full text to RMS-weighted allocator
                piece = clean_t
                char_pos = len(clean_t)
            elif is_final:
                piece = clean_t[char_pos:]
                char_pos = len(clean_t)
            else:
                # Streamed 80ms chunk: advance proportional mora slice
                n_fr = max(1.0, float(chunk.numel()) / float(self.config.samples_per_frame))
                mora_accum += mora_per_frame * n_fr
                start_pos = char_pos
                while char_pos < len(clean_t) and mora_accum >= char_weights[char_pos]:
                    mora_accum -= char_weights[char_pos]
                    char_pos += 1
                piece = clean_t[start_pos:char_pos]

            if first_chunk:
                first_tts_ms = (time.perf_counter() - t_tts0) * 1000.0

            timing = current_timing() if first_chunk else None
            if timing:
                timing.data["first_clause"] = first_clause
                if trace:
                    timing.data["turn"] = trace.id
            session.vocal_buffer.enqueue_clause_waveform(
                chunk,
                timing=timing,
                first_clause=first_clause and first_chunk,
                text=piece,
                pause_after_sec=pause_after_sec if is_final else 0.0,
                seam_already_crossfaded=not first_chunk,
                is_stream_chunk=not is_final,
            )
            any_enqueued = True
            if first_chunk:
                first_chunk = False
                if on_first_chunk is not None:
                    on_first_chunk(first_tts_ms)

        return first_tts_ms, any_enqueued

    @staticmethod
    def _pick_initial_style_from_prosody(user_tension: str, user_emotion: str) -> Tuple[str, str]:
        """Choose a leading tone tag from observed user prosody so turn_speak_stream can pre-inject it."""
        t = (user_tension or "mid").strip().lower()
        emo = (user_emotion or "").strip()
        if any(k in emo for k in ("悲", "不安", "疲", "困", "落", "怒")):
            return "[E]", "empathetic"
        if any(k in emo for k in ("驚", "びっく")):
            return "[X]", "surprised"
        if any(k in emo for k in ("喜", "楽", "嬉", "高揚", "興奮")) or t == "high":
            return "[C]", "cheerful"
        if t == "low":
            return "[G]", "gentle"
        return "[N]", "natural"

    def _launch_kv_speak_stream(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        probe_ms: float = 0.0,
        recent_bc: Optional[List[str]] = None,
        prefetched: Optional[Dict[str, Any]] = None,
        silence_frames: int = 0,
        user_transcript: str = "",
    ) -> None:
        t_start = time.perf_counter()
        st_init = self._get_kv_state(session)
        trace = st_init.trace
        # A standalone stop ends the topic. Commit the same short acknowledgement
        # to the KV history and the audio stream, without generating a continuation.
        check_resumed_stop = st_init.stop_requested and st_init.stop_resumed
        stop_ack = "わかりました。" if st_init.stop_requested and not check_resumed_stop else ""
        st_init.stop_requested = False
        st_init.stop_resumed = False
        if stop_ack or check_resumed_stop:
            prefetched = None
        trace.emit("commit", voiced_ns=st_init.voiced_ns, silence=silence_frames,
                   spec=prefetched.get("spec") if prefetched else None, in_flight=st_init.spec_prefetch_in_flight)
        sb_turn_pcm = bytes(st_init.sb_pcm_16k)
        # A provisional prefix must never suppress the full audio transcription at commit.
        sb_turn_transcript = (user_transcript or st_init.last_asr_text or "").strip()
        sb_turn_acoustic = st_init.sb_last_acoustic or "特記なし"
        sb_voiced_count = int(st_init.turn_voiced_frames)
        st_init.sb_pcm_16k.clear()
        st_init.sb_last_transcript = ""
        st_init.sb_last_acoustic = ""
        st_init.sb_last_prov_voiced = 0
        st_init.sb_pause_prov_fired = False
        st_init.sb_turn_started = False
        st_init.overlap_onset_spoken_text = ""
        st_init.overlap_onset_ts = 0.0
        steer_memo_now = (
            self.thinker.get_ready_steer_memo(current_voiced_frames=sb_voiced_count)
            if self.thinker is not None
            else ""
        )
        if st_init.last_ai_turn_user_bcs:
            bc_note = f"直前のAI発話中にユーザーは「{'」「'.join(st_init.last_ai_turn_user_bcs[-3:])}」と相槌・反応していた"
            steer_memo_now = f"{bc_note} / {steer_memo_now}" if steer_memo_now else bc_note
            st_init.last_ai_turn_user_bcs.clear()
        if st_init.active_reaction_directive:
            rx_dir = st_init.active_reaction_directive
            st_init.active_reaction_directive = ""
            steer_memo_now = f"{rx_dir} / {steer_memo_now}" if steer_memo_now else rx_dir

        session.current_planned_assistant_text = ""
        session.vocal_buffer.start_new_assistant_turn()

        prefill_text = ""
        prefill_is_complete = False
        first_clause_logged = False
        st_cur = self._get_kv_state(session)
        user_tension_now = st_cur.last_user_tension or "mid"
        user_emotion_now = (st_cur.last_user_emotion or "").strip()
        preinject_style_tag, preinject_style_name = self._pick_initial_style_from_prosody(
            user_tension_now, user_emotion_now
        )
        initial_style: SpeechStyleDirective = SpeechStyleDirective.from_name(
            preinject_style_name, user_tension=user_tension_now
        )
        # Stream the actual context-appropriate response directly from seq_id=0 (~60-90ms TTFT)
        # instead of inserting a generic THINK BRIDGE filler ("いいですね、") that delays the real answer.
        use_think_bridge = False

        if prefetched is not None:
            prefill_text = str(prefetched.get("raw_text", ""))
            spoken_1st = str(prefetched.get("spoken_text", prefill_text))
            wav_1st = prefetched.get("wav")
            prefetched_style = prefetched.get("style")
            if isinstance(prefetched_style, SpeechStyleDirective):
                initial_style = prefetched_style
            prefill_is_complete = bool(prefetched.get("is_complete", False))
            if wav_1st is not None and wav_1st.numel() > 0:
                session.current_planned_assistant_text = spoken_1st
                pause_1st = initial_style.pause_after_sec if initial_style is not None else 0.06
                if prefetched.get("timing"):
                    prefetched["timing"].data["turn"] = trace.id
                session.vocal_buffer.enqueue_clause_waveform(
                    wav_1st,
                    text=spoken_1st,
                    pause_after_sec=pause_1st,
                    timing=prefetched.get("timing"),
                    first_clause=True,
                )
                first_clause_logged = True
                session.turn_latency_logs.append(
                    {
                        "mode": "streaming_kv_prefetched",
                        "silence_at_commit_ms": silence_frames * 80,
                        "probe_ms": round(probe_ms, 1),
                        "prefetch_clause_ms": prefetched.get("prefetch_clause_ms"),
                        "prefetch_tts_ms": prefetched.get("prefetch_tts_ms"),
                        "total_ttfa_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    }
                )
                if len(session.turn_latency_logs) > 64:
                    session.turn_latency_logs = session.turn_latency_logs[-64:]

        def _gen_worker() -> None:
            nonlocal first_clause_logged, prefill_text, steer_memo_now, initial_style, sb_turn_transcript
            trace.emit("worker")
            acknowledgement = stop_ack
            if check_resumed_stop and sb_turn_pcm and self._sb_asr is not None:
                # "Stop ... that's enough" and "Wait ... another question" share
                # an onset. Recheck the complete audio outside the session lock.
                try:
                    complete = (self._sb_asr.transcribe_pcm_f32(sb_turn_pcm, 16000) or "").strip()
                    if complete:
                        sb_turn_transcript = complete
                        if is_explicit_stop(complete):
                            acknowledgement = "わかりました。"
                except Exception as exc:
                    print(f"[StreamingKV] resumed overlap ASR error: {exc}", flush=True)
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch:
                        return
            bridge_used = False
            if use_think_bridge:
                try:
                    bres = self.kv_client.turn_think_bridge(
                        max_tokens=12,
                        temperature=self.config.llm_temperature,
                    )
                    b_txt = str(bres.get("text", "") or "").strip()
                    b_style = SpeechStyleDirective.from_name(
                        str(bres.get("style", "natural") or "natural"),
                        user_tension=user_tension_now,
                    )
                    if bres.get("ok") and b_txt:
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.current_planned_assistant_text = b_txt

                        def _is_b_cancelled() -> bool:
                            with session.state_lock:
                                return session.closed or session.generation_epoch != epoch

                        trace.emit("bridge", chars=len(b_txt))
                        b_tts_ms, b_any = self._stream_clause_to_vocal_buffer(
                            session=session,
                            text=b_txt,
                            style=b_style,
                            pause_after_sec=0.10,
                            cancel_fn=_is_b_cancelled,
                            trace=trace,
                        )
                        if _is_b_cancelled():
                            return
                        if b_any:
                            prefill_text = b_txt
                            initial_style = b_style
                            bridge_used = True
                            first_clause_logged = True
                            print(
                                f"[StreamingKV] 💭 THINK BRIDGE ({bres.get('ms', 0):.0f}ms, tts_ttfa={b_tts_ms:.0f}ms) -> 「{b_txt}」 "
                                "(yielding GPU to seq_id=2 Thinker...)",
                                flush=True,
                            )
                        if bridge_used and self.thinker is not None:
                            # Wait for seq_id=2 Thinking=ON ONLY while the bridge still has >=0.45s
                            # buffered audio left, so continuation starts before silence occurs.
                            wait_deadline = time.perf_counter() + 1.8
                            while (
                                time.perf_counter() < wait_deadline
                                and session.vocal_buffer.buffered_turn_seconds > 0.45
                            ):
                                with session.state_lock:
                                    if session.closed or session.generation_epoch != epoch:
                                        return
                                if not self.thinker.is_thinking_active():
                                    break
                                time.sleep(0.05)
                            fresh_memo = self.thinker.get_ready_steer_memo(
                                current_voiced_frames=sb_voiced_count,
                                max_lag_voiced_frames=40,
                            )
                            if fresh_memo:
                                steer_memo_now = fresh_memo
                                print(f"[StreamingKV] 🧠 THINK BRIDGE READY -> {fresh_memo}", flush=True)
                except Exception as exc:
                    print(f"[StreamingKV] think_bridge skipped: {exc}", flush=True)

            parser = ClauseStreamParser(
                default_style=initial_style,
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
                comma_pause_after_sec=self.config.comma_pause_after_sec,
            )
            full_text_parts: List[str] = []
            ttft_ms = 0.0
            initial_plan_submitted = False

            def _maybe_submit_initial_plan(first_spoken: str) -> None:
                nonlocal initial_plan_submitted, sb_turn_transcript
                if initial_plan_submitted:
                    return
                initial_plan_submitted = True
                if not (self.split_brain_enabled and self.thinker is not None):
                    return
                if sb_turn_transcript:
                    _, cur_plan_b = self.thinker.get_active_plan_snapshot()
                    if cur_plan_b is None or not cur_plan_b.has_active_plan:
                        self.thinker.submit_initial_plan(
                            user_transcript=sb_turn_transcript,
                            ai_spoken_so_far=first_spoken,
                            acoustic_hint=sb_turn_acoustic,
                        )
                elif (
                    self.active_input_mode != "text_only"
                    and self._sb_asr is not None
                    and len(sb_turn_pcm) >= 3200
                ):
                    def _bg_initial_plan() -> None:
                        nonlocal sb_turn_transcript
                        try:
                            u_txt = (self._sb_asr.transcribe_pcm_f32(sb_turn_pcm, 16000) or "").strip()
                            if not u_txt or session.closed:
                                return
                            sb_turn_transcript = u_txt
                            session.pending_events.put({"type": "asr_final", "text": u_txt})
                            if self.thinker is not None:
                                _, cur_plan_b = self.thinker.get_active_plan_snapshot()
                                if cur_plan_b is None or not cur_plan_b.has_active_plan:
                                    self.thinker.submit_initial_plan(
                                        user_transcript=u_txt,
                                        ai_spoken_so_far=first_spoken,
                                        acoustic_hint=sb_turn_acoustic,
                                    )
                        except Exception as exc:
                            print(f"[HybridAudioKV] initial_plan ASR error: {exc}", flush=True)

                    Thread(target=_bg_initial_plan, daemon=True).start()

            if prefetched is not None and prefill_text:
                _maybe_submit_initial_plan(prefill_text)

            throttle_fn = self._make_lookahead_throttle_fn(session, epoch)
            first_token_seen = False
            trace.emit("generate")
            raw_speak_stream = self.kv_client.turn_speak_stream(
                max_tokens=int(self.config.max_new_tokens),
                temperature=self.config.llm_temperature,
                recent_bc=recent_bc,
                prefill_text=acknowledgement or prefill_text,
                prefill_is_complete=bool(acknowledgement) or prefill_is_complete,
                steer_memo=st_init.conversation.response_memo(st_init.turn_start_frame, steer_memo_now),
                throttle_fn=throttle_fn,
                fallback_user_text=sb_turn_transcript,
                initial_style_tag="" if prefill_text else preinject_style_tag,
            )

            def _event_iter() -> Iterator[LLMStreamEvent]:
                nonlocal ttft_ms, first_token_seen
                for ev in raw_speak_stream:
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        if not first_token_seen:
                            first_token_seen = True
                            trace.emit("token", ttft_ms=ev.get("ttft_ms"))
                        piece = str(ev.get("text", ""))
                        if not ttft_ms and ev.get("ttft_ms"):
                            ttft_ms = float(ev["ttft_ms"])
                        full_text_parts.append(piece)
                        for parsed_ev in parser.feed(piece):
                            if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                yield parsed_ev
                    elif ev.get("event") == "tool_call":
                        tname = str(ev.get("name", "")).strip()
                        targs = ev.get("arguments") or {}
                        if tname and self.tool_executor is not None and tname in self.tool_executor.tools:
                            print(f"[StreamingKV] 🔧 TOOL_CALL -> {tname}({targs})", flush=True)
                            self.tool_executor.dispatch(
                                tool_name=tname,
                                arguments=targs if isinstance(targs, dict) else {},
                                result_queue=session.tool_result_queue,
                                epoch=epoch,
                            )
                            session.pending_events.put({"type": "tool_call", "name": tname, "arguments": targs})
                    elif ev.get("event") == "done":
                        # The completed-prefill path emits done inside the KV lock.
                        # Exhaust the generator here before handing off to TTS.
                        continue
                if acknowledgement:
                    yield LLMStreamEvent(kind="clause", text=acknowledgement, style=initial_style)
                for parsed_ev in parser.finalize():
                    if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                        yield parsed_ev

            def _dedup_bc_opener_iter(src_iter: Iterator[LLMStreamEvent]) -> Iterator[LLMStreamEvent]:
                if not recent_bc or prefill_text:
                    yield from src_iter
                    return
                first_checked = False
                held_dup: Optional[LLMStreamEvent] = None
                for ev_in in src_iter:
                    if ev_in.kind != "clause" or not ev_in.text.strip():
                        if held_dup is not None and ev_in.kind == "done":
                            yield held_dup
                            held_dup = None
                        yield ev_in
                        continue
                    if not first_checked:
                        first_checked = True
                        cleaned_first = self._strip_duplicate_bc_opener(ev_in.text.strip(), recent_bc)
                        if self._is_duplicate_bc_phrase(cleaned_first, recent_bc):
                            # Hold short duplicate opener; drop it if substantive Clause 2 follows
                            held_dup = LLMStreamEvent(kind="clause", text=cleaned_first, style=ev_in.style)
                            continue
                        yield LLMStreamEvent(kind="clause", text=cleaned_first, style=ev_in.style)
                        continue
                    if held_dup is not None:
                        # Substantive continuation exists -> drop the redundant backchannel echo!
                        held_dup = None
                    yield ev_in
                if held_dup is not None:
                    yield held_dup

            try:
                clauses_iter = self._coalesce_post_first_clauses(
                    _dedup_bc_opener_iter(_event_iter()),
                    max_batch_chars=max(24, int(self.clause_batch_chars)),
                    split_on_sentence_end=True,
                )
                for ev_out in clauses_iter:
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = self._strip_stage_directions(ev_out.text.strip())
                    if not clause_text:
                        continue
                    style = ev_out.style
                    sub_clauses = self._split_long_clause_for_tts(clause_text, max_chars=self.tts_max_clause_chars)
                    for sub_idx, sub_text in enumerate(sub_clauses):
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.current_planned_assistant_text += sub_text
                        is_last_sub = sub_idx == len(sub_clauses) - 1
                        pause_s = style.pause_after_sec if is_last_sub else 0.14

                        def _is_sub_cancelled() -> bool:
                            with session.state_lock:
                                return session.closed or session.generation_epoch != epoch

                        def _on_first_chunk(tts_ms: float) -> None:
                            nonlocal first_clause_logged
                            if not first_clause_logged:
                                first_clause_logged = True
                                total_ms = (time.perf_counter() - t_start) * 1000.0
                                llm_clause1_ms = max(0.0, total_ms - tts_ms)
                                llm_clause1_gen_ms = max(0.0, llm_clause1_ms - ttft_ms)
                                print(
                                    f"[TTFA-Breakdown] post_commit={total_ms:.0f}ms "
                                    f"(llm_ttft={ttft_ms:.0f}ms + llm_c1_gen={llm_clause1_gen_ms:.0f}ms = llm_c1={llm_clause1_ms:.0f}ms, "
                                    f"tts_first_chunk={tts_ms:.0f}ms) | probe={probe_ms:.0f}ms | c1_len={len(sub_text)} text={sub_text!r}",
                                    flush=True,
                                )
                                session.turn_latency_logs.append(
                                    {
                                        "mode": "streaming_kv",
                                        "silence_at_commit_ms": silence_frames * 80,
                                        "probe_ms": round(probe_ms, 1),
                                        "llm_ttft_ms": round(ttft_ms, 1),
                                        "llm_first_clause_ms": round(llm_clause1_ms, 1),
                                        "tts_first_clause_ms": round(tts_ms, 1),
                                        "total_ttfa_ms": round(total_ms, 1),
                                    }
                                )
                                if len(session.turn_latency_logs) > 64:
                                    session.turn_latency_logs = session.turn_latency_logs[-64:]
                            # Only launch background seq_id=2 initial plan AFTER 1st clause audio is enqueued!
                            if not acknowledgement:
                                _maybe_submit_initial_plan(sub_text)

                        if not first_clause_logged:
                            trace.emit("clause", chars=len(sub_text))
                        self._stream_clause_to_vocal_buffer(
                            session=session,
                            text=sub_text,
                            style=style,
                            pause_after_sec=pause_s,
                            cancel_fn=_is_sub_cancelled,
                            on_first_chunk=_on_first_chunk,
                            first_clause=not first_clause_logged,
                            trace=trace if not first_clause_logged else None,
                        )
                        if _is_sub_cancelled():
                            return
            except Exception as exc:
                print(f"[StreamingKV] speak_stream error: {exc}")
            finally:
                # Cancellation must also release generator-owned locks on this worker.
                raw_speak_stream.close()
                st_cur = self._get_kv_state(session)
                with session.state_lock:
                    if session.generation_epoch == epoch:
                        st_cur.speak_in_flight = False
                        st_cur.active_reaction_directive = ""
                        st_cur.last_user_activity_ts = time.monotonic()
                # Wait in background until TTS playback finishes or is interrupted so Thinker
                # ONLY commits actually-played AI speech (never unplayed spoiler clauses!).
                if self.split_brain_enabled and self.thinker is not None and sb_voiced_count >= 10:
                    def _commit_thinker() -> None:
                        u_txt = sb_turn_transcript
                        if self.active_input_mode != "text_only" and self._sb_asr is not None and len(sb_turn_pcm) >= 3200:
                            try:
                                u_txt = (self._sb_asr.transcribe_pcm_f32(sb_turn_pcm, 16000) or "").strip() or u_txt
                            except Exception:
                                pass
                        # Wait for playback completion or barge-in interruption (up to 18s, non-blocking)
                        wait_deadline = time.perf_counter() + 18.0
                        was_interrupted = False
                        while time.perf_counter() < wait_deadline:
                            if session.closed:
                                return
                            if session.generation_epoch != epoch:
                                was_interrupted = True
                                break
                            if not session.vocal_buffer.is_speaking:
                                break
                            time.sleep(0.08)
                        if was_interrupted:
                            played_txt = (getattr(session.vocal_buffer, "last_interrupted_text", "") or "").strip()
                            ai_committed = (
                                f"{played_txt}…（ここまで発話してユーザー割り込みにより中断）"
                                if played_txt
                                else "（発話前にユーザー割り込みにより中断）"
                            )
                        else:
                            played_txt = (getattr(session.vocal_buffer, "spoken_assistant_text", "") or "").strip()
                            ai_committed = played_txt or session.current_planned_assistant_text.strip()
                        if self.thinker is not None and not session.closed:
                            self.thinker.submit_committed(
                                user_transcript=u_txt or "（ユーザー発話）",
                                ai_response_text=ai_committed,
                                acoustic_hint=sb_turn_acoustic,
                            )

                    Thread(target=_commit_thinker, daemon=True).start()

        th = Thread(target=_gen_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def _launch_kv_tool_followup(
        self,
        session: NativeAudioSessionContext,
        tool_name: str,
        tool_result: Any,
        epoch: int,
    ) -> None:
        """Stream spoken report after an async tool completes, seamlessly queued behind any filler."""
        result_json = json.dumps(tool_result, ensure_ascii=False)
        st = self._get_kv_state(session)

        def _followup_worker() -> None:
            # Wait briefly if initial filler stream is still finishing so KV seq_id=0 stays clean
            prev_th = session.active_gen_thread
            if prev_th is not None and prev_th.is_alive() and prev_th is not threading.current_thread():
                prev_th.join(timeout=3.0)

            with session.state_lock:
                if session.closed or session.generation_epoch != epoch:
                    return
                if not session.vocal_buffer.is_speaking_turn:
                    session.vocal_buffer.start_new_assistant_turn()

            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
            )

            def _event_iter() -> Iterator[LLMStreamEvent]:
                for ev in self.kv_client.turn_tool_result_stream(
                    tool_name=tool_name,
                    result_json=result_json,
                    max_tokens=160,
                    temperature=self.config.llm_temperature,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        piece = str(ev.get("text", ""))
                        for parsed_ev in parser.feed(piece):
                            if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                yield parsed_ev
                    elif ev.get("event") == "done":
                        break
                for parsed_ev in parser.finalize():
                    if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                        yield parsed_ev

            try:
                for ev_out in self._coalesce_post_first_clauses(
                    _event_iter(),
                    max_batch_chars=max(24, int(self.clause_batch_chars)),
                    split_on_sentence_end=True,
                ):
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = ev_out.text.strip()
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                        session.current_planned_assistant_text += clause_text
                    wav = self.tts_backend.synthesize_clause(clause_text, session.speaker_profile, style=ev_out.style)
                    with session.state_lock:
                        if (
                            session.closed
                            or session.generation_epoch != epoch
                            or st.turn_active
                            or st.overlap_active
                            or st.speak_in_flight
                        ):
                            return
                        if wav is not None and wav.numel() > 0:
                            session.vocal_buffer.enqueue_clause_waveform(
                                wav,
                                text=clause_text,
                                pause_after_sec=ev_out.style.pause_after_sec,
                            )
            except Exception as exc:
                print(f"[StreamingKV] tool_followup error: {exc}")

        th = Thread(target=_followup_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def _trigger_yield_and_handoff(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        reason: str = "YIELD",
        emit_pending_event: bool = True,
    ) -> Tuple[Optional[torch.Tensor], str]:
        """
        Cleanly stop AI speech (5ms fade-out + discard remaining buffer) and hand off all
        accumulated user overlap audio seamlessly into the main listening turn (seq_id=0).
        Must be called while holding `session.state_lock`.
        """
        handoff_frames = list(st.overlap_pcm_history) if st.overlap_pcm_history else list(st.overlap_chunk_frames)
        if len(handoff_frames) > 50:
            handoff_frames = handoff_frames[-50:]
        handoff_voiced = int(st.overlap_voiced_frames)
        handoff_start = st.overlap_start_frame or session.frame_index
        handoff_sil = int(st.overlap_silence_frames)
        handoff_asr = st.overlap_last_asr_text

        st.overlap_active = False
        st.overlap_chunk_frames.clear()
        st.overlap_pcm_history.clear()
        st.overlap_voiced_frames = 0
        st.overlap_hold_frames = 0
        st.overlap_silence_frames = 0
        st.overlap_consec_steer = 0
        st.overlap_consec_yield = 0
        st.overlap_last_action = ""
        st.overlap_final_probed = False
        st.overlap_last_asr_text = ""
        st.overlap_onset_spoken_text = ""
        st.overlap_onset_ts = 0.0
        st.speak_in_flight = False

        session.generation_epoch += 1
        fade_frame, yielded_spoken = session.vocal_buffer.interrupt_barge_in()
        if emit_pending_event:
            session.pending_events.put(
                {
                    "type": "barge_in",
                    "action": reason,
                    "fade_frame": fade_frame,
                }
            )

        # Seamlessly carry over user's interrupting speech into the main turn so nothing is lost
        if handoff_frames and handoff_voiced >= 2:
            st.trace = TurnTiming()
            st.turn_active = True
            st.stop_requested = reason == "explicit_stop"
            st.stop_resumed = False
            st.turn_start_frame = handoff_start
            st.turn_voiced_frames = handoff_voiced
            st.turn_silence_frames = handoff_sil
            st.turn_eos_flushed = False
            st.turn_consec_speak_hits = 0
            st.turn_last_p_i = 0.0
            st.turn_chunk_frames = handoff_frames
            st.last_asr_text = handoff_asr
            st.last_user_activity_ts = time.monotonic()

        st.overlap_sync_in_flight = True
        print(
            f"[StreamingKV] 🛑 YIELD ({reason}) spoken={yielded_spoken!r} "
            f"handoff_frames={len(handoff_frames)} voiced={handoff_voiced} asr={handoff_asr!r}",
            flush=True,
        )

        # Synchronize seq_id=0 and release seq_id=1 sequentially BEFORE main turn_push_probe runs
        def _sync_yield(spoken_txt: str = yielded_spoken) -> None:
            try:
                try:
                    self.kv_client.overlap_end()
                except Exception:
                    pass
                try:
                    self.kv_client.turn_sync_interrupt(action="YIELD", spoken_text=spoken_txt)
                except Exception:
                    pass
            finally:
                with session.state_lock:
                    st.overlap_sync_in_flight = False

        Thread(target=_sync_yield, daemon=True).start()
        return fade_frame, yielded_spoken

    def _sample_overlap_stop(self, session, st: _StreamingKVState, epoch: int) -> None:
        """Called under state_lock. Partial ASR can only attenuate playback."""
        asr = self._sb_asr
        probe = st.stop_probe
        voiced = st.overlap_voiced_frames
        if (self.active_input_mode != "audio_stream" or asr is None or not st.overlap_active
                or st.overlap_final_probed or probe.in_flight or not st.overlap_pcm_history
                or voiced <= probe.sampled_voiced or voiced > 24):
            return
        if voiced - probe.sampled_voiced < 4 and not st.overlap_silence_frames:
            return
        frames = list(st.overlap_pcm_history)
        probe.sampled_voiced = voiced
        probe.in_flight = True

        def sample():
            try:
                audio = _resample_24k_to_16k_antialias(torch.cat(frames, dim=0))
                text = asr.transcribe_pcm_f32(audio.contiguous().cpu().numpy().astype("float32").tobytes(), 16000)
                with session.state_lock:
                    if (session.closed or session.generation_epoch != epoch or not st.overlap_active
                            or probe is not st.stop_probe or st.overlap_final_probed):
                        return
                    was_pending = probe.pending
                    probe.observe(text)
                    self._observe_speech(session, st, epoch, text, overlap=True)
                    if probe.pending:
                        session.vocal_buffer.set_provisional_duck(True, duck_gain=0.20)
                    elif was_pending:
                        session.vocal_buffer.set_provisional_duck(
                            st.overlap_last_action != "CONTINUE", duck_gain=self.overlap_duck_gain)
                    st.trace.emit("stop_partial", voiced=voiced, pending=probe.pending,
                                  stable_chars=len(probe.transcript.stable))
            except Exception as exc:
                print(f"[StreamingKV] partial ASR error: {exc}", flush=True)
            finally:
                with session.state_lock:
                    probe.in_flight = False

        Thread(target=sample, name="overlap-asr", daemon=True).start()

    def _launch_kv_overlap_probe(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        chunk_24k: Optional[torch.Tensor],
        epoch: int,
        is_first: bool,
        user_finished: bool = False,
    ) -> None:
        if chunk_24k is not None and chunk_24k.numel() > 0:
            gain = self._compute_mic_gain(session, chunk_24k)
            pcm_bytes = _pcm_24k_to_16k_f32_bytes(chunk_24k, gain=gain)
        else:
            pcm_bytes = b""
        spoken_so_far, remaining = session.vocal_buffer.get_current_and_remaining_text()
        if not remaining:
            planned = session.current_planned_assistant_text
            remaining = planned[len(spoken_so_far):] if planned.startswith(spoken_so_far) else planned
        if not remaining.strip():
            remaining = "（現在の文節をそのまま話し続けている）"

        # Preserve the overlap until the final transcript is available: a stop
        # needs the original audio for YIELD, even when the model proposed STEER.
        overlap_start = st.overlap_start_frame
        voiced_at_probe = st.overlap_voiced_frames
        final_audio = list(st.overlap_pcm_history) if user_finished else []

        def _ov_worker() -> None:
            try:
                if is_first:
                    self.kv_client.overlap_begin(ai_spoken=spoken_so_far, ai_remaining=remaining)
                res = self.kv_client.overlap_push_probe(
                    pcm_f32_bytes=pcm_bytes,
                    user_finished=user_finished,
                )
                # A short final chunk can end before the next KV audio row.
                has_decision = bool(res.get("probed"))
                if not has_decision and not (
                    user_finished and final_audio and self.active_input_mode == "audio_stream"
                    and res.get("n_rows") == 0 and not res.get("kv_full")
                ):
                    return
                action = str(res.get("action", "CONTINUE"))
                p_c = float(res.get("p_c", 0.0))
                p_y = float(res.get("p_y", 0.0))
                p_int = float(res.get("p_int", 0.0))
                asr_text = str(res.get("asr_text", "") or "").strip()

                # The audio classifier can label even a clear stop as CONTINUE.
                # Check every completed streaming overlap, never interim audio.
                if (final_audio and not asr_text and self._sb_asr is not None
                        and (self.active_input_mode == "audio_stream"
                             or (action == "STEER" and self.active_input_mode != "text_only"))):
                    try:
                        wav = _resample_24k_to_16k_antialias(torch.cat(final_audio, dim=0))
                        audio = wav.contiguous().cpu().numpy().astype("float32").tobytes()
                        asr_text = (self._sb_asr.transcribe_pcm_f32(audio, 16000) or "").strip()
                    except Exception as exc:
                        print(f"[StreamingKV] overlap ASR error: {exc}", flush=True)

                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.overlap_active:
                        return
                    # user_finished プローブの完了前にユーザーが話し再開していた場合は古い最終判定を破棄
                    if st.overlap_start_frame != overlap_start:
                        return
                    if user_finished and (st.overlap_silence_frames == 0 or st.overlap_voiced_frames != voiced_at_probe):
                        st.overlap_final_probed = False
                        return
                    if not has_decision and not is_explicit_stop(asr_text) and not reaction_kind(asr_text):
                        if st.stop_probe.pending:
                            st.stop_probe.pending = False
                            session.vocal_buffer.set_provisional_duck(False)
                            st.overlap_final_probed = st.overlap_silence_frames >= 6
                        return
                    if asr_text:
                        self._observe_speech(session, st, epoch, asr_text, overlap=True)
                        st.overlap_last_asr_text = asr_text
                    cur_asr = st.overlap_last_asr_text

                    yield_reason = "YIELD"
                    if user_finished and (self.active_input_mode == "audio_stream" or is_explicit_stop(asr_text)):
                        st.stop_probe.pending = False
                        if is_explicit_stop(asr_text):
                            action = "YIELD"
                            yield_reason = "explicit_stop"
                        elif cur_asr and action == "STEER":
                            session.pending_events.put(
                                {"type": "user_overlap_transcript", "text": cur_asr, "final": True}
                            )

                    if user_finished and asr_text and not is_explicit_stop(asr_text):
                        st.conversation.feedback(asr_text, st.last_frame_idx)
                        kind = reaction_kind(asr_text)
                        if kind and (action != "YIELD" or kind == "aside"):
                            action = "STEER"
                    st.overlap_last_action = action
                    fin_tag = " [FINAL]" if user_finished else ""
                    asr_log = f" asr={cur_asr!r}" if cur_asr else ""
                    vap_p_now_log, _, vap_ready_log = (
                        self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
                    )
                    vap_str = f" vap={vap_p_now_log:.2f}" if vap_ready_log else ""
                    print(
                        f"[StreamingKV] OVL{fin_tag} action={action} p_c={p_c:.2f} p_y={p_y:.2f} p_int={p_int:.2f} "
                        f"voiced={st.overlap_voiced_frames} sil={st.overlap_silence_frames}{vap_str} "
                        f"({res.get('step_ms', 0.0):.0f}ms){asr_log}",
                        flush=True,
                    )

                    session.overlap_events.append(
                        {"action": action, "p_int": p_int, "step_ms": res.get("step_ms", 0.0), "asr": cur_asr}
                    )
                    if len(session.overlap_events) > 64:
                        session.overlap_events = session.overlap_events[-64:]

                    if action == "CONTINUE":
                        # Only restore full volume if user already finished or this is a brief backchannel (<480ms);
                        # while user keeps speaking continuously over AI, stay softly ducked to avoid loud crosstalk.
                        if user_finished or st.overlap_voiced_frames < 6:
                            session.vocal_buffer.set_provisional_duck(False)
                            session.vocal_buffer.set_hold(False)
                        else:
                            session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                        st.overlap_hold_frames = 0
                        st.overlap_consec_steer = 0
                        st.overlap_consec_yield = 0
                        if cur_asr:
                            if not st.last_ai_turn_user_bcs or st.last_ai_turn_user_bcs[-1] != cur_asr:
                                st.last_ai_turn_user_bcs.append(cur_asr)
                                if len(st.last_ai_turn_user_bcs) > 4:
                                    st.last_ai_turn_user_bcs = st.last_ai_turn_user_bcs[-4:]
                            session.pending_events.put({"type": "user_backchannel", "text": cur_asr})
                        if user_finished:
                            # 聞き終えた上で LLM が CONTINUE と判定: 通常ターンへ handoff せず AI 発話をそのまま継続
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            st.overlap_pcm_history.clear()
                            st.overlap_voiced_frames = 0
                            st.overlap_hold_frames = 0
                            st.overlap_silence_frames = 0
                            st.overlap_last_asr_text = ""
                            st.overlap_final_probed = False
                            Thread(target=self.kv_client.overlap_end, daemon=True).start()
                    elif action == "HOLD":
                        # 短い言いかけ・反応中はソフトダッキングのみで現在の文節を途切れさせず、
                        # 長く発話が重なった場合 (>= 16 frames = 1.28s) のみ非破壊 HOLD で一時停止する
                        session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                        if st.overlap_voiced_frames >= 16:
                            session.vocal_buffer.set_hold(True)
                    elif action == "YIELD":
                        st.overlap_consec_yield += 1
                        if self.turn_policy.should_immediate_yield(
                            llm_action=action,
                            user_finished=user_finished,
                            p_y=p_y,
                            consec_yield=st.overlap_consec_yield,
                        ):
                            self._trigger_yield_and_handoff(session, st, reason=yield_reason)
                        else:
                            session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                            if p_y >= 0.65 or st.overlap_voiced_frames >= 6:
                                session.vocal_buffer.set_hold(True)
                    elif action == "STEER":
                        st.overlap_consec_steer += 1
                        # 言いかけ断片での誤 STEER を防ぐため、ユーザーが言い終えた (user_finished) 時点で確定する
                        if user_finished:
                            reaction_text = cur_asr
                            onset_snap = st.overlap_onset_spoken_text
                            st.overlap_onset_spoken_text = ""
                            st.overlap_onset_ts = 0.0
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            st.overlap_pcm_history.clear()
                            st.overlap_voiced_frames = 0
                            st.overlap_hold_frames = 0
                            st.overlap_silence_frames = 0
                            st.overlap_last_asr_text = ""
                            st.overlap_last_action = ""
                            st.overlap_final_probed = False
                            # 現在再生中の文節の残り（1.28秒以内）は自然に言い切りつつ後続未再生キューを破棄し、
                            # 無音ギャップと単語途中ブツ切りなしで Planner リプラン合流へシームレスに繋ぐ
                            session.generation_epoch += 1
                            steer_epoch = session.generation_epoch
                            st.speak_in_flight = True
                            _, rem_in_cur_clause = session.vocal_buffer.get_current_and_remaining_text()
                            del rem_in_cur_clause
                            drop_cur = bool(
                                session.vocal_buffer.is_held
                                or session.vocal_buffer.buffered_turn_seconds > 4.5
                            )
                            if reaction_text and hasattr(self.kv_client, "turn_reaction_bridge"):
                                Thread(target=self.kv_client.overlap_end, daemon=True).start()
                                self._launch_kv_planner_reaction_merge(
                                    session=session,
                                    epoch=steer_epoch,
                                    user_reaction=reaction_text,
                                    drop_current_clause=drop_cur,
                                    onset_spoken=onset_snap,
                                )
                            else:
                                self._launch_kv_steer_stream(session, steer_epoch, drop_current_clause=drop_cur)
                        else:
                            # 反応を聞き終える間はソフトダッキングで現在の文節を滑らかに言い切らせ、単語途中切れを防ぐ
                            session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                            if st.overlap_voiced_frames >= 28:
                                session.vocal_buffer.set_hold(True)

                    if st.overlap_active and st.stop_probe.pending:
                        session.vocal_buffer.set_provisional_duck(True, duck_gain=0.20)
            except Exception as exc:
                print(f"[StreamingKV] overlap probe error: {exc}")
            finally:
                with session.state_lock:
                    st.overlap_probe_in_flight = False

        th = Thread(target=_ov_worker, daemon=True)
        session.overlap_thread = th
        th.start()

    def _launch_kv_planner_reaction_merge(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        user_reaction: str,
        drop_current_clause: bool = False,
        onset_spoken: str = "",
    ) -> None:
        """
        2-phase parallel reaction merge (Planner + Whiteboard [plan] + Talker):
          1. Discard unplayed vocal queue (keeping current playing clause) and launch Planner
             `submit_replan` asynchronously in parallel.
          2. Phase 1 (Talker seq_id=0): Roll back unplayed KV via `seq_rm` and emit an immediate
             1-clause acknowledgement/bridge ("案1ですね！" / "でしょ！しかもね、") to TTS.
          3. While the bridge plays (~0.8-1.5s), Planner (seq_id=2) finishes rewriting `[plan]`.
          4. Phase 2 (Talker seq_id=0): Inject the rewritten `[plan]` directive and seamlessly
             stream the continuation from after `bridge_text` with lookahead throttling.
        """

        def _merge_worker() -> None:
            t_start = time.perf_counter()
            st_cur = self._get_kv_state(session)
            user_tension_now = st_cur.last_user_tension or "mid"
            default_style = SpeechStyleDirective.from_name("natural", user_tension=user_tension_now)

            def _is_cancelled() -> bool:
                with session.state_lock:
                    return session.closed or session.generation_epoch != epoch

            # 1. Inspect exact speaker-playback state BEFORE cutting unplayed queue.
            #    When keeping the currently playing clause (`drop_current_clause=False`),
            #    `committed_spoken` includes the finishing current clause and `discarded_remaining`
            #    contains STRICTLY the subsequent unplayed clauses (zero overlap!).
            session.vocal_buffer.set_provisional_duck(False)
            pb_status = session.vocal_buffer.get_playback_status()
            planned_before = session.current_planned_assistant_text
            if drop_current_clause or session.vocal_buffer.is_held:
                _, committed_spoken = session.vocal_buffer.interrupt_barge_in()
                discarded_remaining = str(pb_status.get("unplayed_text") or "")
            else:
                session.vocal_buffer.set_hold(False)
                _, rem_after_cur = session.vocal_buffer.get_current_and_remaining_text()
                committed_spoken, rem_cur_frames = session.vocal_buffer.truncate_after_current_clause()
                # Safety cap: if the current clause still has > 18 frames (~1.44s) left, fade out now
                # so the user does not wait > 1.5s before hearing their steering acknowledged.
                if rem_cur_frames > 18:
                    _, committed_spoken = session.vocal_buffer.interrupt_barge_in()
                    discarded_remaining = str(pb_status.get("unplayed_text") or "")
                else:
                    discarded_remaining = rem_after_cur
            if planned_before.startswith(committed_spoken):
                tail_beyond = planned_before[len(committed_spoken) :]
                if len(tail_beyond) > len(discarded_remaining):
                    discarded_remaining = tail_beyond

            print(
                f"[StreamingKV] ⚡ REACTION MERGE user={user_reaction!r} "
                f"played={committed_spoken!r} played_clauses={len(pb_status.get('played_clauses') or [])} "
                f"unplayed={discarded_remaining[:60]!r}",
                flush=True,
            )
            session.pending_events.put({"type": "user_reaction", "text": user_reaction})

            replan_done_ev: Optional[threading.Event] = None
            replan_holder: Optional[List[Optional[ThoughtBoard]]] = None
            bridge_text = ""
            bridge_style = default_style
            full_merged_parts: List[str] = []
            try:
                if _is_cancelled():
                    return

                # 2. Immediately record a deterministic whiteboard directive BEFORE Phase 1/2 so
                #    even if seq_id=2 replan takes >1.2s (or a follow-up YIELD interrupts mid-merge),
                #    the Talker ALWAYS knows what was already spoken, what the user reacted to,
                #    and that remaining/unspoken options MUST be skipped.
                st_merge = self._get_kv_state(session)
                feedback_plan = reaction_plan(user_reaction, committed_spoken, discarded_remaining)
                onset_clean = (onset_spoken or "").strip()
                has_onset_drift = bool(
                    onset_clean
                    and committed_spoken
                    and committed_spoken.startswith(onset_clean)
                    and (len(committed_spoken) - len(onset_clean)) >= 5
                )
                if has_onset_drift:
                    onset_tail = onset_clean[-80:]
                    drift_tail = committed_spoken[len(onset_clean) :].strip()[:60]
                    immediate_directive = (
                        f"方針: ユーザーが反応「{user_reaction}」を言い始めた時点の直前発話は「{onset_tail}」まで"
                        f"（※「それ」「いいね」等の指示対象はこちら）。"
                        f"もし「{onset_tail}」にまだ出ていない案や具体名への先走り反応なら、話したふりをせず「まだお話ししていませんよ」等と軽くツッコミを入れてから改めて案内すること。"
                        f"すでに話した対象への反応なら、反応中に続けて流れた「{drift_tail}」や未発話の残り案には移らず、「{onset_tail}」を最優先で深掘り・応答すること。"
                    )
                else:
                    spoken_tail = committed_spoken[-80:] if committed_spoken else "（未発話）"
                    skip_note = (
                        "未発話の残り案や第二案・第三案には進まずスキップすること。"
                        if discarded_remaining
                        else "別の案や次の話題には移らず、ユーザーが興味を示した対象だけに応えること。"
                    )
                    immediate_directive = (
                        f"方針: 実際に声に出したのは「{spoken_tail}」まで。"
                        f"ユーザー反応「{user_reaction}」がまだ声に出していない案や具体名への先走り反応なら、"
                        "話したふりを絶対にせず「まだお話ししていませんよ」等と軽くツッコミを入れてから改めて案内すること。"
                        f"すでに声に出した内容への反応なら、その対象に絞って深掘り・応答し、{skip_note}"
                    )
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch:
                        return
                    if feedback_plan:
                        immediate_directive = feedback_plan
                    session.current_planned_assistant_text = committed_spoken
                    st_merge.active_reaction_directive = immediate_directive

                # Phase 1: Optional 1-clause reaction bridge on Talker (seq_id=0) + seq_rm rollback.
                # Controlled independently by `enable_reaction_bridge` (NOT `enable_listening_backchannel`);
                # when skipped, Phase 2 (`turn_plan_continue_stream`) performs the seq_rm rollback directly.
                if self.enable_reaction_bridge and not feedback_plan:
                    bres = self.kv_client.turn_reaction_bridge(
                        spoken_text=committed_spoken,
                        user_reaction=user_reaction,
                        unplayed_text=discarded_remaining,
                        onset_spoken_text=onset_clean,
                        max_tokens=36,
                        temperature=self.config.llm_temperature,
                    )
                else:
                    bres = {"ok": False, "text": "", "style": "natural", "ms": 0.0}
                if _is_cancelled():
                    return
                if bres.get("ok") and str(bres.get("text", "")).strip():
                    bridge_text = self._strip_stage_directions(str(bres["text"]).strip())
                    bridge_style = SpeechStyleDirective.from_name(
                        str(bres.get("style", "natural") or "natural"),
                        user_tension=user_tension_now,
                    )

                # 3. Launch Planner replan conditioned on `bridge_text` so Phase 2 NEVER contradicts
                #    Phase 1, running on GPU while TTS synthesizes & plays the current clause + bridge!
                if not feedback_plan and self.split_brain_enabled and self.thinker is not None:
                    _, replan_done_ev, replan_holder = self.thinker.submit_replan(
                        user_reaction=user_reaction,
                        ai_spoken=committed_spoken,
                        ai_remaining=discarded_remaining,
                        ai_bridge_text=bridge_text,
                        max_tokens=72,
                    )

                if bridge_text:
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                        session.current_planned_assistant_text = (
                            f"{committed_spoken}{bridge_text}" if committed_spoken else bridge_text
                        )
                    full_merged_parts.append(bridge_text)
                    b_tts_ms, _ = self._stream_clause_to_vocal_buffer(
                        session=session,
                        text=bridge_text,
                        style=bridge_style,
                        pause_after_sec=0.08,
                        cancel_fn=_is_cancelled,
                    )
                    print(
                        f"[StreamingKV] 🤝 REACTION BRIDGE ({bres.get('ms', 0):.0f}ms, tts={b_tts_ms:.0f}ms) -> 「{bridge_text}」",
                        flush=True,
                    )
                    if _is_cancelled():
                        return

                # 4. Wait briefly for Planner replan while bridge audio is playing (non-blocking feel),
                #    falling back cleanly to the immediate whiteboard directive if seq_id=2 is still busy.
                plan_directive = immediate_directive
                if replan_done_ev is not None:
                    wait_deadline = time.perf_counter() + 1.2
                    while time.perf_counter() < wait_deadline and not replan_done_ev.is_set():
                        if _is_cancelled():
                            return
                        # Stop waiting early if vocal buffer is about to run dry (< 0.25s)
                        if session.vocal_buffer.buffered_turn_seconds < 0.25:
                            break
                        replan_done_ev.wait(timeout=0.04)
                    board_out = replan_holder[0] if (replan_holder and replan_holder[0] is not None) else None
                    if board_out is None and self.thinker is not None:
                        _, snap_b = self.thinker.get_active_plan_snapshot()
                        if snap_b is not None and snap_b.board_mode == "replan":
                            board_out = snap_b
                    if board_out is not None:
                        plan_directive = board_out.to_plan_directive()
                        with session.state_lock:
                            st_merge.active_reaction_directive = plan_directive
                        print(
                            f"[StreamingKV] 📋 PLAN MERGE READY ({(time.perf_counter()-t_start)*1000:.0f}ms) -> {plan_directive}",
                            flush=True,
                        )
                    else:
                        print(
                            f"[StreamingKV] 📋 IMMEDIATE WHITEBOARD DIRECTIVE -> {plan_directive}",
                            flush=True,
                        )

                if _is_cancelled():
                    return

                # 5. Phase 2: Seamlessly continue from `bridge_text` under the rewritten `[plan]`
                parser = ClauseStreamParser(
                    default_style=bridge_style,
                    first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                    second_clause_min_comma_len=self.second_clause_min_comma_len,
                    comma_pause_after_sec=self.config.comma_pause_after_sec,
                )
                throttle_fn = self._make_lookahead_throttle_fn(session, epoch)
                raw_cont = self.kv_client.turn_plan_continue_stream(
                    user_reaction=user_reaction,
                    bridge_text=bridge_text,
                    plan_directive=plan_directive,
                    unplayed_text=discarded_remaining,
                    spoken_text=committed_spoken,
                    max_tokens=int(self.config.max_new_tokens),
                    temperature=self.config.llm_temperature,
                    throttle_fn=throttle_fn,
                )

                def _event_iter() -> Iterator[LLMStreamEvent]:
                    for ev in raw_cont:
                        if _is_cancelled():
                            return
                        if ev.get("event") == "token":
                            piece = str(ev.get("text", ""))
                            for parsed_ev in parser.feed(piece):
                                if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                    yield parsed_ev
                        elif ev.get("event") == "done":
                            break
                    for parsed_ev in parser.finalize():
                        if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                            yield parsed_ev

                for ev_out in self._coalesce_post_first_clauses(
                    _event_iter(),
                    max_batch_chars=max(24, int(self.clause_batch_chars)),
                    split_on_sentence_end=True,
                ):
                    if _is_cancelled():
                        return
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = self._strip_stage_directions(ev_out.text.strip())
                    if not clause_text:
                        continue
                    sub_clauses = self._split_long_clause_for_tts(clause_text, max_chars=self.tts_max_clause_chars)
                    for sub_idx, sub_text in enumerate(sub_clauses):
                        if _is_cancelled():
                            return
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.current_planned_assistant_text += sub_text
                        full_merged_parts.append(sub_text)
                        is_last_sub = sub_idx == len(sub_clauses) - 1
                        pause_s = ev_out.style.pause_after_sec if is_last_sub else 0.14
                        self._stream_clause_to_vocal_buffer(
                            session=session,
                            text=sub_text,
                            style=ev_out.style,
                            pause_after_sec=pause_s,
                            cancel_fn=_is_cancelled,
                        )
                        if _is_cancelled():
                            return
            except Exception as exc:
                print(f"[StreamingKV] planner_reaction_merge error: {exc}", flush=True)
            finally:
                with session.state_lock:
                    if session.generation_epoch == epoch:
                        st_cur.speak_in_flight = False
                        st_cur.active_reaction_directive = ""
                        st_cur.last_user_activity_ts = time.monotonic()
                if self.split_brain_enabled and self.thinker is not None and not session.closed:
                    def _commit_reaction() -> None:
                        wait_deadline = time.perf_counter() + 18.0
                        was_interrupted = False
                        while time.perf_counter() < wait_deadline:
                            if session.closed:
                                return
                            if session.generation_epoch != epoch:
                                was_interrupted = True
                                break
                            if not session.vocal_buffer.is_speaking:
                                break
                            time.sleep(0.08)
                        ai_final = (
                            (getattr(session.vocal_buffer, "last_interrupted_text", "") or "").strip()
                            if was_interrupted
                            else "".join(full_merged_parts).strip()
                        )
                        if self.thinker is not None and not session.closed and ai_final:
                            self.thinker.submit_committed(
                                user_transcript=user_reaction,
                                ai_response_text=ai_final,
                                acoustic_hint="AI発話中のユーザー反応",
                            )

                    Thread(target=_commit_reaction, daemon=True).start()

        th = Thread(target=_merge_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def _launch_kv_steer_stream(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        drop_current_clause: bool = False,
    ) -> None:
        def _steer_worker() -> None:
            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
                comma_pause_after_sec=self.config.comma_pause_after_sec,
            )
            truncated = False
            committed_before_steer = ""
            steered_parts: List[str] = []

            def _apply_steer_cut() -> str:
                session.vocal_buffer.set_provisional_duck(False)
                if drop_current_clause or session.vocal_buffer.is_held:
                    _, spoken = session.vocal_buffer.interrupt_barge_in()
                    return spoken
                session.vocal_buffer.set_hold(False)
                committed, _ = session.vocal_buffer.truncate_after_current_clause()
                return committed

            def _is_steer_cancelled() -> bool:
                with session.state_lock:
                    return session.closed or session.generation_epoch != epoch

            def _emit_steer_clause(pe: LLMStreamEvent) -> bool:
                nonlocal truncated, committed_before_steer
                sub_clauses = self._split_long_clause_for_tts(
                    pe.text.strip(), max_chars=self.tts_max_clause_chars
                )
                for sub_idx, clause_txt in enumerate(sub_clauses):
                    if _is_steer_cancelled():
                        return False
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return False
                        if not truncated:
                            committed_before_steer = _apply_steer_cut()
                            session.current_planned_assistant_text = committed_before_steer + clause_txt
                            truncated = True
                        else:
                            session.current_planned_assistant_text += clause_txt
                    steered_parts.append(clause_txt)
                    pause_s = pe.style.pause_after_sec if sub_idx == len(sub_clauses) - 1 else 0.14
                    self._stream_clause_to_vocal_buffer(
                        session=session,
                        text=clause_txt,
                        style=pe.style,
                        pause_after_sec=pause_s,
                        cancel_fn=_is_steer_cancelled,
                    )
                    if _is_steer_cancelled():
                        return False
                return True

            try:
                for ev in self.kv_client.overlap_steer_stream(
                    max_tokens=int(self.config.max_new_tokens),
                    temperature=self.config.llm_temperature,
                ):
                    if _is_steer_cancelled():
                        return
                    if ev.get("event") == "token":
                        for pe in parser.feed(str(ev.get("text", ""))):
                            if pe.kind == "clause" and pe.text.strip():
                                if not _emit_steer_clause(pe):
                                    return
                    elif ev.get("event") == "done":
                        break
                for pe in parser.finalize():
                    if pe.kind == "clause" and pe.text.strip():
                        if not _emit_steer_clause(pe):
                            return
                steered_full = "".join(steered_parts).strip()
                if steered_full:
                    print(
                        f"[StreamingKV] 🎯 STEER committed={committed_before_steer!r} -> steered={steered_full!r}",
                        flush=True,
                    )
                    try:
                        self.kv_client.turn_sync_interrupt(
                            action="STEER",
                            spoken_text=committed_before_steer,
                            steered_text=steered_full,
                        )
                    except Exception:
                        pass
            except Exception as exc:
                print(f"[StreamingKV] steer_stream error: {exc}")
            finally:
                st_cur = self._get_kv_state(session)
                with session.state_lock:
                    if session.generation_epoch == epoch:
                        st_cur.speak_in_flight = False
                        st_cur.active_reaction_directive = ""
                        st_cur.last_user_activity_ts = time.monotonic()

        th = Thread(target=_steer_worker, daemon=True)
        session.active_gen_thread = th
        th.start()

    def step_waveform(
        self,
        session: NativeAudioSessionContext,
        user_pcm_frame: torch.Tensor,
        block_on_generation: bool = False,
        on_tool_complete: Optional[Any] = None,
        **kwargs: Any,
    ) -> NativeFrameStepResult:
        """80ms non-blocking full-duplex step driven by Streaming KV logits (no silence EoT timer)."""
        if self.is_mock:
            return self._step_mock_frame(session, user_pcm_frame)

        f1d = user_pcm_frame.detach().to(dtype=torch.float32, device="cpu").view(-1)
        # Feed current 80ms frame to MaAI VAP at the start of the step so turn/overlap
        # decisions observe the freshest acoustic state instead of lagging by 1 frame.
        if self.vap_detector is not None:
            self.vap_detector.push_frame_24k(f1d.detach().cpu().numpy())
        st = self._get_kv_state(session)
        session.frame_index += 1
        frame_idx = session.frame_index

        ai_speaking = session.vocal_buffer.is_speaking_turn
        is_voiced, _rms = session.vad.step(f1d, ai_speaking=ai_speaking)

        # Drain pending UI metadata events
        barge_in_triggered = False
        bc_triggered = False
        bc_text = None
        user_bc_text: Optional[str] = None
        recognized_user_text: Optional[str] = None
        user_asr_partial: Optional[str] = None
        dispatched_tool_call: Optional[str] = None
        thought_board_payload: Optional[Dict[str, Any]] = None
        fade_frame_override: Optional[torch.Tensor] = None
        while True:
            try:
                ev = session.pending_events.get_nowait()
                etype = ev.get("type")
                if etype == "barge_in":
                    barge_in_triggered = True
                    if ev.get("fade_frame") is not None:
                        fade_frame_override = ev["fade_frame"]
                elif etype == "backchannel":
                    bc_triggered = True
                    bc_text = ev.get("text")
                elif etype == "user_backchannel":
                    user_bc_text = str(ev.get("text") or "") or None
                elif etype == "user_reaction":
                    user_bc_text = f"⚡ {str(ev.get('text') or '').strip()}" or None
                elif etype == "asr_partial":
                    user_asr_partial = str(ev.get("text") or "") or None
                elif etype == "asr_final":
                    recognized_user_text = str(ev.get("text") or "") or None
                elif etype == "tool_call":
                    tname = str(ev.get("name") or "")
                    targs = ev.get("arguments")
                    dispatched_tool_call = f"{tname}({json.dumps(targs, ensure_ascii=False)})" if targs else tname
                elif etype == "thought_board":
                    if isinstance(ev.get("board"), dict):
                        thought_board_payload = ev["board"]
            except Empty:
                break

        with session.state_lock:
            epoch = session.generation_epoch
            st.last_frame_idx = frame_idx
            if st.trace.id and is_voiced:
                st.voiced_ns = time.perf_counter_ns()

            if ai_speaking or st.speak_in_flight:
                # --- AI IS SPEAKING (including inter-clause generation gaps): Overlap Control on seq_id=1 ---
                if st.turn_active:
                    # Preserve any user speech buffered while LLM+TTS was generating
                    # so a subsequent YIELD hands it off to seq_id=0 without dropping words!
                    if st.turn_chunk_frames:
                        st.overlap_pcm_history.extend(st.turn_chunk_frames)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]
                    st.turn_active = False
                    st.turn_chunk_frames.clear()
                    Thread(target=self.kv_client.turn_cancel, daemon=True).start()

                if session.vocal_buffer.is_held:
                    st.overlap_hold_frames += 1
                else:
                    st.overlap_hold_frames = 0

                if is_voiced:
                    st.overlap_silence_frames = 0
                    st.overlap_final_probed = False
                    st.overlap_voiced_frames += 1
                    st.overlap_chunk_frames.append(f1d)
                    if st.overlap_active:
                        st.overlap_pcm_history.append(f1d)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]

                    # ユーザーが連続して話し続け、LLM も CONTINUE 以外を返している場合のみ安全 YIELD
                    if st.overlap_active and self.turn_policy.should_sustained_speech_yield(
                        st.overlap_voiced_frames, st.overlap_last_action
                    ):
                        fade_frame_override, _ = self._trigger_yield_and_handoff(
                            session, st, reason="sustained_user_speech", emit_pending_event=False
                        )
                        barge_in_triggered = True
                    elif not st.overlap_active and len(st.overlap_chunk_frames) >= self.overlap_start_voiced_frames:
                        st.overlap_active = True
                        st.stop_probe = StopProbe()
                        st.overlap_start_frame = frame_idx - len(st.overlap_chunk_frames)
                        now_mono = time.monotonic()
                        if (not st.overlap_onset_spoken_text) or (now_mono - st.overlap_onset_ts) > 3.5:
                            st.overlap_onset_spoken_text = (
                                getattr(session.vocal_buffer, "spoken_assistant_text", "") or ""
                            ).strip()
                            st.overlap_onset_ts = now_mono
                        st.overlap_last_asr_text = ""
                        st.overlap_last_action = ""
                        st.overlap_final_probed = False
                        preroll = list(session.vad.preroll) if hasattr(session.vad, "preroll") and session.vad.preroll else []
                        if st.overlap_pcm_history:
                            st.overlap_pcm_history.extend(st.overlap_chunk_frames)
                            if len(st.overlap_pcm_history) > 50:
                                st.overlap_pcm_history = st.overlap_pcm_history[-50:]
                        else:
                            st.overlap_pcm_history = preroll + list(st.overlap_chunk_frames)
                        session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                        chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                        st.overlap_chunk_frames.clear()
                        st.overlap_probe_in_flight = True
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=True, user_finished=False)
                    elif st.overlap_active and not st.overlap_probe_in_flight and len(st.overlap_chunk_frames) >= self.chunk_frames:
                        chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                        st.overlap_chunk_frames.clear()
                        st.overlap_probe_in_flight = True
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=False, user_finished=False)
                else:
                    if st.overlap_active:
                        st.overlap_silence_frames += 1
                        st.overlap_chunk_frames.append(f1d)
                        st.overlap_pcm_history.append(f1d)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]
                        # MaAI (音響 VAP) による発話終了判定で、ユーザーが話し終えたタイミングで
                        # 聞き終えた全文を LLM に渡し CONTINUE / YIELD / STEER を最終判定させる
                        eff_ov_eagerness = self._session_eagerness(session, st)
                        ov_vap_p_now, _, ov_vap_ready = (
                            self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
                        )
                        ov_acoustic_done = self.turn_policy.is_overlap_user_finished(
                            eagerness=eff_ov_eagerness,
                            vap_p_now=ov_vap_p_now,
                            vap_ready=ov_vap_ready,
                            silence_frames=st.overlap_silence_frames,
                        )
                        if st.stop_probe.early_boundary(st.overlap_voiced_frames, st.overlap_silence_frames):
                            ov_acoustic_done = True
                        if (
                            st.overlap_silence_frames >= 1
                            and ov_acoustic_done
                            and not st.overlap_final_probed
                            and not st.overlap_probe_in_flight
                        ):
                            st.overlap_final_probed = True
                            chunk = torch.cat(st.overlap_chunk_frames, dim=0) if st.overlap_chunk_frames else None
                            st.overlap_chunk_frames.clear()
                            st.overlap_probe_in_flight = True
                            self._launch_kv_overlap_probe(
                                session, st, chunk, epoch, is_first=False, user_finished=True
                            )
                        elif (
                            st.overlap_silence_frames >= self.hold_auto_resume_silence_frames
                            and not st.overlap_probe_in_flight
                        ):
                            # 最終判定が CONTINUE または無発話でタイムアウトした場合: ダッキング解除してそのまま継続
                            session.vocal_buffer.set_hold(False)
                            session.vocal_buffer.set_provisional_duck(False)
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            st.overlap_pcm_history.clear()
                            st.overlap_voiced_frames = 0
                            st.overlap_hold_frames = 0
                            st.overlap_silence_frames = 0
                            st.overlap_last_asr_text = ""
                            st.overlap_final_probed = False
                            Thread(target=self.kv_client.overlap_end, daemon=True).start()
                    else:
                        st.overlap_chunk_frames.clear()
                        st.overlap_voiced_frames = 0
                if st.overlap_active:
                    self._sample_overlap_stop(session, st, epoch)
            else:
                # --- AI IS SILENT: Continuous Context Turn Monitoring on seq_id=0 ---
                if st.overlap_active or st.overlap_chunk_frames:
                    # Hand off user speech captured right as AI finished speaking
                    # ONLY if the overlap LLM has not already judged it as CONTINUE!
                    ov_asr = (st.overlap_last_asr_text or "").strip()
                    ov_already_continued = st.overlap_last_action == "CONTINUE"
                    handoff_frames = (
                        list(st.overlap_pcm_history) if st.overlap_pcm_history else list(st.overlap_chunk_frames)
                    )
                    if len(handoff_frames) > 50:
                        handoff_frames = handoff_frames[-50:]
                    should_handoff = (
                        (not st.turn_active)
                        and (not st.speak_in_flight)
                        and bool(handoff_frames)
                        and (not ov_already_continued)
                        and (st.overlap_voiced_frames >= 2 or bool(ov_asr))
                    )
                    if should_handoff:
                        st.trace = TurnTiming()
                        st.turn_active = True
                        st.turn_start_frame = st.overlap_start_frame or frame_idx
                        st.turn_voiced_frames = max(int(st.overlap_voiced_frames), 2)
                        st.turn_silence_frames = int(st.overlap_silence_frames)
                        st.turn_eos_flushed = False
                        st.turn_consec_speak_hits = 0
                        st.turn_last_p_i = 0.0
                        st.turn_chunk_frames = handoff_frames
                        st.last_asr_text = ov_asr
                        st.last_user_activity_ts = time.monotonic()
                    was_ov_active = st.overlap_active
                    st.overlap_active = False
                    st.overlap_chunk_frames.clear()
                    st.overlap_pcm_history.clear()
                    st.overlap_voiced_frames = 0
                    st.overlap_hold_frames = 0
                    st.overlap_silence_frames = 0
                    st.overlap_last_asr_text = ""
                    st.overlap_last_action = ""
                    st.overlap_final_probed = False
                    if was_ov_active:
                        Thread(target=self.kv_client.overlap_end, daemon=True).start()

                if is_voiced and not st.speak_in_flight:
                    if st.stop_requested:
                        st.stop_resumed = True
                        st.last_asr_text = ""
                    st.last_user_activity_ts = time.monotonic()
                    if st.turn_active:
                        st.conversation.resumed(st.turn_silence_frames)
                    st.turn_silence_frames = 0
                    st.turn_eos_flushed = False
                    st.sb_pause_prov_fired = False
                    # Smoothly soft-duck any currently playing overlapping backchannel so user speech stays foregrounded
                    if session.vocal_buffer.is_playing_backchannel_only:
                        session.vocal_buffer.soft_duck_backchannel(
                            duck_gain=float(getattr(self.config, "backchannel_soft_duck_gain", 0.74))
                        )
                    if not st.turn_active:
                        st.trace = TurnTiming()
                        st.turn_active = True
                        st.stop_requested = st.stop_resumed = False
                        st.turn_start_frame = frame_idx
                        st.sb_turn_started = False
                        st.turn_last_p_w = st.turn_last_p_s = st.turn_last_p_b = 0.0
                        st.turn_voiced_frames = 0
                        st.turn_consec_speak_hits = 0
                        st.turn_last_p_i = 0.0
                        st.last_bc_asr_tail = ""
                        # Include VAD preroll so initial consonants are never clipped
                        if hasattr(session.vad, "preroll") and session.vad.preroll:
                            st.turn_chunk_frames = list(session.vad.preroll)
                        else:
                            st.turn_chunk_frames = []
                    st.turn_voiced_frames += 1
                    st.turn_chunk_frames.append(f1d)
                    # Only abort an early sil=0/1 speculative 1st-clause draft if user genuinely continues
                    # speaking (>= 3 new voiced frames = 240ms beyond prefetch launch, not 1-2 frames of vowel tail!)
                    if (st.spec_first_clause is not None or st.spec_prefetch_in_flight) and (
                        (st.turn_voiced_frames - st.spec_prefetch_voiced_frames) >= 3
                    ):
                        st.trace.emit("invalidate", spec=st.spec_prefetch_epoch, reason="resumed")
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                elif st.turn_active:
                    st.turn_silence_frames += 1
                    if st.turn_silence_frames == 1:
                        st.trace.emit("silence", frame=frame_idx, voiced_ns=st.voiced_ns)
                    st.turn_chunk_frames.append(f1d)

                # Fast-cancel brief non-speech clicks only after ASR has had time to finalize
                # trailing silence, so short replies ("はい", "お願い") are never dropped.
                if (
                    st.turn_active
                    and not st.turn_probe_in_flight
                    and not st.overlap_sync_in_flight
                    and not st.last_asr_text.strip()
                    and (
                        (st.turn_voiced_frames <= 1 and st.turn_silence_frames >= 8)
                        or (st.turn_voiced_frames <= 2 and st.turn_silence_frames >= 12)
                    )
                ):
                    st.turn_active = False
                    st.turn_chunk_frames.clear()
                    st.turn_bc_texts.clear()
                    st.last_asr_text = ""
                    st.last_bc_asr_tail = ""
                    Thread(target=self.kv_client.turn_cancel, daemon=True).start()

                streaming = self.active_input_mode == "audio_stream"
                if streaming and st.turn_active and not st.overlap_sync_in_flight:
                    # An audio encoder push need not emit any rows. Check a prepared
                    # reply against the current pause without waiting for more tokens.
                    if (st.spec_first_clause is not None and not st.turn_probe_in_flight
                            and st.turn_silence_frames >= 2):
                        self._try_commit_after_prefetch_locked(session, st, epoch)
                    if (st.turn_active and self.enable_listening_backchannel
                            and self.vap_detector is not None and st.turn_silence_frames == 3):
                        now, future, ready = self.vap_detector.snapshot()
                        if ready and self.turn_policy.acoustic_continuer(
                            voiced=st.turn_voiced_frames, silence=st.turn_silence_frames,
                            since_bc=frame_idx - st.last_bc_frame, count=len(st.turn_bc_texts),
                            p_s=st.turn_last_p_s, p_i=st.turn_last_p_i,
                            vap_now=now, vap_future=future,
                            eagerness=self._session_eagerness(session, st),
                        ):
                            self._launch_kv_backchannel(
                                session, st, epoch, reason="acoustic_pause", bc_tier="neutral",
                                pregenerated_text=self._pick_cached_neutral_bc(st),
                            )

                    self._check_frame_prefetch_locked(session, st, epoch)

                # Flush immediately at sil==1 (when P(S)>=0.85) or sil>=2 (160ms end-of-speech boundary,
                # even if a prior probe was in flight at sil==2) so short replies never get stranded!
                eos_flush_due = (not st.turn_eos_flushed) and (st.turn_silence_frames >= 2)
                # While LLM already judges the utterance complete (P(S)>=0.80), probe every frame (80ms;
                # effectively back-to-back since turn_probe_in_flight serializes) instead of the 240ms stride,
                # regardless of energy-VAD silence count.
                eff_chunk_stride = (
                    1
                    if (st.turn_last_p_s >= 0.80 and st.turn_voiced_frames >= 6)
                    else self.chunk_frames
                )
                if streaming and st.turn_voiced_frames >= 6:
                    if st.turn_silence_frames:
                        eff_chunk_stride = 1
                    elif st.turn_last_p_s >= 0.35:
                        eff_chunk_stride = min(eff_chunk_stride, 2)
                ready_for_probe = len(st.turn_chunk_frames) >= eff_chunk_stride or (
                    (
                        eos_flush_due
                        or (st.turn_silence_frames == 1 and st.turn_last_p_s >= 0.85 and st.turn_voiced_frames >= 12)
                    )
                    and st.turn_voiced_frames >= 1
                    and len(st.turn_chunk_frames) >= 1
                )
                if (
                    st.turn_active
                    and not st.turn_probe_in_flight
                    and not st.overlap_sync_in_flight
                    and ready_for_probe
                ):
                    if st.turn_silence_frames >= 2:
                        st.turn_eos_flushed = True
                    chunk = torch.cat(st.turn_chunk_frames, dim=0)
                    st.turn_chunk_frames.clear()
                    st.turn_probe_in_flight = True
                    turn_age = frame_idx - st.turn_start_frame
                    if ((self.split_brain_enabled and self.thinker is not None)
                            or (streaming and self._sb_asr is not None and self.enable_listening_backchannel)):
                        if not st.sb_turn_started:
                            st.sb_turn_started = True
                            st.provisional_asr = IncrementalTranscript()
                            st.sb_pcm_16k.clear()
                            st.sb_last_transcript = ""
                            st.sb_last_prov_voiced = 0
                            st.sb_pause_prov_fired = False
                            self._sb_prosody.reset_turn()
                            if self.split_brain_enabled and self.thinker is not None:
                                self.thinker.begin_user_turn()
                        pcm16_b = _pcm_24k_to_16k_f32_bytes(chunk, gain=self._compute_mic_gain(session, chunk))
                        if pcm16_b:
                            st.sb_pcm_16k.extend(pcm16_b)
                            psnap = self._sb_prosody.update(pcm16_b)
                            if psnap.tone_hint:
                                st.sb_last_acoustic = psnap.tone_hint
                        # Only run mid-utterance provisional Thinker during active listening when Thinker
                        # is hosted on a separate GPU/server (`_in_process_brain is None`); on single-GPU
                        # multi-seq, keep 100% GPU bandwidth on seq_id=0 probes & prefetch for low TTFA!
                        if (self.active_input_mode == "audio_stream" or
                                getattr(self.thinker, "_in_process_brain", None) is None) and st.turn_voiced_frames >= 8:
                            prov_stride = 5 if self.active_input_mode == "audio_stream" else 18
                            if (st.turn_voiced_frames - st.sb_last_prov_voiced) >= prov_stride:
                                st.sb_last_prov_voiced = st.turn_voiced_frames
                                self._trigger_split_brain_provisional(session, st, epoch)
                            elif st.turn_silence_frames and not st.sb_pause_prov_fired:
                                st.sb_pause_prov_fired = True
                                self._trigger_split_brain_provisional(session, st, epoch)
                    self._launch_kv_turn_probe(session, st, chunk, epoch, turn_age, frame_idx)

                # Stage 3 deadlock prevention: if user spoke and stayed silent for 2.0s without
                # MaAI/LLM firing SPEAK, commit & speak instead of hanging forever.
                if st.turn_active and not st.turn_probe_in_flight and not st.overlap_sync_in_flight:
                    eff_eag_step = self._session_eagerness(session, st)
                    timed_out, can_safety_commit = self.turn_policy.should_safety_commit(
                        eagerness=eff_eag_step,
                        silence_frames=st.turn_silence_frames,
                        voiced_frames=st.turn_voiced_frames,
                        has_asr_text=bool(st.last_asr_text.strip()),
                        last_p_i=st.turn_last_p_i,
                        is_text_only=(self.active_input_mode == "text_only"),
                    )
                    if timed_out:
                        recent_bc_copy = list(st.turn_bc_texts)
                        spec_ready = st.spec_first_clause
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                        st.turn_active = False
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        if can_safety_commit:
                            st.speak_in_flight = True
                            st.last_user_activity_ts = time.monotonic()
                            final_asr = st.last_asr_text
                            st.last_asr_text = ""
                            if final_asr:
                                session.pending_events.put({"type": "asr_final", "text": final_asr})
                            print(
                                f"[StreamingKV] safety-commit after {st.turn_silence_frames*0.08:.2f}s silence "
                                f"(voiced={st.turn_voiced_frames})",
                                flush=True,
                            )
                            self._launch_kv_speak_stream(
                                session,
                                epoch,
                                probe_ms=0.0,
                                recent_bc=recent_bc_copy,
                                prefetched=spec_ready,
                                silence_frames=st.turn_silence_frames,
                                user_transcript=final_asr,
                            )
                        else:
                            st.last_asr_text = ""
                            Thread(target=self.kv_client.turn_cancel, daemon=True).start()

        # Pop 80ms audio frame from vocal cord buffer (or return 5ms fade-out frame on YIELD)
        if barge_in_triggered and fade_frame_override is not None:
            return NativeFrameStepResult(
                frame_index=frame_idx,
                ai_pcm_frame=fade_frame_override,
                text_piece="",
                is_muted=False,
                is_backchannel_frame=False,
                barge_in_triggered=True,
                backchannel_triggered=bc_triggered,
                backchannel_text=bc_text,
                user_backchannel_text="🛑 [YIELD] ターン譲り",
            )
        ai_pcm, text_piece, is_muted, is_bc_frame = session.vocal_buffer.pop_next_frame()
        res_out = NativeFrameStepResult(
            frame_index=frame_idx,
            ai_pcm_frame=ai_pcm,
            tts_timing=session.vocal_buffer.popped_timing,
            text_piece=text_piece,
            is_muted=is_muted,
            is_backchannel_frame=is_bc_frame,
            barge_in_triggered=barge_in_triggered,
            backchannel_triggered=bc_triggered,
            backchannel_text=bc_text,
            user_backchannel_text=user_bc_text,
            recognized_user_text=recognized_user_text,
            user_asr_partial=user_asr_partial,
            thought_board=thought_board_payload,
        )
        return res_out

    # Alias expected by LocalFullDuplexAudioIO
    step_frame = step_waveform

    def _session_eagerness(self, session, st):
        requested = getattr(session, "turn_eagerness", None) or self.turn_eagerness
        return normalize_eagerness(st.conversation.eagerness(requested))

    @staticmethod
    def _normalize_eagerness(value: Optional[str]) -> str:
        v = str(value or "medium").strip().lower()
        if v in ("low", "medium", "high", "auto"):
            return v
        return "medium"

    def apply_runtime_config(self) -> None:
        """Apply updated values from `self.config` immediately to engine, brain, thinker, and TTS."""
        d = self.config.duplex
        self.chunk_frames = int(d.chunk_frames)
        self.turn_eagerness = self._normalize_eagerness(getattr(d, "turn_eagerness", "medium"))
        self.speak_prob_threshold = float(d.speak_prob_threshold)
        self.speak_prob_paused_threshold = float(d.speak_prob_paused_threshold)
        self.short_turn_frames = int(d.short_turn_frames)
        self.bc_min_turn_frames = int(d.bc_min_turn_frames)
        self.bc_cooldown_frames = int(d.bc_cooldown_frames)
        self.bc_delta_abs_min = float(d.bc_delta_abs_min)
        self.bc_delta_spike_min = float(d.bc_delta_spike_min)
        self.overlap_start_voiced_frames = int(d.overlap_start_voiced_frames)
        self.overlap_int_threshold = float(d.overlap_int_threshold)
        self.overlap_max_hold_frames = int(d.overlap_max_hold_frames)
        self.overlap_yield_voiced_frames = int(d.overlap_yield_voiced_frames)
        self.provisional_duck_gain = float(d.barge_in_provisional_duck_gain)
        self.overlap_duck_gain = max(0.35, float(self.provisional_duck_gain))
        self.mic_target_rms = float(d.mic_target_rms)
        self.mic_max_gain = float(d.mic_max_gain)
        self.clause_batch_chars = int(d.clause_batch_chars)
        self.second_clause_min_comma_len = int(d.second_clause_min_comma_len)
        self.tts_max_clause_chars = max(16, int(d.tts_max_clause_chars))
        self.lookahead_throttle_sec = max(0.0, float(getattr(d, "lookahead_throttle_sec", 1.4)))
        self.enable_listening_backchannel = bool(getattr(d, "enable_listening_backchannel", True))
        self.enable_reaction_bridge = bool(getattr(d, "enable_reaction_bridge", False))

        self.turn_policy.speak_prob_paused_threshold = self.speak_prob_paused_threshold
        self.turn_policy.bc_cooldown_floor_frames = self.bc_cooldown_frames

        if hasattr(self.tts_backend, "send_style_instructions_with_ref"):
            self.tts_backend.send_style_instructions_with_ref = bool(
                self.config.tts.send_style_instructions_with_ref
            )
        if self.kv_brain is not None:
            self.kv_brain.enable_prosody = bool(self.config.audio.enable_prosody)
            self.kv_brain.profile.calibration.overlap_int_threshold = float(self.overlap_int_threshold)
        if not self.is_mock:
            self.split_brain_enabled = bool(self.config.thinker.enabled and self.thinker is not None)
            if self.thinker is not None:
                self.thinker.enable_thinking = bool(self.config.thinker.enable_thinking)
                self.thinker.provisional_think_tokens = int(self.config.thinker.provisional_think_tokens)
                self.thinker.committed_think_tokens = int(self.config.thinker.committed_think_tokens)
            self._ensure_sb_asr()

    def _ensure_sb_asr(self) -> None:
        """Initialize background ASR helper when running in native Audio KV mode for Thinker/STEER."""
        if self.is_mock or self.active_input_mode == "text_only":
            return
        if self._sb_asr is not None:
            return
        try:
            ep = self.config.asr.resolved_endpoint_url()
            self._sb_asr = SpeechCppASR(
                endpoint_url=ep,
                model_name=self.config.asr.resolved_model(),
                language=self.config.asr.language,
                timeout_sec=float(self.config.asr.timeout_sec),
            )
            print(
                f"[HybridAudioKV] background Thinker/STEER ASR ready: endpoint={ep}",
                flush=True,
            )
        except Exception as exc:
            print(f"[HybridAudioKV] background ASR unavailable (continuing audio-only): {exc}", flush=True)
            self._sb_asr = None

    def reload_llm(self, reload_model: bool = True) -> None:
        """Reload the in-process LLM and/or system prompts according to `self.config`."""
        if self.is_mock:
            self.apply_runtime_config()
            return

        if not reload_model and self.kv_brain is not None:
            self.kv_brain.system_template = self.config.prompts.load_foreground_system()
            if self.thinker is not None:
                self.thinker.system_prompt = self.config.prompts.load_thinker_system()
            self.apply_runtime_config()
            return

        # Close existing thinker & brain before loading the new GGUF to free GPU VRAM cleanly.
        if self.thinker is not None:
            try:
                self.thinker.close()
            except Exception:
                pass
            self.thinker = None
        if self.kv_brain is not None:
            try:
                self.kv_brain.close()
            except Exception:
                pass
            self.kv_brain = None
            self.kv_client = None

        new_brain = StreamingKVBrain.from_config(self.config)
        self.kv_brain = new_brain
        self.kv_client = InProcessKVBrainClient(new_brain)
        try:
            self._apply_profile_calibration(self.kv_client.get_profile())
        except Exception:
            pass

        self.split_brain_enabled = bool(self.config.thinker.enabled)
        if self.split_brain_enabled:
            self.thinker = SplitBrainThinker(
                model_name=str(getattr(new_brain, "model_name", "") or "thinker"),
                enable_thinking=bool(self.config.thinker.enable_thinking),
                provisional_think_tokens=int(self.config.thinker.provisional_think_tokens),
                committed_think_tokens=int(self.config.thinker.committed_think_tokens),
                system_prompt=self.config.prompts.load_thinker_system(),
                in_process_brain=new_brain,
                on_provisional=self._on_thinker_provisional,
                on_committed=self._on_thinker_committed,
                on_plan=self._on_thinker_plan,
            )

        self.apply_runtime_config()

    def close(self) -> None:
        if self.vap_detector is not None:
            try:
                self.vap_detector.close()
            except Exception:
                pass
        if self._sb_asr is not None:
            try:
                self._sb_asr.close()
            except Exception:
                pass
            self._sb_asr = None
        if self.thinker is not None:
            try:
                self.thinker.close()
            except Exception:
                pass
        if self.kv_brain is not None:
            try:
                self.kv_brain.close()
            except Exception:
                pass


def create_duplex_engine(config: DuplexKitConfig) -> StreamingKVDuplexEngine:
    """Create the Single-Model Multi-Seq TextKV engine (in-process) or mock engine from config."""
    if config.mock:
        return StreamingKVDuplexEngine(config=config)
    brain = StreamingKVBrain.from_config(config)
    return StreamingKVDuplexEngine(config=config, kv_brain=brain)
