"""
Route-B: Streaming KV Continuous-Context Full-Duplex Runtime.

Connects to the Windows-native `streaming_kv_server.py` (llama.dll + mtmd.dll)
over Keep-Alive HTTP/SSE (`TCP_NODELAY`) and drives `StreamingVocalCordBuffer` +
Zero-Shot TTS (`speech.cpp` / `Irodori-TTS`) on the 80ms real-time loop WITHOUT
silence-duration EoT timers.

Drop-in compatible with `NativeAudioDuplexEngine`, `LocalFullDuplexAudioIO`,
and `FullDuplexWebServer` (`scripts/web_server.py`).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import http.client
import json
from queue import Empty, Queue
import re
import socket
import struct
import threading
from threading import Lock, Thread
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlparse

import torch
import torch.nn.functional as F

from duplex_kit.audio.audio_utils import (
    is_complete_utterance_text,
    is_continuation_utterance_text,
    is_hesitation_filler_text,
    resample_24k_to_16k_antialias as _resample_24k_to_16k_antialias,
)
from duplex_kit.audio.prosody_lite import StreamingProsodyTracker
from duplex_kit.config import DuplexKitConfig
from duplex_kit.llm.clause_parser import ClauseStreamParser, LLMStreamEvent, SpeechStyleDirective
from duplex_kit.llm.streaming_kv_brain import StreamingKVBrain
from duplex_kit.llm.thought_board import SplitBrainThinker, ThoughtBoard
from duplex_kit.runtime.duplex_base import (
    BaseDuplexEngine as NativeAudioDuplexEngine,
    DuplexSessionContext as NativeAudioSessionContext,
    FrameStepResult as NativeFrameStepResult,
)
from duplex_kit.runtime.text_cues import (
    extract_new_segment,
    has_backchannel_cue,
    has_explicit_barge_in_cue,
    is_direct_question_or_command_text,
    is_pure_user_backchannel,
    is_user_backchannel_prefix,
    is_user_reaction_backchannel,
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


def _pcm_24k_to_16k_f32_b64(wav_24k_1d: torch.Tensor, gain: float = 1.0) -> str:
    """Fast 24kHz -> 16kHz Float32 PCM antialias resample + DC removal + safe gain + base64."""
    raw = _pcm_24k_to_16k_f32_bytes(wav_24k_1d, gain=gain)
    return base64.b64encode(raw).decode("ascii") if raw else ""


class StreamingKVBrainClient:
    """Low-latency Keep-Alive HTTP/SSE client to `streaming_kv_server.py`."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout_sec: float = 15.0):
        parsed = urlparse(base_url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8080
        self.timeout_sec = timeout_sec
        self._conn_lock = Lock()
        self._conn: Optional[http.client.HTTPConnection] = None

    def _get_conn(self) -> http.client.HTTPConnection:
        if self._conn is None:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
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

    def post_json(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Content-Length": str(len(body)),
            "Connection": "keep-alive",
        }
        with self._conn_lock:
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("POST", path, body=body, headers=headers)
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"POST {path} HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        return {}

    def post_sse(self, path: str, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=max(30.0, self.timeout_sec))
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.request(
                "POST",
                path,
                body=body,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "Content-Length": str(len(body)),
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                err = resp.read().decode("utf-8", "replace")
                raise RuntimeError(f"SSE {path} HTTP {resp.status}: {err}")
            while True:
                line = resp.readline()
                if not line:
                    break
                text = line.decode("utf-8", "replace").strip()
                if not text.startswith("data:"):
                    continue
                data_str = text[5:].strip()
                if not data_str:
                    continue
                yield json.loads(data_str)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def get_json(self, path: str) -> Dict[str, Any]:
        with self._conn_lock:
            for attempt in range(2):
                try:
                    conn = self._get_conn()
                    conn.request("GET", path, headers={"Connection": "keep-alive"})
                    resp = conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"GET {path} HTTP {resp.status}: {raw.decode('utf-8', 'replace')}")
                    return json.loads(raw.decode("utf-8"))
                except Exception:
                    self._reset_conn()
                    if attempt == 1:
                        raise
        return {}

    def get_profile(self) -> Dict[str, Any]:
        return self.get_json("/v1/duplex/profile")

    def reset(
        self,
        persona_prompt: str,
        step_ms: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"persona_prompt": persona_prompt}
        if step_ms is not None:
            payload["step_ms"] = int(step_ms)
        if tools is not None:
            payload["tools"] = tools
        return self.post_json("/v1/duplex/reset", payload)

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
        b64 = pcm_f32_b64 or (base64.b64encode(pcm_f32_bytes).decode("ascii") if pcm_f32_bytes else "")
        payload: Dict[str, Any] = {
            "pcm_f32_b64": b64,
            "generate_bc": generate_bc,
            "silence_ms": int(silence_ms),
            "bc_min_prob": float(bc_min_prob),
            "avoid_last_bc": avoid_last_bc or "",
            "avoid_words": avoid_words or [],
            "emitted_bcs": emitted_bcs or [],
            "bc_tier": bc_tier or "auto",
        }
        if text is not None:
            payload["text"] = text
        return self.post_json("/v1/duplex/turn/push_probe", payload)

    def turn_generate_backchannel(
        self,
        avoid_words: Optional[List[str]] = None,
        bc_tier: str = "empathy",
        silence_ms: int = 240,
        emitted_bcs: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/gen_bc",
            {
                "avoid_words": avoid_words or [],
                "bc_tier": bc_tier or "empathy",
                "silence_ms": int(silence_ms),
                "emitted_bcs": emitted_bcs or [],
            },
        )

    def turn_think_bridge(
        self,
        max_tokens: int = 28,
        temperature: float = 0.35,
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/think_bridge",
            {"max_tokens": int(max_tokens), "temperature": float(temperature)},
        )

    def turn_prefetch_first_clause(
        self,
        recent_bc: Optional[List[str]] = None,
        temperature: float = 0.35,
        steer_memo: str = "",
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/prefetch_first_clause",
            {"recent_bc": recent_bc or [], "temperature": temperature, "steer_memo": steer_memo or ""},
        )

    def memo_inject(self, memo_text: str) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/memo/inject", {"memo_text": memo_text})

    def board_sync(
        self,
        summary: str = "",
        intent: str = "",
        user_transcript: str = "",
        steer: str = "",
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/board/sync",
            {
                "summary": summary,
                "intent": intent,
                "user_transcript": user_transcript,
                "steer": steer,
            },
        )

    def turn_cancel(self) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/turn/cancel", {})

    def turn_sync_interrupt(
        self,
        action: str,
        spoken_text: str = "",
        steered_text: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/turn/sync_interrupt",
            {
                "action": action,
                "spoken_text": spoken_text,
                "steered_text": steered_text,
                "user_note": user_note,
            },
        )

    def turn_speak_stream(
        self,
        max_tokens: int = 180,
        temperature: float = 0.35,
        recent_bc: Optional[List[str]] = None,
        prefill_text: str = "",
        prefill_is_complete: bool = False,
        steer_memo: str = "",
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/turn/speak_stream",
            {
                "max_tokens": max_tokens,
                "temperature": temperature,
                "recent_bc": recent_bc or [],
                "prefill_text": prefill_text,
                "prefill_is_complete": prefill_is_complete,
                "steer_memo": steer_memo or "",
            },
        )

    def turn_tool_result_stream(
        self,
        tool_name: str,
        result_json: str,
        max_tokens: int = 160,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/turn/tool_result_stream",
            {
                "tool_name": tool_name,
                "result_json": result_json,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def turn_reaction_continue_stream(
        self,
        user_reaction: str,
        max_tokens: int = 120,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/turn/reaction_continue_stream",
            {
                "user_reaction": user_reaction,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )

    def overlap_begin(self, ai_spoken: str, ai_remaining: str) -> Dict[str, Any]:
        return self.post_json(
            "/v1/duplex/overlap/begin",
            {"ai_spoken": ai_spoken, "ai_remaining": ai_remaining},
        )

    def overlap_push_probe(
        self,
        pcm_f32_b64: str = "",
        pcm_f32_bytes: Optional[bytes] = None,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        b64 = pcm_f32_b64 or (base64.b64encode(pcm_f32_bytes).decode("ascii") if pcm_f32_bytes else "")
        payload: Dict[str, Any] = {"pcm_f32_b64": b64}
        if text is not None:
            payload["text"] = text
        return self.post_json("/v1/duplex/overlap/push_probe", payload)

    def overlap_steer_stream(self, max_tokens: int = 120, temperature: float = 0.35) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/overlap/steer_stream",
            {"max_tokens": max_tokens, "temperature": temperature},
        )

    def overlap_end(self) -> Dict[str, Any]:
        return self.post_json("/v1/duplex/overlap/end", {})

    def vision_update_frame(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        scene_change_score: float = 0.0,
    ) -> Dict[str, Any]:
        b64 = base64.b64encode(rgb_bytes).decode("ascii") if rgb_bytes else ""
        return self.post_json(
            "/v1/duplex/vision/frame",
            {
                "rgb_b64": b64,
                "width": int(width),
                "height": int(height),
                "scene_change_score": float(scene_change_score),
            },
        )

    def vision_proactive_stream(
        self,
        max_tokens: int = 80,
        temperature: float = 0.35,
        min_speak_prob: float = 0.45,
    ) -> Iterator[Dict[str, Any]]:
        return self.post_sse(
            "/v1/duplex/vision/proactive_stream",
            {
                "max_tokens": int(max_tokens),
                "temperature": float(temperature),
                "min_speak_prob": float(min_speak_prob),
            },
        )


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
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_speak_stream(
            max_tokens=max_tokens,
            temperature=temperature,
            recent_bc=recent_bc,
            prefill_text=prefill_text,
            prefill_is_complete=prefill_is_complete,
            steer_memo=steer_memo,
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

    def turn_reaction_continue_stream(
        self,
        user_reaction: str,
        max_tokens: int = 120,
        temperature: float = 0.35,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.turn_reaction_continue_stream(
            user_reaction=user_reaction,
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
    ) -> Dict[str, Any]:
        raw = pcm_f32_bytes if pcm_f32_bytes is not None else (base64.b64decode(pcm_f32_b64) if pcm_f32_b64 else b"")
        return self.brain.overlap_push_probe(pcm_f32_bytes=raw, text=text)

    def overlap_steer_stream(self, max_tokens: int = 120, temperature: float = 0.35) -> Iterator[Dict[str, Any]]:
        return self.brain.overlap_steer_stream(max_tokens=max_tokens, temperature=temperature)

    def overlap_end(self) -> Dict[str, Any]:
        return self.brain.overlap_end()

    def vision_update_frame(
        self,
        rgb_bytes: bytes,
        width: int,
        height: int,
        scene_change_score: float = 0.0,
    ) -> Dict[str, Any]:
        return self.brain.vision_update_frame(
            rgb_bytes=rgb_bytes,
            width=int(width),
            height=int(height),
            scene_change_score=float(scene_change_score),
        )

    def vision_proactive_stream(
        self,
        max_tokens: int = 80,
        temperature: float = 0.35,
        min_speak_prob: float = 0.45,
    ) -> Iterator[Dict[str, Any]]:
        return self.brain.vision_proactive_stream(
            max_tokens=int(max_tokens),
            temperature=temperature,
            min_speak_prob=float(min_speak_prob),
        )


@dataclass
class _StreamingKVState:
    """Per-session streaming KV tracking state (attached onto NativeAudioSessionContext)."""

    turn_active: bool = False
    turn_start_frame: int = 0
    turn_voiced_frames: int = 0
    turn_chunk_frames: List[torch.Tensor] = field(default_factory=list)
    turn_probe_in_flight: bool = False
    turn_consec_speak_hits: int = 0
    turn_silence_frames: int = 0
    turn_last_p_w: float = 0.0
    turn_last_p_b: float = 0.0
    turn_last_p_s: float = 0.0
    turn_last_p_i: float = 0.0
    turn_pause_bc_fired: bool = False
    last_asr_text: str = ""
    last_bc_asr_tail: str = ""
    last_prosody: Dict[str, Any] = field(default_factory=dict)
    last_user_tension: str = "mid"
    last_user_emotion: str = ""
    # Parallel non-speech audio event lane (CED-Tiny ONNX, 0 MB VRAM)
    non_speech_ring: List[torch.Tensor] = field(default_factory=list)
    non_speech_burst_frames: int = 0
    non_speech_silence_frames: int = 0
    non_speech_in_flight: bool = False
    last_audio_event_frame: int = -100
    turn_bc_texts: List[str] = field(default_factory=list)
    session_recent_bcs: List[str] = field(default_factory=list)
    delta_bw_ema: Optional[float] = None
    last_bc_frame: int = -100
    last_frame_idx: int = 0
    spec_prefetch_epoch: int = 0
    spec_prefetch_in_flight: bool = False
    spec_prefetch_voiced_frames: int = 0
    spec_prefetch_asr_text: str = ""
    spec_first_clause: Optional[Dict[str, Any]] = None  # {raw_text, spoken_text, wav, style, is_complete}
    spec_bc_epoch: int = 0
    spec_bc_in_flight: bool = False
    spec_bc: Optional[Dict[str, Any]] = None  # {text, style_name, wav, created_frame, reason}

    overlap_active: bool = False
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
    last_ai_turn_user_bcs: List[str] = field(default_factory=list)
    pending_mid_turn_reaction: str = ""
    mid_turn_reaction_used: bool = False
    mid_turn_pacing_ready: bool = False
    current_ai_is_proactive: bool = False

    # Live screen vision state
    vision_in_flight: bool = False
    vision_pending_frame: Optional[Tuple[bytes, int, int, float]] = None
    vision_frame_count: int = 0
    vision_last_status: str = "idle"
    vision_last_kv_tokens: int = 0
    vision_last_step_ms: float = 0.0
    vision_proactive_enabled: bool = True
    vision_proactive_in_flight: bool = False
    vision_last_proactive_ts: float = 0.0
    vision_proactive_cooldown_sec: float = 12.0
    vision_proactive_change_threshold: float = 0.10
    speak_in_flight: bool = False
    last_user_activity_ts: float = 0.0

    # Split-Brain background thinker bridge state (zero VRAM CPU ASR + prosody)
    sb_pcm_16k: bytearray = field(default_factory=bytearray)
    sb_last_transcript: str = ""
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
        elif not self.is_mock:
            kv_base_url = (streaming_kv_url or "http://127.0.0.1:8080").rstrip("/")
            self.kv_client = StreamingKVBrainClient(base_url=kv_base_url)
        else:
            self.kv_client = None

        think_enabled = config.thinker.enabled if enable_split_brain is None else bool(enable_split_brain)
        self.split_brain_enabled: bool = bool(think_enabled and not self.is_mock)
        self.thinker: Optional[SplitBrainThinker] = None
        self._sb_asr: Any = None
        self._sb_prosody = StreamingProsodyTracker(sample_rate=16000)
        self._sb_active_session: Optional[NativeAudioSessionContext] = None
        self._audio_event_detector: Optional[Any] = None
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
        self.active_profile_name = "default"
        self.active_input_mode = "text_only"
        self.supports_vision = False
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

    def _launch_audio_event_check(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        audio_24k: torch.Tensor,
        epoch: int,
        frame_idx: int,
        ai_speaking: bool,
    ) -> None:
        """
        Classify a non-voiced acoustic burst on CPU (CED-Tiny ONNX, ~3ms) and, when a
        non-speech event like `[物を落とした音]` is detected, delegate reaction vs ignore
        to `seq_id=0` (when silent) or `seq_id=1` (salient events during AI speech).
        """
        det = self._audio_event_detector
        if det is None or not det.enabled:
            with session.state_lock:
                st.non_speech_in_flight = False
            return

        def _ev_worker() -> None:
            try:
                pcm16 = _pcm_24k_to_16k_f32_bytes(audio_24k, gain=1.0)
                if not pcm16:
                    return
                ev = det.classify_pcm_f32(pcm16, sample_rate=16000)
                if not ev.event_tag or ev.is_speech:
                    return

                print(
                    f"[StreamingKV] 🔊 AUDIO_EVENT -> {ev.event_tag} "
                    f"(label={ev.raw_label!r}, conf={ev.confidence:.2f}, rms={ev.rms:.3f}, "
                    f"salient={ev.is_salient}, {ev.latency_ms:.1f}ms, ai_speaking={ai_speaking})",
                    flush=True,
                )

                if not ai_speaking:
                    with session.state_lock:
                        if (
                            session.closed
                            or session.generation_epoch != epoch
                            or st.turn_active
                            or st.speak_in_flight
                            or session.vocal_buffer.is_speaking_turn
                        ):
                            return
                    res = self.kv_client.turn_push_probe(text=ev.event_tag, silence_ms=240)
                    p_s = float(res.get("p_s", 0.0))
                    p_i = float(res.get("p_i", 0.0))
                    print(
                        f"[StreamingKV] 🔊 EVENT PROBE {ev.event_tag} -> P(S)={p_s:.2f} P(I)={p_i:.2f}",
                        flush=True,
                    )
                    if p_s >= 0.55 and p_s > p_i:
                        with session.state_lock:
                            if (
                                session.closed
                                or session.generation_epoch != epoch
                                or (st.turn_active and bool(st.last_asr_text.strip()))
                                or st.speak_in_flight
                                or session.vocal_buffer.is_speaking_turn
                            ):
                                Thread(target=self.kv_client.turn_cancel, daemon=True).start()
                                return
                            # Clear any trailing frames of the same non-speech sound so AI responds cleanly
                            st.turn_active = False
                            st.turn_chunk_frames.clear()
                            st.turn_bc_texts.clear()
                            st.speak_in_flight = True
                            st.last_user_activity_ts = time.monotonic()
                            session.pending_events.put({"type": "asr_final", "text": ev.event_tag})
                        self._launch_kv_speak_stream(
                            session=session,
                            epoch=epoch,
                            probe_ms=float(res.get("step_ms", 0.0)),
                            recent_bc=[],
                            prefetched=None,
                        )
                    else:
                        self.kv_client.turn_cancel()
                else:
                    # During AI speech: forward only salient, clearly audible events to seq_id=1
                    if not ev.is_salient or ev.rms < 0.032:
                        return
                    with session.state_lock:
                        if (
                            session.closed
                            or session.generation_epoch != epoch
                            or st.overlap_active
                            or st.overlap_probe_in_flight
                            or not session.vocal_buffer.is_speaking_turn
                        ):
                            return
                        ai_spoken, ai_rem = session.vocal_buffer.get_current_and_remaining_text()
                        st.overlap_probe_in_flight = True
                    try:
                        self.kv_client.overlap_begin(ai_spoken=ai_spoken, ai_remaining=ai_rem)
                        ores = self.kv_client.overlap_push_probe(text=ev.event_tag)
                        action = str(ores.get("action", "CONTINUE") or "CONTINUE").upper()
                        p_int = float(ores.get("p_int", 0.0))
                        print(
                            f"[StreamingKV] 🔊 OVL EVENT {ev.event_tag} -> action={action} p_int={p_int:.2f}",
                            flush=True,
                        )
                        if action == "STEER" and p_int >= 0.65:
                            with session.state_lock:
                                if not session.closed and session.generation_epoch == epoch:
                                    committed, _ = session.vocal_buffer.truncate_after_current_clause()
                                    self._launch_kv_overlap_steer(
                                        session=session,
                                        epoch=epoch,
                                        committed_spoken=committed,
                                        was_held=False,
                                    )
                        elif action == "HOLD" and p_int >= 0.65:
                            with session.state_lock:
                                if not session.closed and session.generation_epoch == epoch:
                                    session.vocal_buffer.set_hold(True)
                                    session.hold_started_frame = frame_idx
                        else:
                            self.kv_client.overlap_end()
                    finally:
                        with session.state_lock:
                            st.overlap_probe_in_flight = False
            except Exception as exc:
                print(f"[StreamingKV] audio event check warning: {exc}", flush=True)
            finally:
                with session.state_lock:
                    st.non_speech_in_flight = False

        Thread(target=_ev_worker, daemon=True).start()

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
        if isinstance(backchannel_patterns, dict):
            for key in ("neutral", "empathy"):
                for w in backchannel_patterns.get(key) or []:
                    s = str(w or "").strip()
                    if s and s not in phrases_list:
                        phrases_list.append(s)
        if not phrases_list:
            phrases_list = ["はい", "ええ", "なるほど", "そうですね", "いいですね"]
        phrases = tuple(phrases_list)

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
        print(
            f"[SplitBrain] 🧠 PROVISIONAL rev={board.revision} ({board.gen_ms:.0f}ms) "
            f"intent={board.intent!r} steer={board.steer!r}",
            flush=True,
        )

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

    def _trigger_split_brain_provisional(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
    ) -> None:
        if not self.split_brain_enabled or self.thinker is None or st.sb_asr_in_flight:
            return
        pcm_snap = bytes(st.sb_pcm_16k)
        known_asr = (st.last_asr_text or st.sb_last_transcript or "").strip()
        acoustic_hint = st.sb_last_acoustic or "特記なし"
        voiced_snap = int(st.turn_voiced_frames)
        st.sb_asr_in_flight = True

        def _bg() -> None:
            try:
                transcript = known_asr
                if self.active_input_mode != "text_only" and self._sb_asr is not None and len(pcm_snap) >= 3200:
                    transcript = (self._sb_asr.transcribe_pcm_f32(pcm_snap, 16000) or "").strip() or transcript
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.turn_active:
                        return
                    if transcript:
                        st.sb_last_transcript = transcript
                if transcript and self.thinker is not None:
                    self.thinker.submit_provisional(
                        user_transcript=transcript,
                        acoustic_hint=acoustic_hint,
                        source_voiced_frames=voiced_snap,
                    )
            except Exception as exc:
                print(f"[SplitBrain] provisional bridge error: {exc}", flush=True)
            finally:
                with session.state_lock:
                    st.sb_asr_in_flight = False

        Thread(target=_bg, daemon=True).start()

    def set_vision_config(
        self,
        session: NativeAudioSessionContext,
        proactive_enabled: Optional[bool] = None,
        cooldown_sec: Optional[float] = None,
        change_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        st = self._get_kv_state(session)
        with session.state_lock:
            if proactive_enabled is not None:
                st.vision_proactive_enabled = bool(proactive_enabled)
            if cooldown_sec is not None:
                st.vision_proactive_cooldown_sec = max(3.0, float(cooldown_sec))
            if change_threshold is not None:
                st.vision_proactive_change_threshold = max(0.01, min(0.5, float(change_threshold)))
            return {
                "supports_vision": self.supports_vision,
                "proactive_enabled": st.vision_proactive_enabled,
                "cooldown_sec": st.vision_proactive_cooldown_sec,
                "change_threshold": st.vision_proactive_change_threshold,
            }

    def push_vision_frame(
        self,
        session: NativeAudioSessionContext,
        rgb_bytes: bytes,
        width: int,
        height: int,
        scene_change_score: float = 0.0,
        proactive_enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Accept a 1-FPS RGB24 frame without blocking the 80ms audio loop; optionally trigger proactive comment."""
        if not self.supports_vision:
            return {"ok": False, "supported": False, "status": "vision_unsupported"}
        st = self._get_kv_state(session)
        with session.state_lock:
            if session.closed:
                return {"ok": False, "supported": True, "status": "session_closed"}
            if proactive_enabled is not None:
                st.vision_proactive_enabled = bool(proactive_enabled)
            st.vision_frame_count += 1
            frame_count = st.vision_frame_count
            if st.vision_in_flight:
                # Coalesce bursts: keep only the newest frame so we never build a queue backlog
                st.vision_pending_frame = (rgb_bytes, int(width), int(height), float(scene_change_score))
                return {
                    "ok": True,
                    "supported": True,
                    "status": "coalesced",
                    "frame_count": frame_count,
                }
            st.vision_in_flight = True
            epoch = session.generation_epoch

        def _vision_worker(
            cur_rgb: bytes,
            cur_w: int,
            cur_h: int,
            cur_change: float,
            cur_epoch: int,
        ) -> None:
            while True:
                res: Dict[str, Any] = {}
                try:
                    res = self.kv_client.vision_update_frame(
                        rgb_bytes=cur_rgb,
                        width=cur_w,
                        height=cur_h,
                        scene_change_score=cur_change,
                    )
                except Exception as exc:
                    res = {"ok": False, "status": f"error:{exc}"}

                should_proactive = False
                proactive_epoch = cur_epoch
                with session.state_lock:
                    st.vision_last_status = str(res.get("status", "unknown"))
                    st.vision_last_kv_tokens = int(res.get("kv_tokens", 0) or 0)
                    st.vision_last_step_ms = float(res.get("step_ms", 0.0) or 0.0)

                    if not session.closed and res.get("ok") and res.get("status") in ("injected", "up_to_date"):
                        now = time.monotonic()
                        is_ai_busy = (
                            st.speak_in_flight
                            or session.vocal_buffer.is_speaking_turn
                            or (session.active_gen_thread is not None and session.active_gen_thread.is_alive())
                        )
                        if (
                            st.vision_proactive_enabled
                            and not st.vision_proactive_in_flight
                            and not st.turn_active
                            and not st.turn_probe_in_flight
                            and not st.overlap_active
                            and not is_ai_busy
                            and cur_change >= st.vision_proactive_change_threshold
                            and (now - st.vision_last_proactive_ts) >= st.vision_proactive_cooldown_sec
                            and (now - st.last_user_activity_ts) >= 6.0
                        ):
                            st.vision_proactive_in_flight = True
                            st.vision_last_proactive_ts = now
                            proactive_epoch = session.generation_epoch
                            should_proactive = True

                    nxt = st.vision_pending_frame
                    st.vision_pending_frame = None
                    if nxt is None or session.closed:
                        st.vision_in_flight = False
                        break_loop = True
                    else:
                        cur_rgb, cur_w, cur_h, cur_change = nxt
                        cur_epoch = session.generation_epoch
                        break_loop = False

                if should_proactive:
                    self._launch_kv_proactive_vision_comment(session, proactive_epoch, cur_change)

                if break_loop:
                    break

        Thread(
            target=_vision_worker,
            args=(rgb_bytes, int(width), int(height), float(scene_change_score), epoch),
            daemon=True,
        ).start()
        return {
            "ok": True,
            "supported": True,
            "status": "scheduled",
            "frame_count": frame_count,
            "last_status": st.vision_last_status,
            "last_kv_tokens": st.vision_last_kv_tokens,
            "last_step_ms": st.vision_last_step_ms,
        }

    def _launch_kv_proactive_vision_comment(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        change_score: float,
    ) -> None:
        """Stream a short proactive comment when a notable screen change occurs during idle time."""
        st = self._get_kv_state(session)

        def _proactive_worker() -> None:
            started_turn = False
            parser = ClauseStreamParser(
                first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                second_clause_min_comma_len=self.second_clause_min_comma_len,
            )

            def _event_iter() -> Iterator[LLMStreamEvent]:
                nonlocal started_turn
                for ev in self.kv_client.vision_proactive_stream(
                    max_tokens=80,
                    temperature=self.config.llm_temperature,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch or st.turn_active or st.speak_in_flight:
                            return
                    ev_type = ev.get("event")
                    if ev_type == "skipped":
                        return
                    if ev_type == "token":
                        piece = str(ev.get("text", ""))
                        if not started_turn:
                            started_turn = True
                            with session.state_lock:
                                if session.closed or session.generation_epoch != epoch or st.turn_active or st.speak_in_flight or st.overlap_active:
                                    return
                                st.current_ai_is_proactive = True
                                session.current_planned_assistant_text = ""
                                session.vocal_buffer.start_new_assistant_turn()
                            print(
                                f"[StreamingKV] 👁️ PROACTIVE_VISION (change={change_score:.3f})",
                                flush=True,
                            )
                        for parsed_ev in parser.feed(piece):
                            if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                                yield parsed_ev
                    elif ev_type == "done":
                        break
                if started_turn:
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
                print(f"[StreamingKV] proactive_vision error: {exc}", flush=True)
            finally:
                with session.state_lock:
                    st.vision_proactive_in_flight = False

        th = Thread(target=_proactive_worker, daemon=True)
        with session.state_lock:
            session.active_gen_thread = th
        th.start()

    def _get_bc_policy(self, session: NativeAudioSessionContext) -> Dict[str, Any]:
        """Compute backchannel timing/frequency limits scaled by active `turn_eagerness`."""
        eff = self._normalize_eagerness(getattr(session, "turn_eagerness", None) or self.turn_eagerness)
        is_text_only = self.active_input_mode == "text_only"
        if eff == "low":
            return {
                "eagerness": eff,
                "min_age": 30,
                "min_voiced": 16,
                "cooldown": max(self.bc_cooldown_frames, 50),
                "max_per_turn": 2,
                "allow_overlap": False,
                "direct_pb_min": 0.30,
            }
        if eff == "high":
            return {
                "eagerness": eff,
                "min_age": 10 if is_text_only else 8,
                "min_voiced": 6,
                "cooldown": max(self.bc_cooldown_frames, 20) if is_text_only else self.bc_cooldown_frames,
                "max_per_turn": 4,
                "allow_overlap": True,
                "direct_pb_min": 0.18,
            }
        # medium (default)
        return {
            "eagerness": eff,
            "min_age": 16 if is_text_only else 10,
            "min_voiced": 10 if is_text_only else 6,
            "cooldown": max(self.bc_cooldown_frames, 30) if is_text_only else self.bc_cooldown_frames,
            "max_per_turn": 3,
            "allow_overlap": True,
            "direct_pb_min": 0.22,
        }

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
        cur_sil_ms = int(st.turn_silence_frames * 80)
        recent_avoid = list(st.session_recent_bcs[-4:])
        last_bc_word = recent_avoid[-1] if recent_avoid else ""
        emitted_turn_bcs = list(st.turn_bc_texts)
        is_text_only = self.active_input_mode == "text_only"
        bc_pol = self._get_bc_policy(session)
        eff_bc_cooldown = int(bc_pol["cooldown"])
        eff_bc_min_age = int(bc_pol["min_age"])
        eff_bc_min_voiced = int(bc_pol["min_voiced"])
        eff_bc_max_turn = int(bc_pol["max_per_turn"])
        bc_tier_hint = "short" if (is_text_only and cur_sil_ms < 160) else ("empathy" if cur_sil_ms >= 160 else "auto")
        want_inline_bc = (
            self.enable_listening_backchannel
            and st.spec_bc is None
            and not st.spec_bc_in_flight
            and turn_age_frames >= eff_bc_min_age
            and st.turn_voiced_frames >= eff_bc_min_voiced
            and len(st.turn_bc_texts) < eff_bc_max_turn
            and (frame_idx - st.last_bc_frame) >= eff_bc_cooldown
        )

        def _worker() -> None:
            try:
                # 1-step probe (+ inline 2-tier BC generation when P(B) >= 0.08, zero extra KV prefill!)
                res = self.kv_client.turn_push_probe(
                    pcm_f32_bytes=pcm_bytes,
                    generate_bc=want_inline_bc,
                    silence_ms=cur_sil_ms,
                    bc_min_prob=0.08,
                    avoid_last_bc=last_bc_word,
                    avoid_words=recent_avoid,
                    emitted_bcs=emitted_turn_bcs,
                    bc_tier=bc_tier_hint,
                )
                if not res.get("probed"):
                    # In text_only mode, periodic non-speech sounds (e.g. alarm, dog bark, impact)
                    # can pass voiced VAD yet yield empty ASR. Classify them with CED-Tiny ONNX!
                    if (
                        self.active_input_mode == "text_only"
                        and self._audio_event_detector is not None
                        and self._audio_event_detector.enabled
                        and not st.last_asr_text
                        and not st.non_speech_in_flight
                        and (frame_idx - st.last_audio_event_frame) >= 20
                    ):
                        with session.state_lock:
                            ev_audio = (
                                torch.cat(st.non_speech_ring, dim=0)
                                if st.non_speech_ring
                                else chunk
                            )
                        ev_pcm = _pcm_24k_to_16k_f32_bytes(ev_audio, gain=1.0)
                        ev = self._audio_event_detector.classify_pcm_f32(ev_pcm, sample_rate=16000)
                        if ev.event_tag and not ev.is_speech:
                            with session.state_lock:
                                st.turn_active = False
                                st.turn_chunk_frames.clear()
                                st.turn_bc_texts.clear()
                                st.last_asr_text = ""
                                st.non_speech_in_flight = True
                                st.last_audio_event_frame = frame_idx
                            self.kv_client.turn_cancel()
                            self._launch_audio_event_check(
                                session=session,
                                st=st,
                                audio_24k=ev_audio,
                                epoch=epoch,
                                frame_idx=frame_idx,
                                ai_speaking=False,
                            )
                    return
                inline_bc = str(res.get("bc_text", "") or "").strip()
                inline_bc_style = str(res.get("bc_style", "natural") or "natural")
                prosody_meta = res.get("prosody") if isinstance(res.get("prosody"), dict) else {}
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.turn_active:
                        return
                    p_w = float(res.get("p_w", 0.0))
                    p_b = float(res.get("p_b", 0.0))
                    p_s = float(res.get("p_s", 0.0))
                    p_i = float(res.get("p_i", 0.0))
                    st.turn_last_p_w = p_w
                    st.turn_last_p_b = p_b
                    st.turn_last_p_s = p_s
                    st.turn_last_p_i = p_i
                    st.last_prosody = dict(prosody_meta)
                    t_lvl = str(prosody_meta.get("tension_level", "") or "").strip().lower()
                    if t_lvl in ("low", "mid", "high"):
                        st.last_user_tension = t_lvl
                    emo_ja = str(prosody_meta.get("emotion_ja", "") or "").strip()
                    if emo_ja:
                        st.last_user_emotion = emo_ja
                    cadence_drop = bool(prosody_meta.get("clause_cadence_drop", False))
                    vowel_stretch = bool(prosody_meta.get("vowel_stretch", False))
                    rising_inton = bool(prosody_meta.get("rising_intonation", False))
                    delta_bw = float(res.get("delta_bw", -6.0))
                    step_ms = float(res.get("step_ms", 0.0))
                    asr_text = str(res.get("asr_text", "") or "").strip()
                    if asr_text and asr_text != st.last_asr_text:
                        st.last_asr_text = asr_text
                        session.pending_events.put({"type": "asr_partial", "text": asr_text})
                        # If user added new words after an early sil=0/1 prefetch, invalidate stale draft
                        if (
                            (st.spec_first_clause is not None or st.spec_prefetch_in_flight)
                            and st.spec_prefetch_asr_text
                            and asr_text != st.spec_prefetch_asr_text
                        ):
                            st.spec_first_clause = None
                            st.spec_prefetch_epoch += 1

                    # Update EMA baseline for lB - lW spike detection
                    prev_ema = st.delta_bw_ema
                    if prev_ema is None:
                        st.delta_bw_ema = delta_bw
                        spike = 0.0
                    else:
                        spike = delta_bw - prev_ema
                        st.delta_bw_ema = 0.75 * prev_ema + 0.25 * delta_bw

                    # 1. Turn-End Detection ([S]): MaAI (Acoustic VAP) + LLM (Semantic)
                    eff_asr = asr_text or st.last_asr_text
                    grammar_cont = bool(eff_asr and is_continuation_utterance_text(eff_asr))
                    grammar_complete = bool(
                        eff_asr
                        and not grammar_cont
                        and (is_complete_utterance_text(eff_asr) or is_direct_question_or_command_text(eff_asr))
                    )
                    eff_eagerness = self._normalize_eagerness(
                        getattr(session, "turn_eagerness", None) or self.turn_eagerness
                    )
                    vap_p_now, vap_p_fut, vap_ready = (
                        self.vap_detector.snapshot() if self.vap_detector is not None else (0.5, 0.5, False)
                    )
                    kv_near_full = bool(res.get("kv_near_full", False))
                    has_asr_text = bool(eff_asr and eff_asr.strip())
                    should_speak = False
                    if kv_near_full and st.turn_voiced_frames >= 1:
                        should_speak = True
                    elif (st.turn_voiced_frames >= 3 or (has_asr_text and st.turn_voiced_frames >= 1)) and st.turn_silence_frames >= 1:
                        llm_ready = (
                            (p_s >= self.speak_prob_paused_threshold and p_s > p_w)
                            or ((p_s + p_b) >= 0.70 and p_w < 0.15)
                        )
                        is_short_or_direct_prompt = (not grammar_cont) and (
                            grammar_complete
                            or (st.turn_voiced_frames <= 14 and p_s >= 0.85 and p_w < 0.10)
                        )
                        if vap_ready:
                            # Pure MaAI (acoustic p_now shift) + LLM (semantic readiness).
                            # Even in eagerness='low', respond promptly to brief greetings or direct questions
                            # instead of waiting 800ms+ (keep 'low' patience focused on long/ongoing monologues).
                            vap_thr = {"low": 0.55, "medium": 0.35, "high": 0.25}[eff_eagerness]
                            fast_sil = {"low": 10, "medium": 5, "high": 3}[eff_eagerness]
                            if eff_eagerness == "low" and is_short_or_direct_prompt:
                                vap_thr = 0.35
                                fast_sil = 4
                            should_speak = (
                                (vap_p_now >= vap_thr and llm_ready)
                                or (st.turn_silence_frames >= fast_sil and p_s >= 0.70 and p_s > p_w)
                            )
                        else:
                            # Lightweight fallback when MaAI VAP is not installed
                            min_sil = {"low": 10, "medium": 3, "high": 2}[eff_eagerness]
                            if eff_eagerness == "low" and is_short_or_direct_prompt:
                                min_sil = 3
                            should_speak = (st.turn_silence_frames >= min_sil) and llm_ready

                    asr_log = f" asr={asr_text!r}" if asr_text else ""
                    vap_log = f" vap={vap_p_now:.2f}/{vap_p_fut:.2f}" if vap_ready else ""
                    pros_log = (
                        f" [{' stretch' if vowel_stretch else ''}{' drop' if cadence_drop else ''}{' rise' if rising_inton else ''}]"
                        if (vowel_stretch or cadence_drop or rising_inton)
                        else ""
                    )
                    print(
                        f"[StreamingKV] t={turn_age_frames*0.08:.2f}s rms={chunk_rms:.4f} (x{gain:.1f}) "
                        f"P(W)={p_w:.2f} P(B)={p_b:.2f} P(S)={p_s:.2f} P(I)={p_i:.2f} "
                        f"dBW={delta_bw:+.1f} sil={st.turn_silence_frames}{vap_log}{pros_log} -> "
                        f"{'SPEAK' if should_speak else 'WAIT'} ({step_ms:.0f}ms){asr_log}",
                        flush=True,
                    )

                    if should_speak:
                        final_asr = st.last_asr_text
                        st.last_asr_text = ""
                        st.last_bc_asr_tail = ""
                        if final_asr:
                            session.pending_events.put({"type": "asr_final", "text": final_asr})
                        recent_bc_copy = list(st.turn_bc_texts)
                        spec_ready = st.spec_first_clause
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                        st.spec_bc = None
                        st.spec_bc_epoch += 1
                        st.turn_active = False
                        st.speak_in_flight = True
                        st.last_user_activity_ts = time.monotonic()
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        st.delta_bw_ema = None
                        sil_frames_at_commit = int(st.turn_silence_frames)
                        self._launch_kv_speak_stream(
                            session,
                            epoch,
                            probe_ms=step_ms,
                            recent_bc=recent_bc_copy,
                            prefetched=spec_ready,
                            silence_frames=sil_frames_at_commit,
                        )
                        return

                    # 1b. Early / Pre-Silence Speculative First-Clause Prefetch (Moshi-like Latching!)
                    # Start pre-generating + TTS-synthesizing Clause 1 as soon as turn-completion cues appear
                    # (even at sil=0 while the final mora is trailing off, or at sil>=1 on 80ms micro-pause!),
                    # so SPEAK commits with ~0ms TTFA!
                    can_early_prefetch = (
                        st.spec_first_clause is None
                        and not st.spec_prefetch_in_flight
                        and st.turn_voiced_frames >= 6
                        and not vowel_stretch
                        and not grammar_cont
                        and (
                            (
                                not is_text_only
                                and (
                                    (
                                        st.turn_silence_frames >= 1
                                        and (p_s >= 0.16 or (p_s + p_b) >= 0.25 or (grammar_complete and p_s >= 0.10))
                                    )
                                    or (
                                        st.turn_silence_frames == 0
                                        and (p_s >= 0.42 or (grammar_complete and (cadence_drop or rising_inton or p_s >= 0.22)))
                                    )
                                )
                            )
                            or (
                                is_text_only
                                and (
                                    (st.turn_silence_frames >= 2 and p_s >= 0.30)
                                    or (st.turn_silence_frames >= 1 and grammar_complete and p_s >= 0.50)
                                )
                            )
                        )
                    )
                    if can_early_prefetch:
                        st.spec_prefetch_in_flight = True
                        st.spec_prefetch_epoch += 1
                        st.spec_prefetch_voiced_frames = st.turn_voiced_frames
                        st.spec_prefetch_asr_text = eff_asr
                        self._launch_kv_prefetch_first_clause(
                            session,
                            st,
                            epoch=epoch,
                            spec_epoch=st.spec_prefetch_epoch,
                            recent_bc=list(st.turn_bc_texts),
                        )

                    # 2. Pure noise/silence abort ([I]) — ONLY after silence has clearly returned
                    if (
                        p_i >= 0.90
                        and st.turn_silence_frames >= 5
                        and st.turn_voiced_frames <= 2
                        and turn_age_frames <= 12
                    ):
                        st.turn_active = False
                        st.spec_bc = None
                        st.spec_bc_epoch += 1
                        st.turn_chunk_frames.clear()
                        st.turn_bc_texts.clear()
                        st.last_bc_asr_tail = ""
                        st.delta_bw_ema = None
                        try:
                            self.kv_client.turn_cancel()
                        except Exception:
                            pass
                        return

                    # 3. Context & Prosody Driven 2-Tier Backchannel (Overlap at sil=0..1 + Expressive at sil>=2)
                    not_direct_q = not (eff_asr and is_direct_question_or_command_text(eff_asr))
                    can_bc = (
                        self.enable_listening_backchannel
                        and p_s < 0.35
                        and not_direct_q
                        and turn_age_frames >= eff_bc_min_age
                        and st.turn_voiced_frames >= eff_bc_min_voiced
                        and len(st.turn_bc_texts) < eff_bc_max_turn
                        and (frame_idx - st.last_bc_frame) >= eff_bc_cooldown
                    )
                    clean_asr = re.sub(r"\s+", "", eff_asr)
                    new_asr_seg = extract_new_segment(
                        st.last_bc_asr_tail, clean_asr
                    )
                    has_fresh_seg = (not clean_asr) or (len(new_asr_seg) >= 5)

                    in_breath_pause = 2 <= st.turn_silence_frames <= 15
                    in_overlap_window = st.turn_silence_frames <= 1

                    # (A) Zero-silence / micro-pause overlap backchannel (sil = 0..1)
                    # Scaled by eagerness ('low' disables zero-silence overlap backchannels).
                    overlap_text_cue_bc = (
                        bool(bc_pol["allow_overlap"])
                        and can_bc
                        and in_overlap_window
                        and bool(clean_asr)
                        and has_fresh_seg
                        and not vowel_stretch
                        and turn_age_frames >= max(self.bc_min_turn_frames, eff_bc_min_age)
                        and st.turn_voiced_frames >= eff_bc_min_voiced
                        and has_backchannel_cue(
                            eff_asr,
                            new_segment=new_asr_seg,
                            is_in_pause=(st.turn_silence_frames >= 1),
                        )
                        and (cadence_drop or st.turn_silence_frames == 1 or p_b >= (0.14 if is_text_only else 0.10))
                    )
                    clause_spike_bc = (
                        (not is_text_only)
                        and bool(bc_pol["allow_overlap"])
                        and can_bc
                        and not vowel_stretch
                        and turn_age_frames >= max(16, eff_bc_min_age)  # >= ~1.28s into an ongoing turn
                        and 0 <= st.turn_silence_frames <= 5
                        and (st.turn_silence_frames >= 1 or cadence_drop)
                        and (
                            (
                                p_w >= 0.50
                                and delta_bw >= (self.bc_delta_abs_min - 0.8)
                                and spike >= max(0.8, self.bc_delta_spike_min * 0.65)
                            )
                            or (p_b >= 0.28 and has_fresh_seg)
                        )
                    )

                    # (B) Breath-pause expressive context reaction (sil = 2..15)
                    direct_pb_bc = (
                        can_bc
                        and in_breath_pause
                        and has_fresh_seg
                        and turn_age_frames >= eff_bc_min_age
                        and st.turn_voiced_frames >= eff_bc_min_voiced
                        and p_b >= float(bc_pol["direct_pb_min"])
                    )
                    clause_cue_bc = (
                        can_bc
                        and in_breath_pause
                        and bool(clean_asr)
                        and has_fresh_seg
                        and p_b >= 0.06
                        and turn_age_frames >= max(self.bc_min_turn_frames, eff_bc_min_age)
                        and st.turn_voiced_frames >= eff_bc_min_voiced
                        and (
                            has_backchannel_cue(eff_asr, new_segment=new_asr_seg, is_in_pause=True)
                            or grammar_cont
                            or is_hesitation_filler_text(clean_asr)
                        )
                    )

                    fire_overlap_now = overlap_text_cue_bc or (clause_spike_bc and in_overlap_window)
                    fire_pause_now = direct_pb_bc or clause_cue_bc or (clause_spike_bc and in_breath_pause)

                    if can_bc and (in_breath_pause or fire_overlap_now) and st.spec_bc is not None:
                        self._release_spec_bc_locked(session, st, frame_idx)
                    elif (fire_overlap_now or fire_pause_now) and not st.spec_bc_in_flight:
                        st.last_bc_frame = frame_idx
                        if in_breath_pause:
                            st.turn_pause_bc_fired = True
                        avoid = list(st.session_recent_bcs[-4:])
                        tier = "short" if fire_overlap_now else "empathy"
                        reason = (
                            "overlap_clause"
                            if overlap_text_cue_bc
                            else (
                                "direct_pb"
                                if direct_pb_bc
                                else ("clause_spike" if clause_spike_bc else "clause_cue")
                            )
                        )
                        # For overlap continuers, discard overly long pregenerated text so we don't talk over user
                        pre_txt = inline_bc if (inline_bc and (tier == "empathy" or len(inline_bc) <= 6)) else None
                        self._launch_kv_backchannel(
                            session,
                            st,
                            epoch,
                            reason=reason,
                            avoid_words=avoid,
                            pregenerated_text=pre_txt,
                            pregenerated_style=inline_bc_style,
                            bc_tier=tier,
                            silence_ms=cur_sil_ms,
                        )
                    elif (
                        can_bc
                        and not in_breath_pause
                        and inline_bc
                        and len(inline_bc) <= 14
                        and st.spec_bc is None
                        and not st.spec_bc_in_flight
                        and turn_age_frames >= 8
                        and st.turn_voiced_frames >= 6
                    ):
                        # Pre-synthesize context- & tone-matched backchannel in background
                        # so it releases with ~0ms latency on the very next clause boundary or breath!
                        st.spec_bc_in_flight = True
                        st.spec_bc_epoch += 1
                        self._launch_kv_bc_tts_prefetch(
                            session,
                            st,
                            epoch=epoch,
                            bc_epoch=st.spec_bc_epoch,
                            bc_text=inline_bc,
                            bc_style=inline_bc_style,
                            created_frame=frame_idx,
                            reason="inline_prefetch",
                        )
            except Exception as exc:
                print(f"[StreamingKV] turn probe error: {exc}")
            finally:
                with session.state_lock:
                    st.turn_probe_in_flight = False

        Thread(target=_worker, daemon=True).start()

    def _release_spec_bc_locked(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        frame_idx: int,
    ) -> bool:
        """Immediately play a dynamically prefetched backchannel at a breath pause (caller holds state_lock)."""
        spec = st.spec_bc
        if spec is None:
            return False
        bc_pol = self._get_bc_policy(session)
        eff_bc_cooldown = int(bc_pol["cooldown"])
        if (
            session.closed
            or not st.turn_active
            or st.speak_in_flight
            or session.vocal_buffer.is_speaking_turn
            or st.turn_last_p_s >= 0.35
            or len(st.turn_bc_texts) >= int(bc_pol["max_per_turn"])
            or (frame_idx - st.last_bc_frame) < eff_bc_cooldown
            or (st.last_asr_text and is_direct_question_or_command_text(st.last_asr_text))
        ):
            return False
        if (frame_idx - int(spec.get("created_frame", frame_idx))) > 22:
            st.spec_bc = None
            return False
        wav = spec.get("wav")
        bc_text = str(spec.get("text", "")).strip()
        st.spec_bc = None
        if not bc_text or wav is None or wav.numel() == 0:
            return False
        st.last_bc_frame = frame_idx
        if st.turn_silence_frames >= 2:
            st.turn_pause_bc_fired = True
        if st.last_asr_text:
            clean_cur = re.sub(r"\s+", "", st.last_asr_text)
            st.last_bc_asr_tail = clean_cur[-14:] if len(clean_cur) > 14 else clean_cur
        st.turn_bc_texts.append(bc_text)
        st.session_recent_bcs.append(bc_text)
        if len(st.session_recent_bcs) > 8:
            st.session_recent_bcs = st.session_recent_bcs[-8:]
        session.vocal_buffer.enqueue_clause_waveform(
            wav * float(self.config.backchannel_gain),
            text=bc_text,
            pause_after_sec=0.0,
            is_backchannel=True,
        )
        session.pending_events.put({"type": "backchannel", "text": bc_text})
        bc_style = str(spec.get("style_name", "natural") or "natural")
        print(
            f"[StreamingKV] ★ BACKCHANNEL (spec_release/{bc_style}, 0ms) -> 「{bc_text}」",
            flush=True,
        )
        return True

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

    def _launch_kv_bc_tts_prefetch(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        bc_epoch: int,
        bc_text: str,
        created_frame: int,
        bc_style: str = "natural",
        reason: str = "inline_prefetch",
    ) -> None:
        def _bc_pf_worker() -> None:
            try:
                wav = self._synthesize_backchannel_wav(session, bc_text, style_name=bc_style)
                if wav is None or wav.numel() == 0:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.generation_epoch != epoch
                        or not st.turn_active
                        or st.speak_in_flight
                        or session.vocal_buffer.is_speaking_turn
                        or st.spec_bc_epoch != bc_epoch
                    ):
                        return
                    st.spec_bc = {
                        "text": bc_text,
                        "style_name": bc_style,
                        "wav": wav,
                        "created_frame": created_frame,
                        "reason": reason,
                    }
                    # Release immediately if user is in a breath pause OR hit a clause cadence drop!
                    if 2 <= st.turn_silence_frames <= 15 or bool(st.last_prosody.get("clause_cadence_drop")):
                        self._release_spec_bc_locked(session, st, st.last_frame_idx)
            except Exception as exc:
                print(f"[StreamingKV] bc_prefetch error: {exc}")
            finally:
                with session.state_lock:
                    st.spec_bc_in_flight = False

        Thread(target=_bc_pf_worker, daemon=True).start()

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
                        or session.vocal_buffer.is_speaking_turn
                    ):
                        return
                    if st.last_asr_text:
                        clean_cur = re.sub(r"\s+", "", st.last_asr_text)
                        st.last_bc_asr_tail = clean_cur[-14:] if len(clean_cur) > 14 else clean_cur
                    st.turn_bc_texts.append(bc_text)
                    st.session_recent_bcs.append(bc_text)
                    if len(st.session_recent_bcs) > 8:
                        st.session_recent_bcs = st.session_recent_bcs[-8:]
                    session.vocal_buffer.enqueue_clause_waveform(
                        wav * float(self.config.backchannel_gain),
                        text=bc_text,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.pending_events.put({"type": "backchannel", "text": bc_text})
                print(
                    f"[StreamingKV] ★ BACKCHANNEL ({reason}/{bc_style}, {gen_ms:.0f}ms) -> 「{bc_text}」",
                    flush=True,
                )
            except Exception as exc:
                print(f"[StreamingKV] backchannel error: {exc}")

        Thread(target=_bc_worker, daemon=True).start()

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

    @staticmethod
    def _strip_redundant_opener(clause_text: str, recent_bc: Optional[List[str]]) -> str:
        if not recent_bc:
            return clause_text
        cleaned = clause_text
        # Strip exact repetition of any backchannel uttered during this turn, while preserving
        # novel conversational openers (e.g. 「あー、それはですね、」「うーん、たしかに、」)
        for bc_item in reversed(recent_bc[-3:]):
            bc_core = re.sub(r"^\s*\[[CGENcgen]\]\s*", "", str(bc_item or "")).strip(" ！!。、,…ー〜")
            if bc_core:
                cleaned = re.sub(rf"^{re.escape(bc_core)}[！!。、,…\s]+", "", cleaned).strip()
        return cleaned or clause_text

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
        spoken = self._strip_stage_directions(self._strip_redundant_opener(txt, recent_bc))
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

    def _launch_kv_prefetch_first_clause(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        epoch: int,
        spec_epoch: int,
        recent_bc: Optional[List[str]] = None,
    ) -> None:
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
                    steer_memo=steer_memo,
                )
                raw_clause = str(res.get("first_clause", "")).strip()
                if not raw_clause:
                    return
                spoken_clause, clause_style = self._parse_prefetched_clause(
                    raw_clause, recent_bc, user_tension=st.last_user_tension
                )
                if not spoken_clause:
                    return
                wav = self.tts_backend.synthesize_clause(
                    spoken_clause,
                    session.speaker_profile,
                    style=clause_style,
                )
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
                    st.spec_first_clause = {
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
            except Exception as exc:
                print(f"[StreamingKV] prefetch error: {exc}")
            finally:
                with session.state_lock:
                    st.spec_prefetch_in_flight = False

        Thread(target=_pf_worker, daemon=True).start()

    def _launch_kv_speak_stream(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        probe_ms: float = 0.0,
        recent_bc: Optional[List[str]] = None,
        prefetched: Optional[Dict[str, Any]] = None,
        silence_frames: int = 0,
    ) -> None:
        t_start = time.perf_counter()
        st_init = self._get_kv_state(session)
        st_init.current_ai_is_proactive = False
        st_init.pending_mid_turn_reaction = ""
        st_init.mid_turn_reaction_used = False
        st_init.mid_turn_pacing_ready = False
        sb_turn_pcm = bytes(st_init.sb_pcm_16k)
        sb_turn_transcript = (st_init.sb_last_transcript or st_init.last_asr_text or "").strip()
        sb_turn_acoustic = st_init.sb_last_acoustic or "特記なし"
        sb_voiced_count = int(st_init.turn_voiced_frames)
        st_init.sb_pcm_16k.clear()
        st_init.sb_last_transcript = ""
        st_init.sb_last_acoustic = ""
        st_init.sb_last_prov_voiced = 0
        st_init.sb_pause_prov_fired = False
        st_init.sb_turn_started = False
        steer_memo_now = (
            self.thinker.get_ready_steer_memo(current_voiced_frames=sb_voiced_count)
            if self.thinker is not None
            else ""
        )
        if st_init.last_ai_turn_user_bcs:
            bc_note = f"直前のAI発話中にユーザーは「{'」「'.join(st_init.last_ai_turn_user_bcs[-3:])}」と相槌・反応していた"
            steer_memo_now = f"{bc_note} / {steer_memo_now}" if steer_memo_now else bc_note
            st_init.last_ai_turn_user_bcs.clear()

        session.current_planned_assistant_text = ""
        session.vocal_buffer.start_new_assistant_turn()

        prefill_text = ""
        prefill_is_complete = False
        first_clause_logged = False
        st_cur = self._get_kv_state(session)
        user_tension_now = st_cur.last_user_tension or "mid"
        initial_style: SpeechStyleDirective = SpeechStyleDirective.from_name(
            "natural", user_tension=user_tension_now
        )
        use_think_bridge = False
        if (
            prefetched is None
            and not steer_memo_now
            and self.thinker is not None
            and getattr(self.thinker, "enable_thinking", False)
            and self.thinker.is_thinking_active()
        ):
            clean_u = re.sub(r"[\s、。，・！？!?…ー〜,.]", "", sb_turn_transcript)
            is_trivial_turn = (
                len(clean_u) < 12
                or any(
                    k in clean_u
                    for k in ("もういい", "ストップ", "別の話", "ちょっとだけ質問", "ありがとう", "ごめん", "おはよう", "こんにちは")
                )
            )
            if not is_trivial_turn:
                use_think_bridge = True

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
                session.vocal_buffer.enqueue_clause_waveform(
                    wav_1st,
                    text=spoken_1st,
                    pause_after_sec=pause_1st,
                )
                first_clause_logged = True
                session.turn_latency_logs.append(
                    {
                        "mode": "streaming_kv_prefetched",
                        "probe_ms": round(probe_ms, 1),
                        "llm_ttft_ms": 0.0,
                        "tts_first_clause_ms": 0.0,
                        "total_ttfa_ms": round((time.perf_counter() - t_start) * 1000.0, 1),
                    }
                )
                if len(session.turn_latency_logs) > 64:
                    session.turn_latency_logs = session.turn_latency_logs[-64:]

        def _gen_worker() -> None:
            nonlocal first_clause_logged, prefill_text, steer_memo_now, initial_style
            bridge_used = False
            if use_think_bridge:
                try:
                    bres = self.kv_client.turn_think_bridge(
                        max_tokens=28,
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
                        b_wav = self.tts_backend.synthesize_clause(
                            b_txt,
                            session.speaker_profile,
                            style=b_style,
                        )
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            if b_wav is not None and b_wav.numel() > 0:
                                session.current_planned_assistant_text = b_txt
                                session.vocal_buffer.enqueue_clause_waveform(
                                    b_wav,
                                    text=b_txt,
                                    pause_after_sec=0.10,
                                )
                                prefill_text = b_txt
                                initial_style = b_style
                                bridge_used = True
                                first_clause_logged = True
                                print(
                                    f"[StreamingKV] 💭 THINK BRIDGE ({bres.get('ms', 0):.0f}ms) -> 「{b_txt}」 "
                                    "(yielding GPU to seq_id=2 Thinker...)",
                                    flush=True,
                                )
                        if bridge_used and self.thinker is not None:
                            # Wait for seq_id=2 Thinking=ON while the dynamic bridge phrase plays aloud!
                            wait_deadline = time.perf_counter() + 2.6
                            while time.perf_counter() < wait_deadline:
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

            raw_speak_stream = self.kv_client.turn_speak_stream(
                max_tokens=int(self.config.max_new_tokens),
                temperature=self.config.llm_temperature,
                recent_bc=recent_bc,
                prefill_text=prefill_text,
                prefill_is_complete=prefill_is_complete,
                steer_memo=steer_memo_now,
            )

            def _event_iter() -> Iterator[LLMStreamEvent]:
                nonlocal ttft_ms
                for ev in raw_speak_stream:
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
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
                        break
                for parsed_ev in parser.finalize():
                    if parsed_ev.kind == "clause" and parsed_ev.text.strip():
                        yield parsed_ev

            def _pace_and_check_reaction() -> Tuple[str, str]:
                """
                Playback-synced backpressure: keep vocal_buffer ahead by ~0.85-1.15s instead of
                pre-synthesizing the entire turn up front, and wake immediately if the user gives
                a mid-turn reaction (e.g. 'おー、安いね') so the next sentence weaves it in live!
                """
                st_p = self._get_kv_state(session)
                while True:
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return "abort", ""
                        if st_p.pending_mid_turn_reaction and not st_p.mid_turn_reaction_used:
                            rtxt = st_p.pending_mid_turn_reaction
                            st_p.pending_mid_turn_reaction = ""
                            st_p.mid_turn_reaction_used = True
                            return "reaction", rtxt
                    if session.vocal_buffer.buffered_turn_seconds <= 0.90:
                        return "continue", ""
                    time.sleep(0.04)

            def _stream_reaction_continuation(reaction_text: str) -> None:
                print(
                    f"[StreamingKV] 💬 MID-TURN REACTION WOVEN -> 「{reaction_text}」",
                    flush=True,
                )
                r_parser = ClauseStreamParser(
                    default_style=initial_style,
                    first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                    second_clause_min_comma_len=self.second_clause_min_comma_len,
                    comma_pause_after_sec=self.config.comma_pause_after_sec,
                )

                def _r_iter() -> Iterator[LLMStreamEvent]:
                    for rev in self.kv_client.turn_reaction_continue_stream(
                        user_reaction=reaction_text,
                        max_tokens=120,
                        temperature=self.config.llm_temperature,
                    ):
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                        if rev.get("event") == "token":
                            for pe in r_parser.feed(str(rev.get("text", ""))):
                                if pe.kind == "clause" and pe.text.strip():
                                    yield pe
                        elif rev.get("event") == "done":
                            break
                    for pe in r_parser.finalize():
                        if pe.kind == "clause" and pe.text.strip():
                            yield pe

                for rev_out in self._coalesce_post_first_clauses(
                    _r_iter(),
                    max_batch_chars=max(24, int(self.clause_batch_chars)),
                    split_on_sentence_end=True,
                ):
                    if rev_out.kind != "clause" or not rev_out.text.strip():
                        continue
                    r_clause = self._strip_stage_directions(rev_out.text.strip())
                    if not r_clause:
                        continue
                    r_subs = self._split_long_clause_for_tts(r_clause, max_chars=self.tts_max_clause_chars)
                    for r_idx, r_sub in enumerate(r_subs):
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.current_planned_assistant_text += r_sub
                        r_wav = self.tts_backend.synthesize_clause(
                            r_sub, session.speaker_profile, style=rev_out.style
                        )
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                        if r_wav is not None and r_wav.numel() > 0:
                            is_last_r = r_idx == len(r_subs) - 1
                            r_pause = rev_out.style.pause_after_sec if is_last_r else 0.14
                            session.vocal_buffer.enqueue_clause_waveform(
                                r_wav,
                                text=r_sub,
                                pause_after_sec=r_pause,
                            )

            try:
                clauses_iter = self._coalesce_post_first_clauses(
                    _event_iter(),
                    max_batch_chars=max(24, int(self.clause_batch_chars)),
                    split_on_sentence_end=True,
                )
                first_clause_seen = bool(prefetched is not None)
                weave_reaction_text = ""
                for ev_out in clauses_iter:
                    if ev_out.kind != "clause" or not ev_out.text.strip():
                        continue
                    clause_text = self._strip_stage_directions(ev_out.text.strip())
                    if not clause_text:
                        continue
                    if not first_clause_seen:
                        first_clause_seen = True
                        clause_text = self._strip_redundant_opener(clause_text, recent_bc)
                    style = ev_out.style
                    sub_clauses = self._split_long_clause_for_tts(clause_text, max_chars=self.tts_max_clause_chars)
                    for sub_idx, sub_text in enumerate(sub_clauses):
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.current_planned_assistant_text += sub_text
                        t_tts0 = time.perf_counter()
                        wav = self.tts_backend.synthesize_clause(sub_text, session.speaker_profile, style=style)
                        tts_ms = (time.perf_counter() - t_tts0) * 1000.0
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                        if wav is not None and wav.numel() > 0:
                            is_last_sub = sub_idx == len(sub_clauses) - 1
                            pause_s = style.pause_after_sec if is_last_sub else 0.14
                            session.vocal_buffer.enqueue_clause_waveform(
                                wav,
                                text=sub_text,
                                pause_after_sec=pause_s,
                            )
                            with session.state_lock:
                                self._get_kv_state(session).mid_turn_pacing_ready = True
                            if not first_clause_logged:
                                first_clause_logged = True
                                total_ms = (time.perf_counter() - t_start) * 1000.0
                                session.turn_latency_logs.append(
                                    {
                                        "mode": "streaming_kv",
                                        "probe_ms": round(probe_ms, 1),
                                        "llm_ttft_ms": round(ttft_ms, 1),
                                        "tts_first_clause_ms": round(tts_ms, 1),
                                        "total_ttfa_ms": round(total_ms, 1),
                                    }
                                )
                                if len(session.turn_latency_logs) > 64:
                                    session.turn_latency_logs = session.turn_latency_logs[-64:]

                    # Playback-synced pacing between clauses (prevents pre-baking the entire reply
                    # and allows live mid-turn user reactions like 'おー、安いね' to steer the next sentence!)
                    if session.vocal_buffer.buffered_turn_seconds > 1.15 or self._get_kv_state(session).pending_mid_turn_reaction:
                        pace_status, rtxt = _pace_and_check_reaction()
                        if pace_status == "abort":
                            return
                        if pace_status == "reaction" and rtxt:
                            weave_reaction_text = rtxt
                            break

                if weave_reaction_text:
                    if hasattr(raw_speak_stream, "close"):
                        try:
                            raw_speak_stream.close()
                        except Exception:
                            pass
                    _stream_reaction_continuation(weave_reaction_text)
            except Exception as exc:
                print(f"[StreamingKV] speak_stream error: {exc}")
            finally:
                st_cur = self._get_kv_state(session)
                with session.state_lock:
                    st_cur.speak_in_flight = False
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

        def _followup_worker() -> None:
            # Wait briefly if initial filler stream is still finishing so KV seq_id=0 stays clean
            prev_th = session.active_gen_thread
            if prev_th is not None and prev_th.is_alive() and prev_th is not threading.current_thread():
                prev_th.join(timeout=3.0)

            with session.state_lock:
                if session.closed or session.generation_epoch != epoch:
                    return
                self._get_kv_state(session).current_ai_is_proactive = False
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

    @staticmethod
    def _is_question_or_topic_text(text: str) -> bool:
        clean = re.sub(r"[\s、。，・！!…ー〜,.]", "", text or "")
        if not clean:
            return False
        if "?" in clean or "？" in clean:
            return True
        if re.search(r"(?:どう|なに|何|どこ|いつ|だれ|誰|なぜ|なんで|どれ|教えて|調べて|って|かな|ですか|ますか|いいの)", clean):
            return True
        return False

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
        st.overlap_last_asr_text = ""
        st.current_ai_is_proactive = False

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
            st.turn_active = True
            st.turn_start_frame = handoff_start
            st.turn_voiced_frames = handoff_voiced
            st.turn_silence_frames = handoff_sil
            st.turn_consec_speak_hits = 0
            st.turn_last_p_i = 0.0
            st.turn_pause_bc_fired = False
            st.delta_bw_ema = None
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

    def _launch_kv_overlap_probe(
        self,
        session: NativeAudioSessionContext,
        st: _StreamingKVState,
        chunk_24k: torch.Tensor,
        epoch: int,
        is_first: bool,
    ) -> None:
        gain = self._compute_mic_gain(session, chunk_24k)
        pcm_bytes = _pcm_24k_to_16k_f32_bytes(chunk_24k, gain=gain)
        spoken_so_far, remaining = session.vocal_buffer.get_current_and_remaining_text()
        if not remaining:
            planned = session.current_planned_assistant_text
            remaining = planned[len(spoken_so_far):] if planned.startswith(spoken_so_far) else planned
        if not remaining.strip():
            remaining = "（現在の文節をそのまま話し続けている）"

        def _ov_worker() -> None:
            try:
                if is_first:
                    self.kv_client.overlap_begin(ai_spoken=spoken_so_far, ai_remaining=remaining)
                res = self.kv_client.overlap_push_probe(pcm_f32_bytes=pcm_bytes)
                if not res.get("probed"):
                    return
                action = str(res.get("action", "CONTINUE"))
                p_int = float(res.get("p_int", 0.0))
                asr_text = str(res.get("asr_text", "") or "").strip()

                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch or not st.overlap_active:
                        return
                    if asr_text:
                        st.overlap_last_asr_text = asr_text
                    cur_asr = st.overlap_last_asr_text

                    is_bc_text = bool(cur_asr and (is_pure_user_backchannel(cur_asr) or is_user_reaction_backchannel(cur_asr)))
                    is_explicit_cue = bool(cur_asr and has_explicit_barge_in_cue(cur_asr))
                    norm_asr = re.sub(r"[\s、。，・！？!?…ー〜,.]", "", cur_asr)
                    is_substantive_text = bool(
                        norm_asr and len(norm_asr) >= 3 and not is_user_backchannel_prefix(cur_asr)
                    )
                    has_remaining_to_steer = (
                        (not st.speak_in_flight)
                        and bool(remaining.strip())
                        and remaining.strip() != "（現在の文節をそのまま話し続けている）"
                        and len(remaining.strip()) >= 10
                    )

                    yield_reason = "YIELD"
                    if is_explicit_cue:
                        action = "YIELD"
                        yield_reason = "explicit_cue"
                    elif is_bc_text:
                        action = "CONTINUE"
                    elif (
                        action in ("YIELD", "STEER", "HOLD")
                        and not is_explicit_cue
                        and norm_asr
                        and len(norm_asr) <= 3
                        and (is_user_backchannel_prefix(cur_asr) or norm_asr in ("なる", "なるほ", "へへ", "そう", "はい", "ええ", "うん"))
                        and st.overlap_voiced_frames <= 14
                    ):
                        # Short partial backchannel prefix (e.g. "なる" -> "なるほどね"): do not instant-yield!
                        action = "CONTINUE"
                    elif st.current_ai_is_proactive and (action != "CONTINUE" or is_substantive_text):
                        # Proactive vision remarks always yield immediately to real user speech
                        action = "YIELD"
                        yield_reason = "proactive_yield"
                    elif is_substantive_text and action == "HOLD":
                        action = "YIELD"
                        yield_reason = "substantive_speech"
                    elif action == "STEER":
                        # Never let STEER kill an in-flight main response (e.g. during THINK BRIDGE)
                        # or tack a late reaction onto an already-finishing turn!
                        if not has_remaining_to_steer:
                            action = "YIELD" if is_substantive_text else "CONTINUE"
                            yield_reason = "no_remaining_to_steer"
                        elif (
                            self._is_question_or_topic_text(cur_asr)
                            or (st.overlap_silence_frames == 0 and st.overlap_voiced_frames >= 10)
                        ):
                            action = "YIELD"
                            yield_reason = "steer_to_yield"

                    asr_log = f" asr={cur_asr!r}" if cur_asr else ""
                    print(
                        f"[StreamingKV] OVL action={action} p_int={p_int:.2f} "
                        f"voiced={st.overlap_voiced_frames} sil={st.overlap_silence_frames} "
                        f"hold={st.overlap_hold_frames} ({res.get('step_ms', 0.0):.0f}ms){asr_log}",
                        flush=True,
                    )

                    session.overlap_events.append(
                        {"action": action, "p_int": p_int, "step_ms": res.get("step_ms", 0.0), "asr": cur_asr}
                    )
                    if len(session.overlap_events) > 64:
                        session.overlap_events = session.overlap_events[-64:]

                    if action == "CONTINUE":
                        session.vocal_buffer.set_provisional_duck(False)
                        session.vocal_buffer.set_hold(False)
                        st.overlap_hold_frames = 0
                        st.overlap_consec_steer = 0
                        st.overlap_consec_yield = 0
                        # Only wipe accumulated overlap audio when we have a confirmed user backchannel
                        # (or non-text_only mode); in text_only mode, empty/punctuation-only early ASR
                        # chunks (e.g. '。') must NOT discard the start of a real interrupting utterance.
                        if is_bc_text or self.active_input_mode != "text_only":
                            st.overlap_voiced_frames = 0
                            st.overlap_pcm_history.clear()
                        if cur_asr:
                            is_meaningful_reaction = (
                                (not is_pure_user_backchannel(cur_asr))
                                or is_user_reaction_backchannel(cur_asr)
                                or len(norm_asr) >= 4
                            )
                            if (
                                is_meaningful_reaction
                                and not is_explicit_cue
                                and st.overlap_silence_frames >= 1
                                and st.speak_in_flight
                                and st.mid_turn_pacing_ready
                                and not st.mid_turn_reaction_used
                                and not st.pending_mid_turn_reaction
                            ):
                                st.pending_mid_turn_reaction = cur_asr
                                print(
                                    f"[StreamingKV] 💬 MID-TURN REACTION QUEUED -> 「{cur_asr}」",
                                    flush=True,
                                )
                                session.pending_events.put({"type": "user_backchannel", "text": f"💬 {cur_asr}"})
                            elif is_bc_text or is_meaningful_reaction:
                                if not st.last_ai_turn_user_bcs or st.last_ai_turn_user_bcs[-1] != cur_asr:
                                    st.last_ai_turn_user_bcs.append(cur_asr)
                                    if len(st.last_ai_turn_user_bcs) > 4:
                                        st.last_ai_turn_user_bcs = st.last_ai_turn_user_bcs[-4:]
                                session.pending_events.put({"type": "user_backchannel", "text": cur_asr})
                    elif action == "HOLD":
                        # Always allow at least one HOLD cycle so the LLM can inspect the next chunk
                        # (e.g. 'な' -> 'なるほどね' resolves to CONTINUE instead of premature YIELD).
                        is_bc_prefix = bool(cur_asr and is_user_backchannel_prefix(cur_asr))
                        if (
                            not is_bc_prefix
                            and (
                                st.overlap_hold_frames >= self.overlap_max_hold_frames
                                or (st.overlap_hold_frames >= 2 and st.overlap_voiced_frames >= self.overlap_yield_voiced_frames)
                            )
                        ):
                            self._trigger_yield_and_handoff(session, st, reason="hold_escalate")
                        else:
                            session.vocal_buffer.set_hold(True)
                            session.hold_started_frame = session.frame_index
                    elif action == "YIELD":
                        st.overlap_consec_yield += 1
                        immediate_yield = (
                            yield_reason != "YIELD"
                            or p_int >= 0.85
                            or st.overlap_consec_yield >= 2
                            or st.overlap_hold_frames > 0
                        )
                        if immediate_yield:
                            self._trigger_yield_and_handoff(session, st, reason=yield_reason)
                        elif p_int >= 0.45:
                            # Early listening mute (~0.48s) so AI stops talking over user while confirming next chunk
                            session.vocal_buffer.set_hold(True)
                            session.hold_started_frame = session.frame_index
                        else:
                            session.vocal_buffer.set_provisional_duck(True, duck_gain=self.overlap_duck_gain)
                    elif action == "STEER":
                        st.overlap_consec_steer += 1
                        if p_int >= 0.72 or st.overlap_consec_steer >= 2:
                            was_held = session.vocal_buffer.is_held
                            st.overlap_active = False
                            st.overlap_chunk_frames.clear()
                            st.overlap_pcm_history.clear()
                            st.overlap_voiced_frames = 0
                            st.overlap_hold_frames = 0
                            st.overlap_last_asr_text = ""
                            st.current_ai_is_proactive = False
                            session.generation_epoch += 1
                            steer_epoch = session.generation_epoch
                            self._launch_kv_steer_stream(session, steer_epoch, drop_current_clause=was_held)
                        elif p_int >= 0.45:
                            # Early listening mute so AI doesn't talk over the user's steering request
                            session.vocal_buffer.set_hold(True)
                            session.hold_started_frame = session.frame_index
            except Exception as exc:
                print(f"[StreamingKV] overlap probe error: {exc}")
            finally:
                with session.state_lock:
                    st.overlap_probe_in_flight = False

        th = Thread(target=_ov_worker, daemon=True)
        session.overlap_thread = th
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
            )
            truncated = False
            committed_before_steer = ""
            steered_parts: List[str] = []

            def _apply_steer_cut() -> str:
                session.vocal_buffer.set_provisional_duck(False)
                if drop_current_clause or session.vocal_buffer.is_held:
                    # Never resume a mid-word held clause fragment (e.g. "いい...景色だね")
                    _, spoken = session.vocal_buffer.interrupt_barge_in()
                    return spoken
                session.vocal_buffer.set_hold(False)
                committed, _ = session.vocal_buffer.truncate_after_current_clause()
                return committed

            try:
                for ev in self.kv_client.overlap_steer_stream(
                    max_tokens=int(self.config.max_new_tokens),
                    temperature=self.config.llm_temperature,
                ):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    if ev.get("event") == "token":
                        for pe in parser.feed(str(ev.get("text", ""))):
                            if pe.kind == "clause" and pe.text.strip():
                                sub_clauses = self._split_long_clause_for_tts(
                                    pe.text.strip(), max_chars=self.tts_max_clause_chars
                                )
                                for sub_idx, clause_txt in enumerate(sub_clauses):
                                    wav = self.tts_backend.synthesize_clause(
                                        clause_txt, session.speaker_profile, style=pe.style
                                    )
                                    if wav is not None and wav.numel() > 0:
                                        with session.state_lock:
                                            if session.closed or session.generation_epoch != epoch:
                                                return
                                            if not truncated:
                                                committed_before_steer = _apply_steer_cut()
                                                session.current_planned_assistant_text = clause_txt
                                                truncated = True
                                            else:
                                                session.current_planned_assistant_text += clause_txt
                                            steered_parts.append(clause_txt)
                                            pause_s = (
                                                pe.style.pause_after_sec
                                                if sub_idx == len(sub_clauses) - 1
                                                else 0.14
                                            )
                                            session.vocal_buffer.enqueue_clause_waveform(
                                                wav,
                                                text=clause_txt,
                                                pause_after_sec=pause_s,
                                            )
                    elif ev.get("event") == "done":
                        break
                for pe in parser.finalize():
                    if pe.kind == "clause" and pe.text.strip():
                        sub_clauses = self._split_long_clause_for_tts(
                            pe.text.strip(), max_chars=self.tts_max_clause_chars
                        )
                        for sub_idx, clause_txt in enumerate(sub_clauses):
                            wav = self.tts_backend.synthesize_clause(
                                clause_txt, session.speaker_profile, style=pe.style
                            )
                            if wav is not None and wav.numel() > 0:
                                with session.state_lock:
                                    if session.closed or session.generation_epoch != epoch:
                                        return
                                    if not truncated:
                                        committed_before_steer = _apply_steer_cut()
                                        session.current_planned_assistant_text = clause_txt
                                        truncated = True
                                    else:
                                        session.current_planned_assistant_text += clause_txt
                                    steered_parts.append(clause_txt)
                                    pause_s = (
                                        pe.style.pause_after_sec
                                        if sub_idx == len(sub_clauses) - 1
                                        else 0.14
                                    )
                                    session.vocal_buffer.enqueue_clause_waveform(
                                        wav,
                                        text=clause_txt,
                                        pause_after_sec=pause_s,
                                    )
                steered_full = "".join(steered_parts).strip()
                if steered_full:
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
        st = self._get_kv_state(session)
        session.frame_index += 1
        frame_idx = session.frame_index

        ai_speaking = session.vocal_buffer.is_speaking_turn
        is_voiced, _rms = session.vad.step(f1d, ai_speaking=ai_speaking)

        # Parallel non-speech audio event lane (CED-Tiny ONNX, 0 MB VRAM, ~3ms)
        if self._audio_event_detector is not None and self._audio_event_detector.enabled:
            with session.state_lock:
                st.non_speech_ring.append(f1d)
                if len(st.non_speech_ring) > 10:  # 800ms rolling window
                    st.non_speech_ring = st.non_speech_ring[-10:]
                if is_voiced:
                    st.non_speech_burst_frames = 0
                    st.non_speech_silence_frames = 0
                elif _rms >= 0.024:
                    st.non_speech_burst_frames += 1
                    st.non_speech_silence_frames = 0
                elif st.non_speech_burst_frames > 0:
                    st.non_speech_silence_frames += 1

                ready_ev = (
                    st.non_speech_burst_frames >= 1
                    and (st.non_speech_burst_frames >= 4 or st.non_speech_silence_frames >= 2)
                    and not st.non_speech_in_flight
                    and not st.turn_active
                    and not st.speak_in_flight
                    and not st.overlap_active
                    and not st.overlap_probe_in_flight
                    and (frame_idx - st.last_audio_event_frame) >= 25  # 2.0s cooldown
                )
                if ready_ev:
                    ev_audio = torch.cat(st.non_speech_ring, dim=0)
                    st.non_speech_burst_frames = 0
                    st.non_speech_silence_frames = 0
                    st.non_speech_in_flight = True
                    st.last_audio_event_frame = frame_idx
                    ev_epoch = session.generation_epoch
                    self._launch_audio_event_check(
                        session=session,
                        st=st,
                        audio_24k=ev_audio,
                        epoch=ev_epoch,
                        frame_idx=frame_idx,
                        ai_speaking=ai_speaking,
                    )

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

            if ai_speaking:
                # --- AI IS SPEAKING: Overlap Control on seq_id=1 ---
                if st.turn_active:
                    # Preserve any user speech buffered while LLM+TTS was generating
                    # so a subsequent YIELD hands it off to seq_id=0 without dropping words!
                    if st.turn_chunk_frames:
                        st.overlap_pcm_history.extend(st.turn_chunk_frames)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]
                    st.turn_active = False
                    st.spec_bc = None
                    st.spec_bc_epoch += 1
                    st.turn_chunk_frames.clear()
                    Thread(target=self.kv_client.turn_cancel, daemon=True).start()

                if session.vocal_buffer.is_held:
                    st.overlap_hold_frames += 1
                else:
                    st.overlap_hold_frames = 0

                if is_voiced:
                    st.overlap_silence_frames = 0
                    st.overlap_voiced_frames += 1
                    st.overlap_chunk_frames.append(f1d)
                    if st.overlap_active:
                        st.overlap_pcm_history.append(f1d)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]

                    # Never leave AI stuck mid-word in HOLD while user keeps speaking:
                    # cleanly YIELD and hand off full user speech to main turn (seq_id=0).
                    if (
                        st.overlap_active
                        and session.vocal_buffer.is_held
                        and st.overlap_hold_frames >= self.overlap_max_hold_frames
                    ):
                        fade_frame_override, _ = self._trigger_yield_and_handoff(
                            session, st, reason="hold_timeout_voiced", emit_pending_event=False
                        )
                        barge_in_triggered = True
                    elif not st.overlap_active and len(st.overlap_chunk_frames) >= self.overlap_start_voiced_frames:
                        st.overlap_active = True
                        st.overlap_start_frame = frame_idx - len(st.overlap_chunk_frames)
                        st.overlap_last_asr_text = ""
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
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=True)
                    elif st.overlap_active and not st.overlap_probe_in_flight and len(st.overlap_chunk_frames) >= self.chunk_frames:
                        chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                        st.overlap_chunk_frames.clear()
                        st.overlap_probe_in_flight = True
                        self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=False)
                else:
                    if st.overlap_active:
                        st.overlap_silence_frames += 1
                        st.overlap_chunk_frames.append(f1d)
                        st.overlap_pcm_history.append(f1d)
                        if len(st.overlap_pcm_history) > 50:
                            st.overlap_pcm_history = st.overlap_pcm_history[-50:]
                        # Flush one trailing chunk if silence follows overlap speech
                        if not st.overlap_probe_in_flight and len(st.overlap_chunk_frames) >= self.chunk_frames:
                            chunk = torch.cat(st.overlap_chunk_frames, dim=0)
                            st.overlap_chunk_frames.clear()
                            st.overlap_probe_in_flight = True
                            self._launch_kv_overlap_probe(session, st, chunk, epoch, is_first=False)
                        if st.overlap_silence_frames >= self.hold_auto_resume_silence_frames:
                            had_real_speech = (
                                st.overlap_voiced_frames >= 5
                                or (
                                    bool(st.overlap_last_asr_text)
                                    and not is_pure_user_backchannel(st.overlap_last_asr_text)
                                )
                            )
                            if session.vocal_buffer.is_held and had_real_speech:
                                # User actually spoke while AI was held -> never resume mid-word!
                                fade_frame_override, _ = self._trigger_yield_and_handoff(
                                    session, st, reason="hold_silence_yield", emit_pending_event=False
                                )
                                barge_in_triggered = True
                            else:
                                session.vocal_buffer.set_hold(False)
                                session.vocal_buffer.set_provisional_duck(False)
                                st.overlap_active = False
                                st.overlap_chunk_frames.clear()
                                st.overlap_pcm_history.clear()
                                st.overlap_voiced_frames = 0
                                st.overlap_hold_frames = 0
                                st.overlap_last_asr_text = ""
                                Thread(target=self.kv_client.overlap_end, daemon=True).start()
                    else:
                        st.overlap_chunk_frames.clear()
                        st.overlap_voiced_frames = 0
            else:
                # --- AI IS SILENT: Continuous Context Turn Monitoring on seq_id=0 ---
                if st.overlap_active or st.overlap_chunk_frames:
                    # Hand off any non-backchannel user speech captured right as AI finished speaking
                    # so short replies like "お願い" spoken over AI's tail are NEVER dropped!
                    ov_asr = (st.overlap_last_asr_text or "").strip()
                    ov_is_pure_bc = bool(ov_asr and is_pure_user_backchannel(ov_asr))
                    handoff_frames = (
                        list(st.overlap_pcm_history) if st.overlap_pcm_history else list(st.overlap_chunk_frames)
                    )
                    if len(handoff_frames) > 50:
                        handoff_frames = handoff_frames[-50:]
                    should_handoff = (
                        (not st.turn_active)
                        and (not st.speak_in_flight)
                        and bool(handoff_frames)
                        and (not ov_is_pure_bc)
                        and (st.overlap_voiced_frames >= 2 or bool(ov_asr))
                    )
                    if should_handoff:
                        st.turn_active = True
                        st.turn_start_frame = st.overlap_start_frame or frame_idx
                        st.turn_voiced_frames = max(int(st.overlap_voiced_frames), 2)
                        st.turn_silence_frames = int(st.overlap_silence_frames)
                        st.turn_consec_speak_hits = 0
                        st.turn_last_p_i = 0.0
                        st.turn_pause_bc_fired = False
                        st.delta_bw_ema = None
                        st.turn_chunk_frames = handoff_frames
                        st.last_asr_text = ov_asr
                        st.last_user_activity_ts = time.monotonic()
                    was_ov_active = st.overlap_active
                    st.overlap_active = False
                    st.overlap_chunk_frames.clear()
                    st.overlap_pcm_history.clear()
                    st.overlap_voiced_frames = 0
                    st.overlap_hold_frames = 0
                    st.overlap_last_asr_text = ""
                    if was_ov_active:
                        Thread(target=self.kv_client.overlap_end, daemon=True).start()
                st.current_ai_is_proactive = False

                if is_voiced and not st.speak_in_flight:
                    st.last_user_activity_ts = time.monotonic()
                    st.turn_silence_frames = 0
                    st.turn_pause_bc_fired = False
                    # Smoothly soft-duck any currently playing overlapping backchannel so user speech stays foregrounded
                    if session.vocal_buffer.is_playing_backchannel_only:
                        session.vocal_buffer.soft_duck_backchannel(
                            duck_gain=float(getattr(self.config, "backchannel_soft_duck_gain", 0.74))
                        )
                    if not st.turn_active:
                        st.turn_active = True
                        st.turn_start_frame = frame_idx
                        st.turn_voiced_frames = 0
                        st.turn_consec_speak_hits = 0
                        st.turn_last_p_i = 0.0
                        st.last_bc_asr_tail = ""
                        st.last_prosody.clear()
                        st.delta_bw_ema = None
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
                        st.spec_first_clause = None
                        st.spec_prefetch_epoch += 1
                elif st.turn_active:
                    st.turn_silence_frames += 1
                    st.turn_chunk_frames.append(f1d)
                    # Expire stale speculative backchannel if older than ~1.76s
                    if st.spec_bc is not None and (frame_idx - int(st.spec_bc.get("created_frame", frame_idx))) > 22:
                        st.spec_bc = None
                    # 1) 80ms-precision instant release of dynamically prefetched backchannel on micro-pause / breath!
                    released_spec = False
                    if 1 <= st.turn_silence_frames <= 15 and st.spec_bc is not None:
                        if st.turn_silence_frames >= 2 or bool(st.last_prosody.get("clause_cadence_drop")):
                            released_spec = self._release_spec_bc_locked(session, st, frame_idx)
                    # 2) Fallback 80ms-precision pause-sync expressive backchannel if no speculative BC was prefetched
                    is_text_only_step = self.active_input_mode == "text_only"
                    bc_pol_step = self._get_bc_policy(session)
                    eff_step_bc_cooldown = int(bc_pol_step["cooldown"])
                    if (
                        not released_spec
                        and not st.spec_bc_in_flight
                        and self.enable_listening_backchannel
                        and st.turn_silence_frames in (2, 3)
                        and not st.turn_pause_bc_fired
                        and st.turn_voiced_frames >= int(bc_pol_step["min_voiced"])
                        and len(st.turn_bc_texts) < int(bc_pol_step["max_per_turn"])
                        and (frame_idx - st.turn_start_frame) >= int(bc_pol_step["min_age"])
                        and (
                            (st.turn_last_p_w + st.turn_last_p_b) >= 0.62
                            or st.turn_last_p_b >= 0.16
                            or (
                                st.last_asr_text
                                and (
                                    is_continuation_utterance_text(st.last_asr_text)
                                    or is_hesitation_filler_text(st.last_asr_text)
                                )
                            )
                        )
                        and st.turn_last_p_s < 0.28
                        and not bool(st.last_prosody.get("vowel_stretch"))
                        and not (st.last_asr_text and is_direct_question_or_command_text(st.last_asr_text))
                        and (frame_idx - st.last_bc_frame) >= eff_step_bc_cooldown
                    ):
                        st.turn_pause_bc_fired = True
                        st.last_bc_frame = frame_idx
                        avoid = list(st.session_recent_bcs[-4:])
                        self._launch_kv_backchannel(
                            session,
                            st,
                            epoch,
                            reason="pause_sync_80ms",
                            avoid_words=avoid,
                            bc_tier="short" if is_text_only_step else "empathy",
                            silence_ms=int(st.turn_silence_frames * 80),
                        )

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
                    st.spec_bc = None
                    st.spec_bc_epoch += 1
                    st.turn_chunk_frames.clear()
                    st.turn_bc_texts.clear()
                    st.last_asr_text = ""
                    st.last_bc_asr_tail = ""
                    st.delta_bw_ema = None
                    Thread(target=self.kv_client.turn_cancel, daemon=True).start()

                # Flush immediately at sil==1 (when P(S)>=0.85) or sil==2 (160ms end-of-speech boundary)
                # even for short 1-2 voiced-frame replies ("はい", "お願い") so ASR finalizes immediately!
                ready_for_probe = len(st.turn_chunk_frames) >= self.chunk_frames or (
                    (
                        st.turn_silence_frames == 2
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
                    chunk = torch.cat(st.turn_chunk_frames, dim=0)
                    st.turn_chunk_frames.clear()
                    st.turn_probe_in_flight = True
                    turn_age = frame_idx - st.turn_start_frame
                    if self.split_brain_enabled and self.thinker is not None:
                        if not st.sb_turn_started:
                            st.sb_turn_started = True
                            st.sb_pcm_16k.clear()
                            st.sb_last_transcript = ""
                            st.sb_last_prov_voiced = 0
                            st.sb_pause_prov_fired = False
                            self._sb_prosody.reset_turn()
                            self.thinker.begin_user_turn()
                        pcm16_b = _pcm_24k_to_16k_f32_bytes(chunk, gain=self._compute_mic_gain(session, chunk))
                        if pcm16_b:
                            st.sb_pcm_16k.extend(pcm16_b)
                            psnap = self._sb_prosody.update(pcm16_b)
                            if psnap.tone_hint:
                                st.sb_last_acoustic = psnap.tone_hint
                        # Trigger provisional Thinker job every ~2.2s of continuous speech or at 320ms breath pause
                        if st.turn_voiced_frames >= 12:
                            if (st.turn_voiced_frames - st.sb_last_prov_voiced) >= 28:
                                st.sb_last_prov_voiced = st.turn_voiced_frames
                                self._trigger_split_brain_provisional(session, st, epoch)
                            elif st.turn_silence_frames >= 4 and not st.sb_pause_prov_fired and st.turn_last_p_s < 0.65:
                                st.sb_pause_prov_fired = True
                                self._trigger_split_brain_provisional(session, st, epoch)
                    self._launch_kv_turn_probe(session, st, chunk, epoch, turn_age, frame_idx)

                # Safety fallback: if user actually spoke and then stopped for 1.6s without P(S) firing,
                # commit & speak instead of silently discarding! Only cancel if noise/non-speech.
                if st.turn_active and not st.turn_probe_in_flight and not st.overlap_sync_in_flight and st.turn_silence_frames >= 20:
                    recent_bc_copy = list(st.turn_bc_texts)
                    spec_ready = st.spec_first_clause
                    st.spec_first_clause = None
                    st.spec_prefetch_epoch += 1
                    st.spec_bc = None
                    st.spec_bc_epoch += 1
                    st.turn_active = False
                    st.turn_chunk_frames.clear()
                    st.turn_bc_texts.clear()
                    st.delta_bw_ema = None
                    # Safety fallback: in text_only mode, never commit empty ASR as speech!
                    # Instead check if it was a non-speech audio event, else cancel cleanly.
                    can_safety_commit = (
                        (st.turn_voiced_frames >= 4 or (self.active_input_mode == "text_only" and bool(st.last_asr_text.strip())))
                        and st.turn_last_p_i < 0.95
                        and (self.active_input_mode != "text_only" or bool(st.last_asr_text.strip()))
                    )
                    if can_safety_commit:
                        st.speak_in_flight = True
                        st.last_user_activity_ts = time.monotonic()
                        final_asr = st.last_asr_text
                        st.last_asr_text = ""
                        if final_asr:
                            session.pending_events.put({"type": "asr_final", "text": final_asr})
                        print(
                            f"[StreamingKV] safety-commit after 1.6s silence (voiced={st.turn_voiced_frames})",
                            flush=True,
                        )
                        self._launch_kv_speak_stream(
                            session,
                            epoch,
                            probe_ms=0.0,
                            recent_bc=recent_bc_copy,
                            prefetched=spec_ready,
                        )
                    else:
                        st.last_asr_text = ""
                        Thread(target=self.kv_client.turn_cancel, daemon=True).start()
                        if (
                            self.active_input_mode == "text_only"
                            and self._audio_event_detector is not None
                            and self._audio_event_detector.enabled
                            and not st.non_speech_in_flight
                            and st.non_speech_ring
                            and (frame_idx - st.last_audio_event_frame) >= 20
                        ):
                            ev_audio = torch.cat(st.non_speech_ring, dim=0)
                            st.non_speech_in_flight = True
                            st.last_audio_event_frame = frame_idx
                            self._launch_audio_event_check(
                                session=session,
                                st=st,
                                audio_24k=ev_audio,
                                epoch=epoch,
                                frame_idx=frame_idx,
                                ai_speaking=False,
                            )

        # Pop 80ms audio frame from vocal cord buffer (or return 5ms fade-out frame on YIELD)
        if barge_in_triggered and fade_frame_override is not None:
            if self.vap_detector is not None:
                self.vap_detector.push_frame_24k(f1d.detach().cpu().numpy())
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
        if self.vap_detector is not None:
            self.vap_detector.push_frame_24k(f1d.detach().cpu().numpy())
        res_out = NativeFrameStepResult(
            frame_index=frame_idx,
            ai_pcm_frame=ai_pcm,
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

    @staticmethod
    def _normalize_eagerness(value: Optional[str]) -> str:
        v = str(value or "medium").strip().lower()
        if v in ("low", "medium", "high"):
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

        if hasattr(self.tts_backend, "send_style_instructions_with_ref"):
            self.tts_backend.send_style_instructions_with_ref = bool(
                self.config.tts.send_style_instructions_with_ref
            )
        if self.kv_brain is not None:
            self.kv_brain.enable_prosody = bool(self.config.audio.enable_prosody)
        if not self.is_mock:
            self.split_brain_enabled = bool(self.config.thinker.enabled and self.thinker is not None)
            if self.thinker is not None:
                self.thinker.enable_thinking = bool(self.config.thinker.enable_thinking)
                self.thinker.provisional_think_tokens = int(self.config.thinker.provisional_think_tokens)
                self.thinker.committed_think_tokens = int(self.config.thinker.committed_think_tokens)

    def close(self) -> None:
        if self.vap_detector is not None:
            try:
                self.vap_detector.close()
            except Exception:
                pass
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
