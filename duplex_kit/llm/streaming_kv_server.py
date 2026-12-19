"""
Model-Agnostic Streaming KV Full-Duplex Brain & Keep-Alive HTTP/SSE Server.

Uses the 2-layer adapter architecture:
  - Layer 1 (`kv_driver.py`): C/C++ ABI shim (`duplex_kv_shim`) or direct ctypes fallback
    over `llama` + `mtmd`, transparently handling both stateful streaming audio encoders
    (`mtmd_audio_stream`) and non-causal re-encode audio encoders.
  - Layer 2 (`kv_profiles.py`): GGUF metadata auto-detection + per-family model profiles
    (chat templates, audio markers, thinking-block suppression, and calibration thresholds).

Can be used either:
  - In-process directly from `StreamingKVDuplexEngine(kv_brain=brain)` (zero HTTP/base64 overhead)
  - As a standalone Keep-Alive HTTP/SSE server (`python -m duplex_kit.llm.streaming_kv_server`)
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
import re
import socket
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

try:
    from duplex_kit.llm.kv_driver import BaseKVDriver, KVInputMode, create_kv_driver
    from duplex_kit.llm.kv_profiles import (
        ModelKVProfile,
        ThoughtStreamFilter,
        resolve_model_profile,
    )
except ModuleNotFoundError:
    _LLM_DIR = str(Path(__file__).resolve().parent)
    if _LLM_DIR not in sys.path:
        sys.path.insert(0, _LLM_DIR)
    from kv_driver import BaseKVDriver, KVInputMode, create_kv_driver  # type: ignore
    from kv_profiles import (  # type: ignore
        ModelKVProfile,
        ThoughtStreamFilter,
        resolve_model_profile,
    )

_LOCAL_APP_DATA = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "DuplexKit"
DEFAULT_ROCM_BIN = os.environ.get("DUPLEX_ROCM_BIN", r"C:\Program Files\AMD\ROCm\7.2\bin")
DEFAULT_LLAMA_DIR = os.environ.get("DUPLEX_LLAMA_DIR", str(_LOCAL_APP_DATA / "llama-rocm"))
DEFAULT_MODEL_4B = os.environ.get("DUPLEX_MODEL_4B", str(_LOCAL_APP_DATA / "models" / "gemma-4-E4B-it-Q8_0.gguf"))
DEFAULT_MMPROJ_4B = os.environ.get("DUPLEX_MMPROJ_4B", str(_LOCAL_APP_DATA / "models" / "mmproj-gemma-4-E4B-it-BF16.gguf"))
DEFAULT_MODEL_12B = os.environ.get("DUPLEX_MODEL_12B", str(_LOCAL_APP_DATA / "models" / "gemma-4-12b-it-Q4_K_M.gguf"))
DEFAULT_MMPROJ_12B = os.environ.get("DUPLEX_MMPROJ_12B", str(_LOCAL_APP_DATA / "models" / "mmproj-gemma-4-12b-it-BF16.gguf"))


# ---------------------------------------------------------------------------
# System Prompts (V1 proven optimal for W/S separation + lB-lW spike)
# ---------------------------------------------------------------------------
TURN_SYSTEM_TEMPLATE = """{persona_prompt}

あなたはリアルタイム全二重音声対話AIです。ユーザーの音声が少しずつ届きます。
今の時点で自分がどう振る舞うべきかを、先頭の1文字タグだけで即座に判定してください。

タグの定義:
- [W] まだユーザーが話している途中、または接続表現・言い淀み（「〜んだけど」「〜て」「えーっと」等）の途中で続きを待つべき。
- [B] ユーザーの話は続いているが、今ちょうど自然な相槌（「うん」「なるほど」「へえ」等）を短く挟むと心地よい切れ目。
- [S] ユーザーの発話・質問が文脈的にも語尾的にも完結した。すぐに応答本文を話し始めるべき。
- [I] 無音やノイズのみで発話がない。

出力ルール:
- [B] を選んだら直後に「」で囲んだ2〜5文字の短い相槌1語だけを出す（例: [B]「うん」 / [B]「なるほど」 / [B]「へえ！」）。
- [S] を選んだら直後に「」で囲んだ、話し言葉として自然で簡潔な日本語の応答（1〜3文）だけを出力する（例: [S]「こんにちは！今日はどうされましたか？」）。思考過程や説明文は一切書かない。"""


def _format_tools_prompt_section(tools: Optional[List[Dict[str, Any]]]) -> str:
    if not tools:
        return ""
    lines = [
        "",
        "利用可能な外部ツール:",
    ]
    for t in tools:
        name = str(t.get("name", "")).strip()
        desc = str(t.get("description", "")).strip()
        params = json.dumps(t.get("parameters", {}), ensure_ascii=False)
        if name:
            lines.append(f"- {name}: {desc} / 引数JSON: {params}")
    lines.extend(
        [
            "",
            "ツール呼び出しルール:",
            "- ユーザーが天気予報などリアルタイム情報や外部ツールの実行を求めた場合のみ、[S]「...」の中で最初に短い一言（例: ちょっと調べてみますね！）を言った直後に `<tool_call>{\"name\": \"ツール名\", \"arguments\": {...}}</tool_call>` を出力する。",
            "- 例: [S]「ちょっと調べてみますね！<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"location\": \"東京\"}}</tool_call>」",
            "- 通常の雑談やツールが不要な質問では絶対に `<tool_call>` を出力しない。",
        ]
    )
    return "\n".join(lines)


class _ToolCallStreamInterceptor:
    """
    Separates spoken text from `<tool_call>{...}</tool_call>` inside a streaming response.
    Text before `<tool_call>` is emitted immediately for zero-latency TTS;
    once `</tool_call>` closes, emits a parsed tool_call dict.
    """

    _OPEN = "<tool_call>"
    _CLOSE = "</tool_call>"

    def __init__(self) -> None:
        self._buf: str = ""
        self._in_call: bool = False
        self._call_buf: str = ""
        self.parsed_calls: List[Dict[str, Any]] = []

    def feed(self, text: str) -> Tuple[str, List[Dict[str, Any]]]:
        if not text:
            return "", []
        emitted_parts: List[str] = []
        new_calls: List[Dict[str, Any]] = []

        if self._in_call:
            self._call_buf += text
        else:
            self._buf += text

        while True:
            if not self._in_call:
                idx = self._buf.find(self._OPEN)
                if idx != -1:
                    if idx > 0:
                        emitted_parts.append(self._buf[:idx])
                    self._call_buf = self._buf[idx + len(self._OPEN) :]
                    self._buf = ""
                    self._in_call = True
                    continue
                # Hold back any suffix that could be a partial "<tool_call>" prefix
                hold = 0
                max_k = min(len(self._buf), len(self._OPEN) - 1)
                for k in range(max_k, 0, -1):
                    if self._OPEN.startswith(self._buf[-k:]):
                        hold = k
                        break
                if hold > 0:
                    safe = self._buf[:-hold]
                    if safe:
                        emitted_parts.append(safe)
                    self._buf = self._buf[-hold:]
                else:
                    if self._buf:
                        emitted_parts.append(self._buf)
                        self._buf = ""
                break
            else:
                end_idx = self._call_buf.find(self._CLOSE)
                if end_idx == -1:
                    break
                raw_json = self._call_buf[:end_idx].strip()
                rest = self._call_buf[end_idx + len(self._CLOSE) :]
                self._call_buf = ""
                self._in_call = False
                parsed = self._parse_tool_json(raw_json)
                if parsed is not None:
                    self.parsed_calls.append(parsed)
                    new_calls.append(parsed)
                if rest:
                    self._buf += rest
                    continue
                break

        return "".join(emitted_parts), new_calls

    def flush(self) -> Tuple[str, List[Dict[str, Any]]]:
        new_calls: List[Dict[str, Any]] = []
        if self._in_call and self._call_buf.strip():
            parsed = self._parse_tool_json(self._call_buf.strip())
            if parsed is not None:
                self.parsed_calls.append(parsed)
                new_calls.append(parsed)
            self._call_buf = ""
            self._in_call = False
        rem = self._buf
        self._buf = ""
        return rem, new_calls

    @staticmethod
    def _parse_tool_json(raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None
        s = raw.strip()
        # Extract outermost JSON object if extra characters surround it
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            s = m.group(0)
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        name = str(obj.get("name", "")).strip()
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if not isinstance(args, dict):
            args = {}
        if not name:
            return None
        return {"name": name, "arguments": args}

OVERLAP_SYSTEM_PROMPT = """あなたは全二重音声対話AIのオーバーラップ制御器です。
AIが現在発話している最中に、ユーザーの音声がリアルタイムに少しずつ入ってきます。
AIがすでに話した内容と、これから話す予定の内容、そして入ってきたユーザー音声をもとに、今とるべき行動を先頭1文字タグで即座に選んでください。

タグの定義:
- [C] CONTINUE: ユーザーの声は相槌（「うん」「なるほど」「へえ」「はい」等）・笑い・物音・無音のみ。AIは中断せずそのまま話し続ける。
- [H] HOLD: ユーザーが何か言いかけている途中（「あ、」「えっと」「ちょっと…」等）。AIは一時停止して続きを聞く。
- [Y] YIELD: 明確な制止・ストップ要求（「待って」「止めて」「いや、」等）や本格的な話の割り込み開始。AIは即停止してターンを譲る。
- [T] STEER: ユーザーの感想・質問・要望・話題転換がもう聞き取れた。直後に自然な軌道修正の応答文を1〜2文で続ける。

[T] を選んだ場合のみ、直後に「」で囲んだ軌道修正の日本語応答（1〜2文）だけを出力してください（例: [T]「あ、わかりました！カフェの話題に戻しましょう。」）。思考過程や説明文は一切書かないでください。"""


# ---------------------------------------------------------------------------
# Strategy Layer: Capability-Driven Turn Input Feeders (Audio vs ASR->Text)
# ---------------------------------------------------------------------------
class _BaseTurnInputFeeder:
    """Mode-specific turn input strategy selected automatically from caps.input_mode."""

    def begin_turn(self, seq_id: int, start_pos: int, step_ms: int, open_prefix: str) -> int:
        raise NotImplementedError

    def push_and_sync(
        self,
        seq_id: int,
        current_pos: int,
        pcm_f32_bytes: bytes = b"",
        text: Optional[str] = None,
    ) -> Tuple[int, int, Dict[str, Any]]:
        """Returns (new_pos, n_emitted_or_changed, extra_meta)."""
        raise NotImplementedError

    def end_turn(self, seq_id: int) -> None:
        raise NotImplementedError

    def last_text(self, seq_id: int) -> str:
        return ""


class _AudioTurnInputFeeder(_BaseTurnInputFeeder):
    """Handles AUDIO_STREAM (Gemma 4) and AUDIO_BATCH (non-streaming audio encoder)."""

    def __init__(self, driver: BaseKVDriver):
        self.driver = driver

    def begin_turn(self, seq_id: int, start_pos: int, step_ms: int, open_prefix: str) -> int:
        return self.driver.audio_begin(
            seq_id=seq_id,
            start_pos=start_pos,
            step_ms=step_ms,
            audio_open_prefix=open_prefix,
        )

    def push_and_sync(
        self,
        seq_id: int,
        current_pos: int,
        pcm_f32_bytes: bytes = b"",
        text: Optional[str] = None,
    ) -> Tuple[int, int, Dict[str, Any]]:
        new_pos, n_rows = self.driver.audio_push_and_sync(
            seq_id=seq_id,
            pcm_f32_bytes=pcm_f32_bytes,
            current_pos=current_pos,
        )
        return new_pos, n_rows, {}

    def end_turn(self, seq_id: int) -> None:
        self.driver.audio_end(seq_id)


class _TextTurnInputFeeder(_BaseTurnInputFeeder):
    """Handles TEXT_ONLY mode (Streaming ASR -> LCP incremental Text KV)."""

    def __init__(
        self,
        driver: BaseKVDriver,
        sample_rate: int = 16000,
        asr_transcribe_fn: Optional[Callable[[bytes, int], str]] = None,
    ):
        self.driver = driver
        self.sample_rate = int(sample_rate or 16000)
        self.asr_transcribe_fn = asr_transcribe_fn
        self._pcm_accum: Dict[int, bytearray] = {}
        self._last_texts: Dict[int, str] = {}

    def begin_turn(self, seq_id: int, start_pos: int, step_ms: int, open_prefix: str) -> int:
        self._pcm_accum[seq_id] = bytearray()
        self._last_texts[seq_id] = ""
        return self.driver.text_begin(
            seq_id=seq_id,
            start_pos=start_pos,
            text_open_prefix=open_prefix,
        )

    def push_and_sync(
        self,
        seq_id: int,
        current_pos: int,
        pcm_f32_bytes: bytes = b"",
        text: Optional[str] = None,
    ) -> Tuple[int, int, Dict[str, Any]]:
        resolved_text = text
        if resolved_text is None:
            if pcm_f32_bytes:
                buf = self._pcm_accum.setdefault(seq_id, bytearray())
                buf.extend(pcm_f32_bytes)
            if self.asr_transcribe_fn is None:
                raise RuntimeError(
                    "TEXT_ONLY mode requires either explicit `text` input or an `asr_transcribe_fn`."
                )
            acc = bytes(self._pcm_accum.get(seq_id, b""))
            resolved_text = (self.asr_transcribe_fn(acc, self.sample_rate) or "").strip()
        else:
            resolved_text = resolved_text.strip()

        if not resolved_text:
            return current_pos, 0, {"asr_text": "", "n_reused": 0, "n_decoded": 0}

        new_pos, n_reused, n_decoded = self.driver.text_sync(
            seq_id=seq_id,
            text=resolved_text,
            current_pos=current_pos,
        )
        self._last_texts[seq_id] = resolved_text
        # Report positive rows whenever we have non-empty text so Logit Probe runs even if
        # ASR hypothesis stabilized (n_decoded == 0) and caller wants to re-probe.
        n_rows = n_decoded if n_decoded > 0 else max(1, n_reused)
        return new_pos, n_rows, {
            "asr_text": resolved_text,
            "n_reused": int(n_reused),
            "n_decoded": int(n_decoded),
        }

    def end_turn(self, seq_id: int) -> None:
        self.driver.text_end(seq_id)
        self._pcm_accum.pop(seq_id, None)

    def last_text(self, seq_id: int) -> str:
        return self._last_texts.get(seq_id, "")


# ---------------------------------------------------------------------------
# Core Model-Agnostic Streaming KV Brain
# ---------------------------------------------------------------------------
class StreamingKVBrain:
    def __init__(
        self,
        model_path: str = "",
        mmproj_path: str = "",
        llama_dir: str = DEFAULT_LLAMA_DIR,
        rocm_bin: str = DEFAULT_ROCM_BIN,
        n_ctx: int = 6144,
        verbose: bool = False,
        profile_name: str = "auto",
        profile_json_path: str = "",
        shim_path: str = "",
        prefer_c_shim: bool = True,
        driver: Optional[BaseKVDriver] = None,
        profile: Optional[ModelKVProfile] = None,
        n_seq_max: int = 2,
        seq_main: int = 0,
        seq_ovl: int = 1,
        driver_lock: Optional[threading.RLock] = None,
        owns_driver: bool = True,
        asr_transcribe_fn: Optional[Callable[[bytes, int], str]] = None,
        asr_model_dir: str = "",
    ):
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.n_ctx = int(n_ctx)
        self._n_seq_max = int(n_seq_max)
        self._seq_main = int(seq_main)
        self._seq_ovl = int(seq_ovl)
        self._owns_driver = bool(owns_driver and driver is None)
        self._lock = driver_lock if driver_lock is not None else threading.RLock()

        t0 = time.perf_counter()
        if driver is not None:
            self.driver = driver
        else:
            extra_dirs = [rocm_bin] if rocm_bin and os.path.isdir(rocm_bin) else []
            self.driver = create_kv_driver(
                model_path=model_path,
                mmproj_path=mmproj_path,
                llama_dir=llama_dir,
                extra_dll_dirs=extra_dirs,
                shim_path=shim_path,
                prefer_c_shim=prefer_c_shim,
                n_ctx=n_ctx,
                n_seq_max=self._n_seq_max,
                n_gpu_layers=99,
                swa_full=True,
                verbose=verbose,
            )

        self.caps = self.driver.capabilities()
        if not self.caps.supports_partial_rollback:
            raise RuntimeError(
                f"Model '{self.caps.model_name or model_path}' (arch={self.caps.architecture}) "
                "does not support partial KV rollback (llama_memory_seq_rm). "
                "Pure Recurrent/SSM models require state-snapshot mode, which is not yet enabled."
            )

        self.profile = profile or resolve_model_profile(
            self.caps,
            model_path=model_path,
            profile_name=profile_name,
            profile_json_path=profile_json_path,
        )

        self.sample_rate = self.caps.sample_rate
        self.input_mode = self.caps.input_mode
        self.support_stream = (self.input_mode == KVInputMode.AUDIO_STREAM)
        self.is_text_only = (self.input_mode == KVInputMode.TEXT_ONLY)
        self._asr_engine: Optional[Any] = None

        if self.is_text_only:
            resolved_asr_fn = asr_transcribe_fn
            if resolved_asr_fn is None:
                try:
                    from duplex_kit.audio.sherpa_streaming_asr import (
                        SherpaSenseVoiceASR,
                        find_default_asr_model_dir,
                    )
                    if find_default_asr_model_dir(asr_model_dir) is not None:
                        self._asr_engine = SherpaSenseVoiceASR(model_dir=asr_model_dir)
                        resolved_asr_fn = self._asr_engine
                except Exception as exc:
                    print(f"[StreamingKVBrain] Auto-ASR init skipped: {exc}")
            self._feeder: _BaseTurnInputFeeder = _TextTurnInputFeeder(
                self.driver,
                sample_rate=self.sample_rate,
                asr_transcribe_fn=resolved_asr_fn,
            )
        else:
            self._feeder = _AudioTurnInputFeeder(self.driver)

        # Resolve single-token tag IDs from the active model's tokenizer
        self.turn_tags = self._resolve_tag_tokens(self.profile.turn_tag_chars, ("W", "B", "S", "I"))
        self.overlap_tags = self._resolve_tag_tokens(self.profile.overlap_tag_chars, ("C", "H", "Y", "T"))
        self.close_bracket_quote_tokens = self.driver.tokenize(
            f"{self.profile.probe_close_bracket}{self.profile.quote_open}",
            add_special=False,
            parse_special=False,
        )
        self.probe_tokens = self.driver.tokenize(
            self.profile.probe_suffix(self.support_stream),
            add_special=False,
            parse_special=True,
        )
        self.turn_end_tokens = self.driver.tokenize(
            self.profile.assistant_suffix,
            add_special=False,
            parse_special=True,
        )

        # Session state
        self.persona_prompt: str = "あなたは明るく親しみやすい日本語の音声対話AIです。"
        self.tools_schema: List[Dict[str, Any]] = []
        # TEXT_ONLY + fast CPU ASR uses snappy streaming cadence (240ms) rather than heavy audio re-encode (480ms)
        self.step_ms: int = self.profile.effective_step_ms(self.support_stream or self.is_text_only)
        self.pos0_sys: int = 0
        self.pos0_turn_start: int = 0
        self.pos0_ai_start: int = 0
        self.pos0: int = 0
        self.turn_audio_open: bool = False
        self.turn_history: List[Tuple[str, str]] = []
        self._speak_abort_event = threading.Event()
        self._steer_abort_event = threading.Event()
        self._speak_gen_id: int = 0

        self.pos1_sys: int = 0
        self.pos1: int = 0
        self.overlap_active: bool = False

        # Warmup & initialize default session
        self.reset_session(self.persona_prompt, step_ms=self.step_ms)
        if not self.is_text_only:
            self.driver.warmup_audio(step_ms=self.step_ms)
        print(
            f"[StreamingKVBrain] ready in {(time.perf_counter()-t0)*1000:.0f} ms | "
            f"driver={self.caps.driver_name} profile={self.profile.name} "
            f"input_mode={self.input_mode} sr={self.sample_rate} n_ctx={self.n_ctx} "
            f"arch={self.caps.architecture or 'unknown'}"
        )

    def _resolve_tag_tokens(
        self,
        tag_chars: Tuple[str, str, str, str],
        canonical_keys: Tuple[str, str, str, str],
    ) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for key, ch in zip(canonical_keys, tag_chars):
            toks = self.driver.tokenize(ch, add_special=False, parse_special=False)
            if not toks:
                raise RuntimeError(f"Tokenizer returned empty tokens for probe tag '{ch}'")
            out[key] = toks[0]
        return out

    def get_profile_info(self) -> Dict[str, Any]:
        return {
            "profile": self.profile.name,
            "driver": self.caps.driver_name,
            "architecture": self.caps.architecture,
            "model_name": self.caps.model_name or os.path.basename(self.model_path),
            "input_mode": self.input_mode,
            "sample_rate": self.sample_rate,
            "supports_audio_stream": self.support_stream,
            "supports_partial_rollback": self.caps.supports_partial_rollback,
            "step_ms": self.step_ms,
            "calibration": self.profile.calibration.to_dict(),
        }

    def _compact_seq0_history(self, keep_recent_turns: int = 6) -> None:
        """Compact seq_id=self._seq_main by replacing old audio KV with recent text-only turns (~15ms)."""
        self.driver.seq_rm(self._seq_main, self.pos0_sys, -1)
        self.pos0 = self.pos0_sys
        self.pos0_turn_start = self.pos0_sys
        self.pos0_ai_start = self.pos0_sys
        self.turn_audio_open = False
        self._feeder.end_turn(self._seq_main)

        recent = self.turn_history[-keep_recent_turns:] if keep_recent_turns > 0 else []
        if not recent:
            return
        hist_parts: List[str] = []
        s_tag = self.profile.turn_tag_chars[2]
        for u_txt, a_txt in recent:
            u_clean = (u_txt or "（ユーザー発話）").strip()
            a_clean = (a_txt or "").strip()
            if not a_clean:
                continue
            hist_parts.append(
                self.profile.format_user_text_turn(u_clean)
                + self.profile.format_assistant_turn(s_tag, a_clean)
            )
        if hist_parts:
            toks = self.driver.tokenize("".join(hist_parts), add_special=False, parse_special=True)
            max_hist_toks = max(256, self.n_ctx // 3)
            if len(toks) > max_hist_toks:
                toks = toks[-max_hist_toks:]
            self.pos0 = self.driver.decode_tokens(toks, self.pos0, seq_id=self._seq_main, need_last_logit=False)
            self.pos0_turn_start = self.pos0
            self.pos0_ai_start = self.pos0
            self.turn_history = list(recent)

    def _ensure_kv_headroom(self, needed: int = 512) -> None:
        soft_limit = self.n_ctx - max(1024, needed + 512)
        hard_limit = self.n_ctx - max(384, needed + 128)
        if not self.turn_audio_open and self.pos0 >= soft_limit:
            self._compact_seq0_history(keep_recent_turns=6)
        elif self.pos0 >= hard_limit:
            self._compact_seq0_history(keep_recent_turns=4)

    # ------------------------------------------------------------------
    # Public RPC / In-Process Operations
    # ------------------------------------------------------------------
    def reset_session(
        self,
        persona_prompt: Optional[str] = None,
        step_ms: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        self._speak_abort_event.set()
        self._steer_abort_event.set()
        with self._lock:
            self._speak_abort_event.clear()
            self._steer_abort_event.clear()
            if persona_prompt:
                self.persona_prompt = persona_prompt
            if tools is not None:
                self.tools_schema = list(tools)
            self.step_ms = self.profile.effective_step_ms(
                self.support_stream or self.is_text_only, requested_step_ms=step_ms
            )
            self._feeder.end_turn(self._seq_main)
            self._feeder.end_turn(self._seq_ovl)
            self.overlap_active = False
            self.turn_audio_open = False
            self.turn_history.clear()

            if self._owns_driver and self._n_seq_max <= 2 and self._seq_main == 0 and self._seq_ovl == 1:
                self.driver.memory_clear()
            else:
                self.driver.seq_rm(self._seq_main, 0, -1)
                self.driver.seq_rm(self._seq_ovl, 0, -1)

            sys0_text = TURN_SYSTEM_TEMPLATE.format(persona_prompt=self.persona_prompt) + _format_tools_prompt_section(
                self.tools_schema
            )
            sys0 = self.profile.format_system_turn(sys0_text)
            tok0 = self.driver.tokenize(
                sys0, add_special=self.profile.add_bos_on_system, parse_special=True
            )
            self.pos0_sys = self.driver.decode_tokens(tok0, 0, seq_id=self._seq_main, need_last_logit=False)
            self.pos0_turn_start = self.pos0_sys
            self.pos0_ai_start = self.pos0_sys
            self.pos0 = self.pos0_sys

            sys1 = self.profile.format_system_turn(OVERLAP_SYSTEM_PROMPT)
            tok1 = self.driver.tokenize(
                sys1, add_special=self.profile.add_bos_on_system, parse_special=True
            )
            self.pos1_sys = self.driver.decode_tokens(tok1, 0, seq_id=self._seq_ovl, need_last_logit=False)
            self.pos1 = self.pos1_sys

            return {
                "ok": True,
                "pos0_sys": self.pos0_sys,
                "pos1_sys": self.pos1_sys,
                "step_ms": self.step_ms,
                "sample_rate": self.sample_rate,
                "profile": self.profile.name,
                "input_mode": self.input_mode,
                "supports_audio_stream": self.support_stream,
                "calibration": self.profile.calibration.to_dict(),
            }

    def turn_push_probe(
        self,
        pcm_f32_bytes: bytes = b"",
        generate_bc: bool = False,
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            self._ensure_kv_headroom(needed=256)

            if not self.turn_audio_open:
                self._speak_gen_id += 1
                self.pos0_turn_start = self.pos0
                open_prefix = (
                    self.profile.user_text_open()
                    if self.is_text_only
                    else self.profile.user_audio_open(self.support_stream)
                )
                self.pos0 = self._feeder.begin_turn(
                    seq_id=self._seq_main,
                    start_pos=self.pos0,
                    step_ms=self.step_ms,
                    open_prefix=open_prefix,
                )
                self.turn_audio_open = True

            self.pos0, n_rows, extra_meta = self._feeder.push_and_sync(
                seq_id=self._seq_main,
                current_pos=self.pos0,
                pcm_f32_bytes=pcm_f32_bytes,
                text=text,
            )
            if n_rows <= 0:
                res_empty: Dict[str, Any] = {
                    "probed": False,
                    "n_rows": int(n_rows),
                    "step_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                res_empty.update(extra_meta)
                return res_empty

            pos_before_probe = self.pos0
            pos_after_probe = self.driver.decode_tokens(
                self.probe_tokens, pos_before_probe, seq_id=self._seq_main, need_last_logit=True
            )
            logits_map = self.driver.get_logits_subset(list(self.turn_tags.values()))
            raw = {k: logits_map[tid] for k, tid in self.turn_tags.items()}
            mv = max(raw.values())
            exps = {k: math.exp(v - mv) for k, v in raw.items()}
            z = sum(exps.values())
            probs = {k: exps[k] / z for k in raw}
            delta_bw = raw["B"] - raw["W"]
            delta_sw = raw["S"] - raw["W"]

            bc_text = ""
            if generate_bc and probs["S"] < 0.55:
                p_b = self.driver.decode_tokens(
                    [self.turn_tags["B"]] + self.close_bracket_quote_tokens,
                    pos_after_probe,
                    seq_id=self._seq_main,
                    need_last_logit=True,
                )
                pieces: List[str] = []
                for _ in range(6):
                    tid = self.driver.sample_next(temperature=0.0)
                    if self.driver.is_eog(tid):
                        break
                    piece = self.driver.token_to_piece(tid)
                    pieces.append(piece)
                    if any(s in piece for s in (self.profile.quote_close, "\n", "。", "[", "<")):
                        break
                    p_b = self.driver.decode_tokens([tid], p_b, seq_id=self._seq_main, need_last_logit=True)
                raw_bc = "".join(pieces).strip()
                for sep in (self.profile.quote_close, "\n", "[", "<", "。"):
                    if sep and sep in raw_bc:
                        raw_bc = raw_bc.split(sep, 1)[0]
                bc_text = raw_bc.strip(f" {self.profile.quote_open}{self.profile.quote_close}、,")

            # Roll back probe suffix (+ any BC tokens) so audio KV remains contiguous
            self.driver.seq_rm(self._seq_main, pos_before_probe, -1)
            self.pos0 = pos_before_probe

            out: Dict[str, Any] = {
                "probed": True,
                "n_rows": int(n_rows),
                "pos0": self.pos0,
                "p_w": round(probs["W"], 4),
                "p_b": round(probs["B"], 4),
                "p_s": round(probs["S"], 4),
                "p_i": round(probs["I"], 4),
                "delta_bw": round(delta_bw, 3),
                "delta_sw": round(delta_sw, 3),
                "bc_text": bc_text,
                "step_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            out.update(extra_meta)
            return out

    def turn_generate_backchannel(self, avoid_words: Optional[List[str]] = None) -> Dict[str, Any]:
        """Generate a 1-word context-appropriate backchannel directly from current seq_id=self._seq_main KV, then rollback."""
        with self._lock:
            t0 = time.perf_counter()
            if not self.turn_audio_open:
                return {"ok": False, "bc_text": "", "gen_ms": 0.0}

            pos_before = self.pos0
            avoid = [w.strip(" ！!。") for w in (avoid_words or []) if w.strip()]
            b_tag_char = self.profile.turn_tag_chars[1]
            if avoid:
                avoid_str = "・".join(dict.fromkeys(avoid[-3:]))
                note = (
                    f"（直前に使った「{avoid_str}」は避け、文脈に合う別の自然な短い相槌1語"
                    f"（うん・なるほど・そっか・いいね・すごい等）だけを出す）"
                )
                cue = self.profile.forced_tag_suffix(b_tag_char, self.support_stream, extra_user_note=note)
                bc_prefix = self.driver.tokenize(cue, add_special=False, parse_special=True)
                p_b = self.driver.decode_tokens(bc_prefix, pos_before, seq_id=self._seq_main, need_last_logit=True)
            else:
                p_b = self.driver.decode_tokens(self.probe_tokens, pos_before, seq_id=self._seq_main, need_last_logit=False)
                p_b = self.driver.decode_tokens(
                    [self.turn_tags["B"]] + self.close_bracket_quote_tokens,
                    p_b,
                    seq_id=self._seq_main,
                    need_last_logit=True,
                )
            pieces: List[str] = []
            for _ in range(6):
                tid = self.driver.sample_next(temperature=0.65, top_k=16)
                if self.driver.is_eog(tid):
                    break
                piece = self.driver.token_to_piece(tid)
                pieces.append(piece)
                if any(s in piece for s in (self.profile.quote_close, "\n", "。", "[", "<")):
                    break
                p_b = self.driver.decode_tokens([tid], p_b, seq_id=self._seq_main, need_last_logit=True)

            self.driver.seq_rm(self._seq_main, pos_before, -1)
            self.pos0 = pos_before

            raw_bc = "".join(pieces).strip()
            for sep in (self.profile.quote_close, "\n", "[", "<", "。"):
                if sep and sep in raw_bc:
                    raw_bc = raw_bc.split(sep, 1)[0]
            bc_text = raw_bc.strip(f" {self.profile.quote_open}{self.profile.quote_close}、,")
            return {
                "ok": bool(bc_text),
                "bc_text": bc_text,
                "gen_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def turn_prefetch_first_clause(
        self,
        recent_bc: Optional[List[str]] = None,
        temperature: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Speculatively generate only the 1st clause from seq_id=self._seq_main KV, then immediately rollback."""
        temp = self.profile.calibration.default_temperature if temperature is None else float(temperature)
        top_k = self.profile.calibration.default_top_k
        with self._lock:
            t0 = time.perf_counter()
            if not self.turn_audio_open:
                return {"ok": False, "first_clause": "", "gen_ms": 0.0}

            pos_before = self.pos0
            clean_bc = [w.strip() for w in (recent_bc or []) if w.strip()]
            s_tag_char = self.profile.turn_tag_chars[2]
            if clean_bc:
                last_bc = clean_bc[-1]
                note = (
                    f"（今しがた相槌「{last_bc}」を打った直後なので、"
                    f"冒頭に「わあ」「へえ」「うん」等の感嘆詞を重ねず自然に本題から返答する）"
                )
                cue = self.profile.forced_tag_suffix(s_tag_char, self.support_stream, extra_user_note=note)
                p = self.driver.decode_tokens(
                    self.driver.tokenize(cue, add_special=False, parse_special=True),
                    pos_before,
                    seq_id=self._seq_main,
                    need_last_logit=True,
                )
            else:
                p = self.driver.decode_tokens(self.probe_tokens, pos_before, seq_id=self._seq_main, need_last_logit=False)
                p = self.driver.decode_tokens(
                    [self.turn_tags["S"]] + self.close_bracket_quote_tokens,
                    p,
                    seq_id=self._seq_main,
                    need_last_logit=True,
                )

            pieces: List[str] = []
            closed_quote = False
            for _ in range(28):
                tid = self.driver.sample_next(temperature=temp, top_k=top_k)
                if self.driver.is_eog(tid):
                    closed_quote = True
                    break
                piece = self.driver.token_to_piece(tid)
                if "<tool_call" in piece or "<" in piece and "<tool" in ("".join(pieces) + piece):
                    break
                if self.profile.quote_close and self.profile.quote_close in piece:
                    before_q = piece.split(self.profile.quote_close, 1)[0]
                    if before_q:
                        pieces.append(before_q)
                    closed_quote = True
                    break
                pieces.append(piece)
                joined = "".join(pieces)
                if any(s in piece for s in ("。", "！", "？", "!", "?")) and len(joined.strip()) >= 6:
                    break
                if "、" in piece and len(joined.strip()) >= 10:
                    break
                p = self.driver.decode_tokens([tid], p, seq_id=self._seq_main, need_last_logit=True)

            self.driver.seq_rm(self._seq_main, pos_before, -1)
            self.pos0 = pos_before

            clause = "".join(pieces).strip().lstrip(self.profile.quote_open)
            return {
                "ok": bool(clause),
                "first_clause": clause,
                "is_complete": closed_quote,
                "gen_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def turn_cancel(self) -> Dict[str, Any]:
        with self._lock:
            self._feeder.end_turn(self._seq_main)
            if self.turn_audio_open:
                self.driver.seq_rm(self._seq_main, self.pos0_turn_start, -1)
                self.pos0 = self.pos0_turn_start
                self.turn_audio_open = False
            return {"ok": True, "pos0": self.pos0}

    def turn_speak_stream(
        self,
        max_tokens: int = 180,
        temperature: Optional[float] = None,
        recent_bc: Optional[List[str]] = None,
        prefill_text: str = "",
        prefill_is_complete: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        temp = self.profile.calibration.default_temperature if temperature is None else float(temperature)
        top_k = self.profile.calibration.default_top_k
        s_tag_char = self.profile.turn_tag_chars[2]

        with self._lock:
            self._speak_abort_event.set()
            self._speak_gen_id += 1
            my_gen_id = self._speak_gen_id
            self._speak_abort_event.clear()
            user_turn_text = self._feeder.last_text(self._seq_main) or "（ユーザー発話）"
            self._feeder.end_turn(self._seq_main)
            if not self.turn_audio_open:
                yield {"event": "done", "text": "", "ttft_ms": 0.0}
                return

            self.pos0_ai_start = self.pos0
            clean_bc = [w.strip() for w in (recent_bc or []) if w.strip()]
            if clean_bc:
                last_bc = clean_bc[-1]
                note = (
                    f"（今しがた相槌「{last_bc}」を打った直後なので、"
                    f"冒頭に「わあ」「へえ」「うん」等の感嘆詞を重ねず自然に本題から返答する）"
                )
                cue = self.profile.forced_tag_suffix(
                    s_tag_char,
                    self.support_stream,
                    extra_user_note=note,
                    prefill_text=prefill_text,
                )
                speak_prefix = self.driver.tokenize(cue, add_special=False, parse_special=True)
                self.pos0 = self.driver.decode_tokens(
                    speak_prefix, self.pos0, seq_id=self._seq_main, need_last_logit=not prefill_is_complete
                )
            else:
                self.pos0 = self.driver.decode_tokens(
                    self.probe_tokens, self.pos0, seq_id=self._seq_main, need_last_logit=False
                )
                tail_toks = [self.turn_tags["S"]] + self.close_bracket_quote_tokens
                if prefill_text:
                    tail_toks += self.driver.tokenize(prefill_text, add_special=False, parse_special=False)
                self.pos0 = self.driver.decode_tokens(
                    tail_toks, self.pos0, seq_id=self._seq_main, need_last_logit=not prefill_is_complete
                )
            self.turn_audio_open = False

            if prefill_is_complete:
                self.pos0 = self.driver.decode_tokens(
                    self.turn_end_tokens, self.pos0, seq_id=self._seq_main, need_last_logit=False
                )
                self.pos0_turn_start = self.pos0
                if prefill_text.strip():
                    self.turn_history.append((user_turn_text, prefill_text.strip()))
                    if len(self.turn_history) > 16:
                        self.turn_history = self.turn_history[-16:]
                yield {"event": "done", "text": "", "ttft_ms": 0.0, "pos0": self.pos0}
                return

            next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

        filt = ThoughtStreamFilter(self.profile, expected_tag=s_tag_char)
        tc_interceptor = _ToolCallStreamInterceptor()
        first_tok_ms: Optional[float] = None
        emitted_parts: List[str] = []
        tool_calls_emitted: List[Dict[str, Any]] = []
        aborted = False

        for _ in range(max_tokens):
            if self._speak_abort_event.is_set() or self._speak_gen_id != my_gen_id:
                aborted = True
                break
            tid = next_tid
            if self.driver.is_eog(tid):
                break
            piece = self.driver.token_to_piece(tid)

            with self._lock:
                if self._speak_abort_event.is_set() or self._speak_gen_id != my_gen_id:
                    aborted = True
                    break
                self.pos0 = self.driver.decode_tokens([tid], self.pos0, seq_id=self._seq_main, need_last_logit=True)
                next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

            out_text, should_stop = filt.feed(piece)
            if out_text:
                spoken_chunk, new_calls = tc_interceptor.feed(out_text)
                if spoken_chunk:
                    if first_tok_ms is None:
                        first_tok_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    emitted_parts.append(spoken_chunk)
                    yield {"event": "token", "text": spoken_chunk, "ttft_ms": first_tok_ms}
                for tc in new_calls:
                    tool_calls_emitted.append(tc)
                    yield {"event": "tool_call", "name": tc["name"], "arguments": tc["arguments"]}
                    should_stop = True
            if should_stop:
                break

        rem_spoken, rem_calls = tc_interceptor.flush()
        if rem_spoken and not aborted:
            if first_tok_ms is None:
                first_tok_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            emitted_parts.append(rem_spoken)
            yield {"event": "token", "text": rem_spoken, "ttft_ms": first_tok_ms}
        for tc in rem_calls:
            tool_calls_emitted.append(tc)
            yield {"event": "tool_call", "name": tc["name"], "arguments": tc["arguments"]}

        full_emitted = (prefill_text + "".join(emitted_parts)).strip()
        with self._lock:
            if not aborted and not self._speak_abort_event.is_set() and self._speak_gen_id == my_gen_id:
                self.pos0 = self.driver.decode_tokens(
                    self.turn_end_tokens, self.pos0, seq_id=self._seq_main, need_last_logit=False
                )
                self.pos0_turn_start = self.pos0
                if full_emitted:
                    self.turn_history.append((user_turn_text, full_emitted))
                    if len(self.turn_history) > 16:
                        self.turn_history = self.turn_history[-16:]
                self._ensure_kv_headroom(needed=512)
            pos0_snap = self.pos0
        yield {
            "event": "done",
            "text": "".join(emitted_parts).strip(),
            "tool_calls": tool_calls_emitted,
            "ttft_ms": first_tok_ms or 0.0,
            "pos0": pos0_snap,
            "aborted": aborted,
        }

    def turn_tool_result_stream(
        self,
        tool_name: str,
        result_json: str,
        max_tokens: int = 160,
        temperature: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Inject a completed tool result into seq_id=0 KV and stream the spoken report."""
        t0 = time.perf_counter()
        temp = self.profile.calibration.default_temperature if temperature is None else float(temperature)
        top_k = self.profile.calibration.default_top_k
        s_tag_char = self.profile.turn_tag_chars[2]

        with self._lock:
            self._speak_abort_event.set()
            self._speak_gen_id += 1
            my_gen_id = self._speak_gen_id
            self._speak_abort_event.clear()
            self._ensure_kv_headroom(needed=384)
            if self.turn_audio_open:
                self._feeder.end_turn(self._seq_main)
                self.driver.seq_rm(self._seq_main, self.pos0_turn_start, -1)
                self.pos0 = self.pos0_turn_start
                self.turn_audio_open = False

            self.pos0_ai_start = self.pos0
            tool_msg = (
                f"[ツール実行結果: {tool_name}]\n{result_json}\n"
                f"この結果をもとに、話し言葉で分かりやすく簡潔にユーザーへ報告してください。"
                f"（<tool_call> は出力しないでください）"
            )
            prompt_str = (
                self.profile.format_user_text_turn(tool_msg)
                + f"{self.profile.assistant_prefix}{self.profile.thought_suppress_prefix}"
                + f"{self.profile.probe_open_bracket}{s_tag_char}{self.profile.probe_close_bracket}{self.profile.quote_open}"
            )
            toks = self.driver.tokenize(prompt_str, add_special=False, parse_special=True)
            self.pos0 = self.driver.decode_tokens(toks, self.pos0, seq_id=self._seq_main, need_last_logit=True)
            next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

        filt = ThoughtStreamFilter(self.profile, expected_tag=s_tag_char)
        first_tok_ms: Optional[float] = None
        emitted_parts: List[str] = []
        aborted = False

        for _ in range(max_tokens):
            if self._speak_abort_event.is_set() or self._speak_gen_id != my_gen_id:
                aborted = True
                break
            tid = next_tid
            if self.driver.is_eog(tid):
                break
            piece = self.driver.token_to_piece(tid)

            with self._lock:
                if self._speak_abort_event.is_set() or self._speak_gen_id != my_gen_id:
                    aborted = True
                    break
                self.pos0 = self.driver.decode_tokens([tid], self.pos0, seq_id=self._seq_main, need_last_logit=True)
                next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

            out_text, should_stop = filt.feed(piece)
            if out_text:
                if first_tok_ms is None:
                    first_tok_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                emitted_parts.append(out_text)
                yield {"event": "token", "text": out_text, "ttft_ms": first_tok_ms}
            if should_stop:
                break

        full_emitted = "".join(emitted_parts).strip()
        with self._lock:
            if not aborted and not self._speak_abort_event.is_set() and self._speak_gen_id == my_gen_id:
                self.pos0 = self.driver.decode_tokens(
                    self.turn_end_tokens, self.pos0, seq_id=self._seq_main, need_last_logit=False
                )
                self.pos0_turn_start = self.pos0
                if full_emitted:
                    self.turn_history.append((f"[ツール結果: {tool_name}]", full_emitted))
                    if len(self.turn_history) > 16:
                        self.turn_history = self.turn_history[-16:]
                self._ensure_kv_headroom(needed=512)
            pos0_snap = self.pos0
        yield {
            "event": "done",
            "text": full_emitted,
            "ttft_ms": first_tok_ms or 0.0,
            "pos0": pos0_snap,
            "aborted": aborted,
        }

    def turn_sync_interrupt(
        self,
        action: str,
        spoken_text: str = "",
        steered_text: str = "",
        user_note: str = "",
    ) -> Dict[str, Any]:
        """Synchronize seq_id=self._seq_main conversation KV after YIELD or STEER."""
        self._speak_abort_event.set()
        with self._lock:
            t0 = time.perf_counter()
            act = str(action or "").upper()
            spoken_clean = (spoken_text or "").strip()
            steered_clean = (steered_text or "").strip()
            s_tag_char = self.profile.turn_tag_chars[2]
            close_a = self.profile.audio_close(self.support_stream)

            if self.pos0_ai_start >= self.pos0_sys and self.pos0 > self.pos0_ai_start:
                self.driver.seq_rm(self._seq_main, self.pos0_ai_start, -1)
                self.pos0 = self.pos0_ai_start
                self.turn_audio_open = False
                self._feeder.end_turn(self._seq_main)

                if act == "YIELD":
                    interrupted_body = (
                        f"{spoken_clean}…（ユーザー割り込みにより中断）"
                        if spoken_clean
                        else "（ユーザー割り込みにより中断）"
                    )
                    rewrite = (
                        f"{close_a}{self.profile.user_suffix}"
                        + self.profile.format_assistant_turn(s_tag_char, interrupted_body)
                    )
                    toks = self.driver.tokenize(rewrite, add_special=False, parse_special=True)
                    self.pos0 = self.driver.decode_tokens(toks, self.pos0, seq_id=self._seq_main, need_last_logit=False)
                    self.pos0_turn_start = self.pos0
                    self.pos0_ai_start = self.pos0
                    if self.turn_history:
                        self.turn_history[-1] = (self.turn_history[-1][0], interrupted_body)
                    else:
                        self.turn_history.append(("（ユーザー発話）", interrupted_body))
                elif act == "STEER":
                    prior_body = spoken_clean or "（話し始め）"
                    u_note = (user_note or "（AI発話中にユーザーが割り込んで話題を軌道修正）").strip()
                    rewrite = (
                        f"{close_a}{self.profile.user_suffix}"
                        + self.profile.format_assistant_turn(s_tag_char, prior_body)
                        + self.profile.format_user_text_turn(u_note)
                        + self.profile.format_assistant_turn(s_tag_char, steered_clean)
                    )
                    toks = self.driver.tokenize(rewrite, add_special=False, parse_special=True)
                    self.pos0 = self.driver.decode_tokens(toks, self.pos0, seq_id=self._seq_main, need_last_logit=False)
                    self.pos0_turn_start = self.pos0
                    self.pos0_ai_start = self.pos0
                    if self.turn_history:
                        self.turn_history[-1] = (self.turn_history[-1][0], prior_body)
                    else:
                        self.turn_history.append(("（ユーザー発話）", prior_body))
                    if steered_clean:
                        self.turn_history.append((u_note, steered_clean))
                        if len(self.turn_history) > 16:
                            self.turn_history = self.turn_history[-16:]

            self._speak_abort_event.clear()
            self._ensure_kv_headroom(needed=512)
            return {
                "ok": True,
                "action": act,
                "pos0": self.pos0,
                "sync_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    # ------------------------------------------------------------------
    # Overlap Control on seq_id=self._seq_ovl (zero impact on seq_id=self._seq_main)
    # ------------------------------------------------------------------
    def overlap_begin(self, ai_spoken: str, ai_remaining: str) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            self._feeder.end_turn(self._seq_ovl)
            self.driver.seq_rm(self._seq_ovl, self.pos1_sys, -1)
            self.pos1 = self.pos1_sys

            open_prefix = (
                self.profile.overlap_text_open(ai_spoken=ai_spoken, ai_remaining=ai_remaining)
                if self.is_text_only
                else self.profile.overlap_audio_open(
                    ai_spoken=ai_spoken,
                    ai_remaining=ai_remaining,
                    supports_audio_stream=self.support_stream,
                )
            )
            self.pos1 = self._feeder.begin_turn(
                seq_id=self._seq_ovl,
                start_pos=self.pos1,
                step_ms=self.step_ms,
                open_prefix=open_prefix,
            )
            self.overlap_active = True
            return {
                "ok": self.overlap_active,
                "pos1": self.pos1,
                "prefill_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

    def overlap_push_probe(
        self,
        pcm_f32_bytes: bytes = b"",
        text: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            t0 = time.perf_counter()
            if not self.overlap_active:
                return {"probed": False, "error": "overlap_not_active"}

            self.pos1, n_rows, extra_meta = self._feeder.push_and_sync(
                seq_id=self._seq_ovl,
                current_pos=self.pos1,
                pcm_f32_bytes=pcm_f32_bytes,
                text=text,
            )
            if n_rows <= 0:
                res_empty: Dict[str, Any] = {
                    "probed": False,
                    "n_rows": int(n_rows),
                    "step_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
                res_empty.update(extra_meta)
                return res_empty

            pos1_before_probe = self.pos1
            self.driver.decode_tokens(self.probe_tokens, pos1_before_probe, seq_id=self._seq_ovl, need_last_logit=True)
            logits_map = self.driver.get_logits_subset(list(self.overlap_tags.values()))
            raw = {k: logits_map[tid] for k, tid in self.overlap_tags.items()}
            mv = max(raw.values())
            exps = {k: math.exp(v - mv) for k, v in raw.items()}
            z = sum(exps.values())
            probs = {k: exps[k] / z for k in raw}
            p_int = 1.0 - probs["C"]
            if p_int < self.profile.calibration.overlap_int_threshold:
                action = "CONTINUE"
            else:
                top_int = max(("H", "Y", "T"), key=lambda k: probs[k])
                action = {"H": "HOLD", "Y": "YIELD", "T": "STEER"}[top_int]

            self.driver.seq_rm(self._seq_ovl, pos1_before_probe, -1)
            self.pos1 = pos1_before_probe

            out: Dict[str, Any] = {
                "probed": True,
                "n_rows": int(n_rows),
                "p_c": round(probs["C"], 4),
                "p_h": round(probs["H"], 4),
                "p_y": round(probs["Y"], 4),
                "p_t": round(probs["T"], 4),
                "p_int": round(p_int, 4),
                "action": action,
                "step_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            out.update(extra_meta)
            return out

    def overlap_steer_stream(
        self,
        max_tokens: int = 120,
        temperature: Optional[float] = None,
    ) -> Iterator[Dict[str, Any]]:
        t0 = time.perf_counter()
        temp = self.profile.calibration.default_temperature if temperature is None else float(temperature)
        top_k = self.profile.calibration.default_top_k
        t_tag_char = self.profile.overlap_tag_chars[3]

        self._speak_abort_event.set()
        with self._lock:
            self._steer_abort_event.clear()
            self._feeder.end_turn(self._seq_ovl)
            if not self.overlap_active:
                yield {"event": "done", "text": "", "ttft_ms": 0.0}
                return

            self.pos1 = self.driver.decode_tokens(
                self.probe_tokens, self.pos1, seq_id=self._seq_ovl, need_last_logit=False
            )
            self.pos1 = self.driver.decode_tokens(
                [self.overlap_tags["T"]] + self.close_bracket_quote_tokens,
                self.pos1,
                seq_id=self._seq_ovl,
                need_last_logit=True,
            )
            next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

        filt = ThoughtStreamFilter(self.profile, expected_tag=t_tag_char)
        first_tok_ms: Optional[float] = None
        emitted_parts: List[str] = []

        for _ in range(max_tokens):
            if self._steer_abort_event.is_set():
                break
            tid = next_tid
            if self.driver.is_eog(tid):
                break
            piece = self.driver.token_to_piece(tid)

            with self._lock:
                if self._steer_abort_event.is_set() or not self.overlap_active:
                    break
                self.pos1 = self.driver.decode_tokens([tid], self.pos1, seq_id=self._seq_ovl, need_last_logit=True)
                next_tid = self.driver.sample_next(temperature=temp, top_k=top_k)

            out_text, should_stop = filt.feed(piece)
            if out_text:
                if first_tok_ms is None:
                    first_tok_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                emitted_parts.append(out_text)
                yield {"event": "token", "text": out_text, "ttft_ms": first_tok_ms}
            if should_stop:
                break

        with self._lock:
            self.overlap_active = False
            self.driver.seq_rm(self._seq_ovl, self.pos1_sys, -1)
            self.pos1 = self.pos1_sys
        yield {
            "event": "done",
            "text": "".join(emitted_parts).strip(),
            "ttft_ms": first_tok_ms or 0.0,
        }

    def overlap_end(self) -> Dict[str, Any]:
        self._steer_abort_event.set()
        with self._lock:
            self._feeder.end_turn(self._seq_ovl)
            self.overlap_active = False
            self.driver.seq_rm(self._seq_ovl, self.pos1_sys, -1)
            self.pos1 = self.pos1_sys
            return {"ok": True}

    def close(self) -> None:
        self._speak_abort_event.set()
        self._steer_abort_event.set()
        with self._lock:
            self._feeder.end_turn(self._seq_main)
            self._feeder.end_turn(self._seq_ovl)
            if self._owns_driver:
                self.driver.close()


# ---------------------------------------------------------------------------
# Fast Keep-Alive HTTP / SSE Server (optional process-isolation wrapper)
# ---------------------------------------------------------------------------
class _StreamingKVHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, brain: StreamingKVBrain):
        super().__init__(server_address, handler_cls)
        self.brain = brain

    def get_request(self):
        conn, addr = super().get_request()
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        return conn, addr


class _StreamingKVHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, obj: Dict[str, Any], status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.wfile.write(data)
        self.wfile.flush()

    def _send_sse(self, events: Iterator[Dict[str, Any]]) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        for ev in events:
            line = f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()

    def do_GET(self) -> None:
        brain: StreamingKVBrain = self.server.brain  # type: ignore[attr-defined]
        if self.path == "/health":
            info = brain.get_profile_info()
            info.update({"status": "ok", "mode": "streaming_kv", "pos0": brain.pos0})
            self._send_json(info)
            return
        if self.path == "/v1/duplex/profile":
            self._send_json(brain.get_profile_info())
            return
        self._send_json({"error": "not_found"}, status=404)

    def do_POST(self) -> None:
        brain: StreamingKVBrain = self.server.brain  # type: ignore[attr-defined]
        try:
            body = self._read_json()
            if self.path == "/v1/duplex/reset":
                res = brain.reset_session(
                    persona_prompt=body.get("persona_prompt"),
                    step_ms=body.get("step_ms"),
                    tools=body.get("tools"),
                )
                self._send_json(res)
                return

            if self.path == "/v1/duplex/turn/push_probe":
                pcm_b = base64.b64decode(body.get("pcm_f32_b64", "")) if body.get("pcm_f32_b64") else b""
                res = brain.turn_push_probe(
                    pcm_f32_bytes=pcm_b,
                    generate_bc=bool(body.get("generate_bc", False)),
                    text=body.get("text"),
                )
                self._send_json(res)
                return

            if self.path == "/v1/duplex/turn/gen_bc":
                self._send_json(brain.turn_generate_backchannel(avoid_words=body.get("avoid_words")))
                return

            if self.path == "/v1/duplex/turn/prefetch_first_clause":
                self._send_json(
                    brain.turn_prefetch_first_clause(
                        recent_bc=body.get("recent_bc"),
                        temperature=body.get("temperature"),
                    )
                )
                return

            if self.path == "/v1/duplex/turn/cancel":
                self._send_json(brain.turn_cancel())
                return

            if self.path == "/v1/duplex/turn/sync_interrupt":
                self._send_json(
                    brain.turn_sync_interrupt(
                        action=str(body.get("action", "")),
                        spoken_text=str(body.get("spoken_text", "")),
                        steered_text=str(body.get("steered_text", "")),
                        user_note=str(body.get("user_note", "")),
                    )
                )
                return

            if self.path == "/v1/duplex/turn/speak_stream":
                self._send_sse(
                    brain.turn_speak_stream(
                        max_tokens=int(body.get("max_tokens", 180)),
                        temperature=body.get("temperature"),
                        recent_bc=body.get("recent_bc"),
                        prefill_text=str(body.get("prefill_text", "")),
                        prefill_is_complete=bool(body.get("prefill_is_complete", False)),
                    )
                )
                return

            if self.path == "/v1/duplex/turn/tool_result_stream":
                self._send_sse(
                    brain.turn_tool_result_stream(
                        tool_name=str(body.get("tool_name", "")),
                        result_json=str(body.get("result_json", "{}")),
                        max_tokens=int(body.get("max_tokens", 160)),
                        temperature=body.get("temperature"),
                    )
                )
                return

            if self.path == "/v1/duplex/overlap/begin":
                res = brain.overlap_begin(
                    ai_spoken=str(body.get("ai_spoken", "")),
                    ai_remaining=str(body.get("ai_remaining", "")),
                )
                self._send_json(res)
                return

            if self.path == "/v1/duplex/overlap/push_probe":
                pcm_b = base64.b64decode(body.get("pcm_f32_b64", "")) if body.get("pcm_f32_b64") else b""
                self._send_json(brain.overlap_push_probe(pcm_b, text=body.get("text")))
                return

            if self.path == "/v1/duplex/overlap/steer_stream":
                self._send_sse(
                    brain.overlap_steer_stream(
                        max_tokens=int(body.get("max_tokens", 120)),
                        temperature=body.get("temperature"),
                    )
                )
                return

            if self.path == "/v1/duplex/overlap/end":
                self._send_json(brain.overlap_end())
                return

            self._send_json({"error": f"unknown endpoint: {self.path}"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)


def main() -> None:
    ap = argparse.ArgumentParser(description="Model-Agnostic Streaming KV Full-Duplex Brain Server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--model-size", choices=["4B", "12B"], default="4B")
    ap.add_argument("--model", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--text-only", action="store_true", help="Force TEXT_ONLY mode (do not load mmproj)")
    ap.add_argument("--asr-model-dir", default="", help="Optional SenseVoice ONNX model dir for TEXT_ONLY mode")
    ap.add_argument("--llama-dir", default=DEFAULT_LLAMA_DIR)
    ap.add_argument("--n-ctx", type=int, default=6144)
    ap.add_argument("--profile", default="auto", help="Model profile: auto, gemma4, qwen_omni, ultravox, generic_chatml")
    ap.add_argument("--profile-json", default="", help="Optional JSON file overriding model profile/calibration")
    ap.add_argument("--shim-path", default="", help="Optional path to compiled duplex_kv_shim shared library")
    ap.add_argument("--no-c-shim", action="store_true", help="Force direct ctypes fallback driver")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    model_path = args.model or (DEFAULT_MODEL_12B if args.model_size == "12B" else DEFAULT_MODEL_4B)
    if args.text_only:
        mmproj_path = ""
    elif args.mmproj:
        mmproj_path = args.mmproj
    elif args.model:
        # Custom --model passed without --mmproj -> auto-enter TEXT_ONLY mode
        mmproj_path = ""
    else:
        mmproj_path = DEFAULT_MMPROJ_12B if args.model_size == "12B" else DEFAULT_MMPROJ_4B

    brain = StreamingKVBrain(
        model_path=model_path,
        mmproj_path=mmproj_path,
        llama_dir=args.llama_dir,
        n_ctx=args.n_ctx,
        verbose=args.verbose,
        profile_name=args.profile,
        profile_json_path=args.profile_json,
        shim_path=args.shim_path,
        prefer_c_shim=not args.no_c_shim,
        asr_model_dir=args.asr_model_dir,
    )
    server = _StreamingKVHTTPServer((args.host, args.port), _StreamingKVHandler, brain)
    print(f"[StreamingKVServer] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        brain.close()


if __name__ == "__main__":
    main()
