"""
Model Profiles & Calibration Layer for Streaming KV Full-Duplex Brain.

Decouples model-specific chat templates, audio markers, thinking-block suppression,
and logit/gain calibration from the core Streaming KV runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from duplex_kit.llm.kv_driver import KVModelCapabilities
except ModuleNotFoundError:
    from kv_driver import KVModelCapabilities  # type: ignore


@dataclass
class KVCalibrationConfig:
    """Model-specific decision thresholds and audio normalization parameters."""

    speak_prob_threshold: float = 0.75
    speak_prob_paused_threshold: float = 0.52
    bc_delta_abs_min: float = -3.8
    bc_delta_spike_min: float = 1.6
    overlap_int_threshold: float = 0.60
    mic_target_rms: float = 0.075  # ~ -22.5 dB
    mic_max_gain: float = 6.0
    recommended_step_ms: int = 240
    reencode_step_ms: int = 480
    default_temperature: float = 0.35
    default_top_k: int = 24

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KVCalibrationConfig":
        valid = {k: v for k, v in (data or {}).items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ModelKVProfile:
    """Model-family profile for Streaming KV framing, markers, and calibration."""

    name: str
    system_prefix: str
    system_suffix: str
    user_prefix: str
    user_suffix: str
    assistant_prefix: str
    assistant_suffix: str
    audio_open_tag: str = ""
    audio_close_tag: str = ""
    thought_suppress_prefix: str = ""
    thought_open_markers: Tuple[str, ...] = ("<|channel>thought", "<think>")
    thought_close_markers: Tuple[str, ...] = ("<channel|>", "</think>")
    probe_open_bracket: str = "["
    probe_close_bracket: str = "]"
    quote_open: str = "「"
    quote_close: str = "」"
    turn_tag_chars: Tuple[str, str, str, str] = ("W", "B", "S", "I")
    overlap_tag_chars: Tuple[str, str, str, str] = ("C", "H", "Y", "T")
    add_bos_on_system: bool = True
    calibration: KVCalibrationConfig = field(default_factory=KVCalibrationConfig)

    def format_system_turn(self, content: str) -> str:
        return f"{self.system_prefix}{content}{self.system_suffix}"

    def format_user_text_turn(self, content: str) -> str:
        return f"{self.user_prefix}{content}{self.user_suffix}"

    def format_assistant_turn(self, tag: str, content: str) -> str:
        return (
            f"{self.assistant_prefix}{self.thought_suppress_prefix}"
            f"{self.probe_open_bracket}{tag}{self.probe_close_bracket}"
            f"{self.quote_open}{content}{self.quote_close}{self.assistant_suffix}"
        )

    def user_audio_open(self, supports_audio_stream: bool) -> str:
        if supports_audio_stream:
            return f"{self.user_prefix}{self.audio_open_tag}"
        # In re-encode mode, mtmd_tokenize inserts the model's audio tokens at default_media_marker
        return self.user_prefix

    def user_text_open(self) -> str:
        return self.user_prefix

    def overlap_text_open(self, ai_spoken: str, ai_remaining: str) -> str:
        return (
            f"{self.user_prefix}"
            f"[AI発声済み] {ai_spoken}\n"
            f"[AI残り予定] {ai_remaining}\n"
            f"[割り込みユーザー発話] "
        )

    def overlap_audio_open(
        self,
        ai_spoken: str,
        ai_remaining: str,
        supports_audio_stream: bool,
    ) -> str:
        base = (
            f"{self.user_prefix}"
            f"[AI発声済み] {ai_spoken}\n"
            f"[AI残り予定] {ai_remaining}\n"
            f"[割り込みユーザー音声] "
        )
        if supports_audio_stream:
            return f"{base}{self.audio_open_tag}"
        return base

    def audio_close(self, supports_audio_stream: bool) -> str:
        return self.audio_close_tag if supports_audio_stream else ""

    def probe_suffix(
        self,
        supports_audio_stream: bool,
        extra_user_note: str = "",
    ) -> str:
        close_a = self.audio_close(supports_audio_stream)
        return (
            f"{close_a}{extra_user_note}{self.user_suffix}"
            f"{self.assistant_prefix}{self.thought_suppress_prefix}{self.probe_open_bracket}"
        )

    def forced_tag_suffix(
        self,
        tag_char: str,
        supports_audio_stream: bool,
        extra_user_note: str = "",
        prefill_text: str = "",
    ) -> str:
        return (
            f"{self.probe_suffix(supports_audio_stream, extra_user_note=extra_user_note)}"
            f"{tag_char}{self.probe_close_bracket}{self.quote_open}{prefill_text}"
        )

    def effective_step_ms(
        self,
        supports_audio_stream: bool,
        requested_step_ms: Optional[int] = None,
    ) -> int:
        if requested_step_ms is not None and requested_step_ms > 0:
            if not supports_audio_stream:
                return max(int(requested_step_ms), int(self.calibration.reencode_step_ms))
            return max(160, int(requested_step_ms))
        if supports_audio_stream:
            return max(160, int(self.calibration.recommended_step_ms))
        return max(240, int(self.calibration.reencode_step_ms))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["thought_open_markers"] = list(self.thought_open_markers)
        d["thought_close_markers"] = list(self.thought_close_markers)
        d["turn_tag_chars"] = list(self.turn_tag_chars)
        d["overlap_tag_chars"] = list(self.overlap_tag_chars)
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], base: Optional["ModelKVProfile"] = None) -> "ModelKVProfile":
        merged = base.to_dict() if base is not None else {}
        for k, v in (data or {}).items():
            if k == "calibration" and isinstance(v, dict):
                cal = dict(merged.get("calibration", {}))
                cal.update(v)
                merged["calibration"] = cal
            else:
                merged[k] = v

        cal_obj = KVCalibrationConfig.from_dict(merged.get("calibration", {}))
        return cls(
            name=str(merged.get("name", "custom")),
            system_prefix=str(merged.get("system_prefix", "<|im_start|>system\n")),
            system_suffix=str(merged.get("system_suffix", "<|im_end|>\n")),
            user_prefix=str(merged.get("user_prefix", "<|im_start|>user\n")),
            user_suffix=str(merged.get("user_suffix", "<|im_end|>\n")),
            assistant_prefix=str(merged.get("assistant_prefix", "<|im_start|>assistant\n")),
            assistant_suffix=str(merged.get("assistant_suffix", "<|im_end|>\n")),
            audio_open_tag=str(merged.get("audio_open_tag", "")),
            audio_close_tag=str(merged.get("audio_close_tag", "")),
            thought_suppress_prefix=str(merged.get("thought_suppress_prefix", "")),
            thought_open_markers=tuple(merged.get("thought_open_markers", ("<|channel>thought", "<think>"))),
            thought_close_markers=tuple(merged.get("thought_close_markers", ("<channel|>", "</think>"))),
            probe_open_bracket=str(merged.get("probe_open_bracket", "[")),
            probe_close_bracket=str(merged.get("probe_close_bracket", "]")),
            quote_open=str(merged.get("quote_open", "「")),
            quote_close=str(merged.get("quote_close", "」")),
            turn_tag_chars=tuple(merged.get("turn_tag_chars", ("W", "B", "S", "I"))),  # type: ignore[arg-type]
            overlap_tag_chars=tuple(merged.get("overlap_tag_chars", ("C", "H", "Y", "T"))),  # type: ignore[arg-type]
            add_bos_on_system=bool(merged.get("add_bos_on_system", True)),
            calibration=cal_obj,
        )

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Built-in Model Profiles
# ---------------------------------------------------------------------------
def _make_gemma4_profile() -> ModelKVProfile:
    return ModelKVProfile(
        name="gemma4",
        system_prefix="<|turn>system\n",
        system_suffix="<turn|>\n",
        user_prefix="<|turn>user\n",
        user_suffix="<turn|>\n",
        assistant_prefix="<|turn>model\n",
        assistant_suffix="<turn|>\n",
        audio_open_tag="<|audio>",
        audio_close_tag="<audio|>",
        thought_suppress_prefix="<|channel>thought\n<channel|>",
        thought_open_markers=("<|channel>thought",),
        thought_close_markers=("<channel|>",),
        add_bos_on_system=True,
        calibration=KVCalibrationConfig(
            speak_prob_threshold=0.75,
            speak_prob_paused_threshold=0.52,
            bc_delta_abs_min=-3.8,
            bc_delta_spike_min=1.6,
            overlap_int_threshold=0.60,
            mic_target_rms=0.075,
            mic_max_gain=6.0,
            recommended_step_ms=240,
            reencode_step_ms=480,
            default_temperature=0.35,
            default_top_k=24,
        ),
    )


def _make_qwen_omni_profile() -> ModelKVProfile:
    return ModelKVProfile(
        name="qwen_omni",
        system_prefix="<|im_start|>system\n",
        system_suffix="<|im_end|>\n",
        user_prefix="<|im_start|>user\n",
        user_suffix="<|im_end|>\n",
        assistant_prefix="<|im_start|>assistant\n",
        assistant_suffix="<|im_end|>\n",
        audio_open_tag="",
        audio_close_tag="",
        thought_suppress_prefix="",
        thought_open_markers=("<think>",),
        thought_close_markers=("</think>",),
        add_bos_on_system=False,
        calibration=KVCalibrationConfig(
            speak_prob_threshold=0.58,
            speak_prob_paused_threshold=0.38,
            bc_delta_abs_min=5.8,
            bc_delta_spike_min=3.2,
            overlap_int_threshold=0.65,
            mic_target_rms=0.08,
            mic_max_gain=5.0,
            recommended_step_ms=320,
            reencode_step_ms=480,
            default_temperature=0.35,
            default_top_k=24,
        ),
    )


def _make_ultravox_profile() -> ModelKVProfile:
    return ModelKVProfile(
        name="ultravox",
        system_prefix="<|start_header_id|>system<|end_header_id|>\n\n",
        system_suffix="<|eot_id|>",
        user_prefix="<|start_header_id|>user<|end_header_id|>\n\n",
        user_suffix="<|eot_id|>",
        assistant_prefix="<|start_header_id|>assistant<|end_header_id|>\n\n",
        assistant_suffix="<|eot_id|>",
        audio_open_tag="",
        audio_close_tag="",
        thought_suppress_prefix="",
        thought_open_markers=("<think>",),
        thought_close_markers=("</think>",),
        add_bos_on_system=True,
        calibration=KVCalibrationConfig(
            speak_prob_threshold=0.58,
            speak_prob_paused_threshold=0.38,
            bc_delta_abs_min=5.8,
            bc_delta_spike_min=3.2,
            overlap_int_threshold=0.65,
            mic_target_rms=0.08,
            mic_max_gain=5.0,
            recommended_step_ms=320,
            reencode_step_ms=480,
            default_temperature=0.35,
            default_top_k=24,
        ),
    )


def _make_sarashina_profile() -> ModelKVProfile:
    return ModelKVProfile(
        name="sarashina",
        system_prefix="<|system|>",
        system_suffix="</s>",
        user_prefix="<|user|>",
        user_suffix="</s>",
        assistant_prefix="<|assistant|>",
        assistant_suffix="</s>",
        audio_open_tag="",
        audio_close_tag="",
        thought_suppress_prefix="",
        thought_open_markers=("<think>",),
        thought_close_markers=("</think>",),
        add_bos_on_system=True,
        calibration=KVCalibrationConfig(),
    )


def _make_generic_chatml_profile() -> ModelKVProfile:
    return ModelKVProfile(
        name="generic_chatml",
        system_prefix="<|im_start|>system\n",
        system_suffix="<|im_end|>\n",
        user_prefix="<|im_start|>user\n",
        user_suffix="<|im_end|>\n",
        assistant_prefix="<|im_start|>assistant\n",
        assistant_suffix="<|im_end|>\n",
        audio_open_tag="",
        audio_close_tag="",
        thought_suppress_prefix="",
        thought_open_markers=("<|channel>thought", "<think>"),
        thought_close_markers=("<channel|>", "</think>"),
        add_bos_on_system=False,
        calibration=KVCalibrationConfig(),
    )


BUILTIN_PROFILES = {
    "gemma4": _make_gemma4_profile,
    "qwen_omni": _make_qwen_omni_profile,
    "ultravox": _make_ultravox_profile,
    "sarashina": _make_sarashina_profile,
    "generic_chatml": _make_generic_chatml_profile,
}


def detect_profile_name(caps: KVModelCapabilities, model_path: str = "") -> str:
    """Detect best built-in model profile from GGUF metadata and chat_template."""
    arch = (caps.architecture or "").lower()
    mname = (caps.model_name or "").lower()
    tmpl = (caps.chat_template or "").lower()
    fname = Path(model_path).name.lower() if model_path else ""

    if "gemma4" in arch or "gemma-4" in mname or "gemma4" in fname or "gemma-4" in fname or "<|turn>" in tmpl:
        return "gemma4"
    if "qwen" in arch or "qwen" in mname or "qwen" in fname:
        return "qwen_omni"
    if "ultravox" in mname or "ultravox" in fname or "<|start_header_id|>" in tmpl:
        return "ultravox"
    if "<|user|>" in tmpl and "<|assistant|>" in tmpl:
        return "sarashina"
    if "<|im_start|>" in tmpl:
        return "generic_chatml"
    return "generic_chatml"


def resolve_model_profile(
    caps: KVModelCapabilities,
    model_path: str = "",
    profile_name: str = "auto",
    profile_json_path: str = "",
) -> ModelKVProfile:
    """Resolve active ModelKVProfile via explicit JSON, named preset, or GGUF auto-detection."""
    key = (profile_name or "auto").strip().lower()
    if key == "auto":
        key = detect_profile_name(caps, model_path=model_path)

    factory = BUILTIN_PROFILES.get(key)
    if factory is None:
        raise ValueError(f"Unknown model profile '{profile_name}'. Available: {sorted(BUILTIN_PROFILES.keys())}")
    profile = factory()

    # If Qwen3 thinking template is detected in GGUF chat_template, suppress thinking automatically
    if key == "qwen_omni" and "<think>" in (caps.chat_template or "").lower():
        profile.thought_suppress_prefix = "<think>\n</think>\n"

    if profile_json_path:
        raw = json.loads(Path(profile_json_path).read_text(encoding="utf-8"))
        profile = ModelKVProfile.from_dict(raw, base=profile)

    return profile


# ---------------------------------------------------------------------------
# Stateful Streaming Thought/Tag Filter (model-agnostic)
# ---------------------------------------------------------------------------
class ThoughtStreamFilter:
    """Strips stray thought blocks, control tokens, repeated tag echoes, and stops at closing quote."""

    _STOP_CONTROL_TOKENS = ("<|channel>", "<|turn>", "<turn|>", "<|im_end|>", "<|eot_id|>")

    def __init__(self, profile: ModelKVProfile, expected_tag: str = "S"):
        self.profile = profile
        self.expected_tag = expected_tag
        self.in_thought = False
        self.emitted_any = False
        self._quote_depth = 0
        self.buf = ""
        self._tag_echo = f"{profile.probe_open_bracket}{expected_tag}{profile.probe_close_bracket}"
        self._hold_prefixes = tuple(
            m for m in (*profile.thought_open_markers, *self._STOP_CONTROL_TOKENS) if m
        )

    def feed(self, piece: str) -> Tuple[str, bool]:
        """Returns (text_to_emit, should_stop)."""
        q_open = self.profile.quote_open
        q_close = self.profile.quote_close
        if not self.in_thought and q_close and ((q_open and q_open in piece) or q_close in piece):
            kept: List[str] = []
            for ch in piece:
                if q_open and ch == q_open:
                    if self.emitted_any or bool(self.buf.strip()) or any(c.strip() for c in kept):
                        self._quote_depth += 1
                    kept.append(ch)
                elif ch == q_close:
                    if self._quote_depth > 0:
                        self._quote_depth -= 1
                        kept.append(ch)
                    elif not self.emitted_any and not self.buf.strip() and not any(c.strip() for c in kept):
                        # Ignore stray leading closing quote before any response text is emitted
                        continue
                    else:
                        if kept:
                            self.buf += "".join(kept)
                        out = self._flush_buf(final=True) if self.buf else ""
                        return out, True
                else:
                    kept.append(ch)
            piece = "".join(kept)

        self.buf += piece

        # If a stray turn/channel control token appears after we already started speaking,
        # flush any clean text before it and stop immediately (prevents <|channel>thought loops).
        for ctrl in self._STOP_CONTROL_TOKENS:
            idx = self.buf.find(ctrl)
            if idx != -1:
                if self.emitted_any:
                    before = self.buf[:idx]
                    self.buf = before
                    out = self._flush_buf(final=True) if (before and not self.in_thought) else ""
                    return out, True
                if ctrl == "<|channel>":
                    self.in_thought = True

        for open_m in self.profile.thought_open_markers:
            if open_m and open_m in self.buf:
                if self.emitted_any:
                    before = self.buf.split(open_m, 1)[0]
                    self.buf = before
                    out = self._flush_buf(final=True) if before else ""
                    return out, True
                self.in_thought = True

        if self.in_thought:
            for close_m in self.profile.thought_close_markers:
                if close_m and close_m in self.buf:
                    self.buf = self.buf.split(close_m, 1)[1]
                    self.in_thought = False
                    break
            else:
                return "", False

        for close_m in self.profile.thought_close_markers:
            if close_m and close_m in self.buf:
                self.buf = self.buf.replace(close_m, "")

        return self._flush_buf(final=False), False

    def _flush_buf(self, final: bool = False) -> str:
        if not self.emitted_any:
            stripped = self.buf.lstrip(f" \n{self.profile.quote_open}")
            if stripped.startswith(self._tag_echo):
                stripped = stripped[len(self._tag_echo) :].lstrip(f" \n{self.profile.quote_open}")
            if not stripped:
                self.buf = stripped
                return ""
            self.buf = stripped

        if not self.buf:
            return ""

        if not final:
            # Hold back any suffix that could be a split control/thought token (e.g. "<|", "<|channel>")
            hold = 0
            for marker in self._hold_prefixes:
                max_k = min(len(self.buf), len(marker) - 1)
                for k in range(max_k, hold, -1):
                    if marker.startswith(self.buf[-k:]):
                        hold = k
                        break
            if hold > 0:
                safe = self.buf[:-hold]
                self.buf = self.buf[-hold:]
                if safe:
                    self.emitted_any = True
                return safe

        out = self.buf
        self.buf = ""
        self.emitted_any = True
        return out
