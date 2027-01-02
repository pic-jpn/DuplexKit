"""
Configuration loader for DuplexKit (Single-Model Multi-Seq TextKV Reference Implementation).

Reads `config.toml` (falling back to `config.example.toml`) via Python 3.11+ stdlib `tomllib`,
supports environment variable overrides, and loads external prompt templates from `prompts/`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import tomllib
from typing import Any, Dict, List, Optional, Union

REPO_ROOT = Path(__file__).resolve().parents[1]


def _default_data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        return base / "DuplexKit"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    base = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return base / "duplexkit"


def _resolve_path(raw: str, base_dir: Path = REPO_ROOT) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    p = Path(os.path.expandvars(os.path.expanduser(s)))
    if not p.is_absolute():
        p = base_dir / p
    return str(p)


@dataclass
class SpeakerPreset:
    id: str
    label: str
    persona: str

    def to_dict(self) -> Dict[str, str]:
        return {"id": self.id, "label": self.label, "persona": self.persona}


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_allow_origin: str = "*"
    server_aec: bool = False


@dataclass
class UIConfig:
    host: str = "127.0.0.1"
    port: int = 3000
    api_base_url: str = "http://127.0.0.1:8000"


@dataclass
class LLMConfig:
    model_path: str = ""
    mmproj_path: str = ""
    force_text_audio: bool = False
    llama_dir: str = ""
    rocm_bin: str = ""
    profile: str = "auto"
    n_ctx: int = 16384
    n_gpu_layers: int = -1
    temperature: float = 0.4
    max_new_tokens: int = 640

    def resolved_mmproj_path(self) -> str:
        env = os.environ.get("DUPLEX_MMPROJ_PATH", "").strip()
        if env:
            return _resolve_path(env)
        if self.mmproj_path:
            return _resolve_path(self.mmproj_path)
        return ""

    def resolved_model_path(self) -> str:
        env = os.environ.get("DUPLEX_MODEL_PATH", "").strip()
        if env:
            return _resolve_path(env)
        if self.model_path:
            return _resolve_path(self.model_path)
        data_dir = _default_data_dir() / "models"
        for cand in (
            "gemma-4-12b-it-Q4_K_M.gguf",
            "gemma-4-E4B-it-Q8_0.gguf",
            "gemma4-e4b-q4_k_m.gguf",
        ):
            p = data_dir / cand
            if p.is_file():
                return str(p)
        return str(data_dir / "gemma-4-12b-it-Q4_K_M.gguf")

    def resolved_llama_dir(self) -> str:
        env = os.environ.get("DUPLEX_LLAMA_DIR", "").strip()
        if env:
            return _resolve_path(env)
        if self.llama_dir:
            return _resolve_path(self.llama_dir)
        data_dir = _default_data_dir()
        for cand in ("llama-rocm", "llama-vulkan", "llama-cpp", "llama"):
            p = data_dir / cand
            if p.is_dir():
                return str(p)
        return str(data_dir / "llama-rocm")

    def resolved_rocm_bin(self) -> str:
        env = os.environ.get("DUPLEX_ROCM_BIN", "").strip()
        if env:
            return env
        if self.rocm_bin:
            return self.rocm_bin
        if os.name == "nt":
            default_win = Path(r"C:\Program Files\AMD\ROCm\7.2\bin")
            if default_win.is_dir():
                return str(default_win)
        return ""


@dataclass
class ThinkerConfig:
    enabled: bool = True
    enable_thinking: bool = True
    provisional_think_tokens: int = 72
    committed_think_tokens: int = 128


@dataclass
class ASRConfig:
    endpoint_url: str = "http://127.0.0.1:7860/v1/audio/transcriptions"
    model: str = "cohere-transcribe-2.0-nano"
    language: str = "ja"
    timeout_sec: float = 10.0

    def resolved_endpoint_url(self) -> str:
        return os.environ.get("DUPLEX_ASR_ENDPOINT", "").strip() or self.endpoint_url

    def resolved_model(self) -> str:
        return os.environ.get("DUPLEX_ASR_MODEL", "").strip() or self.model


@dataclass
class TTSConfig:
    endpoint_url: str = "http://127.0.0.1:7860/v1/audio/speech"
    model: str = "irodori-tts-v5-pdd2"
    codec_decoder: str = "w384-48k"
    voice: str = "sample_voice"
    ref_wav: str = "voice/sample_voice.wav"
    default_speaker_id: str = "spk_bright_assistant"
    send_style_instructions_with_ref: bool = False

    def resolved_endpoint_url(self) -> str:
        return os.environ.get("DUPLEX_TTS_ENDPOINT", "").strip() or self.endpoint_url

    def resolved_ref_wav(self) -> Optional[str]:
        raw = os.environ.get("DUPLEX_REF_WAV", "").strip() or self.ref_wav
        if not raw:
            return None
        p = Path(_resolve_path(raw))
        return str(p) if p.is_file() else None


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    frame_rate: float = 12.5
    crossfade_ms: float = 10.0
    enable_prosody: bool = True
    enable_vap: bool = True

    @property
    def samples_per_frame(self) -> int:
        return int(round(self.sample_rate / self.frame_rate))

    @property
    def frame_duration_sec(self) -> float:
        return 1.0 / float(self.frame_rate)


@dataclass
class DuplexTuningConfig:
    vad_rms_threshold: float = 0.007
    barge_in_rms_threshold: float = 0.014
    barge_in_provisional_duck_gain: float = 0.55
    backchannel_gain: float = 0.72
    backchannel_max_duration_sec: float = 1.65
    backchannel_soft_duck_gain: float = 0.74
    first_clause_min_comma_len: int = 5
    second_clause_min_comma_len: int = 10
    comma_pause_after_sec: float = 0.06
    clause_batch_chars: int = 24
    tts_max_clause_chars: int = 44

    turn_eagerness: str = "medium"  # "low" | "medium" | "high" | "auto"
    chunk_frames: int = 3
    speak_prob_threshold: float = 0.75
    speak_prob_paused_threshold: float = 0.52
    short_turn_frames: int = 14
    bc_min_turn_frames: int = 11
    bc_cooldown_frames: int = 25
    bc_delta_abs_min: float = -3.8
    bc_delta_spike_min: float = 1.6
    overlap_start_voiced_frames: int = 2
    overlap_int_threshold: float = 0.20
    overlap_max_hold_frames: int = 5
    overlap_yield_voiced_frames: int = 6
    mic_target_rms: float = 0.075
    mic_max_gain: float = 1.8
    lookahead_throttle_sec: float = 3.5
    enable_listening_backchannel: bool = True
    enable_reaction_bridge: bool = False


@dataclass
class PromptsConfig:
    foreground_system: str = "prompts/foreground_system.txt"
    thinker_system: str = "prompts/thinker_system.txt"

    def load_foreground_system(self) -> str:
        p = Path(_resolve_path(self.foreground_system))
        return p.read_text(encoding="utf-8").strip()

    def load_thinker_system(self) -> str:
        p = Path(_resolve_path(self.thinker_system))
        return p.read_text(encoding="utf-8").strip()


def _default_speakers() -> List[SpeakerPreset]:
    return [
        SpeakerPreset(
            id="spk_bright_assistant",
            label="明るいアシスタント (アイ)",
            persona="あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。自然なテンポで相槌を打ち、わかりやすく丁寧に応答します。",
        ),
    ]


@dataclass
class DuplexKitConfig:
    """Unified TOML-backed configuration for DuplexKit."""

    server: ServerConfig = field(default_factory=ServerConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    thinker: ThinkerConfig = field(default_factory=ThinkerConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    duplex: DuplexTuningConfig = field(default_factory=DuplexTuningConfig)
    prompts: PromptsConfig = field(default_factory=PromptsConfig)
    speakers: List[SpeakerPreset] = field(default_factory=_default_speakers)
    mock: bool = False
    config_source: str = ""

    # Convenience properties matching core engine expectations
    @property
    def sample_rate(self) -> int:
        return self.audio.sample_rate

    @property
    def frame_rate(self) -> float:
        return self.audio.frame_rate

    @property
    def crossfade_ms(self) -> float:
        return self.audio.crossfade_ms

    @property
    def samples_per_frame(self) -> int:
        return self.audio.samples_per_frame

    @property
    def frame_duration_sec(self) -> float:
        return self.audio.frame_duration_sec

    @property
    def default_speaker_id(self) -> str:
        return self.tts.default_speaker_id

    @property
    def speech_cpp_endpoint_url(self) -> str:
        return self.tts.resolved_endpoint_url()

    @property
    def speech_cpp_voice(self) -> str:
        return self.tts.voice

    @property
    def vad_rms_threshold(self) -> float:
        return self.duplex.vad_rms_threshold

    @property
    def barge_in_rms_threshold(self) -> float:
        return self.duplex.barge_in_rms_threshold

    @property
    def barge_in_provisional_duck_gain(self) -> float:
        return self.duplex.barge_in_provisional_duck_gain

    @property
    def backchannel_gain(self) -> float:
        return self.duplex.backchannel_gain

    @property
    def backchannel_max_duration_sec(self) -> float:
        return self.duplex.backchannel_max_duration_sec

    @property
    def backchannel_soft_duck_gain(self) -> float:
        return self.duplex.backchannel_soft_duck_gain

    @property
    def first_clause_min_comma_len(self) -> int:
        return self.duplex.first_clause_min_comma_len

    @property
    def second_clause_min_comma_len(self) -> int:
        return self.duplex.second_clause_min_comma_len

    @property
    def comma_pause_after_sec(self) -> float:
        return self.duplex.comma_pause_after_sec

    @property
    def clause_batch_chars(self) -> int:
        return self.duplex.clause_batch_chars

    @property
    def llm_temperature(self) -> float:
        return self.llm.temperature

    @property
    def max_new_tokens(self) -> int:
        return self.llm.max_new_tokens

    def get_speaker(self, speaker_id: Optional[str] = None) -> SpeakerPreset:
        target = speaker_id or self.tts.default_speaker_id
        for spk in self.speakers:
            if spk.id == target:
                return spk
        return self.speakers[0] if self.speakers else _default_speakers()[0]


def _update_dataclass(obj: Any, data: Dict[str, Any]) -> None:
    if not isinstance(data, dict):
        return
    for key, val in data.items():
        if hasattr(obj, key):
            setattr(obj, key, val)


def load_config(config_path: Optional[Union[str, Path]] = None) -> DuplexKitConfig:
    """
    Load DuplexKitConfig from a TOML file.
    Resolution order:
      1. Explicit `config_path` argument
      2. `DUPLEX_CONFIG_PATH` environment variable
      3. `<repo>/config.toml`
      4. `<repo>/config.example.toml`
    """
    candidates: List[Path] = []
    if config_path:
        candidates.append(Path(config_path))
    env_cfg = os.environ.get("DUPLEX_CONFIG_PATH", "").strip()
    if env_cfg:
        candidates.append(Path(env_cfg))
    candidates.append(REPO_ROOT / "config.toml")
    candidates.append(REPO_ROOT / "config.example.toml")

    chosen: Optional[Path] = None
    for cand in candidates:
        if cand.is_file():
            chosen = cand
            break

    cfg = DuplexKitConfig()
    if chosen is None:
        return cfg


    raw = tomllib.loads(chosen.read_text(encoding="utf-8"))
    cfg.config_source = str(chosen)

    _update_dataclass(cfg.server, raw.get("server", {}))
    _update_dataclass(cfg.ui, raw.get("ui", {}))
    _update_dataclass(cfg.llm, raw.get("llm", {}))
    _update_dataclass(cfg.thinker, raw.get("thinker", {}))
    _update_dataclass(cfg.asr, raw.get("asr", {}))
    _update_dataclass(cfg.tts, raw.get("tts", {}))
    _update_dataclass(cfg.audio, raw.get("audio", {}))
    _update_dataclass(cfg.duplex, raw.get("duplex", {}))
    _update_dataclass(cfg.prompts, raw.get("prompts", {}))

    speakers_raw = raw.get("speakers")
    if isinstance(speakers_raw, list) and speakers_raw:
        parsed_speakers: List[SpeakerPreset] = []
        for item in speakers_raw:
            if isinstance(item, dict) and item.get("id"):
                parsed_speakers.append(
                    SpeakerPreset(
                        id=str(item["id"]),
                        label=str(item.get("label") or item["id"]),
                        persona=str(item.get("persona") or ""),
                    )
                )
        if parsed_speakers:
            cfg.speakers = parsed_speakers

    return cfg


RUNTIME_CONFIG_SCHEMA: List[Dict[str, Any]] = [
    {
        "key": "llm.max_new_tokens",
        "section": "LLM",
        "label": "Max Output Tokens",
        "type": "integer",
        "min": 32,
        "max": 2048,
        "step": 16,
        "description": "Maximum tokens generated per AI turn. Increase for longer, more detailed spoken responses.",
    },
    {
        "key": "llm.temperature",
        "section": "LLM",
        "label": "Sampling Temperature",
        "type": "number",
        "min": 0.0,
        "max": 1.5,
        "step": 0.05,
        "description": "Controls response randomness. Lower values are more deterministic; higher values are more varied.",
    },
    {
        "key": "thinker.enabled",
        "section": "Thinker (seq_id=2)",
        "label": "Enable Background Thinker",
        "type": "boolean",
        "description": "Run the background Thought Board on seq_id=2 to track intent, facts, and conversation summary.",
    },
    {
        "key": "thinker.enable_thinking",
        "section": "Thinker (seq_id=2)",
        "label": "Enable Reasoning Tokens",
        "type": "boolean",
        "description": "Allow internal reasoning tokens on seq_id=2 before updating the Thought Board.",
    },
    {
        "key": "thinker.provisional_think_tokens",
        "section": "Thinker (seq_id=2)",
        "label": "Provisional Think Budget",
        "type": "integer",
        "min": 16,
        "max": 512,
        "step": 8,
        "description": "Max thinking tokens for mid-utterance provisional steering memos.",
    },
    {
        "key": "thinker.committed_think_tokens",
        "section": "Thinker (seq_id=2)",
        "label": "Committed Think Budget",
        "type": "integer",
        "min": 16,
        "max": 512,
        "step": 8,
        "description": "Max thinking tokens for post-turn memory distillation into the committed board.",
    },
    {
        "key": "duplex.tts_max_clause_chars",
        "section": "Audio & TTS",
        "label": "TTS Max Clause Length (chars)",
        "type": "integer",
        "min": 16,
        "max": 80,
        "step": 2,
        "description": "Splits long sentences before TTS synthesis to keep zero-shot reference voice timbre stable.",
    },
    {
        "key": "tts.send_style_instructions_with_ref",
        "section": "Audio & TTS",
        "label": "Style Instructions with Ref WAV",
        "type": "boolean",
        "description": "Send emotion/style text instructions alongside a reference WAV. Keep OFF for strictest voice clone fidelity.",
    },
    {
        "key": "audio.enable_prosody",
        "section": "Audio & TTS",
        "label": "Enable Prosody Analysis",
        "type": "boolean",
        "description": "Extract real-time pitch, cadence, and vocal tension cues (CPU, pure NumPy) to guide turn-taking.",
    },
    {
        "key": "duplex.vad_rms_threshold",
        "section": "Duplex & Turn-Taking",
        "label": "VAD RMS Threshold",
        "type": "number",
        "min": 0.002,
        "max": 0.05,
        "step": 0.001,
        "description": "Minimum mic energy to treat audio as user speech while AI is silent. Raise in noisy rooms.",
    },
    {
        "key": "duplex.barge_in_rms_threshold",
        "section": "Duplex & Turn-Taking",
        "label": "Barge-In RMS Threshold",
        "type": "number",
        "min": 0.005,
        "max": 0.08,
        "step": 0.001,
        "description": "Minimum mic energy to detect user interruption while AI is speaking.",
    },
    {
        "key": "duplex.turn_eagerness",
        "section": "Duplex & Turn-Taking",
        "label": "Turn-Taking Eagerness",
        "type": "select",
        "options": ["low", "medium", "high", "auto"],
        "description": "Low waits longer, medium is balanced, high responds sooner. Auto learns from pauses followed by more speech in the same session.",
    },
    {
        "key": "duplex.speak_prob_paused_threshold",
        "section": "Duplex & Turn-Taking",
        "label": "Semantic EoT Threshold P(S)",
        "type": "number",
        "min": 0.2,
        "max": 0.95,
        "step": 0.02,
        "description": "Minimum LLM P(S) probability required alongside MaAI VAP (or pause fallback) to start speaking.",
    },
    {
        "key": "duplex.lookahead_throttle_sec",
        "section": "Duplex & Turn-Taking",
        "label": "Talker Lookahead Buffer (sec)",
        "type": "number",
        "min": 0.4,
        "max": 6.0,
        "step": 0.1,
        "description": "Throttles Talker token generation once TTS playback buffer reaches this duration, minimizing rollback waste and freeing GPU slices for seq_id=2 Planner.",
    },
    {
        "key": "duplex.enable_listening_backchannel",
        "section": "Duplex & Turn-Taking",
        "label": "Enable Listening Backchannels",
        "type": "boolean",
        "description": "Allow short non-intrusive backchannels (e.g. 'はい', 'ええ') during natural breath pauses while the user is speaking.",
    },
    {
        "key": "duplex.enable_reaction_bridge",
        "section": "Duplex & Turn-Taking",
        "label": "Enable Overlap Reaction Bridge",
        "type": "boolean",
        "description": "Emit a separate 1-clause acknowledgement bridge before Planner replanning on STEER overlaps (disable to merge directly into Phase 2).",
    },
    {
        "key": "duplex.backchannel_gain",
        "section": "Duplex & Turn-Taking",
        "label": "Backchannel Volume Gain",
        "type": "number",
        "min": 0.2,
        "max": 1.2,
        "step": 0.05,
        "description": "Output volume multiplier for AI listening backchannels so they blend naturally under user speech.",
    },
    {
        "key": "duplex.bc_cooldown_frames",
        "section": "Duplex & Turn-Taking",
        "label": "Backchannel Cooldown (frames)",
        "type": "integer",
        "min": 5,
        "max": 100,
        "step": 1,
        "description": "Minimum 80ms frames between AI backchannels (25 frames = 2.0s). Increase for fewer backchannels.",
    },
    {
        "key": "duplex.overlap_int_threshold",
        "section": "Duplex & Turn-Taking",
        "label": "Overlap Interrupt Threshold",
        "type": "number",
        "min": 0.05,
        "max": 0.95,
        "step": 0.05,
        "description": "Probability threshold on seq_id=1 to STEER/YIELD when the user speaks during AI output.",
    },
    {
        "key": "duplex.barge_in_provisional_duck_gain",
        "section": "Duplex & Turn-Taking",
        "label": "Overlap Soft-Duck Gain",
        "type": "number",
        "min": 0.25,
        "max": 0.90,
        "step": 0.05,
        "description": "Volume multiplier applied smoothly to AI speech while listening to overlapping user reactions before STEER/YIELD resolves.",
    },
]


def get_runtime_config_items(cfg: DuplexKitConfig) -> List[Dict[str, Any]]:
    """Return schema entries populated with the live values from `cfg`."""
    items: List[Dict[str, Any]] = []
    for spec in RUNTIME_CONFIG_SCHEMA:
        sec_name, attr_name = spec["key"].split(".", 1)
        sec_obj = getattr(cfg, sec_name)
        val = getattr(sec_obj, attr_name)
        items.append({**spec, "value": val})
    return items


def apply_runtime_config_updates(cfg: DuplexKitConfig, updates: Dict[str, Any]) -> List[str]:
    """Validate and apply `section.key -> value` updates onto `cfg`. Returns list of updated keys."""
    schema_map = {s["key"]: s for s in RUNTIME_CONFIG_SCHEMA}
    applied: List[str] = []
    for key, raw_val in (updates or {}).items():
        spec = schema_map.get(key)
        if spec is None:
            continue
        sec_name, attr_name = key.split(".", 1)
        sec_obj = getattr(cfg, sec_name)
        typ = spec["type"]
        if typ == "boolean":
            val: Any = bool(raw_val)
        elif typ == "select":
            val = str(raw_val).strip().lower()
            if val == "auto":
                val = "medium"
            opts = spec.get("options") or []
            if opts and val not in opts:
                raise ValueError(f"Invalid value {val!r} for {key}; expected one of {opts}")
        elif typ == "integer":
            val = int(round(float(raw_val)))
            if "min" in spec:
                val = max(int(spec["min"]), val)
            if "max" in spec:
                val = min(int(spec["max"]), val)
        else:
            val = float(raw_val)
            if "min" in spec:
                val = max(float(spec["min"]), val)
            if "max" in spec:
                val = min(float(spec["max"]), val)
        setattr(sec_obj, attr_name, val)
        applied.append(key)
    return applied


# ---------------------------------------------------------------------------
# Recommended model presets
# ---------------------------------------------------------------------------
_TEXT_KV_VALUES = {
    "llm.temperature": 0.4,
    "llm.max_new_tokens": 640,
    "thinker.enabled": True,
    "thinker.enable_thinking": True,
    "thinker.provisional_think_tokens": 72,
    "thinker.committed_think_tokens": 128,
    "duplex.turn_eagerness": "medium",
    "duplex.speak_prob_threshold": 0.75,
    "duplex.speak_prob_paused_threshold": 0.52,
    "duplex.overlap_int_threshold": 0.6,
    "duplex.lookahead_throttle_sec": 3.5,
    "duplex.bc_cooldown_frames": 25,
    "duplex.tts_max_clause_chars": 44,
    "duplex.barge_in_provisional_duck_gain": 0.55,
    "prompts.foreground_system": "prompts/foreground_system.txt",
    "prompts.thinker_system": "prompts/thinker_system.txt",
}

MODEL_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "gemma4_12b_q4",
        "label": "Gemma 4 12B (Q4_K_M · TextKV) — 高精度・標準推奨",
        "description": "標準推奨構成（モデル 6.6GB / ASR経由TextKV・応答品質＆記憶精度重視）",
        "model_filename": "gemma-4-12b-it-Q4_K_M.gguf",
        "mmproj_filename": "",
        "input_mode": "text_only",
        "values": dict(_TEXT_KV_VALUES),
    },
    {
        "id": "gemma4_e4b_q4",
        "label": "Gemma 4 E4B (Q4_K_M · TextKV) — 省VRAM・高速推奨",
        "description": "省VRAM構成（ROCm0 約4.0GiB / ASR経由TextKV・低TTFA）",
        "model_filename": "gemma4-e4b-q4_k_m.gguf",
        "mmproj_filename": "",
        "input_mode": "text_only",
        "values": {
            "llm.temperature": 0.3,
            "llm.max_new_tokens": 640,
            "thinker.enabled": True,
            "thinker.enable_thinking": True,
            "thinker.provisional_think_tokens": 72,
            "thinker.committed_think_tokens": 128,
            "duplex.turn_eagerness": "medium",
            "duplex.speak_prob_threshold": 0.85,
            "duplex.speak_prob_paused_threshold": 0.65,
            "duplex.overlap_int_threshold": 0.30,
            "duplex.lookahead_throttle_sec": 2.0,
            "duplex.bc_cooldown_frames": 25,
            "duplex.tts_max_clause_chars": 44,
            "duplex.barge_in_provisional_duck_gain": 0.55,
            "prompts.foreground_system": "prompts/foreground_system_e4b.txt",
            "prompts.thinker_system": "prompts/thinker_system.txt",
        },
    },
    {
        "id": "gemma4_e4b_q4_audio_kv",
        "label": "Gemma 4 E4B (Q4_K_M · Streaming Audio KV) — ネイティブ音声直入力",
        "description": "ネイティブ音声KV構成（ROCm0 約4.7GiB / ASR不要・抑揚認識で早出しゼロ）",
        "model_filename": "gemma4-e4b-q4_k_m.gguf",
        "mmproj_filename": "mmproj-gemma-4-E4B-it-Q8_0.gguf",
        "input_mode": "audio_stream",
        "values": {
            "llm.temperature": 0.3,
            "llm.max_new_tokens": 640,
            "thinker.enabled": True,
            "thinker.enable_thinking": True,
            "thinker.provisional_think_tokens": 72,
            "thinker.committed_think_tokens": 128,
            "duplex.turn_eagerness": "medium",
            "duplex.speak_prob_threshold": 0.70,
            "duplex.speak_prob_paused_threshold": 0.45,
            "duplex.overlap_int_threshold": 0.12,
            "duplex.lookahead_throttle_sec": 2.0,
            "duplex.bc_cooldown_frames": 25,
            "duplex.tts_max_clause_chars": 44,
            "duplex.barge_in_provisional_duck_gain": 0.55,
            "prompts.foreground_system": "prompts/foreground_system_e4b.txt",
            "prompts.thinker_system": "prompts/thinker_system.txt",
        },
    },
]


def _vision_preset(base_id: str, projector: str) -> Dict[str, Any]:
    base = next(p for p in MODEL_PRESETS if p["id"] == base_id)
    return {
        **base,
        "id": base_id + "_vision",
        "label": base["label"].split(" — ")[0].replace("TextKV", "TextKV + Vision"),
        "description": "画面認識と会話に同じ Gemma 4 を使用。音声は ASR 経由で入力。",
        "mmproj_filename": projector,
        "force_text_audio": True,
        "values": dict(base["values"]),
    }


MODEL_PRESETS.extend([
    _vision_preset("gemma4_12b_q4", "mmproj-gemma-4-12b-it-BF16.gguf"),
    _vision_preset("gemma4_e4b_q4", "mmproj-gemma-4-E4B-it-Q8_0.gguf"),
])


def _resolve_preset_model_path(filename: str, preset: Dict[str, Any]) -> Path:
    return _default_data_dir() / "models" / filename


def get_model_presets_info(cfg: DuplexKitConfig) -> List[Dict[str, Any]]:
    """Return all recommended model presets with local availability."""
    out: List[Dict[str, Any]] = []
    for preset in MODEL_PRESETS:
        p = _resolve_preset_model_path(preset["model_filename"], preset)
        mm_fname = str(preset.get("mmproj_filename") or "")
        mm_path = _resolve_preset_model_path(mm_fname, preset) if mm_fname else None
        avail = p.is_file() and (mm_path is None or mm_path.is_file())
        out.append(
            {
                "id": preset["id"],
                "label": preset["label"],
                "description": preset["description"],
                "model_filename": preset["model_filename"],
                "model_path": str(p),
                "mmproj_filename": mm_fname,
                "mmproj_path": str(mm_path) if mm_path is not None else "",
                "input_mode": preset.get("input_mode", "text_only"),
                "available": avail,
                "values": dict(preset["values"]),
            }
        )
    return out


def detect_active_model_preset(cfg: DuplexKitConfig, active_model_id: str = "") -> str:
    """Detect which recommended preset matches the currently loaded model + mmproj mode."""
    candidates = [
        Path(cfg.llm.resolved_model_path()).name.lower(),
        Path(cfg.llm.resolved_model_path()).stem.lower(),
        (active_model_id or "").strip().lower(),
    ]
    active_mmproj = bool(cfg.llm.resolved_mmproj_path())
    for preset in MODEL_PRESETS:
        fname = preset["model_filename"].lower()
        fstem = Path(fname).stem.lower()
        wants_mmproj = bool(preset.get("mmproj_filename"))
        if wants_mmproj and cfg.llm.force_text_audio != bool(preset.get("force_text_audio")):
            continue
        if wants_mmproj == active_mmproj and any(c in (fname, fstem) for c in candidates if c):
            return preset["id"]
    return "custom"


def apply_model_preset(cfg: DuplexKitConfig, preset_id: str) -> Dict[str, Any]:
    """Apply a recommended model preset (model path + mmproj + prompts + runtime tuning) to `cfg`."""
    target = next((p for p in MODEL_PRESETS if p["id"] == preset_id), None)
    if target is None:
        valid = [p["id"] for p in MODEL_PRESETS]
        raise ValueError(f"Unknown model preset {preset_id!r}; expected one of {valid}")

    model_path = _resolve_preset_model_path(target["model_filename"], target)
    if not cfg.mock and not model_path.is_file():
        raise FileNotFoundError(
            f"Model file for preset '{preset_id}' not found: {model_path}"
        )

    mm_fname = str(target.get("mmproj_filename") or "")
    mm_path_str = ""
    if mm_fname:
        mm_path = _resolve_preset_model_path(mm_fname, target)
        if not cfg.mock and not mm_path.is_file():
            raise FileNotFoundError(
                f"mmproj file for preset '{preset_id}' not found: {mm_path}"
            )
        mm_path_str = str(mm_path)

    prev_model_path = cfg.llm.resolved_model_path()
    prev_mmproj_path = cfg.llm.resolved_mmproj_path()
    previous_force_text = cfg.llm.force_text_audio
    prev_fg_prompt = cfg.prompts.foreground_system
    prev_th_prompt = cfg.prompts.thinker_system

    cfg.llm.model_path = str(model_path)
    cfg.llm.mmproj_path = mm_path_str
    cfg.llm.force_text_audio = bool(target.get("force_text_audio"))

    values = dict(target["values"])
    runtime_updates = {k: v for k, v in values.items() if not k.startswith("prompts.")}
    applied = apply_runtime_config_updates(cfg, runtime_updates)

    # Also apply non-schema duplex/prompt fields explicitly
    if "duplex.speak_prob_threshold" in values:
        cfg.duplex.speak_prob_threshold = float(values["duplex.speak_prob_threshold"])
        if "duplex.speak_prob_threshold" not in applied:
            applied.append("duplex.speak_prob_threshold")
    if "prompts.foreground_system" in values:
        cfg.prompts.foreground_system = str(values["prompts.foreground_system"])
        applied.append("prompts.foreground_system")
    if "prompts.thinker_system" in values:
        cfg.prompts.thinker_system = str(values["prompts.thinker_system"])
        applied.append("prompts.thinker_system")

    model_changed = os.path.normcase(os.path.abspath(prev_model_path)) != os.path.normcase(
        os.path.abspath(str(model_path))
    )
    prev_mm_norm = os.path.normcase(os.path.abspath(prev_mmproj_path)) if prev_mmproj_path else ""
    new_mm_norm = os.path.normcase(os.path.abspath(mm_path_str)) if mm_path_str else ""
    mmproj_changed = prev_mm_norm != new_mm_norm
    prompt_changed = (
        prev_fg_prompt != cfg.prompts.foreground_system
        or prev_th_prompt != cfg.prompts.thinker_system
    )
    return {
        "preset_id": preset_id,
        "model_path": str(model_path),
        "mmproj_path": mm_path_str,
        "applied": applied,
        "model_changed": bool(model_changed or mmproj_changed or previous_force_text != cfg.llm.force_text_audio),
        "prompt_changed": prompt_changed,
    }


def _toml_literal(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return repr(round(val, 6))
    escaped = str(val).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def save_config_toml(cfg: DuplexKitConfig, dest_path: Optional[Union[str, Path]] = None) -> Path:
    """Persist current `DuplexKitConfig` to `config.toml`."""
    target = Path(dest_path) if dest_path else (REPO_ROOT / "config.toml")
    lines: List[str] = [
        "# Generated by DuplexKit Web UI / API",
        "",
    ]
    sections = [
        ("server", cfg.server),
        ("ui", cfg.ui),
        ("llm", cfg.llm),
        ("thinker", cfg.thinker),
        ("asr", cfg.asr),
        ("tts", cfg.tts),
        ("audio", cfg.audio),
        ("duplex", cfg.duplex),
        ("prompts", cfg.prompts),
    ]
    for sec_name, obj in sections:
        lines.append(f"[{sec_name}]")
        for field_name, val in obj.__dict__.items():
            lines.append(f"{field_name} = {_toml_literal(val)}")
        lines.append("")

    for spk in cfg.speakers:
        lines.append("[[speakers]]")
        lines.append(f"id = {_toml_literal(spk.id)}")
        lines.append(f"label = {_toml_literal(spk.label)}")
        lines.append(f"persona = {_toml_literal(spk.persona)}")
        lines.append("")

    target.write_text("\n".join(lines), encoding="utf-8")
    cfg.config_source = str(target)
    return target
