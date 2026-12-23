"""DuplexKit: Single-Model Multi-Seq TextKV Full-Duplex Voice AI Reference Implementation."""

from .config import DuplexKitConfig, SpeakerPreset, load_config
from .audio import (
    AudioNormalizer,
    ProsodySnapshot,
    SpeechCppASR,
    StreamingProsodyTracker,
    detect_speech_cpp_asr,
)
from .llm import (
    ClauseStreamParser,
    LLMStreamEvent,
    SpeechStyleDirective,
    SplitBrainThinker,
    StreamingKVBrain,
    ThoughtBoard,
)
from .runtime import (
    AdaptiveEchoCanceller,
    DuplexSessionContext,
    FrameStepResult,
    LocalFullDuplexAudioIO,
    StreamingKVDuplexEngine,
    create_duplex_engine,
)
from .tts import (
    BaseZeroShotTTSBackend,
    ProceduralFormantTTSBackend,
    SpeakerProfile,
    SpeechCppZeroShotTTSBackend,
    StreamingVocalCordBuffer,
    create_tts_backend,
)

__all__ = [
    "AdaptiveEchoCanceller",
    "AudioNormalizer",
    "BaseZeroShotTTSBackend",
    "ClauseStreamParser",
    "DuplexKitConfig",
    "DuplexSessionContext",
    "FrameStepResult",
    "LLMStreamEvent",
    "LocalFullDuplexAudioIO",
    "ProceduralFormantTTSBackend",
    "ProsodySnapshot",
    "SpeakerPreset",
    "SpeakerProfile",
    "SpeechCppASR",
    "SpeechCppZeroShotTTSBackend",
    "SpeechStyleDirective",
    "SplitBrainThinker",
    "StreamingKVBrain",
    "StreamingKVDuplexEngine",
    "StreamingProsodyTracker",
    "StreamingVocalCordBuffer",
    "ThoughtBoard",
    "create_duplex_engine",
    "create_tts_backend",
    "detect_speech_cpp_asr",
    "load_config",
]
