"""
Unit & Integration Tests for the 2-Layer Streaming KV Adapter Architecture:
  - GGUF metadata auto-detection & model profiles (gemma4 / qwen_omni / ultravox / generic_chatml)
  - ThoughtStreamFilter (Gemma 4 <|channel>thought & Qwen <think>)
  - StreamingKVBrain in BOTH streaming mode and re-encode mode using a mock BaseKVDriver
  - Partial rollback capability fail-fast check (pure SSM guard)
  - InProcessKVBrainClient + StreamingKVDuplexEngine calibration propagation
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
from typing import Dict, List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit.llm.kv_driver import BaseKVDriver, KVModelCapabilities
from duplex_kit.llm.kv_profiles import (
    ModelKVProfile,
    ThoughtStreamFilter,
    detect_profile_name,
    resolve_model_profile,
)
from duplex_kit.llm.streaming_kv_server import StreamingKVBrain
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.streaming_kv_duplex import InProcessKVBrainClient, StreamingKVDuplexEngine


class MockKVDriver(BaseKVDriver):
    """Deterministic in-memory mock driver verifying both streaming and re-encode modes."""

    def __init__(
        self,
        architecture: str = "gemma4",
        model_name: str = "gemma-4-e4b-it",
        chat_template: str = "<|turn>user\n",
        supports_audio_stream: bool = True,
        supports_partial_rollback: bool = True,
        sample_sequence: List[str] | None = None,
    ):
        self._caps = KVModelCapabilities(
            sample_rate=16000,
            supports_audio_stream=supports_audio_stream,
            supports_partial_rollback=supports_partial_rollback,
            n_vocab=256000,
            n_embd=2048,
            architecture=architecture,
            model_name=model_name,
            chat_template=chat_template,
            default_media_marker="<__media__>",
            driver_name="mock_driver",
        )
        self._tok2id: Dict[str, int] = {"<eog>": 1}
        self._id2tok: Dict[int, str] = {1: "<eog>"}
        self._next_id = 10
        self.seq_positions: Dict[int, int] = {0: 0, 1: 0}
        self.seq_rm_calls: List[Tuple[int, int, int]] = []
        self.audio_begin_calls: List[Tuple[int, int, int, str]] = []
        self.audio_sync_calls: int = 0
        self.decoded_texts: List[str] = []
        self._sample_queue = list(sample_sequence or ["こんにちは", "！", "」"])
        self._sample_idx = 0
        self.next_logits: Dict[str, float] = {"W": 0.1, "B": 0.2, "S": 4.0, "I": -2.0, "C": -1.0, "H": 0.2, "Y": 0.5, "T": 3.5}

    def _intern(self, piece: str) -> int:
        if piece not in self._tok2id:
            tid = self._next_id
            self._next_id += 1
            self._tok2id[piece] = tid
            self._id2tok[tid] = piece
        return self._tok2id[piece]

    def capabilities(self) -> KVModelCapabilities:
        return self._caps

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> List[int]:
        if len(text) == 1:
            return [self._intern(text)]
        # Split into small deterministic chunks
        toks = [self._intern(ch) for ch in text[:16]] if text else []
        if len(text) > 16:
            toks.append(self._intern(text[16:]))
        return toks

    def token_to_piece(self, token_id: int) -> str:
        return self._id2tok.get(token_id, "")

    def is_eog(self, token_id: int) -> bool:
        return token_id == 1

    def memory_clear(self) -> None:
        self.seq_positions = {0: 0, 1: 0}

    def seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        self.seq_rm_calls.append((seq_id, p0, p1))
        self.seq_positions[seq_id] = p0
        return True

    def decode_tokens(self, tokens: List[int], start_pos: int, seq_id: int, need_last_logit: bool = False) -> int:
        self.decoded_texts.append("".join(self.token_to_piece(t) for t in tokens))
        new_pos = start_pos + len(tokens)
        self.seq_positions[seq_id] = new_pos
        return new_pos

    def get_logits_subset(self, token_ids: List[int]) -> Dict[int, float]:
        out = {}
        for tid in token_ids:
            ch = self.token_to_piece(tid)
            out[tid] = self.next_logits.get(ch, 0.0)
        return out

    def sample_next(self, temperature: float = 0.35, top_k: int = 24) -> int:
        if self._sample_idx < len(self._sample_queue):
            piece = self._sample_queue[self._sample_idx]
            self._sample_idx += 1
            return self._intern(piece)
        return 1  # EOG

    def audio_begin(self, seq_id: int, start_pos: int, step_ms: int, audio_open_prefix: str = "") -> int:
        self.audio_begin_calls.append((seq_id, start_pos, step_ms, audio_open_prefix))
        if self._caps.supports_audio_stream and audio_open_prefix:
            toks = self.tokenize(audio_open_prefix)
            return self.decode_tokens(toks, start_pos, seq_id=seq_id)
        return start_pos

    def audio_push_and_sync(self, seq_id: int, pcm_f32_bytes: bytes, current_pos: int) -> Tuple[int, int]:
        self.audio_sync_calls += 1
        n_rows = 10
        new_pos = current_pos + n_rows
        self.seq_positions[seq_id] = new_pos
        return new_pos, n_rows

    def audio_end(self, seq_id: int) -> None:
        return

    def close(self) -> None:
        return


def test_profile_detection_and_json_roundtrip() -> None:
    c_g4 = KVModelCapabilities(16000, True, True, 256000, 2048, "gemma4", "gemma-4-e4b", "<|turn>user", "<__media__>", "mock")
    assert detect_profile_name(c_g4) == "gemma4"

    c_qw = KVModelCapabilities(16000, False, True, 152064, 3584, "qwen2_5_omni", "Qwen2.5-Omni-7B", "<|im_start|>user\n<think>", "<__media__>", "mock")
    assert detect_profile_name(c_qw) == "qwen_omni"
    p_qw = resolve_model_profile(c_qw)
    assert p_qw.thought_suppress_prefix == "<think>\n</think>\n"
    assert p_qw.effective_step_ms(supports_audio_stream=False) == 480

    c_uv = KVModelCapabilities(16000, False, True, 128256, 4096, "llama", "ultravox-v0_5", "<|start_header_id|>user<|end_header_id|>", "<__media__>", "mock")
    assert detect_profile_name(c_uv) == "ultravox"

    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "prof.json"
        p_qw.calibration.speak_prob_threshold = 0.66
        p_qw.save_json(jp)
        loaded = resolve_model_profile(c_qw, profile_json_path=str(jp))
        assert abs(loaded.calibration.speak_prob_threshold - 0.66) < 1e-6


def test_thought_stream_filter() -> None:
    c_qw = KVModelCapabilities(16000, False, True, 152064, 3584, "qwen", "Qwen3-Omni", "<think>", "<__media__>", "mock")
    p_qw = resolve_model_profile(c_qw)
    f = ThoughtStreamFilter(p_qw, expected_tag="S")
    emitted = []
    for piece in ["<think>", "内部思考中", "</think>", "[S]「", "了解", "しました！", "」", "余分"]:
        out, stop = f.feed(piece)
        if out:
            emitted.append(out)
        if stop:
            break
    assert "".join(emitted) == "了解しました！", f"unexpected output: {emitted}"


def test_brain_streaming_and_reencode_modes() -> None:
    pcm_bytes = struct.pack("<3840f", *([0.05] * 3840))

    # 1. Gemma 4 Streaming mode
    d_g4 = MockKVDriver(architecture="gemma4", supports_audio_stream=True)
    b_g4 = StreamingKVBrain(driver=d_g4)
    assert b_g4.profile.name == "gemma4"
    res = b_g4.turn_push_probe(pcm_bytes)
    assert res["probed"] and res["p_s"] > 0.9
    evs = list(b_g4.turn_speak_stream())
    done_ev = [e for e in evs if e["event"] == "done"][0]
    assert done_ev["text"] == "こんにちは！"

    # 2. Qwen-Omni Re-encode mode (non-streaming audio encoder)
    d_qw = MockKVDriver(
        architecture="qwen2_5_omni",
        model_name="Qwen2.5-Omni-7B",
        chat_template="<|im_start|>user\n",
        supports_audio_stream=False,
        sample_sequence=["はい、", "どうぞ！", "」"],
    )
    b_qw = StreamingKVBrain(driver=d_qw)
    assert b_qw.profile.name == "qwen_omni"
    assert not b_qw.support_stream
    assert b_qw.step_ms >= 480
    res_qw = b_qw.turn_push_probe(pcm_bytes)
    assert res_qw["probed"] and res_qw["p_s"] > 0.9
    # Verify overlap path on seq_id=1
    ov_b = b_qw.overlap_begin("春は桜が", "夏は花火が")
    assert ov_b["ok"]
    ov_p = b_qw.overlap_push_probe(pcm_bytes)
    assert ov_p["probed"] and ov_p["action"] == "STEER"
    steer_evs = list(b_qw.overlap_steer_stream())
    assert steer_evs[-1]["event"] == "done"

    # 3. Pure SSM / non-rollbackable model must fail fast with clear error
    d_ssm = MockKVDriver(architecture="mamba", supports_partial_rollback=False)
    failed_fast = False
    try:
        StreamingKVBrain(driver=d_ssm)
    except RuntimeError as exc:
        failed_fast = "partial KV rollback" in str(exc)
    assert failed_fast, "Expected RuntimeError when partial rollback is unsupported"


def test_inprocess_engine_calibration_propagation() -> None:
    d_qw = MockKVDriver(
        architecture="qwen2_5_omni",
        model_name="Qwen2.5-Omni-7B",
        chat_template="<|im_start|>user\n",
        supports_audio_stream=False,
    )
    brain = StreamingKVBrain(driver=d_qw)
    brain.profile.calibration.speak_prob_threshold = 0.61
    brain.profile.calibration.mic_target_rms = 0.09

    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="formant_mock")
    engine = StreamingKVDuplexEngine(config=cfg, kv_brain=brain)
    assert isinstance(engine.kv_client, InProcessKVBrainClient)
    session = engine.start_session(persona_prompt="テスト")
    assert engine.active_profile_name == "qwen_omni"
    assert abs(engine.speak_prob_threshold - 0.61) < 1e-6
    assert abs(engine.mic_target_rms - 0.09) < 1e-6
    assert engine.chunk_frames == 6  # 480ms / 80ms
    session.close()


def main() -> None:
    test_profile_detection_and_json_roundtrip()
    print("[PASS] test_profile_detection_and_json_roundtrip")
    test_thought_stream_filter()
    print("[PASS] test_thought_stream_filter")
    test_brain_streaming_and_reencode_modes()
    print("[PASS] test_brain_streaming_and_reencode_modes")
    test_inprocess_engine_calibration_propagation()
    print("[PASS] test_inprocess_engine_calibration_propagation")
    print("\nALL KV ADAPTER TESTS PASSED!")


if __name__ == "__main__":
    main()
