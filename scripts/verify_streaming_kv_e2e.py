"""
E2E verification of Route-B (StreamingKVDuplexEngine + Windows streaming_kv_server.py).
Runs inside WSL2 (matching scripts/web_server.py) against http://127.0.0.1:8080.
"""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import time
import wave

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit import (
    LocalFullDuplexAudioIO,
    StreamingKVDuplexEngine,
    DuplexKitConfig,
)


def load_wav_24k(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    n = len(raw) // 2
    t = torch.tensor(struct.unpack(f"<{n}h", raw), dtype=torch.float32) / 32768.0
    if ch > 1:
        t = t.view(-1, ch).mean(dim=1)
    if sr != 24000:
        n_out = max(1, int(round(t.numel() * 24000 / sr)))
        t = F.interpolate(t.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)
    return t


def feed_wav_realtime(io_mgr: LocalFullDuplexAudioIO, session, wav_24k: torch.Tensor, tail_frames: int = 12):
    spf = io_mgr.engine.samples_per_frame
    n_frames = (wav_24k.numel() + spf - 1) // spf
    pad = n_frames * spf - wav_24k.numel()
    if pad > 0:
        wav_24k = torch.cat([wav_24k, torch.zeros(pad)], dim=0)
    events = []
    for i in range(n_frames + tail_frames):
        frame = wav_24k[i * spf : (i + 1) * spf] if i < n_frames else torch.zeros(spf)
        res, _ = io_mgr.step_io_frame(session, frame.view(1, 1, spf), block_on_generation=False)
        if res.barge_in_triggered or res.backchannel_triggered:
            events.append((res.frame_index, res.barge_in_triggered, res.backchannel_text))
        time.sleep(0.06)
    return events


def main() -> None:
    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="formant_mock")
    engine = StreamingKVDuplexEngine(config=cfg)
    io_mgr = LocalFullDuplexAudioIO(engine=engine, enable_aec=False)
    session = engine.start_session(
        persona_prompt="あなたは明るく親しみやすい日本語の音声対話AIです。",
        speaker_id="spk_bright_assistant",
    )

    print("=== [TEST 1] Streaming KV Direct Turn (d2_concierge_q_v2.wav) ===")
    w1 = load_wav_24k(ROOT_DIR / "eval_outputs/demo_irodori_v5/user_clips/d2_concierge_q_v2.wav")
    feed_wav_realtime(io_mgr, session, w1, tail_frames=10)
    t0 = time.monotonic()
    spf = io_mgr.engine.samples_per_frame
    while not session.vocal_buffer.is_speaking and (time.monotonic() - t0) < 8.0:
        io_mgr.step_io_frame(session, torch.zeros(1, 1, spf), block_on_generation=False)
        time.sleep(0.06)
    assert session.vocal_buffer.is_speaking, "Expected AI speech to start from Streaming KV turn!"
    if session.active_gen_thread:
        session.active_gen_thread.join(timeout=8.0)
    print("  planned_ai:", session.current_planned_assistant_text)
    print("  latency:", session.turn_latency_logs[-1] if session.turn_latency_logs else None)
    assert "<|channel>" not in session.current_planned_assistant_text, "Thought tag leaked!"

    print("\n=== [TEST 2] AI-Speaking Backchannel (expect CONTINUE, no interruption) ===")
    session.vocal_buffer.reset()
    session.overlap_events.clear()
    tts = engine.tts_backend
    for c in (
        "日本の四季の魅力ですが、まず春は桜が美しく、",
        "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
    ):
        session.vocal_buffer.enqueue_clause_waveform(tts.synthesize_clause(c, session.speaker_profile), text=c)
    session.current_planned_assistant_text = "日本の四季の魅力ですが、まず春は桜が美しく、夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。"

    w_bc = load_wav_24k(ROOT_DIR / "eval_outputs/gate3b_kanji_reading_bench/wavs/miotts/miotts_kanji_01_backchannel.wav")
    ev_bc = feed_wav_realtime(io_mgr, session, w_bc, tail_frames=4)
    if session.overlap_thread:
        session.overlap_thread.join(timeout=5.0)
    print("  overlap_events:", session.overlap_events)
    assert len(session.overlap_events) > 0, "Expected overlap events"
    assert not any(b for _, b, _ in ev_bc), f"Backchannel should NOT trigger barge-in: {ev_bc}"
    assert any(e["action"] == "CONTINUE" for e in session.overlap_events), f"Expected CONTINUE in {session.overlap_events}"

    print("\n=== [TEST 3] AI-Speaking Topic Change (d1_t4b_v2.wav -> HOLD/STEER) ===")
    session.vocal_buffer.reset()
    session.vocal_buffer.start_new_assistant_turn()
    session.overlap_events.clear()
    st = engine._get_kv_state(session)
    st.overlap_active = False
    st.overlap_probe_in_flight = False
    st.overlap_chunk_frames.clear()
    for c in (
        "日本の四季の魅力ですが、まず春は桜が美しく、",
        "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
    ):
        session.vocal_buffer.enqueue_clause_waveform(tts.synthesize_clause(c, session.speaker_profile), text=c)
    w_steer = load_wav_24k(ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t4b_v2.wav")
    feed_wav_realtime(io_mgr, session, w_steer, tail_frames=6)
    if session.overlap_thread:
        session.overlap_thread.join(timeout=8.0)
    print("  overlap_events:", session.overlap_events)
    assert any(e["action"] in ("HOLD", "STEER", "YIELD") for e in session.overlap_events), (
        f"Expected interrupt action, got {session.overlap_events}"
    )

    session.close()
    print("\n[PASS] All Streaming KV E2E checks passed!")


if __name__ == "__main__":
    main()
