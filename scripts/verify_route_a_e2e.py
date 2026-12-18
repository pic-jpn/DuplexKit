"""
Route-A (NativeAudioDuplexEngine + LocalFullDuplexAudioIO + web_server import)
80ms リアルタイムフレーム検証スクリプト.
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

from scripts.web_server import FullDuplexWebServer  # noqa: F401 - verify clean import
from duplex_kit import (
    LocalFullDuplexAudioIO,
    NativeAudioDuplexEngine,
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


def feed_wav_frames(io_mgr: LocalFullDuplexAudioIO, session, wav_24k: torch.Tensor, silence_tail_frames: int = 8):
    spf = io_mgr.engine.samples_per_frame
    n_frames = (wav_24k.numel() + spf - 1) // spf
    pad = n_frames * spf - wav_24k.numel()
    if pad > 0:
        wav_24k = torch.cat([wav_24k, torch.zeros(pad)], dim=0)
    events = []
    for i in range(n_frames + silence_tail_frames):
        frame = wav_24k[i * spf : (i + 1) * spf] if i < n_frames else torch.zeros(spf)
        res, _ = io_mgr.step_io_frame(session, frame.view(1, 1, spf), block_on_generation=False)
        if res.recognized_user_text or res.user_backchannel_text or res.barge_in_triggered:
            events.append((res.frame_index, res.recognized_user_text, res.user_backchannel_text, res.barge_in_triggered))
        time.sleep(0.01)
    return events


def main() -> None:
    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="formant_mock")
    engine = NativeAudioDuplexEngine(config=cfg)
    io_mgr = LocalFullDuplexAudioIO(engine=engine, enable_aec=False)
    session = engine.start_session()

    print("=== [1] Direct Audio Turn (d1_t1_v2.wav) ===")
    w1 = load_wav_24k(ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t1_v2.wav")
    ev1 = feed_wav_frames(io_mgr, session, w1, silence_tail_frames=10)
    # Wait for background generation to enqueue audio
    t0 = time.monotonic()
    while not session.vocal_buffer.is_speaking and (time.monotonic() - t0) < 10.0:
        time.sleep(0.05)
    assert session.vocal_buffer.is_speaking, "Direct audio turn should start AI speech"
    print("  events:", ev1)
    print("  planned_ai:", session.current_planned_assistant_text)
    print("  latency:", session.turn_latency_logs[-1] if session.turn_latency_logs else None)

    print("\n=== [2] Overlap during AI speech (d1_t4b_v2.wav -> YIELD or STEER) ===")
    # Ensure AI has multiple clauses queued so overlap happens during active speech
    tts = engine.tts_backend
    for c in (
        "日本の四季の魅力ですが、まず春は桜が美しく、",
        "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
    ):
        session.vocal_buffer.enqueue_clause_waveform(tts.synthesize_clause(c, session.speaker_profile), text=c)

    w_int = load_wav_24k(ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t4b_v2.wav")
    ev2 = feed_wav_frames(io_mgr, session, w_int, silence_tail_frames=12)
    t0 = time.monotonic()
    while session.overlap_thread is not None and session.overlap_thread.is_alive() and (time.monotonic() - t0) < 10.0:
        res, _ = io_mgr.step_io_frame(session, torch.zeros(1, 1, engine.samples_per_frame))
        if res.user_backchannel_text or res.barge_in_triggered:
            ev2.append((res.frame_index, res.recognized_user_text, res.user_backchannel_text, res.barge_in_triggered))
        time.sleep(0.02)
    # Drain one more frame to flush pending event
    res, _ = io_mgr.step_io_frame(session, torch.zeros(1, 1, engine.samples_per_frame))
    if res.user_backchannel_text or res.barge_in_triggered:
        ev2.append((res.frame_index, res.recognized_user_text, res.user_backchannel_text, res.barge_in_triggered))

    print("  overlap_events:", session.overlap_events)
    print("  frame_events:", ev2)
    assert len(session.overlap_events) >= 1, "Overlap evaluation should have fired"
    session.close()
    print("\n=== ALL ROUTE-A E2E CHECKS PASSED ===")


if __name__ == "__main__":
    main()
