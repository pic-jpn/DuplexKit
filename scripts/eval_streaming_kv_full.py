"""
Comprehensive 80ms Real-Time Full-Duplex Evaluation for Route-B (StreamingKVDuplexEngine).
Runs against live Windows streaming_kv_server (:8080) + live Windows speech.cpp Irodori-TTS (:7860).

Evaluates all 3 user checkpoints with realistic Japanese audio:
  [1] Normal conversation -> low response latency & natural Japanese reply
  [2] Mid-utterance hesitation & long monologue -> silent wait / backchannel / no premature cut-in,
      then clean reply once user finishes continuation
  [3] User speech during AI speech:
        3a. Backchannel ("へへ。なるほどね。") -> CONTINUE (no interruption)
        3b. Explicit stop ("あ、ちょっと待って、止めて。") -> YIELD / interrupt
        3c. Topic change ("すみません。やっぱりカフェの話題に戻してもいい？") -> HOLD -> STEER

Saves stereo duplex WAVs (L=User, R=AI) + JSON summary to eval_outputs/streaming_kv_eval/.
"""

from __future__ import annotations

import argparse
import json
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
    SpeakerProfile,
    StreamingKVDuplexEngine,
    DuplexKitConfig,
)

OUT_DIR = ROOT_DIR / "eval_outputs" / "streaming_kv_eval"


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


def save_stereo_wav_24k(path: Path, left_24k: torch.Tensor, right_24k: torch.Tensor) -> None:
    n = max(left_24k.numel(), right_24k.numel())
    l = F.pad(left_24k.detach().cpu().float().view(-1), (0, n - left_24k.numel()))
    r = F.pad(right_24k.detach().cpu().float().view(-1), (0, n - right_24k.numel()))
    stereo = torch.stack([l, r], dim=1).reshape(-1).clamp(-1.0, 1.0)
    pcm16 = (stereo * 32767.0).to(torch.int16).numpy().tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16)


def synth_clip(engine: StreamingKVDuplexEngine, session, text: str, speaker=None) -> torch.Tensor:
    spk = speaker if speaker is not None else session.speaker_profile
    wav = engine.tts_backend.synthesize_clause(text, spk)
    return wav.detach().cpu().float().view(-1)


def run_timeline(
    io_mgr: LocalFullDuplexAudioIO,
    session,
    user_wav_24k: torch.Tensor,
    extra_tail_sec: float = 12.0,
    realtime_sleep: float = 0.075,
    stop_after_ai_finishes: bool = True,
):
    """Feed user_wav_24k frame-by-frame at ~80ms real-time pacing until AI finishes speaking cleanly."""
    spf = io_mgr.engine.samples_per_frame
    speech_frames = (user_wav_24k.numel() + spf - 1) // spf
    tail_frames = int(round(extra_tail_sec / 0.08))
    total_frames = speech_frames + tail_frames

    user_rec = []
    ai_rec = []
    bc_events = []
    barge_in_events = []
    ai_first_speech_frame = None
    ai_was_speaking = False
    ai_finished_quiet = 0

    for i in range(total_frames):
        if i < speech_frames:
            chunk = user_wav_24k[i * spf : (i + 1) * spf]
            if chunk.numel() < spf:
                chunk = F.pad(chunk, (0, spf - chunk.numel()))
        else:
            chunk = torch.zeros(spf)

        res, _ = io_mgr.step_io_frame(session, chunk.view(1, 1, spf), block_on_generation=False)
        user_rec.append(chunk)
        ai_pcm = res.ai_pcm_frame.detach().cpu().float().view(-1)
        ai_rec.append(ai_pcm)

        if res.backchannel_triggered:
            bc_events.append({"t_sec": round(i * 0.08, 2), "text": res.backchannel_text})
        if res.barge_in_triggered:
            barge_in_events.append({"t_sec": round(i * 0.08, 2)})

        speaking_now = (not res.is_muted) and (not res.is_backchannel_frame) and (float(ai_pcm.abs().max()) > 1e-4)
        if speaking_now and ai_first_speech_frame is None:
            ai_first_speech_frame = i
        if speaking_now or (session.active_gen_thread is not None and session.active_gen_thread.is_alive()):
            if speaking_now:
                ai_was_speaking = True
            ai_finished_quiet = 0
        elif ai_was_speaking or (not stop_after_ai_finishes and i >= speech_frames and not session.vocal_buffer.is_speaking):
            ai_finished_quiet += 1
            if i >= speech_frames and ai_finished_quiet >= 8:  # 0.64s clean silence tail after AI finishes
                break

        time.sleep(realtime_sleep)

    return {
        "speech_frames": speech_frames,
        "speech_dur_sec": round(speech_frames * 0.08, 2),
        "ai_first_speech_frame": ai_first_speech_frame,
        "ai_first_speech_sec": round(ai_first_speech_frame * 0.08, 2) if ai_first_speech_frame is not None else None,
        "gap_after_speech_ms": (
            round((ai_first_speech_frame - speech_frames) * 80.0, 1)
            if ai_first_speech_frame is not None
            else None
        ),
        "bc_events": bc_events,
        "barge_in_events": barge_in_events,
        "user_wav": torch.cat(user_rec, dim=0),
        "ai_wav": torch.cat(ai_rec, dim=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="80ms Real-Time Full-Duplex WAV Evaluation")
    ap.add_argument("--out-dir", default=str(OUT_DIR), help="Directory to save stereo WAVs and summary.json")
    default_ref = ROOT_DIR / "voice" / "sample_voice.wav"
    ap.add_argument(
        "--ref-wav",
        default=str(default_ref) if default_ref.is_file() else "",
        help="AI reference WAV path (uses registered sample_voice on speech.cpp when set)",
    )
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = args.ref_wav.strip() or None
    user_sim_speaker = SpeakerProfile(speaker_id="spk_polite_butler")

    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="speech_cpp")
    engine = StreamingKVDuplexEngine(config=cfg)
    io_mgr = LocalFullDuplexAudioIO(engine=engine, enable_aec=False)
    persona = "あなたは明るく親しみやすい日本語の音声対話AI『アイ』です。自然なテンポで相槌を打ち、簡潔に応答します。"

    results = {}

    # ------------------------------------------------------------------
    # [1] Normal Conversation -> Low response latency
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 1] Normal Speech -> Response Latency & Quality")
    print("=" * 88)
    s1 = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    w_q = load_wav_24k(ROOT_DIR / "eval_outputs/demo_irodori_v5/user_clips/d2_concierge_q_v2.wav")
    r1 = run_timeline(io_mgr, s1, w_q, extra_tail_sec=12.0)
    if s1.active_gen_thread:
        s1.active_gen_thread.join(timeout=5.0)
    save_stereo_wav_24k(out_dir / "01_normal_turn.wav", r1["user_wav"], r1["ai_wav"])
    lat1 = s1.turn_latency_logs[-1] if s1.turn_latency_logs else None
    results["1_normal_turn"] = {
        "speech_dur_sec": r1["speech_dur_sec"],
        "ai_first_speech_sec": r1["ai_first_speech_sec"],
        "gap_after_speech_ms": r1["gap_after_speech_ms"],
        "latency": lat1,
        "ai_reply": s1.current_planned_assistant_text,
    }
    print(f"  Speech dur: {r1['speech_dur_sec']}s | AI first audio: {r1['ai_first_speech_sec']}s | Gap: {r1['gap_after_speech_ms']}ms")
    print(f"  Latency: {lat1}")
    print(f"  AI Reply: {s1.current_planned_assistant_text}")
    s1.close()

    # ------------------------------------------------------------------
    # [2a] Mid-utterance Hesitation (pause in middle + continuation)
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 2a] Mid-Utterance Hesitation -> Wait / Nudge without Cutting In")
    print("=" * 88)
    s2a = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    part1 = synth_clip(engine, s2a, "えーっと、昨日ね、ずっと行きたかったカフェに行ってさ、", speaker=user_sim_speaker)
    pause_09s = torch.zeros(int(24000 * 0.90))
    part2 = synth_clip(engine, s2a, "そこで飲んだ抹茶ラテがすごく美味しかったんだよね。", speaker=user_sim_speaker)
    w_hes = torch.cat([part1, pause_09s, part2], dim=0)
    p1_dur = round(part1.numel() / 24000.0, 2)
    p2_start = round((part1.numel() + pause_09s.numel()) / 24000.0, 2)
    r2a = run_timeline(io_mgr, s2a, w_hes, extra_tail_sec=12.0)
    if s2a.active_gen_thread:
        s2a.active_gen_thread.join(timeout=5.0)
    save_stereo_wav_24k(out_dir / "02a_hesitation_wait.wav", r2a["user_wav"], r2a["ai_wav"])
    premature_cut_in = (r2a["ai_first_speech_sec"] is not None) and (r2a["ai_first_speech_sec"] < p2_start)
    results["2a_hesitation"] = {
        "part1_end_sec": p1_dur,
        "part2_start_sec": p2_start,
        "speech_dur_sec": r2a["speech_dur_sec"],
        "ai_first_speech_sec": r2a["ai_first_speech_sec"],
        "premature_cut_in": premature_cut_in,
        "bc_events": r2a["bc_events"],
        "ai_reply": s2a.current_planned_assistant_text,
    }
    print(f"  Part1 end={p1_dur}s, Part2 start={p2_start}s, Total={r2a['speech_dur_sec']}s")
    print(f"  AI first audio={r2a['ai_first_speech_sec']}s | premature_cut_in={premature_cut_in}")
    print(f"  Backchannels during pause/talk: {r2a['bc_events']}")
    print(f"  AI Reply: {s2a.current_planned_assistant_text}")
    s2a.close()

    # ------------------------------------------------------------------
    # [2b] Long Continuous Monologue -> Listening Backchannel + Clean Turn End
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 2b] Long Story (15s Monologue) -> Backchannel & Wait Until Conclusion")
    print("=" * 88)
    s2b = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    # Clean single-speaker Japanese monologue (no baked-in second voice!)
    m1 = synth_clip(engine, s2b, "ねえ、聞いてよ。昨日ずっと欲しかったカメラがついに届いてさ、", speaker=user_sim_speaker)
    m2 = synth_clip(engine, s2b, "早速今朝公園に持って行って、桜の写真をいっぱい撮ってみたんだけど、", speaker=user_sim_speaker)
    m3 = synth_clip(engine, s2b, "想像以上に背景が綺麗にボケて、本当に最高だったんだよね。", speaker=user_sim_speaker)
    w_mono = torch.cat([m1, torch.zeros(int(24000 * 0.55)), m2, torch.zeros(int(24000 * 0.55)), m3], dim=0)
    r2b = run_timeline(io_mgr, s2b, w_mono, extra_tail_sec=12.0)
    if s2b.active_gen_thread:
        s2b.active_gen_thread.join(timeout=5.0)
    save_stereo_wav_24k(out_dir / "02b_monologue_backchannel.wav", r2b["user_wav"], r2b["ai_wav"])
    results["2b_monologue"] = {
        "speech_dur_sec": r2b["speech_dur_sec"],
        "ai_first_speech_sec": r2b["ai_first_speech_sec"],
        "gap_after_speech_ms": r2b["gap_after_speech_ms"],
        "bc_events": r2b["bc_events"],
        "ai_reply": s2b.current_planned_assistant_text,
    }
    print(f"  Monologue dur={r2b['speech_dur_sec']}s | AI first audio={r2b['ai_first_speech_sec']}s | Gap={r2b['gap_after_speech_ms']}ms")
    print(f"  Backchannels: {r2b['bc_events']}")
    print(f"  AI Reply: {s2b.current_planned_assistant_text}")
    s2b.close()

    # ------------------------------------------------------------------
    # [3a] AI-Speaking Overlap: User Backchannel -> CONTINUE
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 3a] Overlap Backchannel during AI Speech -> CONTINUE")
    print("=" * 88)
    s3a = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    ai_clauses = [
        "日本の四季の魅力ですが、まず春は桜が美しく、",
        "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
    ]
    s3a.vocal_buffer.start_new_assistant_turn()
    for c in ai_clauses:
        s3a.vocal_buffer.enqueue_clause_waveform(synth_clip(engine, s3a, c), text=c)
    s3a.current_planned_assistant_text = "".join(ai_clauses)

    w_bc_in = torch.cat([
        torch.zeros(int(24000 * 0.4)),
        load_wav_24k(ROOT_DIR / "eval_outputs/gate3b_kanji_reading_bench/wavs/miotts/miotts_kanji_01_backchannel.wav"),
    ], dim=0)
    r3a = run_timeline(io_mgr, s3a, w_bc_in, extra_tail_sec=8.0, stop_after_ai_finishes=False)
    save_stereo_wav_24k(out_dir / "03a_overlap_backchannel.wav", r3a["user_wav"], r3a["ai_wav"])
    results["3a_overlap_backchannel"] = {
        "overlap_events": s3a.overlap_events,
        "barge_in_events": r3a["barge_in_events"],
    }
    print(f"  Overlap events: {s3a.overlap_events}")
    print(f"  Barge-in triggered: {r3a['barge_in_events']}")
    s3a.close()

    # ------------------------------------------------------------------
    # [3b] AI-Speaking Overlap: Explicit Stop -> YIELD / Interrupt
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 3b] Overlap Explicit Stop during AI Speech -> YIELD / Interrupt")
    print("=" * 88)
    s3b = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    s3b.vocal_buffer.start_new_assistant_turn()
    for c in ai_clauses:
        s3b.vocal_buffer.enqueue_clause_waveform(synth_clip(engine, s3b, c), text=c)
    s3b.current_planned_assistant_text = "".join(ai_clauses)

    w_stop = torch.cat([
        torch.zeros(int(24000 * 0.4)),
        synth_clip(engine, s3b, "あ、ちょっと待って、一回止めてください。", speaker=user_sim_speaker),
    ], dim=0)
    r3b = run_timeline(io_mgr, s3b, w_stop, extra_tail_sec=4.0, stop_after_ai_finishes=False)
    save_stereo_wav_24k(out_dir / "03b_overlap_yield.wav", r3b["user_wav"], r3b["ai_wav"])
    results["3b_overlap_yield"] = {
        "overlap_events": s3b.overlap_events,
        "barge_in_events": r3b["barge_in_events"],
        "ai_still_speaking": s3b.vocal_buffer.is_speaking,
    }
    print(f"  Overlap events: {s3b.overlap_events}")
    print(f"  Barge-in triggered: {r3b['barge_in_events']} | ai_still_speaking={s3b.vocal_buffer.is_speaking}")
    s3b.close()

    # ------------------------------------------------------------------
    # [3c] AI-Speaking Overlap: Topic Change -> HOLD -> STEER
    # ------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("[CHECKPOINT 3c] Overlap Topic Change during AI Speech -> HOLD -> STEER")
    print("=" * 88)
    s3c = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant", ref_wav_path=ref_wav)
    s3c.vocal_buffer.start_new_assistant_turn()
    for c in ai_clauses:
        s3c.vocal_buffer.enqueue_clause_waveform(synth_clip(engine, s3c, c), text=c)
    s3c.current_planned_assistant_text = "".join(ai_clauses)

    w_steer = torch.cat([
        torch.zeros(int(24000 * 0.4)),
        load_wav_24k(ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t4b_v2.wav"),
    ], dim=0)
    r3c = run_timeline(io_mgr, s3c, w_steer, extra_tail_sec=10.0, stop_after_ai_finishes=False)
    save_stereo_wav_24k(out_dir / "03c_overlap_steer.wav", r3c["user_wav"], r3c["ai_wav"])
    results["3c_overlap_steer"] = {
        "overlap_events": s3c.overlap_events,
        "barge_in_events": r3c["barge_in_events"],
    }
    print(f"  Overlap events: {s3c.overlap_events}")
    s3c.close()

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved summary & stereo WAVs to {out_dir}")


if __name__ == "__main__":
    main()
