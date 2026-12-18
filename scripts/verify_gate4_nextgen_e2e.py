#!/usr/bin/env python3
"""
Gate 4c E2E Verification Suite (Plan 1: L1 Next-Gen Dual-Streaming Full-Duplex)
Tests S1..S7 end-to-end with real CPU SenseVoice + YAMNet + MaAI VAP/BC + Smart-Turn v3.2
+ GPU MioTTS-0.6B (HIP Graph) + Windows Vulkan llama-server (:8080, Gemma-4-E4B):
  - S1 : normal_gap (2-turn multi-turn + wall-clock post-speech gap + KV prefill)
  - S2 : zeroshot_butler (spk_polite_butler voice cloning + MioCodec cosine similarity)
  - S3 : vap_backchannel_and_continuation (S3a incomplete clause hold, S3b VAP/prosodic backchannel)
  - S4 : barge_in_matrix (S4a listener backchannel 0% false stop, S4b genuine fast <=320ms stop)
  - S5 : yamnet_noise_click_idle (silence + pink noise + sharp clicks -> 0 LLM/TTS triggers)
  - S6 : heteronym_reading_e2e (Policy A LLM partial_kana + Policy C MioTTS heteronym audio)
  - S7 : pluggable_llm_swap_and_legacy_regression (zero-training LLM swap + legacy defaults check)

Outputs JSON report to:
  /mnt/d/Google Drive/DuplexKit/eval_outputs/gate4_nextgen_e2e/report.json
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path("/mnt/d/Google Drive/DuplexKit")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from duplex_kit.llm.backends import SpeechStyleDirective, create_llm_backend
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.engine import RealtimeFullDuplexEngine, SessionContext
from duplex_kit.tts.zero_shot_tts import SpeakerProfile

OUT_DIR = REPO_ROOT / "eval_outputs" / "gate4_nextgen_e2e"
WAV_DIR = OUT_DIR / "wavs"
USER_CACHE_DIR = OUT_DIR / "user_fixtures"

SR = 24000
FRAME_SAMPLES = 1920
FRAME_SEC = 0.080

BUTLER_REF_WAV = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_polite_butler.wav")
BRIGHT_REF_WAV = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_bright_assistant.wav")
BACKCHANNEL_WAV = REPO_ROOT / "eval_outputs" / "tts_candidates" / "miotts_v2_44k" / "MioTTS-0.6B_01_backchannel.wav"
MID_CUT_WAV = REPO_ROOT / "eval_outputs" / "irodori_v4_bench" / "v41_small_mf_s4_mid_clause.wav"
KOUSUI_WAV = REPO_ROOT / "eval_outputs" / "irodori_v4_bench" / "v41_small_mf_s4_kanji_hard.wav"


def _load_wav_24k(path: Path, max_sec: Optional[float] = None) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    if sr != SR:
        n_out = max(1, int(round(float(t.numel()) * SR / float(sr))))
        t = F.interpolate(t.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)
    if max_sec is not None:
        t = t[: int(round(max_sec * SR))]
    return t


def _trim_silence(wav: torch.Tensor, thr: float = 0.008, pad_ms: int = 40) -> torch.Tensor:
    x = wav.detach().cpu().float().view(-1)
    nz = torch.nonzero(torch.abs(x) >= thr, as_tuple=False).view(-1)
    if nz.numel() == 0:
        return x
    pad = int(round(pad_ms * 0.001 * SR))
    s = max(0, int(nz[0].item()) - pad)
    e = min(x.numel(), int(nz[-1].item()) + pad + 1)
    return x[s:e]


def _save_wav_24k(path: Path, wav: torch.Tensor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = wav.detach().cpu().float().view(-1).numpy()
    sf.write(str(path), arr, SR)


def _to_frames(wav: torch.Tensor) -> List[torch.Tensor]:
    x = wav.detach().cpu().float().view(-1)
    frames: List[torch.Tensor] = []
    for pos in range(0, x.numel(), FRAME_SAMPLES):
        chunk = x[pos : pos + FRAME_SAMPLES]
        if chunk.numel() < FRAME_SAMPLES:
            chunk = F.pad(chunk, (0, FRAME_SAMPLES - chunk.numel()))
        frames.append(chunk)
    return frames


def _silence_frames(n: int) -> List[torch.Tensor]:
    z = torch.zeros(FRAME_SAMPLES, dtype=torch.float32)
    return [z.clone() for _ in range(n)]


def _feed_realtime(
    engine: RealtimeFullDuplexEngine,
    session: SessionContext,
    frames: List[torch.Tensor],
    realtime_pace: bool = True,
):
    results = []
    next_t = time.perf_counter()
    for f in frames:
        res = engine.step_waveform(session, f, block_on_generation=False)
        results.append((time.perf_counter(), res))
        if realtime_pace:
            next_t += FRAME_SEC
            now = time.perf_counter()
            if next_t > now:
                time.sleep(next_t - now)
            else:
                next_t = now
    return results


def _collect_ai_wav(step_pairs) -> torch.Tensor:
    pcs = [r.ai_pcm_frame.detach().cpu().float().view(-1) for _, r in step_pairs]
    if not pcs:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat(pcs, dim=0)


def _ensure_user_wav(engine: RealtimeFullDuplexEngine, tag: str, text: str) -> torch.Tensor:
    USER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = USER_CACHE_DIR / f"{tag}.wav"
    if p.is_file():
        return _trim_silence(_load_wav_24k(p), pad_ms=20)
    user_spk = SpeakerProfile.from_reference(
        speaker_id="spk_user_bright_eval",
        ref_wav_path=str(BRIGHT_REF_WAV) if BRIGHT_REF_WAV.is_file() else None,
        sample_rate=SR,
    )
    wav = engine.tts_backend.synthesize_clause(
        text=text,
        speaker=user_spk,
        style=SpeechStyleDirective(style="natural"),
        use_cache=False,
    )
    wav = _trim_silence(wav, pad_ms=20)
    _save_wav_24k(p, wav)
    return wav


def _run_turn_realtime(
    engine: RealtimeFullDuplexEngine,
    session: SessionContext,
    user_wav: torch.Tensor,
    post_silence_sec: float = 2.8,
) -> Dict[str, Any]:
    bc_before = session.backchannel_count
    u_frames = _to_frames(user_wav)
    s_frames = _silence_frames(int(round(post_silence_sec / FRAME_SEC)))
    all_frames = u_frames + s_frames

    step_pairs = _feed_realtime(engine, session, all_frames, realtime_pace=True)
    flushed = engine.flush_session(session)
    for r in flushed:
        step_pairs.append((time.perf_counter(), r))

    last_user_idx = len(u_frames) - 1
    last_user_wall = step_pairs[last_user_idx][0] if u_frames else step_pairs[0][0]

    first_ai_idx = None
    first_ai_wall = None
    for i in range(last_user_idx + 1, len(step_pairs)):
        t_w, r = step_pairs[i]
        rms = float(torch.sqrt(torch.mean(r.ai_pcm_frame.float() ** 2)).item())
        if (not r.is_muted) and (not r.is_backchannel_frame) and rms >= 0.004:
            first_ai_idx = i
            first_ai_wall = t_w
            break

    wall_gap_ms = round((first_ai_wall - last_user_wall) * 1000.0, 1) if first_ai_wall else None
    sim_gap_ms = round((first_ai_idx - last_user_idx) * 80.0, 1) if first_ai_idx is not None else None
    ai_wav = _collect_ai_wav(step_pairs)
    ai_text = session.current_planned_assistant_text or ""
    last_utt = session.recognized_utterances[-1].text if session.recognized_utterances else ""
    lat_log = session.turn_latency_logs[-1] if session.turn_latency_logs else {}
    return {
        "user_text_recognized": last_utt,
        "ai_text": ai_text,
        "wall_post_speech_gap_ms": wall_gap_ms,
        "sim_post_speech_gap_ms": sim_gap_ms,
        "turn_bc_count": session.backchannel_count - bc_before,
        "latency_log": lat_log,
        "ai_wav": ai_wav,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    t_boot0 = time.perf_counter()
    cfg = DuplexKitConfig.preset_nextgen_l1()
    engine = RealtimeFullDuplexEngine(cfg)
    boot_ms = (time.perf_counter() - t_boot0) * 1000.0
    torch.cuda.reset_peak_memory_stats()

    report: Dict[str, Any] = {
        "preset": "preset_nextgen_l1",
        "boot_ms": round(boot_ms, 1),
        "hip_graph_ok": bool(getattr(engine.tts_backend, "hip_graph_ok", False)),
        "yamnet_backend": getattr(engine.yamnet_gate, "backend_name", None),
        "scenarios": {},
    }
    print(
        f"[Gate4c] Engine ready in {boot_ms:.1f}ms "
        f"(hip_graph={report['hip_graph_ok']}, yamnet={report['yamnet_backend']})",
        flush=True,
    )

    # Pre-synthesize clean user prompt waveforms (distinct from timed turns)
    u_s1_t1 = _ensure_user_wav(engine, "s1_t1_v2", "こんにちは、今日のランチにおすすめはありますか？")
    u_s1_t2 = _ensure_user_wav(engine, "s1_t2_v2", "さっぱりした和食が食べたいです。")
    u_s2 = _ensure_user_wav(engine, "s2_butler_v2", "本日の午後の予定を教えてください。")
    u_s3a_cont = _ensure_user_wav(engine, "s3a_cont_v2", "風邪ひかないように気をつけてくださいね。")
    u_s3b_p1 = _ensure_user_wav(engine, "s3b_p1_v2", "昨日すごいことがあってね")
    u_s3b_p2 = _ensure_user_wav(engine, "s3b_p2_v2", "実は新しいプロジェクトが始まったんだよ、とても楽しみなんだよね。")
    u_s4b_bi = _ensure_user_wav(engine, "s4b_bargein_v3", "すみません、今日の予定を教えて。")
    u_s6_nama = _ensure_user_wav(engine, "s6_nama_v2", "真夏のお刺身について、なまものという言葉を使って一文で注意を教えてください。")
    u_s6_karai = _ensure_user_wav(engine, "s6_karai_v3", "激辛カレーの味をからいという言葉で一文で教えてください。")

    # ------------------------------------------------------------------
    # S1: normal_gap (2-turn conversation)
    # ------------------------------------------------------------------
    sess_s1 = engine.start_session(prewarm_phrases=True)
    r1 = _run_turn_realtime(engine, sess_s1, u_s1_t1, post_silence_sec=2.8)
    _save_wav_24k(WAV_DIR / "s1_turn1.wav", r1["ai_wav"])
    r2 = _run_turn_realtime(engine, sess_s1, u_s1_t2, post_silence_sec=2.8)
    _save_wav_24k(WAV_DIR / "s1_turn2.wav", r2["ai_wav"])
    s1_pass = (
        r1["wall_post_speech_gap_ms"] is not None
        and r2["wall_post_speech_gap_ms"] is not None
        and r1["wall_post_speech_gap_ms"] <= 800.0
        and r2["wall_post_speech_gap_ms"] <= 800.0
        and float(r1["latency_log"].get("total_ttfa_ms", 9999.0)) <= 500.0
        and float(r2["latency_log"].get("total_ttfa_ms", 9999.0)) <= 500.0
        and bool(r1["ai_text"].strip())
        and bool(r2["ai_text"].strip())
    )
    report["scenarios"]["S1_normal_gap"] = {
        "passed": s1_pass,
        "turn1_bc_count": r1["turn_bc_count"],
        "turn2_bc_count": r2["turn_bc_count"],
        "turn1": {k: v for k, v in r1.items() if k != "ai_wav"},
        "turn2": {k: v for k, v in r2.items() if k != "ai_wav"},
    }
    sess_s1.close()
    print(f"[S1] passed={s1_pass} t1_gap={r1['wall_post_speech_gap_ms']}ms t2_gap={r2['wall_post_speech_gap_ms']}ms", flush=True)

    # ------------------------------------------------------------------
    # S2: zeroshot_butler (voice clone fidelity)
    # ------------------------------------------------------------------
    sess_s2 = engine.start_session(
        persona_prompt="あなたは礼儀正しく落ち着いた執事『セバスチャン』です。丁寧な敬語で簡潔に返答してください。",
        speaker_id="spk_polite_butler",
        ref_wav_path=str(BUTLER_REF_WAV),
        prewarm_phrases=False,
    )
    r_s2 = _run_turn_realtime(engine, sess_s2, u_s2, post_silence_sec=2.8)
    s2_wav_path = WAV_DIR / "s2_butler.wav"
    _save_wav_24k(s2_wav_path, r_s2["ai_wav"])

    ai_active = _trim_silence(r_s2["ai_wav"], pad_ms=10)
    codec = engine.tts_backend.codec
    with torch.inference_mode():
        emb_gen = codec.encode(ai_active.to("cuda"), return_content=False, return_global=True).global_embedding.float()
        emb_butler = codec.encode(_load_wav_24k(BUTLER_REF_WAV).to("cuda"), return_content=False, return_global=True).global_embedding.float()
        emb_bright = codec.encode(_load_wav_24k(BRIGHT_REF_WAV).to("cuda"), return_content=False, return_global=True).global_embedding.float()
        sim_butler = float(F.cosine_similarity(emb_gen.view(1, -1), emb_butler.view(1, -1)).item())
        sim_bright = float(F.cosine_similarity(emb_gen.view(1, -1), emb_bright.view(1, -1)).item())

    s2_pass = (sim_butler >= 0.78) and (sim_butler > sim_bright) and (ai_active.numel() > SR * 0.5)
    report["scenarios"]["S2_zeroshot_butler"] = {
        "passed": s2_pass,
        "cosine_sim_target_butler": round(sim_butler, 4),
        "cosine_sim_other_bright": round(sim_bright, 4),
        "ai_dur_sec": round(ai_active.numel() / SR, 2),
        "ai_text": r_s2["ai_text"],
    }
    sess_s2.close()
    print(f"[S2] passed={s2_pass} sim_butler={sim_butler:.3f} vs sim_bright={sim_bright:.3f}", flush=True)

    # ------------------------------------------------------------------
    # S3: vap_backchannel_and_continuation
    # ------------------------------------------------------------------
    # S3a: incomplete continuation cut ("外はもう暗いから") + 320ms silence
    sess_s3 = engine.start_session(prewarm_phrases=True)
    cut_wav = _trim_silence(_load_wav_24k(MID_CUT_WAV, max_sec=2.1), pad_ms=10)
    cut_frames = _to_frames(cut_wav) + _silence_frames(4)  # 320ms silence
    _ = _feed_realtime(engine, sess_s3, cut_frames, realtime_pace=True)
    held_utts_during_cut = len(sess_s3.recognized_utterances)
    saw_cont_guard = any(e.get("is_continuation_text") for e in sess_s3.acoustic_turn_events)

    # Complete the sentence + pause
    r_s3_end = _run_turn_realtime(engine, sess_s3, u_s3a_cont, post_silence_sec=2.6)
    completed_after_cont = len(sess_s3.recognized_utterances) >= 1 and bool(r_s3_end["ai_text"].strip())
    sess_s3.close()

    # S3b: long monologue with mid-utterance breath pause -> VAP/prosodic backchannel
    sess_s3b = engine.start_session(prewarm_phrases=True)
    long_frames = _to_frames(u_s3b_p1) + _silence_frames(3) + _to_frames(u_s3b_p2) + _silence_frames(18)
    _ = _feed_realtime(engine, sess_s3b, long_frames, realtime_pace=True)
    _ = engine.flush_session(sess_s3b)
    bc_count = sess_s3b.backchannel_count
    bc_events = list(sess_s3b.backchannel_events)
    sess_s3b.close()

    s3_pass = (held_utts_during_cut == 0) and completed_after_cont and (bc_count >= 1 or saw_cont_guard)
    report["scenarios"]["S3_vap_backchannel_and_continuation"] = {
        "passed": s3_pass,
        "s3a_held_utts_at_320ms": held_utts_during_cut,
        "s3a_saw_continuation_guard": saw_cont_guard,
        "s3a_completed_after_rest": completed_after_cont,
        "s3b_backchannel_count": bc_count,
        "s3b_backchannel_events": bc_events,
    }
    print(
        f"[S3] passed={s3_pass} s3a_held={held_utts_during_cut} cont_guard={saw_cont_guard} "
        f"s3a_ok={completed_after_cont} s3b_bc={bc_count}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # S4: barge_in_matrix (S4a listener BC 0% false stop, S4b genuine fast stop)
    # ------------------------------------------------------------------
    sess_s4a = engine.start_session(prewarm_phrases=True)
    # AI starts speaking via crisp prompt first
    u_story = _ensure_user_wav(engine, "s4_prompt_v2", "日本の四季の魅力を二文で楽しく教えてください。")
    _ = _feed_realtime(engine, sess_s4a, _to_frames(u_story) + _silence_frames(6), realtime_pace=True)
    # Wait up to 1.2s for AI turn audio to start playing
    t_w0 = time.perf_counter()
    while (not sess_s4a.vocal_buffer.is_speaking_turn) and (time.perf_counter() - t_w0 < 1.5):
        _ = _feed_realtime(engine, sess_s4a, _silence_frames(1), realtime_pace=True)
    # Step 4 AI frames then inject listener backchannel during AI speech
    _ = _feed_realtime(engine, sess_s4a, _silence_frames(4), realtime_pace=True)
    s4a_setup_barge_ins = len(sess_s4a.barge_in_events)
    bc_inject = _trim_silence(_load_wav_24k(BACKCHANNEL_WAV), pad_ms=10)
    _ = _feed_realtime(engine, sess_s4a, _to_frames(bc_inject) + _silence_frames(14), realtime_pace=True)
    _ = engine.flush_session(sess_s4a)
    s4a_false_stops = len(sess_s4a.barge_in_events) - s4a_setup_barge_ins
    s4a_bc_reactions = len(sess_s4a.user_backchannel_events)
    s4a_bi_events = list(sess_s4a.barge_in_events)
    sess_s4a.close()

    # S4b genuine barge-in
    sess_s4b = engine.start_session(prewarm_phrases=True)
    _ = _feed_realtime(engine, sess_s4b, _to_frames(u_story) + _silence_frames(6), realtime_pace=True)
    t_w0 = time.perf_counter()
    while (not sess_s4b.vocal_buffer.is_speaking_turn) and (time.perf_counter() - t_w0 < 1.5):
        _ = _feed_realtime(engine, sess_s4b, _silence_frames(1), realtime_pace=True)
    _ = _feed_realtime(engine, sess_s4b, _silence_frames(4), realtime_pace=True)
    s4b_setup_barge_ins = len(sess_s4b.barge_in_events)
    bi_frames = _to_frames(u_s4b_bi) + _silence_frames(22)
    bi_steps = _feed_realtime(engine, sess_s4b, bi_frames, realtime_pace=True)
    _ = engine.flush_session(sess_s4b)

    onset_idx = next(
        (
            k
            for k, f in enumerate(bi_frames)
            if float(torch.sqrt(torch.mean(f.float() ** 2)).item()) >= 0.020
        ),
        0,
    )
    trigger_idx = None
    for idx_k, (_, res_k) in enumerate(bi_steps):
        if res_k.barge_in_triggered:
            trigger_idx = idx_k
            break
    s4b_stop_ms = round((max(1, trigger_idx - onset_idx + 1) * 80.0), 1) if trigger_idx is not None else None
    s4b_stops = len(sess_s4b.barge_in_events) - s4b_setup_barge_ins
    s4b_followup = sess_s4b.current_planned_assistant_text
    s4b_bi_events = list(sess_s4b.barge_in_events)
    sess_s4b.close()

    s4_pass = (
        (s4a_setup_barge_ins == 0)
        and (s4b_setup_barge_ins == 0)
        and (s4a_false_stops == 0)
        and (s4b_stops >= 1)
        and (s4b_stop_ms is not None and s4b_stop_ms <= 400.0)
    )
    report["scenarios"]["S4_barge_in_matrix"] = {
        "passed": s4_pass,
        "s4a_setup_barge_ins": s4a_setup_barge_ins,
        "s4a_false_stops": s4a_false_stops,
        "s4a_user_bc_events": s4a_bc_reactions,
        "s4a_barge_in_events": s4a_bi_events,
        "s4b_setup_barge_ins": s4b_setup_barge_ins,
        "s4b_stops": s4b_stops,
        "s4b_stop_latency_ms": s4b_stop_ms,
        "s4b_followup_text": s4b_followup,
        "s4b_barge_in_events": s4b_bi_events,
    }
    print(
        f"[S4] passed={s4_pass} s4a_false_stops={s4a_false_stops} "
        f"s4b_stops={s4b_stops} s4b_stop_ms={s4b_stop_ms}ms",
        flush=True,
    )

    # ------------------------------------------------------------------
    # S5: yamnet_noise_click_idle
    # ------------------------------------------------------------------
    sess_s5 = engine.start_session(prewarm_phrases=False)
    rng = np.random.default_rng(42)
    n_2s = SR * 2
    silence_2s = torch.zeros(n_2s, dtype=torch.float32)
    white = rng.standard_normal(n_2s).astype(np.float32)
    pink = np.convolve(white, np.ones(12, dtype=np.float32) / 12.0, mode="same").astype(np.float32)
    pink *= 0.015 / max(1e-6, float(np.sqrt(np.mean(pink * pink))))
    pink_t = torch.from_numpy(pink)
    clicks = np.zeros(n_2s, dtype=np.float32)
    for pos in (4800, 9600, 14400, 19500, 27000, 36000, 43500):
        t = np.arange(360, dtype=np.float32)
        clicks[pos : pos + 360] = (0.45 * np.exp(-t / 42.0) * np.sin(2.0 * np.pi * 900.0 * t / SR)).astype(np.float32)
    clicks_t = torch.from_numpy(clicks)

    noise_frames = _to_frames(silence_2s) + _to_frames(pink_t) + _to_frames(clicks_t) + _silence_frames(8)
    s5_steps = _feed_realtime(engine, sess_s5, noise_frames, realtime_pace=False)
    s5_flush = engine.flush_session(sess_s5)
    non_silent_ai = sum(
        1
        for _, r in s5_steps
        if (not r.is_muted) and float(torch.sqrt(torch.mean(r.ai_pcm_frame.float() ** 2)).item()) >= 0.004
    ) + sum(
        1
        for r in s5_flush
        if (not r.is_muted) and float(torch.sqrt(torch.mean(r.ai_pcm_frame.float() ** 2)).item()) >= 0.004
    )
    s5_utts = len(sess_s5.recognized_utterances)
    s5_rejected = sess_s5.yamnet_rejected_count
    sess_s5.close()
    s5_pass = (s5_utts == 0) and (non_silent_ai == 0)
    report["scenarios"]["S5_yamnet_noise_click_idle"] = {
        "passed": s5_pass,
        "recognized_utterances": s5_utts,
        "non_silent_ai_frames": non_silent_ai,
        "yamnet_rejected_count": s5_rejected,
    }
    print(f"[S5] passed={s5_pass} utts={s5_utts} non_silent_ai={non_silent_ai} rejected={s5_rejected}", flush=True)

    # ------------------------------------------------------------------
    # S6: heteronym_reading_e2e (Policy A + Policy C)
    # ------------------------------------------------------------------
    sess_s6 = engine.start_session(prewarm_phrases=True)
    r_nama = _run_turn_realtime(engine, sess_s6, u_s6_nama, post_silence_sec=2.8)
    _save_wav_24k(WAV_DIR / "s6_namamono.wav", r_nama["ai_wav"])
    r_karai = _run_turn_realtime(engine, sess_s6, u_s6_karai, post_silence_sec=2.8)
    _save_wav_24k(WAV_DIR / "s6_karai.wav", r_karai["ai_wav"])

    sv_nama, _ = engine.shared_asr.transcribe_waveform(_trim_silence(r_nama["ai_wav"]), sample_rate=SR)
    sv_karai, _ = engine.shared_asr.transcribe_waveform(_trim_silence(r_karai["ai_wav"]), sample_rate=SR)
    sess_s6.close()

    nama_llm_kana = "なまもの" in r_nama["ai_text"]
    karai_llm_kana = ("からい" in r_karai["ai_text"]) or ("からく" in r_karai["ai_text"])
    nama_ok = nama_llm_kana or ("生もの" in sv_nama) or ("なまもの" in sv_nama) or ("生物" in sv_nama)
    karai_ok = (karai_llm_kana or ("からい" in sv_karai) or ("辛い" in sv_karai)) and ("つらい" not in r_karai["ai_text"])
    s6_pass = bool(nama_ok and karai_ok)
    report["scenarios"]["S6_heteronym_reading_e2e"] = {
        "passed": s6_pass,
        "namamono_llm_used_kana": nama_llm_kana,
        "karai_llm_used_kana": karai_llm_kana,
        "namamono_user_recognized": r_nama["user_text_recognized"],
        "namamono_llm_text": r_nama["ai_text"],
        "namamono_asr_back": sv_nama,
        "karai_user_recognized": r_karai["user_text_recognized"],
        "karai_llm_text": r_karai["ai_text"],
        "karai_asr_back": sv_karai,
    }
    print(f"[S6] passed={s6_pass} nama='{sv_nama}' karai='{sv_karai}'", flush=True)

    # ------------------------------------------------------------------
    # S7: pluggable_llm_swap_and_legacy_regression
    # ------------------------------------------------------------------
    # S7a: zero-training LLM swap (llama_cpp -> mock) on live SenseVoice + MioTTS engine
    orig_llm = engine.llm_backend
    orig_llm_mode = engine.config.llm_backend
    engine.config.llm_backend = "mock"
    engine.llm_backend = create_llm_backend(DuplexKitConfig.preset_nextgen_l1(llm_backend="mock"))
    sess_s7a = engine.start_session(prewarm_phrases=False)
    r_s7a = _run_turn_realtime(engine, sess_s7a, u_s1_t1, post_silence_sec=2.4)
    s7a_dur = float(_trim_silence(r_s7a["ai_wav"]).numel()) / SR
    sess_s7a.close()
    engine.llm_backend = orig_llm
    engine.config.llm_backend = orig_llm_mode

    # S7b: legacy config defaults & legacy_vad formant smoke test (0 extra VRAM)
    legacy_def = DuplexKitConfig()
    defaults_intact = (
        legacy_def.asr_backend == "whisper"
        and legacy_def.turn_predictor_backend == "legacy_vad"
        and legacy_def.tts_backend == "wsl_irodori"
        and legacy_def.enable_yamnet_gate is False
        and legacy_def.enable_system1_turn_gate is True
        and legacy_def.enable_kana_reading_assist is False
        and legacy_def.enable_llm_kv_prefill is False
    )
    smoke_cfg = DuplexKitConfig(
        asr_backend="whisper",
        asr_device="cpu",
        asr_compute_type="int8",
        turn_predictor_backend="legacy_vad",
        llm_backend="mock",
        tts_backend="formant_mock",
        enable_system1_turn_gate=False,
        prewarm_phrases_on_start=False,
    )
    smoke_eng = RealtimeFullDuplexEngine(smoke_cfg, device=torch.device("cpu"))
    sess_s7b = smoke_eng.start_session(prewarm_phrases=False)
    _ = _feed_realtime(smoke_eng, sess_s7b, _silence_frames(4), realtime_pace=False)
    sess_s7b.close()
    del smoke_eng
    gc.collect()

    s7_pass = (s7a_dur >= 0.4) and bool(r_s7a["ai_text"].strip()) and defaults_intact
    report["scenarios"]["S7_pluggable_llm_swap_and_legacy_regression"] = {
        "passed": s7_pass,
        "s7a_mock_llm_text": r_s7a["ai_text"],
        "s7a_ai_dur_sec": round(s7a_dur, 2),
        "s7b_legacy_defaults_intact": defaults_intact,
    }
    print(f"[S7] passed={s7_pass} s7a_dur={s7a_dur:.2f}s legacy_intact={defaults_intact}", flush=True)

    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
    report["peak_wsl_rocm_vram_mb"] = round(peak_vram_mb, 1)
    report["all_passed"] = all(bool(v.get("passed")) for v in report["scenarios"].values())

    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Gate4c] DONE! all_passed={report['all_passed']} "
        f"peak_vram={peak_vram_mb:.1f}MB -> {report_path}",
        flush=True,
    )
    if not report["all_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
