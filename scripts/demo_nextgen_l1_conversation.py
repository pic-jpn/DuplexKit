#!/usr/bin/env python3
"""
Plan 1 (L1 次世代デュアルストリーミング全二重) 実機デモンストレーション
  Demo 1: 4ターン連続フルデュプレックス会話 (spk_bright_assistant 応答 × 男性ユーザー音声)
    - Turn 1: 挨拶・雑談の低遅延キャッチボール
    - Turn 2: 文脈維持＋同形異音語 (辛い=からい) 対策A+C
    - Turn 3: 長め発話への VAP 同期重複相槌 + AI発話中の聞き手相槌スルー (誤停止0%)
    - Turn 4: 「すみません、やっぱりカフェの話題に戻してもいい？」による高速 Barge-in＋話題転換
  Demo 2: ゼロショット声質＆ペルソナ即時切替 (執事セバスチャン spk_polite_butler)

生成WAV・詳細タイムラインレポート:
  eval_outputs/demo_nextgen_l1/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)

from duplex_kit.llm.backends import SpeechStyleDirective
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.engine import FrameStepResult, RealtimeFullDuplexEngine, SessionContext
from duplex_kit.tts.zero_shot_tts import SpeakerProfile

OUT_DIR = REPO_ROOT / "eval_outputs" / "demo_nextgen_l1"
CLIP_DIR = OUT_DIR / "user_clips"

SR = 24000
FRAME_SAMPLES = 1920
FRAME_SEC = 0.080

BRIGHT_REF_WAV = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_bright_assistant.wav")
SPK_USER_1_WAV = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_user_1.wav")
SPK_CALM_WAV = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_calm_operator.wav")
BACKCHANNEL_WAV = REPO_ROOT / "eval_outputs" / "tts_candidates" / "miotts_v2_44k" / "MioTTS-0.6B_01_backchannel.wav"


def _load_wav_24k(path: Path) -> torch.Tensor:
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    t = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))
    if sr != SR:
        n_out = max(1, int(round(float(t.numel()) * SR / float(sr))))
        t = F.interpolate(t.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)
    return t


def _trim_silence(wav: torch.Tensor, thr: float = 0.008, pad_ms: int = 20) -> torch.Tensor:
    x = wav.detach().cpu().float().view(-1)
    nz = torch.nonzero(torch.abs(x) >= thr, as_tuple=False).view(-1)
    if nz.numel() == 0:
        return x
    pad = int(round(pad_ms * 0.001 * SR))
    s = max(0, int(nz[0].item()) - pad)
    e = min(x.numel(), int(nz[-1].item()) + pad + 1)
    return x[s:e]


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


def _save_mix_and_stereo(
    prefix: Path,
    user_frames: List[torch.Tensor],
    step_pairs: List[Tuple[float, FrameStepResult]],
    save_ai_only: bool = True,
) -> Dict[str, Any]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    n = len(step_pairs)
    u_padded = list(user_frames)
    if len(u_padded) < n:
        u_padded.extend(_silence_frames(n - len(u_padded)))

    u_cat = torch.cat([u.detach().cpu().float().view(-1) for u in u_padded[:n]], dim=0)
    a_cat = torch.cat([r.ai_pcm_frame.detach().cpu().float().view(-1) for _, r in step_pairs], dim=0)
    mix = torch.clamp(u_cat * 0.80 + a_cat, -0.98, 0.98)
    stereo = torch.stack([torch.clamp(u_cat * 0.90, -0.98, 0.98), torch.clamp(a_cat, -0.98, 0.98)], dim=1)

    mix_path = Path(f"{prefix}_mix.wav")
    stereo_path = Path(f"{prefix}_stereo.wav")
    sf.write(str(mix_path), mix.numpy(), SR)
    sf.write(str(stereo_path), stereo.numpy(), SR)
    out = {
        "mix_wav": _to_repo_rel(mix_path),
        "stereo_wav": _to_repo_rel(stereo_path),
        "duration_sec": round(len(mix) / SR, 2),
    }
    if save_ai_only:
        ai_path = Path(f"{prefix}_ai_only.wav")
        sf.write(str(ai_path), a_cat.numpy(), SR)
        out["ai_only_wav"] = _to_repo_rel(ai_path)
    return out


def _synth_user_clip(
    engine: RealtimeFullDuplexEngine,
    tag: str,
    text: str,
    ref_wav: Path,
    speaker_id: str,
) -> Tuple[torch.Tensor, str]:
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    p = CLIP_DIR / f"{tag}.wav"
    if not p.is_file():
        spk = SpeakerProfile.from_reference(
            speaker_id=speaker_id,
            ref_wav_path=str(ref_wav),
            sample_rate=SR,
        )
        wav = engine.tts_backend.synthesize_clause(
            text=text,
            speaker=spk,
            style=SpeechStyleDirective(style="natural"),
            use_cache=False,
        )
        wav = _trim_silence(wav, pad_ms=20)
        # 合成クリップ後半で 640ms 以上の無音ギャップ後に幻覚反復が出た場合は最初の発話部分のみ残す
        win = int(0.08 * SR)
        if wav.numel() > int(2.2 * SR):
            n_w = wav.numel() // win
            w_rms = torch.sqrt(torch.mean(wav[: n_w * win].view(n_w, win) ** 2, dim=1))
            min_speech_w = int(1.8 / 0.08)
            sil_run = 0
            for wi in range(min_speech_w, n_w):
                if float(w_rms[wi].item()) < 0.004:
                    sil_run += 1
                else:
                    if sil_run >= 8:
                        cut_idx = min(wav.numel(), (wi - sil_run) * win + int(0.02 * SR))
                        wav = wav[:cut_idx]
                        break
                    sil_run = 0
        sf.write(str(p), wav.numpy(), SR)
    else:
        wav = _trim_silence(_load_wav_24k(p), pad_ms=20)
    sv_txt, _ = engine.shared_asr.transcribe_waveform(wav, sample_rate=SR)
    return wav, sv_txt


def _step_realtime(
    engine: RealtimeFullDuplexEngine,
    session: SessionContext,
    frames: List[torch.Tensor],
    all_user_frames: List[torch.Tensor],
    all_step_pairs: List[Tuple[float, FrameStepResult]],
) -> Tuple[int, int]:
    start_idx = len(all_step_pairs)
    next_t = time.perf_counter()
    for f in frames:
        all_user_frames.append(f)
        res = engine.step_waveform(session, f, block_on_generation=False)
        all_step_pairs.append((time.perf_counter(), res))
        next_t += FRAME_SEC
        now = time.perf_counter()
        if next_t > now:
            time.sleep(next_t - now)
        else:
            next_t = now
    return start_idx, len(all_step_pairs)


def _step_until_ai_quiet(
    engine: RealtimeFullDuplexEngine,
    session: SessionContext,
    all_user_frames: List[torch.Tensor],
    all_step_pairs: List[Tuple[float, FrameStepResult]],
    max_wait_sec: float = 12.0,
    trailing_pause_frames: int = 5,
) -> None:
    """現在進行中のAI発話・バックグラウンド生成が完了するまで実時間ペースで空フレームを送る."""
    max_frames = int(round(max_wait_sec / FRAME_SEC))
    silent_done_streak = 0
    for _ in range(max_frames):
        _step_realtime(engine, session, _silence_frames(1), all_user_frames, all_step_pairs)
        gen_alive = session.active_gen_thread is not None and session.active_gen_thread.is_alive()
        speaking = session.vocal_buffer.is_speaking
        if (not gen_alive) and (not speaking):
            silent_done_streak += 1
            if silent_done_streak >= trailing_pause_frames:
                break
        else:
            silent_done_streak = 0


def _measure_turn_gap(
    all_step_pairs: List[Tuple[float, FrameStepResult]],
    last_user_global_idx: int,
    search_end_idx: int,
) -> Dict[str, Any]:
    last_wall = all_step_pairs[last_user_global_idx][0]
    first_ai_idx = None
    first_ai_wall = None
    for i in range(last_user_global_idx + 1, min(search_end_idx, len(all_step_pairs))):
        tw, r = all_step_pairs[i]
        rms = float(torch.sqrt(torch.mean(r.ai_pcm_frame.float() ** 2)).item())
        if (not r.is_muted) and (not r.is_backchannel_frame) and rms >= 0.004:
            first_ai_idx = i
            first_ai_wall = tw
            break
    return {
        "wall_post_speech_gap_ms": round((first_ai_wall - last_wall) * 1000.0, 1) if first_ai_wall else None,
        "sim_post_speech_gap_ms": round((first_ai_idx - last_user_global_idx) * 80.0, 1) if first_ai_idx is not None else None,
    }


def _transcribe_ai_slice(
    engine: RealtimeFullDuplexEngine,
    step_pairs: List[Tuple[float, FrameStepResult]],
    start_idx: int,
    end_idx: int,
) -> str:
    pcs = [r.ai_pcm_frame.detach().cpu().float().view(-1) for _, r in step_pairs[start_idx:end_idx]]
    if not pcs:
        return ""
    wav = _trim_silence(torch.cat(pcs, dim=0), thr=0.005, pad_ms=10)
    if wav.numel() < int(0.18 * SR):
        return ""
    txt, _ = engine.shared_asr.transcribe_waveform(wav, sample_rate=SR)
    return txt


def main() -> None:
    global OUT_DIR, CLIP_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-backend", default=None, help="Override preset tts_backend (e.g. http)")
    parser.add_argument("--tts-url", default=None, help="Override tts_endpoint_url (e.g. http://127.0.0.1:7861/tts)")
    parser.add_argument("--irodori-steps", type=int, default=12, help="Override Irodori steps")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    parser.add_argument("--no-kana-assist", action="store_true", help="Disable kana reading assist prompt")
    args = parser.parse_args()

    if args.out_dir:
        OUT_DIR = Path(args.out_dir)
        CLIP_DIR = OUT_DIR / "user_clips"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_boot0 = time.perf_counter()
    overrides: Dict[str, Any] = {}
    if args.tts_backend:
        overrides["tts_backend"] = args.tts_backend
    if args.tts_url:
        overrides["tts_endpoint_url"] = args.tts_url
    if args.irodori_steps:
        overrides["first_clause_irodori_steps"] = args.irodori_steps
        overrides["irodori_steps"] = args.irodori_steps
    if args.no_kana_assist:
        overrides["enable_kana_reading_assist"] = False
    cfg = DuplexKitConfig.preset_nextgen_l1(**overrides)
    engine = RealtimeFullDuplexEngine(cfg)
    boot_ms = (time.perf_counter() - t_boot0) * 1000.0
    torch.cuda.reset_peak_memory_stats()
    hip_g = bool(getattr(engine.tts_backend, "hip_graph_ok", False))
    print(f"[Demo] Engine ready in {boot_ms:.1f}ms (tts={cfg.tts_backend}, hip_graph={hip_g})", flush=True)

    # Regenerate fresh user clips with clean spk_user_1.wav / spk_bright_assistant.wav
    if CLIP_DIR.is_dir():
        for old_wav in CLIP_DIR.glob("*.wav"):
            old_wav.unlink()

    u1, u1_sv = _synth_user_clip(engine, "d1_t1_v2", "こんにちは！今日の午後から少し散歩しようと思ってるんだ。", SPK_USER_1_WAV, "demo_user_male")
    u2, u2_sv = _synth_user_clip(engine, "d1_t2_v2", "途中でからいカレーのお店に寄りたいんですが、おすすめはありますか？", SPK_USER_1_WAV, "demo_user_male")
    u3a, u3a_sv = _synth_user_clip(engine, "d1_t3a_v2", "実は最近ずっと仕事が忙しくて、", SPK_USER_1_WAV, "demo_user_male")
    u3b, u3b_sv = _synth_user_clip(engine, "d1_t3b_v2", "やっと今日ゆっくり休めるんだよね。", SPK_USER_1_WAV, "demo_user_male")
    u3_bc = _trim_silence(_load_wav_24k(BACKCHANNEL_WAV), pad_ms=10)
    u4a, u4a_sv = _synth_user_clip(engine, "d1_t4a_v2", "日本の四季の魅力を二文くらいで楽しく教えてくれる？", SPK_USER_1_WAV, "demo_user_male")
    u4b, u4b_sv = _synth_user_clip(engine, "d1_t4b_v2", "すみません、やっぱりカフェの話題に戻してもいい？", SPK_USER_1_WAV, "demo_user_male")
    u_concierge_q, u_cq_sv = _synth_user_clip(engine, "d2_concierge_q_v2", "今日のお茶菓子は何がおすすめですか？", SPK_USER_1_WAV, "demo_user_male")

    print(f"[Demo] Prepared user clips: t1={u1_sv!r} | t2={u2_sv!r} | t3={u3a_sv!r}+{u3b_sv!r} | t4={u4a_sv!r}->{u4b_sv!r}", flush=True)

    # ------------------------------------------------------------------
    # Demo 1: 4-Turn Continuous Full-Duplex Conversation
    # ------------------------------------------------------------------
    sess = engine.start_session(
        speaker_id="spk_bright_assistant",
        ref_wav_path=str(BRIGHT_REF_WAV),
        prewarm_phrases=True,
    )
    all_u_frames: List[torch.Tensor] = []
    all_steps: List[Tuple[float, FrameStepResult]] = []
    turns_log: List[Dict[str, Any]] = []

    # Turn 1
    t1_s, _ = _step_realtime(engine, sess, _to_frames(u1), all_u_frames, all_steps)
    t1_last_u = len(all_steps) - 1
    _step_until_ai_quiet(engine, sess, all_u_frames, all_steps)
    t1_e = len(all_steps)
    turns_log.append({
        "turn": 1,
        "topic": "挨拶・散歩の雑談",
        "time_range_sec": [round(t1_s * 0.08, 2), round(t1_e * 0.08, 2)],
        "user_input_asr": sess.recognized_utterances[-1].text if sess.recognized_utterances else "",
        "ai_planned_text": sess.current_planned_assistant_text,
        "ai_spoken_asr_check": _transcribe_ai_slice(engine, all_steps, t1_last_u + 1, t1_e),
        **_measure_turn_gap(all_steps, t1_last_u, t1_e),
        "latency_log": dict(sess.turn_latency_logs[-1]) if sess.turn_latency_logs else {},
    })
    print(f"[Turn 1] gap={turns_log[-1]['wall_post_speech_gap_ms']}ms AI={turns_log[-1]['ai_planned_text']!r}", flush=True)

    # Turn 2 (multi-turn context + 辛い=からい)
    t2_s, _ = _step_realtime(engine, sess, _to_frames(u2), all_u_frames, all_steps)
    t2_last_u = len(all_steps) - 1
    _step_until_ai_quiet(engine, sess, all_u_frames, all_steps)
    t2_e = len(all_steps)
    turns_log.append({
        "turn": 2,
        "topic": "同形異音語(からいカレー)＋文脈継続",
        "time_range_sec": [round(t2_s * 0.08, 2), round(t2_e * 0.08, 2)],
        "user_input_asr": sess.recognized_utterances[-1].text if sess.recognized_utterances else "",
        "ai_planned_text": sess.current_planned_assistant_text,
        "ai_spoken_asr_check": _transcribe_ai_slice(engine, all_steps, t2_last_u + 1, t2_e),
        **_measure_turn_gap(all_steps, t2_last_u, t2_e),
        "latency_log": dict(sess.turn_latency_logs[-1]) if sess.turn_latency_logs else {},
    })
    print(f"[Turn 2] gap={turns_log[-1]['wall_post_speech_gap_ms']}ms AI={turns_log[-1]['ai_planned_text']!r}", flush=True)

    # Turn 3 (longer speech + VAP backchannel + listener backchannel no-stop during AI speech)
    bc_before_t3 = sess.backchannel_count
    bi_before_t3 = len(sess.barge_in_events)
    t3_s, _ = _step_realtime(
        engine, sess, _to_frames(u3a) + _silence_frames(2) + _to_frames(u3b), all_u_frames, all_steps
    )
    t3_last_u = len(all_steps) - 1
    # Wait for AI to start speaking its main turn
    t_wait0 = time.perf_counter()
    while (not sess.vocal_buffer.is_speaking_turn) and (time.perf_counter() - t_wait0 < 2.0):
        _step_realtime(engine, sess, _silence_frames(1), all_u_frames, all_steps)
    _step_realtime(engine, sess, _silence_frames(5), all_u_frames, all_steps)
    # Inject user listener backchannel ("うんうん") overlapping AI playback
    _step_realtime(engine, sess, _to_frames(u3_bc), all_u_frames, all_steps)
    _step_until_ai_quiet(engine, sess, all_u_frames, all_steps)
    t3_e = len(all_steps)
    turns_log.append({
        "turn": 3,
        "topic": "長話VAP重複相槌 + AI発話中の聞き手相槌(誤停止0)",
        "time_range_sec": [round(t3_s * 0.08, 2), round(t3_e * 0.08, 2)],
        "user_input_asr": sess.recognized_utterances[-1].text if sess.recognized_utterances else "",
        "ai_planned_text": sess.current_planned_assistant_text,
        "ai_spoken_asr_check": _transcribe_ai_slice(engine, all_steps, t3_last_u + 1, t3_e),
        "ai_backchannels_during_turn": sess.backchannel_count - bc_before_t3,
        "false_barge_in_count": len(sess.barge_in_events) - bi_before_t3,
        **_measure_turn_gap(all_steps, t3_last_u, t3_e),
        "latency_log": dict(sess.turn_latency_logs[-1]) if sess.turn_latency_logs else {},
    })
    print(
        f"[Turn 3] gap={turns_log[-1]['wall_post_speech_gap_ms']}ms bc={turns_log[-1]['ai_backchannels_during_turn']} "
        f"false_bi={turns_log[-1]['false_barge_in_count']} AI={turns_log[-1]['ai_planned_text']!r}",
        flush=True,
    )

    # Turn 4 (AI begins answering Seasons -> User interrupts -> AI stops & pivots to Cafe)
    t4_s, _ = _step_realtime(engine, sess, _to_frames(u4a), all_u_frames, all_steps)
    t_wait0 = time.perf_counter()
    while (not sess.vocal_buffer.is_speaking_turn) and (time.perf_counter() - t_wait0 < 2.0):
        _step_realtime(engine, sess, _silence_frames(1), all_u_frames, all_steps)
    _step_realtime(engine, sess, _silence_frames(5), all_u_frames, all_steps)

    bi_onset_frames = _to_frames(u4b)
    onset_local = next(
        (k for k, f in enumerate(bi_onset_frames) if float(torch.sqrt(torch.mean(f.float() ** 2)).item()) >= 0.020),
        0,
    )
    bi_global_start = len(all_steps)
    _step_realtime(engine, sess, bi_onset_frames, all_u_frames, all_steps)
    t4_last_u = len(all_steps) - 1
    _step_until_ai_quiet(engine, sess, all_u_frames, all_steps)
    flushed = engine.flush_session(sess)
    for r in flushed:
        all_user_frames.extend(_silence_frames(1))
        all_steps.append((time.perf_counter(), r))
    t4_e = len(all_steps)

    stop_ms = None
    for idx_g in range(bi_global_start, t4_e):
        if all_steps[idx_g][1].barge_in_triggered:
            stop_ms = round(max(1, (idx_g - (bi_global_start + onset_local) + 1)) * 80.0, 1)
            break

    turns_log.append({
        "turn": 4,
        "topic": "途中割り込み (Barge-in) + カフェ話題への切替",
        "time_range_sec": [round(t4_s * 0.08, 2), round(t4_e * 0.08, 2)],
        "barge_in_stop_latency_ms": stop_ms,
        "barge_in_events": list(sess.barge_in_events),
        "user_interrupt_asr": sess.recognized_utterances[-1].text if sess.recognized_utterances else "",
        "ai_followup_text": sess.current_planned_assistant_text,
        "ai_followup_asr_check": _transcribe_ai_slice(engine, all_steps, t4_last_u + 1, t4_e),
        **_measure_turn_gap(all_steps, t4_last_u, t4_e),
    })
    print(f"[Turn 4] stop_ms={stop_ms}ms followup_AI={turns_log[-1]['ai_followup_text']!r}", flush=True)

    d1_files = _save_mix_and_stereo(OUT_DIR / "01_full_duplex_conversation", all_u_frames, all_steps, save_ai_only=True)
    d1_summary = {
        "files": d1_files,
        "turns": turns_log,
        "all_backchannel_events": list(sess.backchannel_events),
        "user_backchannel_events": list(sess.user_backchannel_events),
        "barge_in_events": list(sess.barge_in_events),
    }
    sess.close()

    # ------------------------------------------------------------------
    # Demo 2: Calm Concierge Persona Zero-Shot Voice Clone Demo
    # ------------------------------------------------------------------
    sess_b = engine.start_session(
        persona_prompt="あなたは落ち着いたコンシェルジュです。丁寧で品のある敬語で簡潔にお応えください。",
        speaker_id="spk_calm_operator",
        ref_wav_path=str(SPK_CALM_WAV),
        prewarm_phrases=True,
    )
    bu_frames: List[torch.Tensor] = []
    b_steps: List[Tuple[float, FrameStepResult]] = []
    _step_realtime(engine, sess_b, _to_frames(u_concierge_q), bu_frames, b_steps)
    b_last_u = len(b_steps) - 1
    _step_until_ai_quiet(engine, sess_b, bu_frames, b_steps)
    for r in engine.flush_session(sess_b):
        bu_frames.extend(_silence_frames(1))
        b_steps.append((time.perf_counter(), r))
    d2_files = _save_mix_and_stereo(OUT_DIR / "02_butler_persona", bu_frames, b_steps, save_ai_only=False)
    d2_gap = _measure_turn_gap(b_steps, b_last_u, len(b_steps))
    d2_summary = {
        "files": d2_files,
        "user_input_asr": sess_b.recognized_utterances[-1].text if sess_b.recognized_utterances else "",
        "ai_planned_text": sess_b.current_planned_assistant_text,
        "ai_spoken_asr_check": _transcribe_ai_slice(engine, b_steps, b_last_u + 1, len(b_steps)),
        **d2_gap,
        "latency_log": dict(sess_b.turn_latency_logs[-1]) if sess_b.turn_latency_logs else {},
    }
    sess_b.close()
    print(f"[Demo 2 Butler] gap={d2_gap['wall_post_speech_gap_ms']}ms AI={d2_summary['ai_planned_text']!r}", flush=True)

    torch.cuda.synchronize()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 1)
    report = {
        "preset": "preset_nextgen_l1",
        "boot_ms": round(boot_ms, 1),
        "peak_wsl_rocm_vram_mb": peak_vram_mb,
        "user_clips_asr": {
            "t1": u1_sv,
            "t2": u2_sv,
            "t3a": u3a_sv,
            "t3b": u3b_sv,
            "t4a": u4a_sv,
            "t4b": u4b_sv,
            "d2_concierge_q": u_cq_sv,
        },
        "demo1_conversation": d1_summary,
        "demo2_butler": d2_summary,
    }
    rep_path = OUT_DIR / "demo_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Demo] Finished! peak_vram={peak_vram_mb}MB -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
