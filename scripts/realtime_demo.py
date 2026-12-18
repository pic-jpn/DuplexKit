import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import wave

_WSL_PY_OVERRIDES = Path("/home/ayame/universal_moshi_workspace/py_overrides")
try:
    _tf_major = int(importlib.metadata.version("transformers").split(".", 1)[0])
except Exception:
    _tf_major = 0
if _tf_major < 5 and _WSL_PY_OVERRIDES.exists():
    sys.path.insert(0, str(_WSL_PY_OVERRIDES))

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from duplex_kit import (
    AudioNormalizer,
    RealtimeFullDuplexEngine,
    SpeakerProfile,
    SpeechStyleDirective,
    DuplexKitConfig,
    WhisperTimestampExtractor,
)


def save_pcm_wav(path: Path, pcm_tensor: torch.Tensor, sample_rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = pcm_tensor.detach().cpu().float().view(-1).numpy()
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def get_weather_tool(location: str = "東京") -> Dict[str, Any]:
    """裏スレッドで非同期実行される外部天気APIツール."""
    time.sleep(0.18)
    return {
        "location": location,
        "condition": "晴れ時々曇り",
        "max_temp_c": 22,
        "rain_prob_percent": 10,
    }


def make_silence_frames(num_frames: int, samples_per_frame: int = 1920) -> List[torch.Tensor]:
    return [torch.zeros(1, 1, samples_per_frame, dtype=torch.float32) for _ in range(num_frames)]


def trim_edge_silence(wav_24k: torch.Tensor, sample_rate: int = 24000, keep_pad_sec: float = 0.04) -> torch.Tensor:
    """合成済みユーザー複数節をつなぐ際、TTSが前後に付加した過剰な無音パディングを除去して意図通りのポーズ長にする."""
    flat = wav_24k.detach().cpu().float().view(-1)
    if flat.numel() == 0:
        return wav_24k
    abs_w = flat.abs()
    peak = float(abs_w.max().item())
    if peak < 1e-4:
        return wav_24k
    thr = min(0.010, max(0.004, peak * 0.05))
    nz = torch.nonzero(abs_w >= thr, as_tuple=False).view(-1)
    if nz.numel() == 0:
        return wav_24k
    pad = int(round(keep_pad_sec * sample_rate))
    s = max(0, int(nz[0].item()) - pad)
    e = min(flat.numel(), int(nz[-1].item()) + pad)
    return flat[s:e].view(1, 1, -1)


def wav_to_80ms_frames(wav_24k: torch.Tensor, samples_per_frame: int = 1920) -> List[torch.Tensor]:
    flat = wav_24k.detach().cpu().float().view(-1)
    rem = flat.numel() % samples_per_frame
    if rem != 0:
        flat = torch.cat([flat, torch.zeros(samples_per_frame - rem, dtype=torch.float32)], dim=0)
    n_fr = max(1, flat.numel() // samples_per_frame)
    chunks = flat.view(n_fr, samples_per_frame)
    return [chunks[i].view(1, 1, samples_per_frame).clone() for i in range(n_fr)]


def feed_frames(
    engine: RealtimeFullDuplexEngine,
    session: Any,
    frames: List[torch.Tensor],
    pace_80ms: bool = False,
) -> List[Any]:
    out = []
    next_deadline = time.monotonic()
    for fr in frames:
        if pace_80ms:
            next_deadline += 0.080
        out.append(
            engine.step_waveform(
                session=session,
                user_pcm_frame=fr,
                block_on_generation=not pace_80ms,
            )
        )
        if pace_80ms:
            sleep_sec = next_deadline - time.monotonic()
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            else:
                next_deadline = time.monotonic()
    return out


def collect_ai_audio_only(step_results: List[Any], samples_per_frame: int = 1920) -> torch.Tensor:
    """無音待機区間および相槌を除き、AIが本編応答として発声したフレーム波形 (前後の微小余白付き) を結合する."""
    active_indices = [
        i
        for i, r in enumerate(step_results)
        if not r.is_muted and not getattr(r, "is_backchannel_frame", False)
    ]
    if not active_indices:
        return torch.zeros(1, 1, samples_per_frame)
    first_i = max(0, active_indices[0] - 1)
    last_i = min(len(step_results) - 1, active_indices[-1] + 2)
    pcms = [
        step_results[i].ai_pcm_frame.detach().cpu().view(-1)
        if not getattr(step_results[i], "is_backchannel_frame", False)
        else torch.zeros(samples_per_frame, dtype=torch.float32)
        for i in range(first_i, last_i + 1)
    ]
    return torch.cat(pcms, dim=0).view(1, 1, -1)


def collect_full_stereo_or_mix(
    user_frames: List[torch.Tensor],
    step_results: List[Any],
    samples_per_frame: int = 1920,
) -> torch.Tensor:
    """タイムライン全体でユーザー音声とAI音声をミックスした対話全体波形を生成する."""
    n = min(len(user_frames), len(step_results))
    mixed = []
    for i in range(n):
        u = user_frames[i].detach().cpu().view(-1) * 0.75
        a = step_results[i].ai_pcm_frame.detach().cpu().view(-1)
        mixed.append(torch.clamp(u + a, -0.98, 0.98))
    for i in range(n, len(step_results)):
        mixed.append(step_results[i].ai_pcm_frame.detach().cpu().view(-1))
    return torch.cat(mixed, dim=0).view(1, 1, -1)


def evaluate_wav_with_whisper(
    asr: WhisperTimestampExtractor,
    wav_path: Path,
    sample_rate: int = 24000,
) -> Dict[str, Any]:
    norm = AudioNormalizer(target_sr=sample_rate)
    wav = norm.load_and_normalize(wav_path, normalize_rms=False)
    rms = float(torch.sqrt(torch.mean(wav ** 2)).item())
    model = asr._get_whisper_model()
    if model is None:
        txt, _ = asr.transcribe_waveform(wav, sample_rate=sample_rate)
        return {"file": wav_path.name, "rms": round(rms, 4), "lang": "ja", "lang_prob": 1.0, "lp": -0.1, "cr": 1.0, "transcript": txt}

    wav_16k = asr._normalizer_16k.resample(wav.view(1, -1), orig_sr=sample_rate, target_sr=16000).view(-1).numpy()
    segs_auto, info_auto = model.transcribe(
        wav_16k,
        language=None,
        beam_size=2,
        temperature=[0.0],
        condition_on_previous_text=False,
        vad_filter=False,
    )
    txt_auto = "".join(s.text for s in segs_auto).strip()
    segs_ja, _ = model.transcribe(
        wav_16k,
        language="ja",
        beam_size=2,
        temperature=[0.0],
        condition_on_previous_text=False,
        vad_filter=False,
    )
    segs_ja = list(segs_ja)
    lp = float(np.mean([s.avg_logprob for s in segs_ja])) if segs_ja else float("nan")
    cr = float(np.mean([s.compression_ratio for s in segs_ja])) if segs_ja else float("nan")
    txt_ja = "".join(s.text for s in segs_ja).strip()
    return {
        "file": wav_path.name,
        "rms": round(rms, 4),
        "lang": info_auto.language,
        "lang_prob": round(float(info_auto.language_probability), 3),
        "lp": None if np.isnan(lp) else round(lp, 3),
        "cr": None if np.isnan(cr) else round(cr, 3),
        "transcript_auto": txt_auto,
        "transcript_ja": txt_ja,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DuplexKit Training-Free Modular Full-Duplex Architecture Demo & E2E Verifier"
    )
    parser.add_argument(
        "--llm-backend",
        choices=["hf", "openai_compat", "llama_cpp", "mock"],
        default="llama_cpp",
        help="使用するプラガブルLLMバックエンド (既定: llama_cpp GPU Vulkan)",
    )
    parser.add_argument("--llm-model", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--output-dir", type=str, default="eval_outputs/modular_duplex_v1")
    parser.add_argument("--ref-wav", type=str, default=None, help="全シナリオ (01〜06d) で共通使用するゼロショット参照音声 WAV パス")
    parser.add_argument("--mock", action="store_true", help="オフライン単体検証モード (Mock LLM + Formant TTS)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    global_ref_wav: Optional[Path] = None
    if args.ref_wav:
        cand_ref = SpeakerProfile._resolve_cross_os_file(args.ref_wav)
        if cand_ref is None:
            raise FileNotFoundError(f"Specified --ref-wav not found: {args.ref_wav}")
        global_ref_wav = cand_ref.resolve()

    def session_voice_kwargs(default_spk: str, default_ref: Optional[Path] = None) -> Dict[str, Any]:
        if global_ref_wav is not None:
            return {"speaker_id": global_ref_wav.stem, "ref_wav_path": global_ref_wav}
        return {"speaker_id": default_spk, "ref_wav_path": default_ref}

    config = DuplexKitConfig(
        llm_backend="mock" if args.mock else args.llm_backend,
        llm_model_name_or_path=args.llm_model,
        tts_backend="formant_mock" if args.mock else "wsl_irodori",
        prewarm_phrases_on_start=not args.mock,
        enable_paralinguistic_bridge=True,
    )

    t0 = time.time()
    engine = RealtimeFullDuplexEngine(config=config)
    engine.tool_executor.register_tool(
        name="get_weather",
        description="指定された都市の天気予報と最高気温を取得する",
        parameters={
            "type": "object",
            "properties": {"location": {"type": "string", "description": "都市名 (例: 東京)"}},
            "required": ["location"],
        },
        handler=get_weather_tool,
    )
    print(f"[{time.time() - t0:.1f}s] RealtimeFullDuplexEngine initialized (llm={config.llm_backend}, tts={config.tts_backend})", flush=True)

    user_spk = SpeakerProfile.from_reference(speaker_id="spk_user_1")
    report: Dict[str, Any] = {
        "ref_wav": str(global_ref_wav) if global_ref_wav is not None else None,
        "scenarios": {},
        "asr_evaluations": [],
    }
    wav_paths_to_eval: List[Tuple[str, Path, str]] = []

    # =========================================================================
    # シナリオ 1: 標準話者 (または --ref-wav 指定話者) での通常応答
    # =========================================================================
    print("\n--- [Scenario 1] Normal Exchange (spk_bright_assistant) ---", flush=True)
    sess1 = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u1_text = "こんにちは！今日の午後の予定について少し相談してもいいですか？"
    u1_wav = engine.tts_backend.synthesize_clause(u1_text, speaker=user_spk)
    sess1.ear.push_transcript_hint(u1_text)
    u1_frames = wav_to_80ms_frames(u1_wav) + make_silence_frames(12)
    res1 = feed_frames(engine, sess1, u1_frames) + engine.flush_session(sess1)
    ai1_wav = collect_ai_audio_only(res1)
    p1 = out_dir / "01_normal_bright_assistant.wav"
    save_pcm_wav(p1, ai1_wav)
    ai1_text = "".join(r.text_piece for r in res1)
    print(f"  User Recognized : {sess1.recognized_utterances[0].text if sess1.recognized_utterances else ''}", flush=True)
    print(f"  AI Spoken Text  : {ai1_text}", flush=True)
    print(f"  Turn Latency    : {sess1.turn_latency_logs}", flush=True)
    report["scenarios"]["01_normal_bright_assistant"] = {
        "user_text": u1_text,
        "ai_spoken_text": ai1_text,
        "paralinguistics": sess1.recognized_utterances[0].paralinguistics.to_prompt_tag() if sess1.recognized_utterances else "",
        "latency_ms": sess1.turn_latency_logs,
    }
    wav_paths_to_eval.append(("01_normal_bright_assistant", p1, ai1_text))
    sess1.close()

    # =========================================================================
    # シナリオ 2: 任意の外部参照音声 WAV を直接指定したゼロショット音声クローン (学習ゼロ)
    # =========================================================================
    print("\n--- [Scenario 2] Zero-Shot Voice Cloning from Reference WAV (spk_polite_butler.wav) ---", flush=True)
    butler_ref_wav = SpeakerProfile._resolve_cross_os_file(
        "/home/ayame/universal_moshi_workspace/voices/voicedesign_refs/spk_polite_butler.wav"
    )

    sess2 = engine.start_session(
        persona_prompt="あなたは冷静沈着で品のある執事『セバスチャン』です。常に丁寧な敬語で穏やかに応答します。",
        **session_voice_kwargs("spk_polite_butler", butler_ref_wav),
    )
    u2_text = "セバスチャン、紅茶を淹れて、今の気分に合う音楽もおすすめしてもらえるかな？"
    u2_wav = engine.tts_backend.synthesize_clause(u2_text, speaker=user_spk)
    sess2.ear.push_transcript_hint(u2_text)
    u2_frames = wav_to_80ms_frames(u2_wav) + make_silence_frames(12)
    res2 = feed_frames(engine, sess2, u2_frames) + engine.flush_session(sess2)
    ai2_wav = collect_ai_audio_only(res2)
    p2 = out_dir / "02_zeroshot_clone_butler.wav"
    save_pcm_wav(p2, ai2_wav)
    ai2_text = "".join(r.text_piece for r in res2)
    print(f"  Cloned Speaker  : {sess2.speaker_profile.speaker_id} (ref_b64={bool(sess2.speaker_profile.ref_wav_base64)})", flush=True)
    print(f"  AI Spoken Text  : {ai2_text}", flush=True)
    print(f"  Turn Latency    : {sess2.turn_latency_logs}", flush=True)
    report["scenarios"]["02_zeroshot_clone_butler"] = {
        "speaker_id": sess2.speaker_profile.speaker_id,
        "custom_ref_loaded": bool(sess2.speaker_profile.ref_wav_base64),
        "ai_spoken_text": ai2_text,
        "latency_ms": sess2.turn_latency_logs,
    }
    wav_paths_to_eval.append(("02_zeroshot_clone_butler", p2, ai2_text))
    sess2.close()

    # =========================================================================
    # シナリオ 3: 双方向パラ言語ブリッジ (疲労・小声 vs 明るく元気な声)
    # =========================================================================
    print("\n--- [Scenario 3] Bidirectional Paralinguistic Bridge (Tired/Quiet vs Cheerful/Energetic) ---", flush=True)
    sess3a = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u3a_text = "一応大丈夫ですのでまだ作業は続けられます。"
    # ゆっくり・小声 (duration_scale=1.35, gain=0.42) のユーザー音声を生成
    u3a_wav = engine.tts_backend.synthesize_clause(
        u3a_text,
        speaker=SpeakerProfile.from_reference(speaker_id="spk_user_5"),
        style=SpeechStyleDirective(style="gentle", duration_scale=1.35, gain=0.42),
    )
    sess3a.ear.push_transcript_hint(u3a_text)
    res3a = feed_frames(engine, sess3a, wav_to_80ms_frames(u3a_wav) + make_silence_frames(12)) + engine.flush_session(sess3a)
    ai3a_wav = collect_ai_audio_only(res3a)
    p3a = out_dir / "03a_paralinguistic_gentle_response.wav"
    save_pcm_wav(p3a, ai3a_wav)
    ai3a_text = "".join(r.text_piece for r in res3a)
    para_3a = sess3a.recognized_utterances[0].paralinguistics if sess3a.recognized_utterances else None
    print(f"  [3A Tired User] Tag : {para_3a.to_prompt_tag() if para_3a else ''}", flush=True)
    print(f"  [3A AI Response]    : {ai3a_text}", flush=True)
    print(f"  [3A Turn Latency]   : {sess3a.turn_latency_logs}", flush=True)

    sess3b = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u3b_text = "はい！今日はすごく調子が良くて、何でもどんどん進められそうです！"
    # 早口・大きめ・高トーン話者 (duration_scale=0.82, gain=1.25) のユーザー音声を生成
    u3b_wav = engine.tts_backend.synthesize_clause(
        u3b_text,
        speaker=SpeakerProfile.from_reference(speaker_id="spk_user_4"),
        style=SpeechStyleDirective(style="cheerful", duration_scale=0.82, gain=1.25),
    )
    sess3b.ear.push_transcript_hint(u3b_text)
    res3b = feed_frames(engine, sess3b, wav_to_80ms_frames(u3b_wav) + make_silence_frames(12)) + engine.flush_session(sess3b)
    ai3b_wav = collect_ai_audio_only(res3b)
    p3b = out_dir / "03b_paralinguistic_cheerful_response.wav"
    save_pcm_wav(p3b, ai3b_wav)
    ai3b_text = "".join(r.text_piece for r in res3b)
    para_3b = sess3b.recognized_utterances[0].paralinguistics if sess3b.recognized_utterances else None
    print(f"  [3B Energetic User] : {para_3b.to_prompt_tag() if para_3b else ''}", flush=True)
    print(f"  [3B AI Response]    : {ai3b_text}", flush=True)
    print(f"  [3B Turn Latency]   : {sess3b.turn_latency_logs}", flush=True)

    report["scenarios"]["03_paralinguistic_bridge"] = {
        "tired_user_tag": para_3a.to_prompt_tag() if para_3a else "",
        "tired_recommended_style": para_3a.recommended_ai_style if para_3a else "",
        "ai_gentle_response": ai3a_text,
        "tired_latency_ms": sess3a.turn_latency_logs,
        "energetic_user_tag": para_3b.to_prompt_tag() if para_3b else "",
        "energetic_recommended_style": para_3b.recommended_ai_style if para_3b else "",
        "ai_cheerful_response": ai3b_text,
        "energetic_latency_ms": sess3b.turn_latency_logs,
    }
    wav_paths_to_eval.append(("03a_paralinguistic_gentle_response", p3a, ai3a_text))
    wav_paths_to_eval.append(("03b_paralinguistic_cheerful_response", p3b, ai3b_text))
    sess3a.close()
    sess3b.close()

    # =========================================================================
    # シナリオ 4: 相槌オーバーラップ ＋ AI発話途中のユーザー割り込み (Barge-in) と履歴切り詰め
    # =========================================================================
    print("\n--- [Scenario 4] Full-Duplex Backchannel + Instant Barge-In & History Truncation ---", flush=True)
    sess4 = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u4_part1 = "あのね、最近新しいプロジェクトの企画書を作っているんだけど、"
    u4_part2 = "全体の構成や最近のAIトレンドについてアドバイスしてくれるかな？"
    w4_p1 = engine.tts_backend.synthesize_clause(u4_part1, speaker=user_spk)
    w4_p2 = engine.tts_backend.synthesize_clause(u4_part2, speaker=user_spk)
    sess4.ear.push_transcript_hint(u4_part1 + u4_part2)

    # Part1 -> 4フレーム(320ms)の息継ぎポーズ -> Part2 -> 12フレーム無音 (発話完了 -> AI長文応答開始)
    w4_p1_clean = trim_edge_silence(w4_p1)
    w4_p2_clean = trim_edge_silence(w4_p2)
    turn1_frames = wav_to_80ms_frames(w4_p1_clean) + make_silence_frames(4) + wav_to_80ms_frames(w4_p2_clean) + make_silence_frames(12)
    res4_turn1 = feed_frames(engine, sess4, turn1_frames, pace_80ms=not args.mock)

    # ノンブロッキング実時間ペーシングでAIが約1.8秒発声したところでユーザーが割り込み発話 (Barge-in)!
    ai_speaking_wait = make_silence_frames(28 if not args.mock else 22)
    res4_mid = feed_frames(engine, sess4, ai_speaking_wait, pace_80ms=not args.mock)

    u4_barge_text = "あ、ごめん、その前に今日の午後の予定を先に教えてくれる？"
    w4_barge = engine.tts_backend.synthesize_clause(u4_barge_text, speaker=user_spk)
    sess4.ear.push_transcript_hint(u4_barge_text)
    barge_frames = wav_to_80ms_frames(w4_barge) + make_silence_frames(14)
    res4_barge = feed_frames(engine, sess4, barge_frames, pace_80ms=not args.mock)
    res4_tail = engine.flush_session(sess4)

    all_u4_frames = turn1_frames + ai_speaking_wait + barge_frames
    all_res4 = res4_turn1 + res4_mid + res4_barge + res4_tail

    # 割り込み発生フレーム以降のAI回復応答のみのクリーン音声を抽出 (ASR明瞭度検証用)
    barge_step_positions = [i for i, r in enumerate(res4_barge) if r.barge_in_triggered]
    post_barge_steps = (
        res4_barge[barge_step_positions[-1] + 1 :] + res4_tail
        if barge_step_positions
        else res4_barge + res4_tail
    )
    post_barge_ai_wav = collect_ai_audio_only(post_barge_steps)
    p4_post = out_dir / "04a_post_barge_in_recovery_ai.wav"
    save_pcm_wav(p4_post, post_barge_ai_wav)

    full_mix_4 = collect_full_stereo_or_mix(all_u4_frames, all_res4)
    p4_mix = out_dir / "04b_full_duplex_barge_in_timeline_mix.wav"
    save_pcm_wav(p4_mix, full_mix_4)

    post_barge_text = "".join(r.text_piece for r in post_barge_steps)
    bc_triggered = any(r.backchannel_triggered for r in all_res4)
    barge_triggered = any(r.barge_in_triggered for r in all_res4)
    print(f"  Backchannel Fired   : {bc_triggered} (count={sess4.backchannel_count}, events={sess4.backchannel_events})", flush=True)
    print(f"  Suppressed End-BC   : {sess4.suppressed_backchannel_events}", flush=True)
    print(f"  Barge-In Fired      : {barge_triggered} | events={sess4.barge_in_events}", flush=True)
    print(f"  Truncated History   : {sess4.messages[-3] if len(sess4.messages) >= 3 else sess4.messages}", flush=True)
    print(f"  Post-Barge AI Text  : {post_barge_text}", flush=True)

    report["scenarios"]["04_backchannel_and_barge_in"] = {
        "backchannel_triggered": bc_triggered,
        "backchannel_events": sess4.backchannel_events,
        "suppressed_backchannel_events": sess4.suppressed_backchannel_events,
        "barge_in_triggered": barge_triggered,
        "barge_in_events": sess4.barge_in_events,
        "post_barge_ai_text": post_barge_text,
        "messages_snapshot": sess4.messages,
    }
    wav_paths_to_eval.append(("04a_post_barge_in_recovery_ai", p4_post, post_barge_text))
    sess4.close()

    # =========================================================================
    # シナリオ 5: ハイブリッド・フィラー ＋ 非同期ツール呼び出し (get_weather)
    # =========================================================================
    print("\n--- [Scenario 5] Hybrid Filler + Async Tool Calling (get_weather) ---", flush=True)
    sess5 = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u5_text = "明日の東京の天気と気温を調べて教えてくれますか？"
    w5_user = engine.tts_backend.synthesize_clause(u5_text, speaker=user_spk)
    sess5.ear.push_transcript_hint(u5_text)
    u5_frames = wav_to_80ms_frames(w5_user) + make_silence_frames(12)

    tool_events_log: List[Dict[str, Any]] = []
    res5 = [
        engine.step_waveform(
            session=sess5,
            user_pcm_frame=fr,
            on_tool_complete=lambda name, res: tool_events_log.append({"name": name, "result": res}),
            block_on_generation=True,
        )
        for fr in u5_frames
    ]
    res5 += engine.flush_session(
        sess5,
        on_tool_complete=lambda name, res: tool_events_log.append({"name": name, "result": res}),
    )
    ai5_wav = collect_ai_audio_only(res5)
    p5 = out_dir / "05_async_tool_call_weather.wav"
    save_pcm_wav(p5, ai5_wav)
    ai5_text = "".join(r.text_piece for r in res5)
    dispatched_calls = [r.dispatched_tool_call for r in res5 if r.dispatched_tool_call]
    print(f"  Dispatched Tool     : {dispatched_calls}", flush=True)
    print(f"  Completed Tool Log  : {tool_events_log}", flush=True)
    print(f"  AI Full Spoken Text : {ai5_text}", flush=True)
    print(f"  Turn Latency        : {sess5.turn_latency_logs}", flush=True)

    report["scenarios"]["05_async_tool_call_weather"] = {
        "dispatched_tool_calls": dispatched_calls,
        "completed_tool_results": tool_events_log,
        "ai_spoken_text": ai5_text,
        "latency_ms": sess5.turn_latency_logs,
    }
    wav_paths_to_eval.append(("05_async_tool_call_weather", p5, ai5_text))
    sess5.close()

    # =========================================================================
    # シナリオ 6: 文脈・テンション・ペルソナ適応型相槌 + 80ms実時間ペーシング先行ASR検証
    # =========================================================================
    print("\n--- [Scenario 6] Contextual & Tension-Matched Backchannels + Real-Time Speculative ASR ---", flush=True)
    bc_cases = [
        (
            "06a_tired_empathy",
            "spk_bright_assistant",
            "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。優しく共感的に応答します。",
            None,
            SpeakerProfile.from_reference(speaker_id="spk_user_5"),
            SpeechStyleDirective(style="gentle", duration_scale=1.35, gain=0.45),
            "最近ずっと残業続きで、正直かなり疲れが溜まってるんだけど、",
            "でも今週もまだ忙しくなりそうでさ。",
        ),
        (
            "06b_cheerful_excitement",
            "spk_bright_assistant",
            "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。楽しく共感的に応答します。",
            None,
            SpeakerProfile.from_reference(speaker_id="spk_user_4"),
            SpeechStyleDirective(style="cheerful", duration_scale=0.84, gain=1.20),
            "ねえ聞いてよ、今日のプレゼンが大成功してすごく嬉しかったんだけど、",
            "来月も新しい企画を任されることになったんだ！",
        ),
        (
            "06c_butler_persona",
            "spk_polite_butler",
            "あなたは冷静沈着で品のある執事『セバスチャン』です。常に丁寧な敬語で穏やかに応答します。",
            butler_ref_wav,
            user_spk,
            SpeechStyleDirective(style="natural", duration_scale=1.05, gain=0.95),
            "最近新しい部署で大きな企画を任されることになったんだけど、",
            "少し勝手が違って手探りで進めているんだ。",
        ),
    ]
    bc_report: Dict[str, Any] = {}
    for tag, spk_id, p_prompt, custom_ref, u_spk, u_style, p1_txt, p2_txt in bc_cases:
        sess6 = engine.start_session(
            persona_prompt=p_prompt,
            **session_voice_kwargs(spk_id, custom_ref),
        )
        w6_p1 = trim_edge_silence(engine.tts_backend.synthesize_clause(p1_txt, speaker=u_spk, style=u_style))
        w6_p2 = trim_edge_silence(engine.tts_backend.synthesize_clause(p2_txt, speaker=u_spk, style=u_style))
        sess6.ear.push_transcript_hint(p1_txt + p2_txt)
        frames6 = wav_to_80ms_frames(w6_p1) + make_silence_frames(4) + wav_to_80ms_frames(w6_p2) + make_silence_frames(16)
        res6 = feed_frames(engine, sess6, frames6, pace_80ms=not args.mock) + engine.flush_session(sess6)
        mix6 = collect_full_stereo_or_mix(frames6, res6)
        p6_mix = out_dir / f"{tag}_mix.wav"
        save_pcm_wav(p6_mix, mix6)
        ai6_text = "".join(r.text_piece for r in res6)
        print(f"  [{tag}] BC events={sess6.backchannel_events} | Suppressed={sess6.suppressed_backchannel_events}", flush=True)
        print(f"  [{tag}] AI Spoken={ai6_text}", flush=True)
        bc_report[tag] = {
            "backchannel_events": sess6.backchannel_events,
            "suppressed_backchannel_events": sess6.suppressed_backchannel_events,
            "ai_spoken_text": ai6_text,
            "latency_ms": sess6.turn_latency_logs,
        }
        sess6.close()

    # 6d: 80ms 実時間ペーシング時のノンブロッキング先行バックグラウンドASRレイテンシ実測
    sess6d = engine.start_session(**session_voice_kwargs("spk_bright_assistant"))
    u6d_txt = "明日の午後に会議があるので、今のうちに資料を確認しておこうと思います。"
    w6d = engine.tts_backend.synthesize_clause(u6d_txt, speaker=user_spk)
    sess6d.ear.push_transcript_hint(u6d_txt)
    frames6d = wav_to_80ms_frames(w6d) + make_silence_frames(18)
    res6d: List[Any] = []
    for fr in frames6d:
        res6d.append(engine.step_waveform(session=sess6d, user_pcm_frame=fr, block_on_generation=args.mock))
        if sess6d.turn_latency_logs:
            break
        if not args.mock:
            time.sleep(0.080)
    res6d += engine.flush_session(sess6d)
    print(f"  [06d_realtime_80ms_paced] Latency={sess6d.turn_latency_logs}", flush=True)
    bc_report["06d_realtime_80ms_paced_latency_ms"] = sess6d.turn_latency_logs
    sess6d.close()
    report["scenarios"]["06_contextual_backchannels"] = bc_report

    # =========================================================================
    # 全生成音声に対する Faster-Whisper ASR 客観品質検証
    # =========================================================================
    print("\n=== Running Faster-Whisper Objective ASR Verification on Generated WAVs ===", flush=True)
    asr_verifier = WhisperTimestampExtractor(model_size="small", device="cpu", compute_type="int8")
    for tag, wp, expected_txt in wav_paths_to_eval:
        ev_res = evaluate_wav_with_whisper(asr_verifier, wp, sample_rate=config.sample_rate)
        ev_res["scenario"] = tag
        ev_res["expected_ai_text"] = expected_txt
        report["asr_evaluations"].append(ev_res)
        print(
            f"  [ASR] {wp.name:40s} | {ev_res['lang']}:{ev_res['lang_prob']:.2f} lp={ev_res['lp']} cr={ev_res['cr']} "
            f"| ASR='{ev_res['transcript_ja']}'",
            flush=True,
        )

    report_path = out_dir / "modular_duplex_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== ALL SCENARIOS COMPLETED. Report saved to {report_path} ===", flush=True)
    engine.tool_executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
