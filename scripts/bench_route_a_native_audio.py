"""
Route-A (Gemma 4 E4B 音声ネイティブ統合 ＋ インフライト・ステアリング) 動作＆レイテンシ検証ベンチマーク.

前提:
  powershell -ExecutionPolicy Bypass -File scripts/manage_win_llama_vulkan.ps1 -Action restart -EnableAudio
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import wave

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.native_audio_duplex import (
    NativeAudioDuplexBrain,
    load_wav_to_base64_16k,
)
from duplex_kit.tts.zero_shot_tts import (
    ProceduralFormantTTSBackend,
    SpeakerProfile,
    StreamingVocalCordBuffer,
)


def _find_sample_clips() -> dict[str, Path]:
    clips: dict[str, Path] = {}
    base = ROOT_DIR / "eval_outputs" / "demo_nextgen_l1" / "user_clips"
    if base.exists():
        for p in sorted(base.glob("*.wav")):
            clips[p.stem] = p
    bc_wav = ROOT_DIR / "eval_outputs" / "tts_candidates" / "miotts_v2_44k" / "MioTTS-0.6B_01_backchannel.wav"
    if bc_wav.exists():
        clips["bc_clip"] = bc_wav
    return clips


def _verify_vocal_buffer_steering() -> None:
    print("=== [1] StreamingVocalCordBuffer: HOLD & Clause-Boundary STEER 単体検証 ===")
    cfg = DuplexKitConfig(tts_backend="formant_mock")
    tts = ProceduralFormantTTSBackend(sample_rate=cfg.sample_rate)
    spk = SpeakerProfile(speaker_id="spk_bright_assistant")
    buf = StreamingVocalCordBuffer(cfg)

    buf.start_new_assistant_turn()
    c1 = "まず構成の全体像からご説明しますね、"
    c2 = "最初に背景と課題を整理して、"
    c3 = "そのあとに具体的なスケジュールをお伝えします。"
    for text in (c1, c2, c3):
        wav = tts.synthesize_clause(text, spk)
        buf.enqueue_clause_waveform(wav, text=text, pause_after_sec=0.06)

    # 3フレーム (240ms) だけ再生
    for _ in range(3):
        _, _, _, _ = buf.pop_next_frame()
    spoken_now = buf.spoken_assistant_text

    # HOLD テスト (非破壊一時停止)
    buf.set_hold(True)
    _, _, muted_hold_1, _ = buf.pop_next_frame()  # 1フレーム目はフェードアウト
    _, _, muted_hold_2, _ = buf.pop_next_frame()  # 2フレーム目は完全無音
    assert muted_hold_2 is True, "HOLD中は無音になるべき"
    assert buf.spoken_assistant_text == spoken_now, "HOLD中は発声済みテキストが進まないべき"

    # 再開して c1 の途中で STEER 発生をシミュレート
    buf.set_hold(False)
    committed, rem_frames = buf.truncate_after_current_clause()
    print(f"  spoken_so_far : {spoken_now!r}")
    print(f"  committed_c1  : {committed!r} (残り {rem_frames} frames = {rem_frames * 80} ms の猶予)")
    assert committed == c1, f"現在文節のみ確定するべき: got {committed!r}"
    assert rem_frames > 0, "現在文節の残りフレームが保持されているべき"

    # 軌道修正後の文節を差し込む
    steered = "あ、そこはご存知でしたか、では要点だけお伝えしますね。"
    buf.enqueue_clause_waveform(tts.synthesize_clause(steered, spk), text=steered, pause_after_sec=0.08)

    # 最後まで再生してテキスト連結を確認
    while buf.is_speaking:
        buf.pop_next_frame()
    print(f"  final_spoken  : {buf.spoken_assistant_text!r}")
    assert buf.spoken_assistant_text == c1 + steered, "c1完走直後にsteeredが綺麗に繋がるべき"
    print("  -> PASS\n")


def main() -> None:
    _verify_vocal_buffer_steering()

    brain = NativeAudioDuplexBrain(api_base_url="http://127.0.0.1:8080/v1", model_name="gemma4-e4b")
    clips = _find_sample_clips()
    if not clips:
        print("No sample clips found in eval_outputs/demo_nextgen_l1/user_clips")
        return

    print("=== [2] Gemma 4 E4B Direct Audio Turn (ASRゼロ・生音声応答) ===")
    first_clip_name = "d1_t1_v2" if "d1_t1_v2" in clips else next(iter(clips))
    b64_first, dur_first = load_wav_to_base64_16k(str(clips[first_clip_name]))
    # Warmup + 実測
    metrics, ev_iter = brain.respond_direct_audio_stream(user_audio_b64=b64_first)
    clauses = [ev.text for ev in ev_iter if ev.kind == "clause" and ev.text]
    print(
        f"  clip={first_clip_name} ({dur_first:.2f}s) | "
        f"TTFT={metrics['ttft_ms']}ms | 1st_clause={metrics['first_clause_ms']}ms | total={metrics['total_ms']}ms"
    )
    print(f"  reply: {''.join(clauses)}\n")

    print("=== [3] Gemma 4 E4B Native Audio Overlap Control (CONTINUE / HOLD / YIELD / STEER) ===")
    scenarios = [
        (
            "bc_clip",
            "（期待: CONTINUE / 相槌）",
            "まず本日の会議アジェンダですが、最初に先月の売上推移を確認して、",
            "そのあとに来月のプロモーション施策と予算配分について順番にご説明しますね。",
        ),
        (
            "d1_t4b_v2",
            "（期待: STEER or YIELD / すみませんやっぱりカフェの話題に戻してもいい）",
            "日本の四季の魅力ですが、まず春は桜が美しく、",
            "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
        ),
        (
            "d2_concierge_q_v2",
            "（期待: YIELD or STEER / 今日のお茶菓子は何がおすすめですか？）",
            "ただいま今月のスケジュールを確認しておりまして、来週の水曜日は午前中に打ち合わせがあり、",
            "午後からは外部パートナー様との定例ミーティングが予定されております。",
        ),
    ]

    report = []
    for clip_key, desc, committed_ai, remaining_ai in scenarios:
        if clip_key not in clips:
            continue
        b64, dur = load_wav_to_base64_16k(str(clips[clip_key]))
        res, steer_iter = brain.evaluate_overlap_stream(
            committed_ai_text=committed_ai,
            remaining_ai_text=remaining_ai,
            user_audio_b64=b64,
        )
        steered_clauses = [ev.text for ev in steer_iter if ev.kind == "clause" and ev.text]
        print(
            f"  clip={clip_key} {desc} ({dur:.2f}s)\n"
            f"    -> action={res.action} | action_ms={res.action_latency_ms}ms | "
            f"1st_clause_ms={res.first_clause_latency_ms}ms | total_ms={res.total_latency_ms}ms"
        )
        if res.action == "STEER":
            print(f"    -> steered: {''.join(steered_clauses)}")
        report.append(
            {
                "clip": clip_key,
                "desc": desc,
                "dur_sec": round(dur, 2),
                "action": res.action,
                "action_latency_ms": res.action_latency_ms,
                "first_clause_latency_ms": res.first_clause_latency_ms,
                "total_latency_ms": res.total_latency_ms,
                "steered_text": "".join(steered_clauses),
            }
        )

    out_path = ROOT_DIR / "eval_outputs" / "route_a_native_audio_bench.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_path}")


if __name__ == "__main__":
    main()
