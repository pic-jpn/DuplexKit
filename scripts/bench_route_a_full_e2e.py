"""
Route-A (Windows Native ROCm Gemma 4 12B + MTP + WSL2 Irodori-TTS + sample_voice.wav)
通し音声生成＆各ステップ（Audio前処理 / LLM TTFT / 第1文節 / TTS第1文節 / Total TTFA）実測ベンチマーク.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.request
import wave

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path)

from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.runtime.native_audio_duplex import (
    NativeAudioDuplexBrain,
    NativeAudioDuplexEngine,
    encode_pcm_to_wav_base64,
)
from duplex_kit.tts.zero_shot_tts import HTTPZeroShotTTSBackend, SpeakerProfile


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


def save_wav_24k(path: Path, wav_1d: torch.Tensor, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = torch.clamp(wav_1d.detach().cpu().float().view(-1), -1.0, 1.0)
    pcm16 = (w * 32767.0).to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16)


def wait_http_ok(url: str, timeout_sec: float = 90.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def main() -> None:
    print("=== [1] Checking LLM (:8080) & Irodori-TTS (:7860) readiness ===", flush=True)
    assert wait_http_ok("http://127.0.0.1:8080/health", timeout_sec=60.0), "LLM :8080 not ready"
    assert wait_http_ok("http://127.0.0.1:7860/api/v1/ready", timeout_sec=90.0), "Irodori-TTS :7860 not ready"
    print("  Both servers READY!\n", flush=True)

    cfg = DuplexKitConfig(
        llm_backend="llama_cpp",
        tts_backend="http",
        tts_endpoint_url="http://127.0.0.1:7860/tts",
        first_clause_irodori_steps=3,
        irodori_steps=4,
    )
    brain = NativeAudioDuplexBrain(api_base_url="http://127.0.0.1:8080/v1", model_name="gemma4-12b")
    tts = HTTPZeroShotTTSBackend(endpoint_url="http://127.0.0.1:7860/tts", sample_rate=24000, default_steps=4)

    ref_wav_wsl = str(ROOT_DIR / "voice" / "sample_voice.wav")
    if len(ref_wav_wsl) >= 3 and ref_wav_wsl[1] == ":" and ref_wav_wsl[2] in ("\\", "/"):
        ref_wav_wsl = f"/mnt/{ref_wav_wsl[0].lower()}/" + ref_wav_wsl[3:].replace("\\", "/")
    spk = SpeakerProfile(speaker_id="spk_custom_default", ref_wav_path=ref_wav_wsl)
    persona = "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。自然なテンポで分かりやすく丁寧に応答します。"

    out_dir = ROOT_DIR / "eval_outputs" / "route_a_e2e_bench"
    out_dir.mkdir(parents=True, exist_ok=True)

    clips_dir = ROOT_DIR / "eval_outputs" / "demo_nextgen_l1" / "user_clips"
    test_turns = [
        ("turn1_walk", "d1_t1_v2.wav", "こんにちは、今日の午後から少し散歩しようと思ってるんだ。"),
        ("turn2_rest", "d1_t3b_v2.wav", "やっと今日ゆっくり休めるんだよね。"),
        ("turn3_cafe", "d1_t4b_v2.wav", "すみませんやっぱりカフェの話題に戻してもいい。"),
        ("turn4_tea", "d2_concierge_q_v2.wav", "今日のお茶菓子は何がおすすめですか？"),
    ]

    # Warmup Slot 0 with 1 short silent audio call (matches production boot warmup)
    silent_b64 = encode_pcm_to_wav_base64(torch.zeros(4800), sample_rate=24000, target_sr=16000)
    _, warm_it = brain.respond_direct_audio_stream(persona, silent_b64, allow_wait=True)
    for _ in warm_it:
        pass

    history: list[dict] = []
    report: list[dict] = []

    print("=== [2] Running Full End-to-End Audio Generation Benchmark ===", flush=True)
    for name, fname, desc in test_turns:
        wav_24k = load_wav_24k(clips_dir / fname)
        t_start = time.perf_counter()

        # Step A: Audio preprocessing (DC removal, trim, normalize, 24k->16k antialias, WAV b64)
        t_enc0 = time.perf_counter()
        user_b64 = encode_pcm_to_wav_base64(wav_24k, sample_rate=24000, target_sr=16000)
        audio_prep_ms = (time.perf_counter() - t_enc0) * 1000.0

        # Step B: Gemma 4 12B (ROCm + MTP) Direct Audio Stream
        metrics, ev_iter = brain.respond_direct_audio_stream(
            persona_prompt=persona,
            user_audio_b64=user_b64,
            recent_history=history[-6:],
            temperature=0.35,
            max_new_tokens=120,
            allow_wait=True,
        )

        # Step C: Streaming Clause -> Irodori-TTS Synthesis
        clauses_text: list[str] = []
        audio_chunks: list[torch.Tensor] = []
        llm_1st_clause_ms = 0.0
        tts_1st_clause_ms = 0.0
        total_ttfa_ms = 0.0
        tts_total_ms = 0.0
        clause_idx = 0

        for ev in ev_iter:
            if ev.kind != "clause" or not ev.text:
                continue
            sub_clauses = NativeAudioDuplexEngine._split_long_clause_for_tts(ev.text, max_chars=28)
            for sub_i, sub_txt in enumerate(sub_clauses):
                if llm_1st_clause_ms == 0.0:
                    llm_1st_clause_ms = (time.perf_counter() - t_start) * 1000.0
                n_steps = cfg.first_clause_irodori_steps if (clause_idx == 0 and sub_i == 0) else max(6, cfg.irodori_steps)
                t_tts0 = time.perf_counter()
                w = tts.synthesize_clause(
                    text=sub_txt,
                    speaker=spk,
                    style=ev.style,
                    num_steps=n_steps,
                    use_cache=False,
                )
                dt_tts = (time.perf_counter() - t_tts0) * 1000.0
                tts_total_ms += dt_tts
                if tts_1st_clause_ms == 0.0:
                    tts_1st_clause_ms = dt_tts
                    total_ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                clauses_text.append(sub_txt)
                audio_chunks.append(w.view(-1))
                # Pause between clauses
                pause_n = int(round((ev.style.pause_after_sec if sub_i == len(sub_clauses) - 1 else 0.04) * 24000))
                if pause_n > 0:
                    audio_chunks.append(torch.zeros(pause_n))
            clause_idx += 1

        total_turn_ms = (time.perf_counter() - t_start) * 1000.0
        full_reply = "".join(clauses_text)
        out_wav = torch.cat(audio_chunks, dim=0) if audio_chunks else torch.zeros(2400)
        audio_sec = out_wav.numel() / 24000.0
        out_wav_path = out_dir / f"{name}_ai.wav"
        save_wav_24k(out_wav_path, out_wav, sr=24000)

        # Update history (same text-compressed history as production)
        if full_reply:
            history.append({"role": "user", "content": "（ユーザー発話）"})
            history.append({"role": "assistant", "content": full_reply})

        row = {
            "turn": name,
            "user_desc": desc,
            "audio_prep_ms": round(audio_prep_ms, 1),
            "llm_ttft_ms": round(float(metrics.get("ttft_ms", 0.0)), 1),
            "llm_1st_clause_ms": round(llm_1st_clause_ms, 1),
            "tts_1st_clause_ms": round(tts_1st_clause_ms, 1),
            "total_ttfa_ms": round(total_ttfa_ms, 1),
            "perceived_gap_ms": round(160.0 + total_ttfa_ms + 56.0, 1),
            "tts_total_ms": round(tts_total_ms, 1),
            "total_turn_ms": round(total_turn_ms, 1),
            "generated_audio_sec": round(audio_sec, 2),
            "clauses": clauses_text,
            "reply": full_reply,
            "wav_path": _to_repo_rel(out_wav_path),
        }
        report.append(row)
        print(
            f"[{name}] prep={row['audio_prep_ms']}ms | TTFT={row['llm_ttft_ms']}ms | "
            f"1stClause={row['llm_1st_clause_ms']}ms | TTS_1st={row['tts_1st_clause_ms']}ms | "
            f"TTFA={row['total_ttfa_ms']}ms (体感={row['perceived_gap_ms']}ms) | "
            f"audio={row['generated_audio_sec']}s | reply={full_reply}",
            flush=True,
        )

    rep_path = out_dir / "e2e_benchmark_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
