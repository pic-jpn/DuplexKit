"""
Route-A (Windows Native ROCm 12B+MTP + Optimized WSL2 Irodori-TTS + 80ms Speculative Turn Prefetch)
実時間 80ms ペーシング通し音声生成＆TTFA <= 300ms 検証ベンチマーク.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import time
import urllib.request
import wave

import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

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


def save_wav_24k(path: Path, wav_1d: torch.Tensor, sr: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w = torch.clamp(wav_1d.detach().cpu().float().view(-1), -1.0, 1.0)
    pcm16 = (w * 32767.0).to(torch.int16).numpy().tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16)


def wait_http_ok(url: str, timeout_sec: float = 120.0) -> bool:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--tts-backend", choices=["speech_cpp", "http"], default="speech_cpp")
    parser.add_argument("--out-dir", type=str, default="eval_outputs/route_a_speech_cpp_bench")
    args = parser.parse_args()

    print(f"=== [1] Waiting for ROCm LLM (:8080) & TTS ({args.tts_backend}) ===", flush=True)
    assert wait_http_ok("http://127.0.0.1:8080/health", timeout_sec=60.0), "LLM :8080 not ready"
    if args.tts_backend == "http":
        assert wait_http_ok("http://127.0.0.1:7860/api/v1/ready", timeout_sec=120.0), "Irodori-TTS :7860 not ready"
    elif args.tts_backend == "speech_cpp":
        assert wait_http_ok("http://127.0.0.1:7860/v1/models", timeout_sec=60.0), "speech.cpp :7860 not ready"
    print("  Servers READY!\n", flush=True)

    cfg = DuplexKitConfig(
        llm_backend="llama_cpp",
        tts_backend=args.tts_backend,
        tts_endpoint_url="http://127.0.0.1:7860/tts",
        first_clause_irodori_steps=3,
        irodori_steps=4,
    )
    engine = NativeAudioDuplexEngine(config=cfg)
    if torch.cuda.is_available():
        alloc_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        res_mb = torch.cuda.memory_reserved() / (1024 * 1024)
        print(f"  TTS loaded on GPU: allocated={alloc_mb:.1f} MB, reserved={res_mb:.1f} MB", flush=True)
    io_mgr = LocalFullDuplexAudioIO(engine=engine, enable_aec=False)
    ref_wav_wsl = str(ROOT_DIR / "voice" / "sample_voice.wav")
    if len(ref_wav_wsl) >= 3 and ref_wav_wsl[1] == ":" and ref_wav_wsl[2] in ("\\", "/"):
        ref_wav_wsl = f"/mnt/{ref_wav_wsl[0].lower()}/" + ref_wav_wsl[3:].replace("\\", "/")
    session = engine.start_session(
        persona_prompt=(
            "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。"
            "相手の話に共感しつつ、具体例やちょっとした提案も交えて、3〜4文の少し長めで丁寧な話し言葉で自然に答えてください。"
        ),
        ref_wav_path=ref_wav_wsl,
    )

    # Boot warmup (matches manage_win_llama_vulkan.ps1 boot audio warmup so Turn 1 has zero ROCm JIT lag)
    from duplex_kit.runtime.native_audio_duplex import encode_pcm_to_wav_base64
    warm_b64 = encode_pcm_to_wav_base64(torch.zeros(4800), sample_rate=24000, target_sr=16000)
    _, warm_it = engine.brain.respond_direct_audio_stream(session.persona_prompt, warm_b64, allow_wait=True)
    for _ in warm_it:
        pass

    out_dir = ROOT_DIR / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = ROOT_DIR / "eval_outputs" / "demo_nextgen_l1" / "user_clips"
    spf = engine.samples_per_frame

    test_turns = [
        ("turn1_curry", "d1_t2_v2.wav"),
        ("turn2_rest", "d1_t3b_v2.wav"),
        ("turn3_cafe", "d1_t4b_v2.wav"),
        ("turn4_tea", "d2_concierge_q_v2.wav"),
    ]

    report = []
    print("=== [2] Real-Time 80ms Paced Full-Duplex TTFA Benchmark ===", flush=True)
    for name, fname in test_turns:
        # Trim leading/trailing dead silence from clip so we feed clean speech followed by real 80ms silence frames
        w_raw = load_wav_24k(clips_dir / fname)
        abs_w = w_raw.abs()
        nz = torch.nonzero(abs_w >= 0.01, as_tuple=False).view(-1)
        w = w_raw[int(nz[0].item()) : int(nz[-1].item()) + 1] if nz.numel() > 0 else w_raw

        n_speech_frames = (w.numel() + spf - 1) // spf
        pad = n_speech_frames * spf - w.numel()
        if pad > 0:
            w = torch.cat([w, torch.zeros(pad)], dim=0)

        prev_log_cnt = len(session.turn_latency_logs)
        ai_frames = []
        first_ai_frame_after_speech = -1

        # Ensure previous turn's audio & threads are fully idle before starting next turn clip
        t_drain = time.monotonic()
        while (
            session.vocal_buffer.is_speaking
            or (session.active_gen_thread is not None and session.active_gen_thread.is_alive())
            or (session.overlap_thread is not None and session.overlap_thread.is_alive())
        ) and (time.monotonic() - t_drain) < 8.0:
            io_mgr.step_io_frame(session, torch.zeros(1, 1, spf))
            time.sleep(0.02)
        for _ in range(3):
            io_mgr.step_io_frame(session, torch.zeros(1, 1, spf))

        # Feed speech frames at real 80ms pacing
        for i in range(n_speech_frames):
            t_f0 = time.perf_counter()
            frame = w[i * spf : (i + 1) * spf]
            res, _ = io_mgr.step_io_frame(session, frame.view(1, 1, spf))
            if not res.is_muted or ai_frames:
                ai_frames.append(res.ai_pcm_frame.view(-1))
            dt = time.perf_counter() - t_f0
            if dt < 0.080:
                time.sleep(0.080 - dt)

        # Now feed real 80ms silence frames and wait for AI response to start & finish completely
        for sil_i in range(400):  # up to 32.0s so long replies never get cut off
            t_f0 = time.perf_counter()
            res, _ = io_mgr.step_io_frame(session, torch.zeros(1, 1, spf))
            if not res.is_muted and first_ai_frame_after_speech == -1:
                first_ai_frame_after_speech = sil_i
            if first_ai_frame_after_speech != -1 or ai_frames:
                ai_frames.append(res.ai_pcm_frame.view(-1))
                if res.is_muted and not session.vocal_buffer.is_speaking and (
                    session.active_gen_thread is None or not session.active_gen_thread.is_alive()
                ):
                    break
            dt = time.perf_counter() - t_f0
            if dt < 0.080:
                time.sleep(0.080 - dt)

        log_entry = session.turn_latency_logs[-1] if len(session.turn_latency_logs) > prev_log_cnt else None
        # Add 60ms clean silence padding at head/tail so media players don't clip the first phoneme
        pad_60ms = torch.zeros(int(24000 * 0.06))
        out_wav = torch.cat([pad_60ms, *ai_frames, pad_60ms], dim=0) if ai_frames else torch.zeros(2400)
        save_wav_24k(out_dir / f"{name}_ai.wav", out_wav, sr=24000)

        row = {
            "turn": name,
            "latency": log_entry,
            "post_speech_gap_ms": (first_ai_frame_after_speech + 1) * 80 if first_ai_frame_after_speech >= 0 else -1,
            "generated_audio_sec": round(out_wav.numel() / 24000.0, 2),
            "reply": session.current_planned_assistant_text,
        }
        report.append(row)
        print(
            f"[{name}] latency={log_entry} | post_speech_gap={row['post_speech_gap_ms']}ms | "
            f"audio={row['generated_audio_sec']}s | reply={row['reply']}",
            flush=True,
        )

    rep_path = out_dir / "realtime_ttfa_report.json"
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {rep_path}", flush=True)
    session.close()


if __name__ == "__main__":
    main()
