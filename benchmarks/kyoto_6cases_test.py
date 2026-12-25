"""Run the 6 Kyoto daily-conversation scenarios against DuplexKit /v1/realtime.

Streams ch0 (user audio) from eval_outputs/single_model_think_12b_6cases/case*.wav
in real time (80 ms / 24 kHz PCM16) with configurable turn_detection.eagerness,
records stereo & mixed WAVs, and writes a structured summary.json.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import glob
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

WIRE_SR = 24000
CHUNK_MS = 80
CHUNK_SAMPLES = int(WIRE_SR * CHUNK_MS / 1000)


async def run_one_case(
    wav_path: Path,
    ws_url: str,
    out_dir: Path,
    eagerness: str,
) -> dict:
    a, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == WIRE_SR, f"Expected 24000 Hz, got {sr}"
    user_f32 = a[:, 0] if a.ndim == 2 else a
    pcm_i16 = np.clip(user_f32 * 32768.0, -32768, 32767).astype(np.int16)
    total_dur = len(pcm_i16) / WIRE_SR
    silence_after_s = 3.0
    deadline = total_dur + silence_after_s + 4.0

    asr_finals: list[tuple[float, str]] = []
    ai_responses: list[dict] = []
    ai_backchannels: list[tuple[float, str]] = []
    barge_ins: list[float] = []
    ai_chunks: list[tuple[float, np.ndarray]] = []

    async with websockets.connect(ws_url, max_size=16 * 1024 * 1024, ping_interval=None) as ws:
        try:
            await asyncio.wait_for(ws.recv(), timeout=10.0)
        except asyncio.TimeoutError:
            pass

        await ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "voice": "spk_bright_assistant",
                        "turn_detection": {"type": "semantic_vad", "eagerness": eagerness},
                        "duplex": {"server_aec": False},
                    },
                }
            )
        )
        t_setup = time.monotonic() + 20.0
        while time.monotonic() < t_setup:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.1, t_setup - time.monotonic()))
            if json.loads(raw).get("type") == "session.updated":
                break

        t0 = time.monotonic()

        async def send_loop():
            silence = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
            n_chunks = (len(pcm_i16) + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
            n_sil = int(round(silence_after_s * 1000.0 / CHUNK_MS))
            for k in range(n_chunks + n_sil):
                dt = k * (CHUNK_MS / 1000.0) - (time.monotonic() - t0)
                if dt > 0:
                    await asyncio.sleep(dt)
                if k < n_chunks:
                    ch = pcm_i16[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]
                    if len(ch) < CHUNK_SAMPLES:
                        ch = np.pad(ch, (0, CHUNK_SAMPLES - len(ch)))
                else:
                    ch = silence
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(ch.tobytes()).decode("ascii"),
                        }
                    )
                )

        async def recv_loop():
            while True:
                rem = deadline - (time.monotonic() - t0)
                if rem <= 0:
                    return
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=rem)
                except (asyncio.TimeoutError, websockets.exceptions.ConnectionClosed):
                    return
                msg = json.loads(raw)
                mtype = msg.get("type", "")
                at = round(time.monotonic() - t0, 2)
                if mtype in ("response.audio.delta", "response.output_audio.delta"):
                    delta = msg.get("delta", "")
                    if delta:
                        ai_chunks.append((time.monotonic() - t0, np.frombuffer(base64.b64decode(delta), dtype=np.int16)))
                elif mtype == "input_audio_buffer.speech_started":
                    barge_ins.append(at)
                elif mtype == "conversation.item.input_audio_transcription.completed":
                    asr_finals.append((at, msg.get("transcript", "")))
                elif mtype == "response.audio_transcript.done":
                    txt = (msg.get("transcript") or "").strip()
                    if txt:
                        ai_responses.append({"t": at, "transcript": txt})
                elif mtype == "duplex.backchannel" and msg.get("role") == "assistant":
                    txt = (msg.get("text") or "").strip()
                    if txt:
                        ai_backchannels.append((at, txt))

        await asyncio.gather(send_loop(), recv_loop())

    # Render stereo + mix WAV
    total_samples = int(round((total_dur + silence_after_s) * WIRE_SR))
    max_end = total_samples
    placed: list[tuple[int, np.ndarray]] = []
    cursor = 0
    jitter_snap_samples = int(round(0.05 * WIRE_SR))  # absorb <=50ms WS jitter like AudioWorklet
    for ts, pcm in ai_chunks:
        target = int(round(ts * WIRE_SR))
        if cursor > 0 and 0 <= (target - cursor) <= jitter_snap_samples:
            start = cursor
        else:
            start = max(target, cursor)
        placed.append((start, pcm))
        cursor = start + len(pcm)
        if cursor > max_end:
            max_end = cursor

    u_pad = np.zeros(max_end, dtype=np.float32)
    u_pad[: len(user_f32)] = user_f32
    ai_f32 = np.zeros(max_end, dtype=np.float32)
    for start, pcm in placed:
        end = min(max_end, start + len(pcm))
        ai_f32[start:end] = pcm[: end - start].astype(np.float32) / 32768.0

    stem = wav_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    stereo_path = out_dir / f"{stem}_stereo.wav"
    mix_path = out_dir / f"{stem}_mix.wav"
    sf.write(str(stereo_path), np.stack([u_pad, ai_f32], axis=1), WIRE_SR, subtype="PCM_16")
    sf.write(str(mix_path), np.clip(u_pad * 0.85 + ai_f32 * 0.9, -0.98, 0.98), WIRE_SR, subtype="PCM_16")

    res = {
        "case": stem,
        "duration_sec": round(total_dur, 2),
        "eagerness": eagerness,
        "barge_ins": barge_ins,
        "ai_backchannels": ai_backchannels,
        "asr_finals": asr_finals,
        "ai_responses": ai_responses,
        "mix_wav": str(mix_path),
        "stereo_wav": str(stereo_path),
    }
    print(f"\n=== {stem} ({total_dur:.1f}s, eagerness={eagerness}) ===")
    print(f"  barge_ins: {barge_ins} | backchannels: {ai_backchannels}")
    for t, txt in asr_finals:
        print(f"  [t={t:5.2f}s] USER: {txt}")
    for r in ai_responses:
        print(f"  [t={r['t']:5.2f}s] AI  : {r['transcript']}")
    return res


async def main_async(eagerness: str) -> None:
    wavs = [Path(p) for p in sorted(glob.glob("eval_outputs/single_model_think_12b_6cases/case*.wav"))]
    out_dir = Path(f"eval_outputs/kyoto_6cases_{eagerness}")
    results = []
    for w in wavs:
        results.append(await run_one_case(w, "ws://127.0.0.1:8000/v1/realtime", out_dir, eagerness))
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] Saved 6-case summary to {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eagerness", default="high", choices=["low", "medium", "high"])
    args = parser.parse_args()
    asyncio.run(main_async(args.eagerness))


if __name__ == "__main__":
    main()
