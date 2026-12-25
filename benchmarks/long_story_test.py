"""Long-utterance (1-page novel) recall & dropout test for DuplexKit.

Synthesizes ~650 Japanese characters (~90-110s of continuous speech) via
speech.cpp TTS, streams it in real time (80 ms / 24 kHz PCM16 frames) to
DuplexKit's /v1/realtime WebSocket, and checks whether:
  1. Streaming ASR drops any early segments over a ~1.5-2 min utterance.
  2. DuplexKit prematurely cuts in / splits the turn mid-story.
  3. DuplexKit accurately recalls specific facts from the very beginning
     when asked at the end of the story.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

WIRE_SR = 24000
CHUNK_MS = 80
CHUNK_SAMPLES = int(WIRE_SR * CHUNK_MS / 1000)  # 1,920 samples

# ~650 chars (~1 Japanese novel page).
# Target facts planted ONLY in the opening 2 sentences:
#   - Protagonist: 桐生 湊 (きりゅう みなと)
#   - Shop: 函館の赤レンガ倉庫の地下にある時計屋「蒼月」
#   - Object: 銀色の懐中時計 (裏蓋に「1928」と刻まれ、長針が欠けている)
STORY_SENTENCES = [
    # --- Opening (planted facts) ---
    "今から少し長い物語を読み上げるので、最後まで聞いてくださいね。",
    "主人公の桐生みなとは、冬の函館の赤レンガ倉庫の地下にある、蒼月という小さな時計屋を訪ねました。",
    "そこでみなとは、裏蓋に一九二八と刻まれた、長針の欠けた銀色の懐中時計を預かったのです。",
    # --- Middle (~500 chars of narrative to stress ASR & KV memory) ---
    "外に出ると、港の方から低い霧笛が響き、冷たい雪が石畳をうっすらと白く染めていました。",
    "みなとはコートの襟を立てて坂道を上り、古い教会が見える角の喫茶店で温かい珈琲を注文しました。",
    "窓際の席に座ると、隣のテーブルでは年配の船乗りらしき男性が、古びた海図を広げて静かにメモを取っていました。",
    "カップから立ち上る湯気を眺めながら、みなとはなぜ見知らぬ老店主があの品を自分に託したのか考え込みました。",
    "店内のラジオからは落ち着いたジャズが流れ、柱時計の振り子が一定のテンポで時を刻んでいます。",
    "しばらくして雪足が強まり、通りを行き交う人影もまばらになった頃、喫茶店の扉がカランと鳴りました。",
    "入ってきたのは、濡れた傘を畳んだ建築家の姉、千秋でした。",
    "千秋はみなとの向かいに腰を下ろすと、息を白く吐きながら、今日の調査で古い設計図の束が見つかったと話し始めました。",
    "その設計図には、明治時代の終わりに建てられた倉庫の地下構造が細かく描かれていて、今の地図には載っていない小部屋が記されていたそうです。",
    "二人はしばらくの間、珈琲を飲み干しながら、港町の歴史や昔の職人たちの仕事ぶりについて語り合いました。",
    "やがて夕暮れが迫り、街灯にオレンジ色の明かりが灯り始めたので、二人は席を立って雪の残る坂道をゆっくりと下っていきました。",
    "港の波音はさっきよりも静かになり、遠くのフェリー乗り場の光が暗い海面に長く揺れていました。",
    # --- Closing question targeting the opening ---
    "物語はここまでです。ところで、一番最初に出てきた主人公の名前と、地下の時計屋の名前、それからそこで預かった物と裏蓋に刻まれていた数字を覚えていますか？",
]


def synthesize_tts_wav(text: str, tts_url: str = "http://127.0.0.1:7860/v1/audio/speech") -> tuple[np.ndarray, int]:
    payload = json.dumps(
        {
            "input": text,
            "voice": "none",
            "voice_caption": "落ち着いてはっきりした標準語の男性の声、自然な朗読調",
            "response_format": "wav",
            "seed": 42,
            "speed": 1.08,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        tts_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read()
    arr, sr = sf.read(io.BytesIO(raw), dtype="float32")
    if arr.ndim == 2:
        arr = arr[:, 0]
    return arr, sr


def resample_to_24k(arr: np.ndarray, sr: int) -> np.ndarray:
    if sr == WIRE_SR:
        return arr.astype(np.float32)
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(int(sr), WIRE_SR)
    return resample_poly(arr, WIRE_SR // g, int(sr) // g).astype(np.float32)


def build_story_audio(out_wav: Path) -> np.ndarray:
    if out_wav.exists():
        arr, sr = sf.read(str(out_wav), dtype="float32")
        if arr.ndim == 2:
            arr = arr[:, 0]
        return resample_to_24k(arr, sr)

    parts: list[np.ndarray] = []
    # 0.3s leading silence
    parts.append(np.zeros(int(WIRE_SR * 0.3), dtype=np.float32))
    for i, sent in enumerate(STORY_SENTENCES):
        print(f"[TTS {i+1:02d}/{len(STORY_SENTENCES)}] {sent}")
        wav, sr = synthesize_tts_wav(sent)
        wav24 = resample_to_24k(wav, sr)
        # Normalize gentle listening RMS (~0.08)
        rms = float(np.sqrt(np.mean(wav24**2))) + 1e-8
        wav24 = np.clip(wav24 * (0.08 / rms), -0.95, 0.95)
        parts.append(wav24)
        # Brief natural breath pause (0.22s mid-story so it stays one continuous reading)
        pause_s = 0.22 if i < len(STORY_SENTENCES) - 1 else 0.0
        if pause_s > 0:
            parts.append(np.zeros(int(WIRE_SR * pause_s), dtype=np.float32))

    full = np.concatenate(parts)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), full, WIRE_SR, subtype="PCM_16")
    print(f"[TTS] Saved story WAV: {out_wav} ({len(full)/WIRE_SR:.1f}s, {sum(len(s) for s in STORY_SENTENCES)} chars)")
    return full


async def run_test(story_f32: np.ndarray, ws_url: str, out_json: Path, eagerness: str = "low") -> None:
    pcm_i16 = np.clip(story_f32 * 32768.0, -32768, 32767).astype(np.int16)
    total_dur = len(pcm_i16) / WIRE_SR
    silence_after_s = 22.0
    deadline = total_dur + silence_after_s + 5.0

    log_events: list[dict] = []
    asr_partials: list[tuple[float, str]] = []
    asr_finals: list[tuple[float, str]] = []
    ai_responses: list[dict] = []
    ai_backchannels: list[tuple[float, str]] = []
    thought_boards: list[tuple[float, dict]] = []
    ai_chunks: list[tuple[float, np.ndarray]] = []
    send_done = [False]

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

        print(f"[WS] Session ready. Streaming {total_dur:.1f}s story (+{silence_after_s:.0f}s wait)...")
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
            send_done[0] = True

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
                        pcm = np.frombuffer(base64.b64decode(delta), dtype=np.int16)
                        ai_chunks.append((time.monotonic() - t0, pcm))
                elif mtype == "conversation.item.input_audio_transcription.delta":
                    asr_partials.append((at, msg.get("delta", "")))
                elif mtype == "conversation.item.input_audio_transcription.completed":
                    txt = msg.get("transcript", "")
                    asr_finals.append((at, txt))
                    print(f"  [t={at:6.2f}s] ASR_FINAL ({len(txt)} chars): {txt[:80]}...{txt[-40:] if len(txt)>80 else ''}")
                elif mtype == "response.audio_transcript.done":
                    txt = msg.get("transcript", "")
                    ai_responses.append({"t": at, "transcript": txt})
                    print(f"  [t={at:6.2f}s] AI_RESP: {txt}")
                elif mtype == "duplex.backchannel" and msg.get("role") == "assistant":
                    txt = msg.get("text", "")
                    if txt:
                        ai_backchannels.append((at, txt))
                        print(f"  [t={at:6.2f}s] AI_BC: {txt}")
                elif mtype == "duplex.thought_board":
                    thought_boards.append((at, msg.get("board")))
                elif mtype == "response.done":
                    log_events.append({"t": at, "type": mtype, "response": msg.get("response")})
                    # Do not exit right after a short Stage-1 Thinker bridge; wait until
                    # the silence_after_s window finishes so Stage-2 full response is captured.

        await asyncio.gather(send_loop(), recv_loop())

    report = {
        "story_chars": sum(len(s) for s in STORY_SENTENCES),
        "story_duration_sec": round(total_dur, 2),
        "asr_finals": asr_finals,
        "asr_partial_count": len(asr_partials),
        "asr_last_partial": asr_partials[-1] if asr_partials else None,
        "ai_backchannels": ai_backchannels,
        "ai_responses": ai_responses,
        "thought_board_last": thought_boards[-1] if thought_boards else None,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # Render time-aligned AI audio, stereo (ch0=user, ch1=AI), and mixed mono WAV
    total_samples = int(round((total_dur + silence_after_s) * WIRE_SR))
    max_end = total_samples
    placed: list[tuple[int, np.ndarray]] = []
    cursor = 0
    for ts, pcm in ai_chunks:
        start = max(int(round(ts * WIRE_SR)), cursor)
        placed.append((start, pcm))
        cursor = start + len(pcm)
        if cursor > max_end:
            max_end = cursor

    user_f32 = np.zeros(max_end, dtype=np.float32)
    user_f32[: len(story_f32)] = story_f32
    ai_f32 = np.zeros(max_end, dtype=np.float32)
    for start, pcm in placed:
        end = min(max_end, start + len(pcm))
        ai_f32[start:end] = pcm[: end - start].astype(np.float32) / 32768.0

    ai_wav = out_json.parent / "ai_24k.wav"
    stereo_wav = out_json.parent / "stereo_user_ai_24k.wav"
    mix_wav = out_json.parent / "mix_24k.wav"
    sf.write(str(ai_wav), ai_f32, WIRE_SR, subtype="PCM_16")
    sf.write(str(stereo_wav), np.stack([user_f32, ai_f32], axis=1), WIRE_SR, subtype="PCM_16")
    mix = np.clip(user_f32 * 0.8 + ai_f32 * 0.9, -0.98, 0.98)
    sf.write(str(mix_wav), mix, WIRE_SR, subtype="PCM_16")
    print(f"\n[DONE] Report saved to {out_json}")
    print(f"[DONE] WAVs saved: {mix_wav} | {stereo_wav} | {ai_wav}")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--eagerness", default="low", choices=["low", "medium", "high"])
    args = parser.parse_args()

    base_dir = Path("eval_outputs/long_story_test")
    story_wav = base_dir / "story_24k.wav"
    story_f32 = build_story_audio(story_wav)
    out_dir = base_dir if args.eagerness == "low" else Path(f"eval_outputs/long_story_test_{args.eagerness}")
    asyncio.run(
        run_test(
            story_f32,
            "ws://127.0.0.1:8000/v1/realtime",
            out_dir / "report.json",
            eagerness=args.eagerness,
        )
    )


if __name__ == "__main__":
    main()
