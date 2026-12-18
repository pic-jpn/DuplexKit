"""
Generate a Twitter/X-ready Full-Duplex Demo Video (1280x720, 30fps, H.264+AAC MP4)
running LIVE through Route-B (StreamingKVDuplexEngine + Windows streaming_kv_server
+ Windows speech.cpp Irodori-TTS v5).

Features:
  - Distinct male-shifted User voice vs bright female AI voice ("アイ")
  - Multi-turn continuous conversation showcasing:
      Turn 1: Normal question -> low-latency, non-overlapping response
      Turn 2: Mid-utterance hesitation pause -> pause-sync backchannel + clean reply
      Turn 3: AI speaking -> User backchannel (CONTINUE) -> User topic-change (STEER)
  - Sleek dark dual-waveform UI:
      Top panel:    USER scrolling waveform + live subtitle
      Bottom panel: AI scrolling waveform (violet=speech, amber=backchannel) + live subtitle
      Header:       Live duplex state badge (LISTENING / BACKCHANNEL / SPEAKING / CONTINUE / STEER)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit import (
    LocalFullDuplexAudioIO,
    StreamingKVDuplexEngine,
    DuplexKitConfig,
)

OUT_DIR = ROOT_DIR / "eval_outputs" / "twitter_demo"
FONT_BOLD = "/mnt/c/Windows/Fonts/YuGothB.ttc"
FONT_MED = "/mnt/c/Windows/Fonts/YuGothM.ttc"


def save_mono_wav_24k(path: Path, wav_24k: torch.Tensor) -> None:
    x = wav_24k.detach().cpu().float().view(-1).clamp(-1.0, 1.0)
    pcm16 = (x * 32767.0).to(torch.int16).numpy().tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16)


def load_mono_wav_24k(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1)
    t = torch.from_numpy(arr)
    if sr != 24000:
        n_out = max(1, int(round(t.numel() * 24000 / sr)))
        t = F.interpolate(t.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)
    return t


def synth_user_male_voice(engine: StreamingKVDuplexEngine, session, text: str) -> torch.Tensor:
    """Synthesize user line and apply clean pitch-down shift (-2.6 semitones) so User != AI voice."""
    raw = engine.tts_backend.synthesize_clause(text, session.speaker_profile).detach().cpu().float().view(-1)
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        save_mono_wav_24k(in_p, raw)
        # Pitch shift down ~14% (male-like warm timbre) while preserving speaking rate
        ratio = 0.85
        flt = f"asetrate=24000*{ratio},aresample=24000,atempo={1.0/ratio:.4f}"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(in_p), "-af", flt, str(out_p)],
            check=True,
        )
        return load_mono_wav_24k(out_p)


def record_live_demo() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="speech_cpp")
    engine = StreamingKVDuplexEngine(config=cfg)
    io_mgr = LocalFullDuplexAudioIO(engine=engine, enable_aec=False)
    persona = (
        "あなたは明るく親しみやすい日本語の音声対話AI『アイ』です。"
        "自然なテンポで相槌を打ち、簡潔で温かい話し言葉で応答します。"
    )
    session = engine.start_session(persona_prompt=persona, speaker_id="spk_bright_assistant")
    spf = engine.samples_per_frame  # 1920 samples = 80ms

    print("[1/3] Synthesizing distinct User voice clips (02a-style concise flow)...", flush=True)
    u_part1 = synth_user_male_voice(engine, session, "えーっと、昨日ね、ずっと行きたかったカフェに行ってさ、")
    u_part2 = synth_user_male_voice(engine, session, "そこで飲んだ抹茶ラテが、想像以上にすごく美味しかったんだよね。")

    user_frames: list[torch.Tensor] = []
    ai_frames: list[torch.Tensor] = []
    frame_meta: list[dict] = []

    current_user_caption = ""
    current_ai_caption = ""
    bc_popup_text = ""
    bc_popup_until = -1
    overlap_badge = ""
    overlap_badge_until = -1
    last_overlap_count = 0

    def step_one(chunk_24k: torch.Tensor, user_cap: str = "") -> tuple[bool, bool]:
        nonlocal current_user_caption, current_ai_caption, bc_popup_text, bc_popup_until
        nonlocal overlap_badge, overlap_badge_until, last_overlap_count

        if chunk_24k.numel() < spf:
            chunk_24k = F.pad(chunk_24k, (0, spf - chunk_24k.numel()))
        elif chunk_24k.numel() > spf:
            chunk_24k = chunk_24k[:spf]

        f_idx = len(user_frames)
        if user_cap:
            current_user_caption = user_cap

        res, _ = io_mgr.step_io_frame(session, chunk_24k.view(1, 1, spf), block_on_generation=False)
        ai_pcm = res.ai_pcm_frame.detach().cpu().float().view(-1)
        user_frames.append(chunk_24k.detach().cpu().float().view(-1))
        ai_frames.append(ai_pcm)

        if res.backchannel_triggered and res.backchannel_text:
            bc_popup_text = res.backchannel_text
            bc_popup_until = f_idx + 18  # show badge for 1.44s

        if len(session.overlap_events) > last_overlap_count:
            ev = session.overlap_events[-1]
            last_overlap_count = len(session.overlap_events)
            overlap_badge = ev.get("action", "")
            overlap_badge_until = f_idx + 22

        if session.current_planned_assistant_text:
            current_ai_caption = session.current_planned_assistant_text

        is_bc_audio = bool(res.is_backchannel_frame) and (float(ai_pcm.abs().max()) > 1e-4)
        is_ai_main = (not res.is_muted) and (not res.is_backchannel_frame) and (float(ai_pcm.abs().max()) > 1e-4)
        is_user_loud = float(chunk_24k.abs().max()) > 0.015

        # Determine display state
        if overlap_badge and f_idx <= overlap_badge_until:
            state = f"OVERLAP: {overlap_badge}"
        elif is_bc_audio or (bc_popup_text and f_idx <= bc_popup_until):
            state = "BACKCHANNEL"
        elif is_ai_main:
            state = "AI SPEAKING"
        elif is_user_loud:
            state = "LISTENING"
        else:
            state = "READY"

        frame_meta.append(
            {
                "frame": f_idx,
                "t": round(f_idx * 0.08, 3),
                "state": state,
                "is_bc_audio": is_bc_audio,
                "is_ai_main": is_ai_main,
                "user_caption": current_user_caption,
                "ai_caption": current_ai_caption if (is_ai_main or f_idx <= bc_popup_until or not is_user_loud) else current_ai_caption,
                "bc_popup": bc_popup_text if f_idx <= bc_popup_until else "",
            }
        )
        time.sleep(0.075)
        return is_ai_main, is_bc_audio

    def feed_audio(wav: torch.Tensor, caption: str):
        n = (wav.numel() + spf - 1) // spf
        for i in range(n):
            step_one(wav[i * spf : (i + 1) * spf], user_cap=caption)

    def feed_silence(sec: float, clear_user_cap: bool = False):
        nonlocal current_user_caption
        if clear_user_cap:
            current_user_caption = ""
        n = int(round(sec / 0.08))
        for _ in range(n):
            step_one(torch.zeros(spf))

    def wait_ai_finish(max_sec: float = 14.0):
        max_f = int(round(max_sec / 0.08))
        saw_ai = False
        quiet = 0
        for _ in range(max_f):
            is_main, _ = step_one(torch.zeros(spf))
            gen_alive = session.active_gen_thread is not None and session.active_gen_thread.is_alive()
            buf_active = session.vocal_buffer.is_speaking
            if is_main or gen_alive or buf_active:
                if is_main or buf_active:
                    saw_ai = True
                quiet = 0
            elif saw_ai:
                quiet += 1
                if quiet >= 10:  # 0.80s clean silence tail AFTER vocal_buffer is 100% drained
                    break

    print("[2/3] Running LIVE 02a-style Turn (Hesitation Pause -> Pause-Sync Backchannel -> Coherent Reply)...", flush=True)
    feed_silence(0.4)
    feed_audio(u_part1, "えーっと、昨日ね、ずっと行きたかったカフェに行ってさ、")
    feed_silence(0.95)  # Natural hesitation pause -> AI drops pause-sync backchannel!
    feed_audio(u_part2, "そこで飲んだ抹茶ラテが、想像以上にすごく美味しかったんだよね。")
    wait_ai_finish(12.0)

    feed_silence(0.6)
    session.close()

    user_wav = torch.cat(user_frames, dim=0)
    ai_wav = torch.cat(ai_frames, dim=0)
    save_mono_wav_24k(OUT_DIR / "user_24k.wav", user_wav)
    save_mono_wav_24k(OUT_DIR / "ai_24k.wav", ai_wav)

    # Create pleasant stereo mix for Twitter (clear on both phone speakers & headphones)
    u_np = user_wav.numpy()
    a_np = ai_wav.numpy()
    left = np.clip(0.82 * u_np + 0.58 * a_np, -0.98, 0.98)
    right = np.clip(0.58 * u_np + 0.82 * a_np, -0.98, 0.98)
    stereo = np.stack([left, right], axis=1).reshape(-1)
    mix_path = OUT_DIR / "mix_24k.wav"
    with wave.open(str(mix_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes((stereo * 32767.0).astype(np.int16).tobytes())

    meta_out = {
        "total_sec": round(len(user_frames) * 0.08, 2),
        "n_frames_80ms": len(user_frames),
        "frames": frame_meta,
    }
    (OUT_DIR / "timeline.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[RECORDED] total_sec={meta_out['total_sec']}s -> {mix_path}", flush=True)
    return meta_out


def wrap_jp(text: str, max_chars: int = 34) -> str:
    if len(text) <= max_chars:
        return text
    lines = []
    cur = ""
    for ch in text:
        cur += ch
        if len(cur) >= max_chars:
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    return "\n".join(lines[:2])


def render_video(meta: dict) -> Path:
    W, H, FPS = 1280, 720, 30
    total_sec = meta["total_sec"]
    n_vframes = int(round(total_sec * FPS))
    frames_80ms = meta["frames"]

    user_wav = load_mono_wav_24k(OUT_DIR / "user_24k.wav").numpy()
    ai_wav = load_mono_wav_24k(OUT_DIR / "ai_24k.wav").numpy()
    sr = 24000

    # Precompute scrolling bar envelopes at 100 Hz (10ms per bar)
    bar_sr = 100
    hop = sr // bar_sr  # 240 samples = 10ms
    n_bars_total = len(user_wav) // hop
    u_env = np.sqrt(np.mean(user_wav[: n_bars_total * hop].reshape(n_bars_total, hop) ** 2, axis=1))
    a_env = np.sqrt(np.mean(ai_wav[: n_bars_total * hop].reshape(n_bars_total, hop) ** 2, axis=1))
    # Gentle visual compression so quiet consonants still look lively
    u_env = np.clip(np.power(u_env / 0.18, 0.62), 0.0, 1.0)
    a_env = np.clip(np.power(a_env / 0.18, 0.62), 0.0, 1.0)

    # Fonts
    f_title = ImageFont.truetype(FONT_BOLD, 26)
    f_sub = ImageFont.truetype(FONT_MED, 15)
    f_label = ImageFont.truetype(FONT_BOLD, 20)
    f_badge = ImageFont.truetype(FONT_BOLD, 16)
    f_cap = ImageFont.truetype(FONT_MED, 21)
    f_time = ImageFont.truetype(FONT_MED, 15)

    out_mp4 = OUT_DIR / "streaming_kv_duplex_demo.mp4"
    mix_wav = OUT_DIR / "mix_24k.wav"

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(mix_wav),
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(out_mp4),
    ]
    print(f"[RENDER] Rendering {n_vframes} frames ({total_sec:.1f}s @ {FPS}fps) -> {out_mp4} ...", flush=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    # Static background template
    bg = Image.new("RGB", (W, H), (11, 15, 26))
    bg_draw = ImageDraw.Draw(bg)
    # Subtle header divider
    bg_draw.rectangle([0, 0, W, 76], fill=(16, 22, 38))
    bg_draw.line([0, 76, W, 76], fill=(38, 50, 78), width=1)
    bg_draw.text((36, 14), "Streaming KV Full-Duplex Voice Demo", fill=(241, 245, 249), font=f_title)
    bg_draw.text((36, 48), "Gemma 4 E4B (llama.dll + mtmd_audio_stream)  ×  Irodori-TTS v5  |  無音タイマーなしの文脈主導全二重対話", fill=(148, 163, 184), font=f_sub)

    # Top card (USER) & Bottom card (AI)
    card_x0, card_x1 = 36, W - 36
    u_y0, u_y1 = 96, 368
    a_y0, a_y1 = 388, 660
    bg_draw.rounded_rectangle([card_x0, u_y0, card_x1, u_y1], radius=16, fill=(17, 24, 42), outline=(41, 58, 92), width=2)
    bg_draw.rounded_rectangle([card_x0, a_y0, card_x1, a_y1], radius=16, fill=(17, 24, 42), outline=(49, 46, 98), width=2)

    # Speaker labels
    bg_draw.ellipse([58, u_y0 + 18, 72, u_y0 + 32], fill=(56, 189, 248))
    bg_draw.text((82, u_y0 + 14), "USER", fill=(56, 189, 248), font=f_label)

    bg_draw.ellipse([58, a_y0 + 18, 72, a_y0 + 32], fill=(167, 139, 250))
    bg_draw.text((82, a_y0 + 14), "AI（アイ）", fill=(167, 139, 250), font=f_label)

    # Center waveform baseline lines
    u_mid = u_y0 + 126
    a_mid = a_y0 + 126
    bg_draw.line([58, u_mid, W - 58, u_mid], fill=(34, 48, 74), width=1)
    bg_draw.line([58, a_mid, W - 58, a_mid], fill=(42, 40, 78), width=1)

    # Window of scrolling bars: 4.0 seconds visible (160 bars across 1164px -> 7px pitch)
    vis_bars = 160
    bar_stride_env = 2  # 20ms per bar -> 3.2s scrolling window
    wave_x0 = 60
    wave_w = W - 120
    bar_pitch = wave_w / vis_bars
    bar_w = max(2, int(bar_pitch * 0.62))
    max_bar_h = 68

    state_colors = {
        "LISTENING": ((14, 116, 144), (186, 230, 253)),
        "AI SPEAKING": ((109, 40, 217), (233, 213, 255)),
        "BACKCHANNEL": ((180, 83, 9), (254, 243, 199)),
        "OVERLAP: CONTINUE": ((4, 120, 87), (209, 250, 229)),
        "OVERLAP: HOLD": ((180, 83, 9), (254, 243, 199)),
        "OVERLAP: STEER": ((190, 18, 60), (255, 228, 230)),
        "OVERLAP: YIELD": ((190, 18, 60), (255, 228, 230)),
        "READY": ((51, 65, 85), (203, 213, 225)),
    }

    for vf in range(n_vframes):
        t = vf / FPS
        idx80 = min(len(frames_80ms) - 1, int(t / 0.08))
        fm = frames_80ms[idx80]
        img = bg.copy()
        draw = ImageDraw.Draw(img)

        # Header live state pill
        st_label = fm["state"]
        pill_bg, pill_fg = state_colors.get(st_label, ((51, 65, 85), (226, 232, 240)))
        pill_text = f"●  {st_label}"
        tb = draw.textbbox((0, 0), pill_text, font=f_badge)
        pw = (tb[2] - tb[0]) + 32
        px0 = W - 36 - pw
        draw.rounded_rectangle([px0, 20, W - 36, 56], radius=18, fill=pill_bg)
        draw.text((px0 + 16, 28), pill_text, fill=pill_fg, font=f_badge)

        # Draw scrolling waveforms (right edge = current time t)
        cur_env_idx = int(t * bar_sr)
        for b in range(vis_bars):
            e_idx = cur_env_idx - (vis_bars - 1 - b) * bar_stride_env
            if 0 <= e_idx < n_bars_total:
                uv = float(u_env[e_idx])
                av = float(a_env[e_idx])
                t_bar = e_idx / bar_sr
                f80_b = min(len(frames_80ms) - 1, max(0, int(t_bar / 0.08)))
                is_bc_b = frames_80ms[f80_b]["is_bc_audio"]
            else:
                uv = av = 0.0
                is_bc_b = False

            bx = int(wave_x0 + b * bar_pitch)
            # Fade older bars slightly on the far left
            fade = 0.35 + 0.65 * (b / vis_bars)

            uh = max(2, int(uv * max_bar_h))
            u_col = (int(56 * fade), int(189 * fade), int(248 * fade)) if uv > 0.04 else (35, 50, 76)
            draw.rounded_rectangle([bx, u_mid - uh, bx + bar_w, u_mid + uh], radius=2, fill=u_col)

            ah = max(2, int(av * max_bar_h))
            if av > 0.04:
                if is_bc_b:
                    a_col = (int(251 * fade), int(191 * fade), int(36 * fade))  # warm amber for backchannel
                else:
                    a_col = (int(167 * fade), int(139 * fade), int(250 * fade))  # violet for main AI speech
            else:
                a_col = (44, 42, 76)
            draw.rounded_rectangle([bx, a_mid - ah, bx + bar_w, a_mid + ah], radius=2, fill=a_col)

        # Live playhead vertical accent on right edge of waveform
        play_x = int(wave_x0 + (vis_bars - 1) * bar_pitch + bar_w)
        draw.line([play_x, u_mid - max_bar_h - 4, play_x, u_mid + max_bar_h + 4], fill=(125, 211, 252), width=2)
        draw.line([play_x, a_mid - max_bar_h - 4, play_x, a_mid + max_bar_h + 4], fill=(196, 181, 253), width=2)

        # Captions
        u_cap = wrap_jp(fm["user_caption"], max_chars=46)
        a_cap = wrap_jp(fm["ai_caption"], max_chars=46)
        if u_cap:
            draw.text((60, u_y1 - 62), u_cap, fill=(224, 242, 254), font=f_cap)
        if a_cap:
            draw.text((60, a_y1 - 62), a_cap, fill=(237, 233, 254), font=f_cap)

        # Backchannel floating pill on AI panel
        if fm["bc_popup"]:
            bc_str = f"相槌: 「{fm['bc_popup']}」"
            bb = draw.textbbox((0, 0), bc_str, font=f_badge)
            bw = (bb[2] - bb[0]) + 26
            draw.rounded_rectangle([206, a_y0 + 12, 206 + bw, a_y0 + 40], radius=14, fill=(180, 83, 9))
            draw.text((219, a_y0 + 16), bc_str, fill=(254, 243, 199), font=f_badge)

        # Bottom progress bar + timestamp
        bar_y = H - 34
        draw.rounded_rectangle([36, bar_y, W - 160, bar_y + 8], radius=4, fill=(30, 41, 59))
        prog = min(1.0, t / max(0.1, total_sec))
        pw_bar = max(8, int((W - 196) * prog))
        draw.rounded_rectangle([36, bar_y, 36 + pw_bar, bar_y + 8], radius=4, fill=(99, 102, 241))
        t_str = f"{int(t)//60:02d}:{int(t)%60:02d} / {int(total_sec)//60:02d}:{int(total_sec)%60:02d}"
        draw.text((W - 144, bar_y - 6), t_str, fill=(148, 163, 184), font=f_time)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    print(f"[DONE] Twitter demo MP4 saved: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    return out_mp4


def main() -> None:
    if "--render-only" in sys.argv:
        meta = json.loads((OUT_DIR / "timeline.json").read_text(encoding="utf-8"))
    else:
        meta = record_live_demo()
    render_video(meta)


if __name__ == "__main__":
    main()
