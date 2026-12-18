"""
Record a real live Full-Duplex Demo Video directly from the DuplexKit Web UI
(http://127.0.0.1:8765) using Chrome DevTools Protocol (CDP) + WSL2 ffmpeg.

- Injects pre-synthesized user WAV clips into a virtual microphone MediaStream
  inside the live browser page so the real AudioWorklet, real dual-track waveforms,
  real WebSocket, real Gemma 4 E4B Q8_0 (duplex.dll), and real speech.cpp TTS all run live.
- Captures exact 24kHz user_in + ai_out PCM frames in lockstep with CDP screencast frames.
- Muxes to 1280x820 H.264 + AAC MP4 via WSL2 ffmpeg.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import urllib.request
import wave

import aiohttp
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
CLIPS_DIR = ROOT_DIR / "eval_outputs" / "webui_demo" / "user_clips"
OUT_DIR = ROOT_DIR / "eval_outputs" / "webui_demo"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
CDP_PORT = 9223

HEALING_PERSONA = (
    "あなたは仕事終わりの相手を優しく労わり、ひたすら癒してあげる親しみやすい音声パートナー『アイ』です。\n"
    "穏やかで温かい口調で、説教やアドバイスはせず、まずは共感して「お疲れさま」「頑張ったね」と寄り添ってください。\n"
    "返答は長くなりすぎないよう 1〜2 文で簡潔に、自然な会話のテンポを大切にしてください。"
)


def load_trimmed_24k_f32(path: Path, gain: float = 1.0) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 24000:
        n_out = max(1, int(round(len(pcm) * 24000 / sr)))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n_out), np.arange(len(pcm)), pcm).astype(np.float32)
    # Trim leading/trailing silence (keep 80ms margin)
    win = 480
    n_win = len(pcm) // win
    if n_win > 2:
        rms = np.array([np.sqrt(np.mean(pcm[i * win : (i + 1) * win] ** 2)) for i in range(n_win)])
        active = np.where(rms > 0.006)[0]
        if len(active) > 0:
            s = max(0, (active[0] - 2) * win)
            e = min(len(pcm), (active[-1] + 5) * win)
            pcm = pcm[s:e]
    if gain != 1.0:
        pcm = np.clip(pcm * gain, -0.98, 0.98)
    return pcm.astype(np.float32)


def save_wav_24k(path: Path, samples: np.ndarray) -> None:
    x = np.clip(samples.astype(np.float32), -1.0, 1.0)
    pcm16 = (x * 32767.0).astype(np.int16).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm16)


def win_to_wsl_path(p: Path) -> str:
    s = str(p.resolve())
    drv = s[0].lower()
    rest = s[2:].replace("\\", "/")
    return f"/mnt/{drv}{rest}"


class CDPClient:
    def __init__(self, ws: aiohttp.ClientWebSocketResponse):
        self.ws = ws
        self._next_id = 1
        self._pending: dict[int, asyncio.Future] = {}
        self.frames: list[tuple[float, bytes]] = []
        self._recording = False
        self._reader_task = asyncio.create_task(self._read_loop())

    async def _read_loop(self) -> None:
        async for msg in self.ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            if "id" in data:
                fut = self._pending.pop(data["id"], None)
                if fut and not fut.done():
                    fut.set_result(data)
            elif data.get("method") == "Page.screencastFrame":
                params = data.get("params", {})
                sid = params.get("sessionId")
                meta = params.get("metadata", {})
                ts = float(meta.get("timestamp") or time.time())
                b64 = params.get("data", "")
                if self._recording and b64:
                    self.frames.append((ts, base64.b64decode(b64)))
                asyncio.create_task(self.send("Page.screencastFrameAck", {"sessionId": sid}))

    async def send(self, method: str, params: dict | None = None) -> dict:
        cid = self._next_id
        self._next_id += 1
        fut = asyncio.get_event_loop().create_future()
        self._pending[cid] = fut
        await self.ws.send_json({"id": cid, "method": method, "params": params or {}})
        return await fut

    async def eval_js(self, expr: str, await_promise: bool = True):
        res = await self.send(
            "Runtime.evaluate",
            {
                "expression": expr,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        r = res.get("result", {}).get("result", {})
        if "exceptionDetails" in res.get("result", {}):
            raise RuntimeError(f"JS exception: {res['result']['exceptionDetails']}")
        return r.get("value")

    async def start_screencast(self) -> None:
        self._recording = True
        self.frames.clear()
        await self.send(
            "Page.startScreencast",
            {
                "format": "jpeg",
                "quality": 92,
                "maxWidth": 1280,
                "maxHeight": 820,
                "everyNthFrame": 1,
            },
        )

    async def stop_screencast(self) -> None:
        self._recording = False
        await self.send("Page.stopScreencast")

    async def close(self) -> None:
        self._reader_task.cancel()
        try:
            await self._reader_task
        except (asyncio.CancelledError, Exception):
            pass


INJECT_HARNESS_JS = r"""
(() => {
  if (window.__duplexDemoInstalled) return true;
  window.__duplexDemoInstalled = true;

  // Virtual mic AudioContext
  const vCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 24000 });
  const vDest = vCtx.createMediaStreamDestination();
  // Keep stream alive with near-zero oscillator
  const osc = vCtx.createOscillator();
  const tinyGain = vCtx.createGain();
  tinyGain.gain.value = 1e-6;
  osc.connect(tinyGain);
  tinyGain.connect(vDest);
  osc.start();

  window.__vCtx = vCtx;
  window.__vDest = vDest;
  window.__recUserChunks = [];
  window.__recAiChunks = [];
  window.__recStartWall = null;

  // Override getUserMedia to feed our virtual mic stream
  navigator.mediaDevices.getUserMedia = async () => {
    if (vCtx.state === "suspended") await vCtx.resume();
    return vDest.stream;
  };

  // Passively tap WebSocket binary frames for exact 24kHz user+ai audio recording
  const OrigWS = window.WebSocket;
  window.WebSocket = function(url, protocols) {
    const ws = protocols ? new OrigWS(url, protocols) : new OrigWS(url);
    const origSend = ws.send.bind(ws);
    ws.send = function(data) {
      if (data instanceof ArrayBuffer && data.byteLength === 1920 * 4) {
        if (window.__recStartWall === null) window.__recStartWall = Date.now() / 1000.0;
        const f32 = new Float32Array(data.slice(0));
        const i16 = new Int16Array(f32.length);
        for (let i = 0; i < f32.length; i++) {
          const v = Math.max(-1, Math.min(1, f32[i]));
          i16[i] = Math.round(v * 32767);
        }
        window.__recUserChunks.push(i16);
      }
      return origSend(data);
    };
    ws.addEventListener("message", (ev) => {
      if (ev.data instanceof ArrayBuffer && ev.data.byteLength === 1920 * 4) {
        if (window.__recStartWall === null) window.__recStartWall = Date.now() / 1000.0;
        const f32 = new Float32Array(ev.data.slice(0));
        const i16 = new Int16Array(f32.length);
        for (let i = 0; i < f32.length; i++) {
          const v = Math.max(-1, Math.min(1, f32[i]));
          i16[i] = Math.round(v * 32767);
        }
        window.__recAiChunks.push(i16);
      }
    });
    return ws;
  };
  window.WebSocket.prototype = OrigWS.prototype;
  window.WebSocket.OPEN = OrigWS.OPEN;
  window.WebSocket.CONNECTING = OrigWS.CONNECTING;
  window.WebSocket.CLOSING = OrigWS.CLOSING;
  window.WebSocket.CLOSED = OrigWS.CLOSED;

  // Helper to inject a 24kHz float32 PCM clip into virtual mic + show caption in User track
  window.__playUserClip = async (b64f32, captionText) => {
    if (vCtx.state === "suspended") await vCtx.resume();
    const bin = atob(b64f32);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const f32 = new Float32Array(bytes.buffer);
    const buf = vCtx.createBuffer(1, f32.length, 24000);
    buf.getChannelData(0).set(f32);
    const src = vCtx.createBufferSource();
    src.buffer = buf;
    src.connect(vDest);

    if (captionText) {
      const box = document.getElementById("userTextArea");
      if (box) {
        const ph = box.querySelector(".track-placeholder");
        if (ph) ph.remove();
        const line = document.createElement("div");
        line.className = "utterance-line utterance-user";
        const now = new Date().toLocaleTimeString("ja-JP", { hour12: false });
        line.innerHTML = `<span class="utterance-meta"><span class="utterance-time mono">${now}</span></span><span class="utterance-body"></span>`;
        line.querySelector(".utterance-body").textContent = captionText;
        box.appendChild(line);
        box.scrollTop = box.scrollHeight;
      }
    }

    return new Promise((resolve) => {
      src.onended = () => resolve(buf.duration);
      src.start();
    });
  };

  window.__getUiState = () => {
    const pillAi = document.getElementById("pillAiSpeaking");
    const aiTag = document.getElementById("aiStateTag");
    const conn = document.getElementById("connStatus");
    return {
      connected: conn ? conn.classList.contains("connected") : false,
      aiSpeaking: pillAi ? pillAi.classList.contains("active-ai") : false,
      aiTag: aiTag ? aiTag.textContent : "",
      userChunks: window.__recUserChunks.length,
      aiChunks: window.__recAiChunks.length,
      recStartWall: window.__recStartWall,
    };
  };

  window.__popRecordedBase64 = (which, startIdx, count) => {
    const arr = which === "user" ? window.__recUserChunks : window.__recAiChunks;
    const end = Math.min(arr.length, startIdx + count);
    if (startIdx >= end) return "";
    let total = 0;
    for (let i = startIdx; i < end; i++) total += arr[i].length;
    const merged = new Int16Array(total);
    let off = 0;
    for (let i = startIdx; i < end; i++) {
      merged.set(arr[i], off);
      off += arr[i].length;
    }
    const bytes = new Uint8Array(merged.buffer);
    let bin = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
    }
    return btoa(bin);
  };

  return true;
})();
"""


async def wait_ai_speak_then_finish(cdp: CDPClient, max_wait_start: float = 6.0, quiet_sec: float = 1.6) -> bool:
    t0 = time.monotonic()
    saw_speaking = False
    quiet_since = None
    while time.monotonic() - t0 < 22.0:
        st = await cdp.eval_js("window.__getUiState()")
        if st["aiSpeaking"]:
            saw_speaking = True
            quiet_since = None
        else:
            if saw_speaking:
                if quiet_since is None:
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= quiet_sec:
                    return True
            elif time.monotonic() - t0 >= max_wait_start:
                return False
        await asyncio.sleep(0.12)
    return saw_speaking


async def wait_ai_start_speaking(cdp: CDPClient, max_wait: float = 7.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait:
        st = await cdp.eval_js("window.__getUiState()")
        if st["aiSpeaking"]:
            return True
        await asyncio.sleep(0.08)
    return False


async def inject_clip(cdp: CDPClient, clip_name: str, caption: str) -> None:
    pcm = load_trimmed_24k_f32(CLIPS_DIR / clip_name)
    b64 = base64.b64encode(pcm.tobytes()).decode("ascii")
    print(f"  [USER] {caption} ({len(pcm)/24000:.2f}s)", flush=True)
    await cdp.eval_js(f"window.__playUserClip({json.dumps(b64)}, {json.dumps(caption)})", await_promise=True)


async def pull_pcm_i16(cdp: CDPClient, which: str, total_chunks: int) -> np.ndarray:
    parts = []
    batch = 40
    for start in range(0, total_chunks, batch):
        b64 = await cdp.eval_js(f"window.__popRecordedBase64({json.dumps(which)}, {start}, {batch})")
        if b64:
            raw = base64.b64decode(b64)
            parts.append(np.frombuffer(raw, dtype=np.int16))
    if not parts:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(parts).astype(np.float32) / 32768.0


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    user_data_dir = Path(tempfile.mkdtemp(prefix="duplex_chrome_"))
    chrome_proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--window-size=1280,820",
            f"--remote-debugging-port={CDP_PORT}",
            "--autoplay-policy=no-user-gesture-required",
            "--use-fake-ui-for-media-stream",
            "--disable-gpu-vsync",
            "--hide-scrollbars",
            f"--user-data-dir={user_data_dir}",
            "http://127.0.0.1:8765",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        # Wait for CDP endpoint
        ws_url = None
        for _ in range(40):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=2) as r:
                    tabs = json.loads(r.read().decode("utf-8"))
                for t in tabs:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        ws_url = t["webSocketDebuggerUrl"]
                        break
                if ws_url:
                    break
            except Exception:
                await asyncio.sleep(0.25)
        if not ws_url:
            raise RuntimeError("Failed to connect to Chrome CDP")

        async with aiohttp.ClientSession() as sess:
            async with sess.ws_connect(ws_url, max_msg_size=32 * 1024 * 1024) as ws:
                cdp = CDPClient(ws)
                await cdp.send("Page.enable")
                await cdp.send("Runtime.enable")
                await cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 1280, "height": 820, "deviceScaleFactor": 1, "mobile": False},
                )
                await asyncio.sleep(1.2)

                # Install virtual mic + audio recorder harness
                await cdp.eval_js(INJECT_HARNESS_JS)

                # Fill healing persona & enter Demo view
                await cdp.eval_js(
                    f"""
                    (() => {{
                      const p = document.getElementById("personaInput");
                      if (p) p.value = {json.dumps(HEALING_PERSONA)};
                      document.getElementById("btnEnterDemo").click();
                    }})()
                    """
                )
                await asyncio.sleep(0.6)

                # Start CDP screencast BEFORE clicking 通話開始 so the whole demo is captured
                print("[1/4] Starting live Web UI screencast...", flush=True)
                await cdp.start_screencast()
                await asyncio.sleep(0.4)

                # Click 通話開始
                await cdp.eval_js('document.getElementById("btnToggle").click()')
                for _ in range(40):
                    st = await cdp.eval_js("window.__getUiState()")
                    if st["connected"]:
                        break
                    await asyncio.sleep(0.2)
                await asyncio.sleep(0.8)

                # Scene 1
                print("[2/4] Scene 1: ただいま〜", flush=True)
                await inject_clip(cdp, "s1_tadaima.wav", "ふぅ……ただいま。いやー、今日はマジで疲れたよ……")
                await wait_ai_speak_then_finish(cdp, max_wait_start=6.0, quiet_sec=1.5)
                await asyncio.sleep(0.5)

                # Scene 2: Hesitation & vent (backchannel test)
                print("[2/4] Scene 2: 言い淀み＆愚痴（相槌テスト）", flush=True)
                await inject_clip(cdp, "s2a_hesitate.wav", "なんかさぁ、えーっと……")
                await asyncio.sleep(0.95)
                await inject_clip(
                    cdp,
                    "s2b_spec_change.wav",
                    "朝から急な仕様変更が立て続けに入ってさ、もう頭がパンクしそうだったんだよね……",
                )
                await asyncio.sleep(0.75)
                await inject_clip(cdp, "s2c_more.wav", "しかもさぁ、やっと終わったと思ったら……")
                await asyncio.sleep(0.80)
                await inject_clip(
                    cdp,
                    "s2d_evening.wav",
                    "夕方にまた別の確認が飛んできて、帰るのがこんな時間になっちゃったよ。",
                )

                # Scene 3: Overlap during AI's comforting reply!
                print("[2/4] Scene 3: AI発話中のオーバーラップ（相槌被せ → 話題変更）", flush=True)
                ai_started = await wait_ai_start_speaking(cdp, max_wait=7.0)
                if ai_started:
                    await asyncio.sleep(0.85)
                    await inject_clip(cdp, "s3a_bc.wav", "うんうん、そうだよねぇ……")
                    await asyncio.sleep(1.3)
                await inject_clip(cdp, "s3b_steer.wav", "あ、そういえば、今日のご飯なに食べようかなぁ……")
                await wait_ai_speak_then_finish(cdp, max_wait_start=6.0, quiet_sec=1.5)
                await asyncio.sleep(0.5)

                # Scene 4: Closing
                print("[2/4] Scene 4: 締め", flush=True)
                await inject_clip(
                    cdp,
                    "s4_closing.wav",
                    "ありがと、ちょっと話したらだいぶ楽になったよ。今日はもうゆっくりするね。",
                )
                await wait_ai_speak_then_finish(cdp, max_wait_start=6.0, quiet_sec=1.8)
                await asyncio.sleep(0.8)

                # Stop call & screencast
                await cdp.eval_js('document.getElementById("btnToggle").click()')
                await asyncio.sleep(0.4)
                await cdp.stop_screencast()

                st_end = await cdp.eval_js("window.__getUiState()")
                rec_start_wall = st_end["recStartWall"]
                print(
                    f"[3/4] Captured {len(cdp.frames)} UI frames, "
                    f"user_chunks={st_end['userChunks']}, ai_chunks={st_end['aiChunks']}",
                    flush=True,
                )

                user_pcm = await pull_pcm_i16(cdp, "user", st_end["userChunks"])
                ai_pcm = await pull_pcm_i16(cdp, "ai", st_end["aiChunks"])
                await cdp.close()

        # Save lossless audio tracks
        n_audio = max(len(user_pcm), len(ai_pcm))
        u_pad = np.pad(user_pcm, (0, n_audio - len(user_pcm)))
        a_pad = np.pad(ai_pcm, (0, n_audio - len(ai_pcm)))
        mix_pcm = np.clip(u_pad * 0.92 + a_pad * 0.98, -0.98, 0.98)

        # Calculate lead-in silence before rec_start_wall so video & audio start at exact same instant
        frames = cdp.frames
        if not frames:
            raise RuntimeError("No screencast frames captured!")
        first_frame_ts = frames[0][0]
        audio_offset_sec = max(0.0, (rec_start_wall - first_frame_ts) if rec_start_wall else 0.0)
        lead_samples = int(round(audio_offset_sec * 24000))
        mix_aligned = np.concatenate([np.zeros(lead_samples, dtype=np.float32), mix_pcm])

        save_wav_24k(OUT_DIR / "user_24k.wav", u_pad)
        save_wav_24k(OUT_DIR / "ai_24k.wav", a_pad)
        mix_wav_path = OUT_DIR / "mix_aligned_24k.wav"
        save_wav_24k(mix_wav_path, mix_aligned)

        # Write JPEG frames + ffmpeg concat list with exact wall-clock durations
        frames_dir = OUT_DIR / "_frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

        concat_lines = []
        for idx, (ts, jpg) in enumerate(frames):
            fpath = frames_dir / f"f_{idx:05d}.jpg"
            fpath.write_bytes(jpg)
            if idx + 1 < len(frames):
                dur = max(0.016, min(0.5, frames[idx + 1][0] - ts))
            else:
                dur = 0.5
            concat_lines.append(f"file '{win_to_wsl_path(fpath)}'")
            concat_lines.append(f"duration {dur:.4f}")
        concat_lines.append(f"file '{win_to_wsl_path(frames_dir / f'f_{len(frames)-1:05d}.jpg')}'")

        concat_path = OUT_DIR / "_concat.txt"
        concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        out_mp4 = OUT_DIR / "duplexkit_webui_demo.mp4"
        print(f"[4/4] Muxing {len(frames)} frames + {len(mix_aligned)/24000:.2f}s audio -> {out_mp4} ...", flush=True)
        ffmpeg_cmd = (
            f"ffmpeg -y -loglevel warning "
            f"-f concat -safe 0 -i '{win_to_wsl_path(concat_path)}' "
            f"-i '{win_to_wsl_path(mix_wav_path)}' "
            f"-vf 'scale=1280:820:flags=lanczos,fps=30,format=yuv420p' "
            f"-c:v libx264 -preset medium -crf 20 "
            f"-c:a aac -b:a 192k -ar 48000 "
            f"-movflags +faststart -shortest "
            f"'{win_to_wsl_path(out_mp4)}'"
        )
        subprocess.run(["wsl", "-e", "bash", "-lc", ffmpeg_cmd], check=True)

        # Cleanup temp frames
        shutil.rmtree(frames_dir, ignore_errors=True)
        concat_path.unlink(missing_ok=True)

        print(f"[DONE] Saved Web UI demo video: {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    finally:
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        shutil.rmtree(user_data_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
