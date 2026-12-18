"""
Autonomous AI-to-AI Full-Duplex Demo Recorder (1 Shared Gemma 4 E4B Q8_0 via duplex.dll).

Architecture:
  - Loads ONE Gemma 4 E4B Q8_0 + BF16 mmproj via duplex.dll with n_seq_max=4:
      * Agent A (健太 / tired middle-aged man): seq_id = 0 (main), 1 (overlap) + male_voice
      * Agent B (アイ / soothing partner):      seq_id = 2 (main), 3 (overlap) + sample_voice
  - Runs an 80ms real-time full-duplex loop where Agent A's audio feeds Agent B's mic
    and Agent B's audio feeds Agent A's mic (100% live autonomous dialogue after opening line).
  - Drives the real DuplexKit 2-Track Web UI (web/index.html + style.css + app.js)
    inside headless Chrome via CDP and muxes screencast frames + lossless 24kHz audio to MP4.
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import asyncio
import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave

from aiohttp import web
import aiohttp
import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit import (
    DuplexKitConfig,
    LocalFullDuplexAudioIO,
    StreamingKVDuplexEngine,
)
from duplex_kit.llm.streaming_kv_server import (
    DEFAULT_LLAMA_DIR,
    DEFAULT_MMPROJ_4B,
    DEFAULT_MODEL_4B,
    StreamingKVBrain,
)
from duplex_kit.tts.zero_shot_tts import SpeechCppZeroShotTTSBackend

WEB_DIR = ROOT_DIR / "web"
OUT_DIR = ROOT_DIR / "eval_outputs" / "ai_to_ai_demo"
STARTER_WAV = ROOT_DIR / "eval_outputs" / "webui_demo" / "user_clips" / "s1_tadaima.wav"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
HTTP_PORT = 8766
CDP_PORT = 9224

PERSONA_A = (
    "あなたは仕事終わりの少し疲れた中年男性『健太』です。"
    "今日の仕事で急な仕様変更や確認が重なってヘトヘトになった愚痴や、これから食べる夕飯のことなどを、"
    "パートナーのアイに自然なタメ口で話します。相手の言葉にしっかり反応しながら、1〜2文でテンポよく会話してください。"
)

PERSONA_B = (
    "あなたは仕事終わりの健太を優しく労わり、ひたすら癒してあげる親しみやすい音声パートナー『アイ』です。"
    "穏やかで温かい口調で、説教やアドバイスはせず、まず共感して『お疲れさま』『頑張ったね』と寄り添ってください。"
    "返答は1〜2文で簡潔に、自然な会話のテンポを大切にしてください。"
)


def load_trimmed_24k_f32(path: Path) -> np.ndarray:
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
    win = 480
    n_win = len(pcm) // win
    if n_win > 2:
        rms = np.array([np.sqrt(np.mean(pcm[i * win : (i + 1) * win] ** 2)) for i in range(n_win)])
        active = np.where(rms > 0.006)[0]
        if len(active) > 0:
            s = max(0, (active[0] - 2) * win)
            e = min(len(pcm), (active[-1] + 5) * win)
            pcm = pcm[s:e]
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
            {"expression": expr, "returnByValue": True, "awaitPromise": await_promise},
        )
        if "exceptionDetails" in res.get("result", {}):
            raise RuntimeError(f"JS exception: {res['result']['exceptionDetails']}")
        return res.get("result", {}).get("result", {}).get("value")

    async def start_screencast(self) -> None:
        self._recording = True
        self.frames.clear()
        await self.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 92, "maxWidth": 1280, "maxHeight": 820, "everyNthFrame": 1},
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


# Client-side bridge that feeds live AI-to-AI dual-track frames directly into the real Web UI DOM & Canvases
AI_TO_AI_UI_BRIDGE_JS = r"""
(() => {
  // Switch directly to full-width Demo view and label as AI-to-AI Dual-Agent Studio
  document.getElementById("setupView").classList.add("hidden");
  document.getElementById("demoView").classList.remove("hidden");
  document.getElementById("stepChipSetup").classList.remove("active");
  document.getElementById("stepChipDemo").classList.add("active");
  document.getElementById("stepChipDemo").textContent = "AI × AI 全二重対話";
  document.getElementById("backendBadge").textContent = "Shared Gemma 4 E4B Q8_0 (duplex.dll / n_seq_max=4) · speech.cpp";
  const conn = document.getElementById("connStatus");
  conn.textContent = "LIVE (AI × AI)";
  conn.className = "badge badge-status connected";
  document.getElementById("brandDot").classList.add("live");

  const summary = document.getElementById("activeProfileSummary");
  if (summary) summary.textContent = "上段: 健太 (仕事帰り・男性 / seq 0,1)  ⇄  下段: アイ (癒しパートナー・女性 / seq 2,3)";

  const labels = document.querySelectorAll(".track-label");
  if (labels[0]) labels[0].textContent = "AGENT A · 健太 (MALE · seq 0,1)";
  if (labels[1]) labels[1].textContent = "AGENT B · アイ (FEMALE · seq 2,3)";

  const legends = document.querySelectorAll(".wave-legend");
  if (legends[0]) legends[0].textContent = "AGENT A OUTPUT · 24kHz";
  if (legends[1]) legends[1].textContent = "AGENT B OUTPUT · 24kHz";

  const uPh = document.getElementById("userPlaceholder");
  if (uPh) uPh.textContent = "健太（Agent A）のリアルタイム発話がここに表示されます。";
  const aPh = document.getElementById("aiPlaceholder");
  if (aPh) aPh.textContent = "アイ（Agent B）のリアルタイム発話と相槌がここに表示されます。";

  // Disable manual mic buttons during autonomous AI-to-AI recording
  ["btnToggle", "btnMute", "btnReset", "btnBackSetup"].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.disabled = true;
  });
  const btnT = document.getElementById("btnToggle");
  if (btnT) {
    btnT.textContent = "AI × AI 自律対話中";
    btnT.classList.remove("btn-primary");
    btnT.classList.add("btn-danger");
  }

  // Own synchronized 20ms dual-track canvas renderer (mirrors app.js exactly)
  const uCanvas = document.getElementById("userWaveCanvas");
  const aCanvas = document.getElementById("aiWaveCanvas");
  const MAX_BARS = 400;
  const uBars = new Array(MAX_BARS).fill(null).map(() => ({ amp: 0, isBc: false, dt: false, barge: false }));
  const aBars = new Array(MAX_BARS).fill(null).map(() => ({ amp: 0, isBc: false, dt: false, barge: false }));
  let dirty = true;

  function drawOne(canvas, bars, mode) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    const midY = h * 0.5;
    const maxAmpPx = h * 0.43;
    ctx.fillStyle = "#0c1018";
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = "rgba(143, 155, 179, 0.08)";
    ctx.lineWidth = Math.max(1, dpr * 0.75);
    const pitch = w / MAX_BARS;
    for (let i = 50; i < MAX_BARS; i += 50) {
      const x = Math.round(i * pitch) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(143, 155, 179, 0.22)";
    ctx.beginPath(); ctx.moveTo(0, midY); ctx.lineTo(w, midY); ctx.stroke();

    const barW = Math.max(1, pitch * 0.74);
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const x = i * pitch;
      if (b.dt) {
        ctx.fillStyle = "rgba(245, 166, 35, 0.11)";
        ctx.fillRect(x, 0, Math.ceil(pitch), h);
      }
      if (b.amp > 0.008) {
        const halfH = Math.max(1.5 * dpr, b.amp * maxAmpPx);
        if (b.isBc) {
          ctx.fillStyle = b.amp > 0.55 ? "#6ee7b7" : "#34d399";
        } else if (mode === "a") {
          ctx.fillStyle = b.amp > 0.55 ? "#7dd3fc" : "#38bdf8";
        } else {
          ctx.fillStyle = b.amp > 0.55 ? "#a5b4fc" : "#818cf8";
        }
        ctx.fillRect(x, midY - halfH, barW, halfH * 2);
      }
      if (b.barge) {
        ctx.fillStyle = "rgba(229, 77, 77, 0.9)";
        ctx.fillRect(x, 0, Math.max(2 * dpr, pitch), h);
      }
    }
  }

  function loop() {
    if (dirty) {
      drawOne(uCanvas, uBars, "a");
      drawOne(aCanvas, aBars, "b");
      dirty = false;
    }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  let curLineA = null, curBcA = false, lastFrameA = -1;
  let curLineB = null, curBcB = false, lastFrameB = -1;

  function appendPiece(boxId, isA, piece, isBc, frameIdx) {
    const box = document.getElementById(boxId);
    const ph = box.querySelector(".track-placeholder");
    if (ph) ph.remove();
    let curLine = isA ? curLineA : curLineB;
    let curBc = isA ? curBcA : curBcB;
    let lastF = isA ? lastFrameA : lastFrameB;
    const gap = lastF >= 0 ? frameIdx - lastF : 0;
    if (!curLine || curBc !== isBc || gap > 18) {
      const line = document.createElement("div");
      line.className = isBc ? "utterance-line utterance-bc" : (isA ? "utterance-line utterance-user" : "utterance-line utterance-ai");
      const now = new Date().toLocaleTimeString("ja-JP", { hour12: false });
      const tagHtml = isBc ? '<span class="utt-tag utt-tag-bc">相槌</span>' : '';
      line.innerHTML = `<span class="utterance-meta"><span class="utterance-time mono">${now}</span>${tagHtml}</span><span class="utterance-body"></span>`;
      box.appendChild(line);
      while (box.children.length > 30) box.removeChild(box.firstChild);
      curLine = line;
      curBc = isBc;
    }
    curLine.querySelector(".utterance-body").textContent += piece;
    box.scrollTop = box.scrollHeight;
    if (isA) { curLineA = curLine; curBcA = curBc; lastFrameA = frameIdx; }
    else { curLineB = curLine; curBcB = curBc; lastFrameB = frameIdx; }
  }

  function appendBcBadge(boxId, text) {
    const box = document.getElementById(boxId);
    const ph = box.querySelector(".track-placeholder");
    if (ph) ph.remove();
    const line = document.createElement("div");
    line.className = "utterance-line utterance-bc";
    const now = new Date().toLocaleTimeString("ja-JP", { hour12: false });
    line.innerHTML = `<span class="utterance-meta"><span class="utterance-time mono">${now}</span><span class="utt-tag utt-tag-bc">傾聴相槌</span></span><span class="utterance-body"></span>`;
    line.querySelector(".utterance-body").textContent = text;
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }

  window.__pushDualFrame = (ev) => {
    for (let i = 0; i < ev.aPeaks.length; i++) {
      uBars.push({ amp: ev.aPeaks[i], isBc: ev.aIsBc, dt: ev.dt, barge: ev.barge && i === 0 });
      aBars.push({ amp: ev.bPeaks[i], isBc: ev.bIsBc, dt: ev.dt, barge: ev.barge && i === 0 });
    }
    if (uBars.length > MAX_BARS) uBars.splice(0, uBars.length - MAX_BARS);
    if (aBars.length > MAX_BARS) aBars.splice(0, aBars.length - MAX_BARS);
    dirty = true;

    document.getElementById("micRmsText").textContent = ev.aRms.toFixed(3);
    document.getElementById("aiRmsText").textContent = ev.bRms.toFixed(3);
    document.getElementById("statFrame").textContent = String(ev.frame);
    document.getElementById("statStepMs").textContent = ev.stepMs.toFixed(1);
    if (ev.ttfa) document.getElementById("statTtfa").textContent = ev.ttfa;

    const uDot = document.getElementById("userActiveDot");
    const uTag = document.getElementById("userStateTag");
    uDot.classList.toggle("active", ev.aSpeaking || ev.aIsBc);
    uTag.textContent = ev.aIsBc ? "相槌中" : (ev.aSpeaking ? "発話中" : "リスニング中");
    uTag.className = ev.aIsBc ? "track-state-tag live-bc" : (ev.aSpeaking ? "track-state-tag live-user" : "track-state-tag");

    const aDot = document.getElementById("aiActiveDot");
    const aTag = document.getElementById("aiStateTag");
    aDot.className = ev.bIsBc ? "track-dot track-dot-ai active-bc" : (ev.bSpeaking ? "track-dot track-dot-ai active" : "track-dot track-dot-ai");
    aTag.textContent = ev.bIsBc ? "相槌中" : (ev.bSpeaking ? "発話中" : "リスニング中");
    aTag.className = ev.bIsBc ? "track-state-tag live-bc" : (ev.bSpeaking ? "track-state-tag live-ai" : "track-state-tag");

    document.getElementById("pillAiSpeaking").classList.toggle("active-ai", ev.bSpeaking);
    document.getElementById("pillBackchannel").classList.toggle("active-bc", ev.aIsBc || ev.bIsBc);
    document.getElementById("pillDoubleTalk").classList.toggle("active-dt", ev.dt);
    document.getElementById("pillBargeIn").classList.toggle("active-barge", ev.barge);

    if (ev.aText) appendPiece("userTextArea", true, ev.aText, ev.aIsBc, ev.frame);
    if (ev.bText) appendPiece("aiTextArea", false, ev.bText, ev.bIsBc, ev.frame);
    if (ev.aBcText) appendBcBadge("userTextArea", ev.aBcText);
    if (ev.bBcText) appendBcBadge("aiTextArea", ev.bBcText);
  };
  return true;
})();
"""


def extract_sub_peaks(pcm_1d: np.ndarray, n_bins: int = 4) -> list[float]:
    out = []
    step = max(1, len(pcm_1d) // n_bins)
    for b in range(n_bins):
        seg = pcm_1d[b * step : (len(pcm_1d) if b == n_bins - 1 else (b + 1) * step)]
        if len(seg) == 0:
            out.append(0.0)
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        peak = float(np.max(np.abs(seg)))
        raw = min(1.0, rms * 2.6 + peak * 0.45)
        out.append(round(raw ** 0.72, 4))
    return out


async def start_static_server() -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", lambda req: web.FileResponse(WEB_DIR / "index.html"))
    app.router.add_get("/api/info", lambda req: web.json_response({"llm_backend": "duplex.dll", "tts_backend": "speech_cpp", "presets": []}))
    app.router.add_static("/static", WEB_DIR)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", HTTP_PORT)
    await site.start()
    return runner


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Warm up both TTS voices
    for vname, txt in (("male_voice", "ただいま"), ("sample_voice", "おかえりなさい")):
        req = urllib.request.Request(
            "http://127.0.0.1:7860/v1/audio/speech",
            data=json.dumps({"input": txt, "voice": vname, "response_format": "wav", "seed": 3203}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            r.read()

    print("[1/5] Loading ONE shared Gemma 4 E4B Q8_0 + BF16 mmproj (n_seq_max=4) via duplex.dll...", flush=True)
    brain_a = StreamingKVBrain(
        model_path=DEFAULT_MODEL_4B,
        mmproj_path=DEFAULT_MMPROJ_4B,
        llama_dir=DEFAULT_LLAMA_DIR,
        n_ctx=8192,
        n_seq_max=4,
        seq_main=0,
        seq_ovl=1,
        prefer_c_shim=True,
    )
    brain_b = StreamingKVBrain(
        driver=brain_a.driver,
        profile=brain_a.profile,
        driver_lock=brain_a._lock,
        owns_driver=False,
        n_ctx=8192,
        n_seq_max=4,
        seq_main=2,
        seq_ovl=3,
    )

    cfg = DuplexKitConfig(llm_backend="llama_cpp", tts_backend="speech_cpp")
    tts_a = SpeechCppZeroShotTTSBackend(endpoint_url="http://127.0.0.1:7860/v1/audio/speech", default_voice="male_voice")
    tts_b = SpeechCppZeroShotTTSBackend(endpoint_url="http://127.0.0.1:7860/v1/audio/speech", default_voice="sample_voice")

    engine_a = StreamingKVDuplexEngine(config=cfg, kv_brain=brain_a, tts_backend=tts_a)
    engine_b = StreamingKVDuplexEngine(config=cfg, kv_brain=brain_b, tts_backend=tts_b)
    io_a = LocalFullDuplexAudioIO(engine=engine_a, enable_aec=False)
    io_b = LocalFullDuplexAudioIO(engine=engine_b, enable_aec=False)

    sess_a = engine_a.start_session(persona_prompt=PERSONA_A, speaker_id="male_voice")
    sess_b = engine_b.start_session(persona_prompt=PERSONA_B, speaker_id="sample_voice")

    runner = await start_static_server()
    user_data_dir = Path(tempfile.mkdtemp(prefix="duplex_ai2ai_"))
    chrome_proc = subprocess.Popen(
        [
            CHROME_EXE,
            "--headless=new",
            "--window-size=1280,820",
            f"--remote-debugging-port={CDP_PORT}",
            "--disable-gpu-vsync",
            "--hide-scrollbars",
            f"--user-data-dir={user_data_dir}",
            f"http://127.0.0.1:{HTTP_PORT}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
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

        async with aiohttp.ClientSession() as http_sess:
            async with http_sess.ws_connect(ws_url, max_msg_size=32 * 1024 * 1024) as ws:
                cdp = CDPClient(ws)
                await cdp.send("Page.enable")
                await cdp.send("Runtime.enable")
                await cdp.send(
                    "Emulation.setDeviceMetricsOverride",
                    {"width": 1280, "height": 820, "deviceScaleFactor": 1, "mobile": False},
                )
                await asyncio.sleep(1.0)
                await cdp.eval_js(AI_TO_AI_UI_BRIDGE_JS)
                await asyncio.sleep(0.3)

                print("[2/5] Starting live AI-to-AI full-duplex conversation & screencast...", flush=True)
                await cdp.start_screencast()

                spf = engine_a.samples_per_frame  # 1920 = 80ms
                starter_pcm = load_trimmed_24k_f32(STARTER_WAV)
                starter_frames = (len(starter_pcm) + spf - 1) // spf
                total_frames = 625  # 50.0 seconds of live autonomous full-duplex conversation

                rec_a: list[np.ndarray] = []
                rec_b: list[np.ndarray] = []
                prev_a_pcm = np.zeros(spf, dtype=np.float32)
                prev_b_pcm = np.zeros(spf, dtype=np.float32)
                t_loop_start = time.monotonic()
                audio_wall_start = time.time()
                last_ttfa_str = ""
                last_lat_a = 0
                last_lat_b = 0

                for f_idx in range(total_frames):
                    ft0 = time.perf_counter()

                    # Kickoff: during first ~5s, play starter line as Agent A's opening speech into Agent B
                    if f_idx < starter_frames:
                        seg = starter_pcm[f_idx * spf : (f_idx + 1) * spf]
                        if len(seg) < spf:
                            seg = np.pad(seg, (0, spf - len(seg)))
                        cur_a_pcm = seg
                        a_text = "ふぅ……ただいま。いやー、今日はマジで疲れたよ……" if f_idx == 0 else ""
                        a_bc_text = ""
                        a_is_bc = False
                        a_speaking = float(np.sqrt(np.mean(cur_a_pcm * cur_a_pcm))) > 0.008
                        a_barge = False
                        # Step Agent B listening to Agent A's starter
                        res_b, _ = await asyncio.to_thread(
                            io_b.step_io_frame, sess_b, torch.from_numpy(cur_a_pcm).view(1, 1, spf), False
                        )
                        cur_b_pcm = res_b.ai_pcm_frame.detach().cpu().float().view(-1).numpy()
                        b_text = res_b.text_piece or ""
                        b_bc_text = res_b.backchannel_text or ""
                        b_is_bc = bool(res_b.is_backchannel_frame)
                        b_speaking = (not res_b.is_muted) and (not b_is_bc) and (float(np.max(np.abs(cur_b_pcm))) > 1e-4)
                        b_barge = bool(res_b.barge_in_triggered)
                    else:
                        # Autonomous full-duplex exchange: A hears prev B, B hears prev A!
                        res_a, _ = await asyncio.to_thread(
                            io_a.step_io_frame, sess_a, torch.from_numpy(prev_b_pcm).view(1, 1, spf), False
                        )
                        res_b, _ = await asyncio.to_thread(
                            io_b.step_io_frame, sess_b, torch.from_numpy(prev_a_pcm).view(1, 1, spf), False
                        )
                        cur_a_pcm = res_a.ai_pcm_frame.detach().cpu().float().view(-1).numpy()
                        cur_b_pcm = res_b.ai_pcm_frame.detach().cpu().float().view(-1).numpy()
                        a_text = res_a.text_piece or ""
                        b_text = res_b.text_piece or ""
                        a_bc_text = res_a.backchannel_text or ""
                        b_bc_text = res_b.backchannel_text or ""
                        a_is_bc = bool(res_a.is_backchannel_frame)
                        b_is_bc = bool(res_b.is_backchannel_frame)
                        a_speaking = (not res_a.is_muted) and (not a_is_bc) and (float(np.max(np.abs(cur_a_pcm))) > 1e-4)
                        b_speaking = (not res_b.is_muted) and (not b_is_bc) and (float(np.max(np.abs(cur_b_pcm))) > 1e-4)
                        a_barge = bool(res_a.barge_in_triggered)
                        b_barge = bool(res_b.barge_in_triggered)

                    prev_a_pcm = cur_a_pcm
                    prev_b_pcm = cur_b_pcm
                    rec_a.append(cur_a_pcm)
                    rec_b.append(cur_b_pcm)

                    if len(sess_b.turn_latency_logs) > last_lat_b:
                        last_lat_b = len(sess_b.turn_latency_logs)
                        tl = sess_b.turn_latency_logs[-1]
                        if "total_ttfa_ms" in tl:
                            last_ttfa_str = f"B:{round(tl['total_ttfa_ms'])}ms"
                    if len(sess_a.turn_latency_logs) > last_lat_a:
                        last_lat_a = len(sess_a.turn_latency_logs)
                        tl = sess_a.turn_latency_logs[-1]
                        if "total_ttfa_ms" in tl:
                            last_ttfa_str = f"A:{round(tl['total_ttfa_ms'])}ms"

                    a_rms = float(np.sqrt(np.mean(cur_a_pcm * cur_a_pcm)))
                    b_rms = float(np.sqrt(np.mean(cur_b_pcm * cur_b_pcm)))
                    dt = (a_rms >= 0.012) and (b_rms >= 0.012)
                    step_ms = (time.perf_counter() - ft0) * 1000.0

                    ev = {
                        "frame": f_idx + 1,
                        "stepMs": step_ms,
                        "aRms": a_rms,
                        "bRms": b_rms,
                        "aPeaks": extract_sub_peaks(cur_a_pcm, 4),
                        "bPeaks": extract_sub_peaks(cur_b_pcm, 4),
                        "aSpeaking": a_speaking,
                        "bSpeaking": b_speaking,
                        "aIsBc": a_is_bc,
                        "bIsBc": b_is_bc,
                        "dt": dt,
                        "barge": a_barge or b_barge,
                        "aText": a_text,
                        "bText": b_text,
                        "aBcText": a_bc_text,
                        "bBcText": b_bc_text,
                        "ttfa": last_ttfa_str,
                    }
                    await cdp.eval_js(f"window.__pushDualFrame({json.dumps(ev, ensure_ascii=False)})", await_promise=False)

                    if a_text:
                        print(f"  [t={f_idx*0.08:5.1f}s] 健太: {a_text}", flush=True)
                    if b_text:
                        print(f"  [t={f_idx*0.08:5.1f}s] アイ: {b_text}", flush=True)
                    if a_bc_text:
                        print(f"  [t={f_idx*0.08:5.1f}s] 健太(相槌): {a_bc_text}", flush=True)
                    if b_bc_text:
                        print(f"  [t={f_idx*0.08:5.1f}s] アイ(相槌): {b_bc_text}", flush=True)

                    # Maintain exact 80ms real-time pacing
                    target_t = t_loop_start + (f_idx + 1) * 0.08
                    rem = target_t - time.monotonic()
                    if rem > 0.002:
                        await asyncio.sleep(rem)

                await asyncio.sleep(0.4)
                await cdp.stop_screencast()
                frames = list(cdp.frames)
                await cdp.close()

        print(f"[3/5] Captured {len(frames)} UI frames, {len(rec_a)} audio frames ({len(rec_a)*0.08:.1f}s)", flush=True)

        a_wav = np.concatenate(rec_a)
        b_wav = np.concatenate(rec_b)
        mix_wav = np.clip(a_wav * 0.92 + b_wav * 0.95, -0.98, 0.98)

        first_ts = frames[0][0]
        lead_sec = max(0.0, audio_wall_start - first_ts)
        mix_aligned = np.concatenate([np.zeros(int(round(lead_sec * 24000)), dtype=np.float32), mix_wav])

        save_wav_24k(OUT_DIR / "agent_a_kenta_24k.wav", a_wav)
        save_wav_24k(OUT_DIR / "agent_b_ai_24k.wav", b_wav)
        mix_path = OUT_DIR / "ai_to_ai_mix_24k.wav"
        save_wav_24k(mix_path, mix_aligned)

        print("[4/5] Writing frames & muxing MP4 via WSL2 ffmpeg...", flush=True)
        frames_dir = OUT_DIR / "_frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)

        concat_lines = []
        for idx, (ts, jpg) in enumerate(frames):
            fpath = frames_dir / f"f_{idx:05d}.jpg"
            fpath.write_bytes(jpg)
            dur = max(0.016, min(0.5, frames[idx + 1][0] - ts)) if idx + 1 < len(frames) else 0.5
            concat_lines.append(f"file '{win_to_wsl_path(fpath)}'")
            concat_lines.append(f"duration {dur:.4f}")
        concat_lines.append(f"file '{win_to_wsl_path(frames_dir / f'f_{len(frames)-1:05d}.jpg')}'")
        concat_path = OUT_DIR / "_concat.txt"
        concat_path.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")

        out_mp4 = OUT_DIR / "duplexkit_ai_to_ai_demo.mp4"
        ffmpeg_cmd = (
            f"ffmpeg -y -loglevel warning "
            f"-f concat -safe 0 -i '{win_to_wsl_path(concat_path)}' "
            f"-i '{win_to_wsl_path(mix_path)}' "
            f"-vf 'scale=1280:820:flags=lanczos,fps=30,format=yuv420p' "
            f"-c:v libx264 -preset medium -crf 20 "
            f"-c:a aac -b:a 192k -ar 48000 "
            f"-movflags +faststart -shortest "
            f"'{win_to_wsl_path(out_mp4)}'"
        )
        subprocess.run(["wsl", "-e", "bash", "-lc", ffmpeg_cmd], check=True)
        shutil.rmtree(frames_dir, ignore_errors=True)
        concat_path.unlink(missing_ok=True)

        print(f"[5/5] DONE! Saved AI-to-AI demo MP4: {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    finally:
        chrome_proc.terminate()
        try:
            chrome_proc.wait(timeout=5)
        except Exception:
            chrome_proc.kill()
        shutil.rmtree(user_data_dir, ignore_errors=True)
        await runner.cleanup()
        sess_a.close()
        sess_b.close()
        brain_b.close()
        brain_a.close()


if __name__ == "__main__":
    asyncio.run(main())
