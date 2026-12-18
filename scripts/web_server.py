import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Optional
import uuid

_WSL_PY_OVERRIDES = Path("/home/ayame/universal_moshi_workspace/py_overrides")
try:
    _tf_major = int(importlib.metadata.version("transformers").split(".", 1)[0])
except Exception:
    _tf_major = 0
if _tf_major < 5 and _WSL_PY_OVERRIDES.exists():
    sys.path.insert(0, str(_WSL_PY_OVERRIDES))

from aiohttp import WSMsgType, web
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT_DIR / "web"
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit import (
    LocalFullDuplexAudioIO,
    NativeAudioDuplexEngine,
    StreamingKVDuplexEngine,
    DuplexKitConfig,
)
from duplex_kit.tts.zero_shot_tts import SpeechCppZeroShotTTSBackend


def get_weather_tool(location: str = "東京") -> Dict[str, Any]:
    """軽量サンプル外部ツール（天気取得）."""
    return {
        "location": str(location or "東京"),
        "weather": "晴れ",
        "temperature_c": 22,
        "humidity_pct": 48,
    }

SPEAKER_PRESETS = [
    {
        "id": "spk_bright_assistant",
        "label": "明るいアシスタント (アイ)",
        "persona": "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。自然なテンポで相槌を打ち、わかりやすく丁寧に応答します。",
    },
    {
        "id": "spk_polite_butler",
        "label": "丁寧な執事",
        "persona": "あなたは礼儀正しく落ち着いた執事AIです。常に丁寧な敬語で、的確かつ分かりやすく応答します。",
    },
    {
        "id": "spk_energetic_tutor",
        "label": "元気なチューター",
        "persona": "あなたは元気で励まし上手な学習チューターAIです。相手のペースに合わせて明るく分かりやすく説明します。",
    },
    {
        "id": "spk_calm_operator",
        "label": "落ち着いたオペレーター",
        "persona": "あなたは穏やかで落ち着いた案内オペレーターAIです。安心感のあるトーンで分かりやすく丁寧に答えます。",
    },
]


class FullDuplexWebServer:
    """
    DuplexKit 動作用の統合 HTTP + WebSocket サーバー (aiohttp).
    - GET /                   : Web UI (web/index.html)
    - GET /static/{filename}  : 静的アセット (CSS / JS / AudioWorklet)
    - GET /api/info           : サーバー設定・プリセット話者一覧
    - POST /api/upload_ref_wav: ゼロショット音声クローン用 参照WAVアップロード
    - GET /ws                 : 80ms Float32 PCM (24kHz / 1,920 samples) 双方向バイナリ + JSON 制御ストリーム
    """

    def __init__(
        self,
        engine: NativeAudioDuplexEngine,
        default_persona: str,
        default_speaker_id: str = "spk_bright_assistant",
        default_ref_wav_path: Optional[str] = None,
        enable_aec: bool = False,
    ):
        self.engine = engine
        self.default_persona = default_persona
        self.default_speaker_id = default_speaker_id
        self.default_ref_wav_path = default_ref_wav_path
        self.enable_aec = enable_aec
        self.upload_dir = Path(tempfile.gettempdir()) / "duplex_kit_web_refs"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        # Single active WebSocket guard to protect single-session LLM KV state from multi-tab corruption
        self._ws_lock = asyncio.Lock()
        self._active_ws: Optional[web.WebSocketResponse] = None
        self._active_session_done: Optional[asyncio.Event] = None

    async def handle_index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(WEB_DIR / "index.html")

    async def handle_info(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "sample_rate": self.engine.config.sample_rate,
                "samples_per_frame": self.engine.samples_per_frame,
                "frame_duration_ms": round(self.engine.frame_duration_sec * 1000.0, 2),
                "llm_backend": self.engine.config.llm_backend,
                "llm_model": self.engine.config.llm_model_name_or_path,
                "tts_backend": self.engine.config.tts_backend,
                "default_speaker_id": self.default_speaker_id,
                "default_persona": self.default_persona,
                "default_ref_wav_path": self.default_ref_wav_path,
                "enable_aec": self.enable_aec,
                "presets": SPEAKER_PRESETS,
            }
        )

    async def handle_upload_ref_wav(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        field = await reader.next()
        if field is None:
            return web.json_response({"error": "ファイルが見つかりません。"}, status=400)

        orig_name = Path(field.filename or "ref.wav").name
        safe_stem = "".join(c for c in Path(orig_name).stem if c.isalnum() or c in ("_", "-"))[:40] or "ref"
        dest = self.upload_dir / f"{safe_stem}_{uuid.uuid4().hex[:8]}.wav"

        size = 0
        with dest.open("wb") as f:
            while True:
                chunk = await field.read_chunk()
                if not chunk:
                    break
                size += len(chunk)
                f.write(chunk)

        voice_name = None
        if isinstance(self.engine.tts_backend, SpeechCppZeroShotTTSBackend):
            try:
                voice_name = await asyncio.to_thread(
                    self.engine.tts_backend.register_reference_wav,
                    str(dest),
                )
            except Exception as exc:
                return web.json_response(
                    {"ok": False, "error": f"参照WAVの音声エンコードに失敗しました: {exc}"},
                    status=500,
                )

        return web.json_response(
            {
                "ok": True,
                "filename": orig_name,
                "path": str(dest),
                "voice_name": voice_name,
                "size_bytes": size,
            }
        )

    async def handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=4 * 1024 * 1024)
        await ws.prepare(request)

        # Enforce single active session: gracefully close any previous tab before claiming KV state
        async with self._ws_lock:
            prev_ws = self._active_ws
            prev_done = self._active_session_done
            if prev_ws is not None and not prev_ws.closed:
                try:
                    await prev_ws.send_json(
                        {"event": "error", "message": "新しいタブから接続されたため、このセッションを終了します。"}
                    )
                except Exception:
                    pass
                try:
                    await prev_ws.close(code=1000, message=b"Replaced by new session")
                except Exception:
                    pass
                if prev_done is not None:
                    try:
                        await asyncio.wait_for(prev_done.wait(), timeout=3.0)
                    except asyncio.TimeoutError:
                        pass
            my_done = asyncio.Event()
            self._active_ws = ws
            self._active_session_done = my_done

        audio_io = LocalFullDuplexAudioIO(
            engine=self.engine,
            enable_aec=self.enable_aec,
        )
        session = await asyncio.to_thread(
            self.engine.start_session,
            persona_prompt=self.default_persona,
            speaker_id=self.default_speaker_id,
            ref_wav_path=self.default_ref_wav_path,
        )
        last_latency_count = len(session.turn_latency_logs)

        await ws.send_json(
            {
                "event": "session_started",
                "sample_rate": self.engine.config.sample_rate,
                "samples_per_frame": self.engine.samples_per_frame,
                "speaker_id": session.speaker_profile.speaker_id,
                "persona_prompt": session.persona_prompt,
                "llm_backend": self.engine.config.llm_backend,
                "tts_backend": self.engine.config.tts_backend,
                "enable_aec": audio_io.enable_aec,
            }
        )

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        ctrl = json.loads(msg.data)
                    except json.JSONDecodeError:
                        await ws.send_json({"event": "error", "message": "Invalid JSON control message"})
                        continue

                    cmd = ctrl.get("command")
                    if cmd == "reset":
                        new_persona = ctrl.get("persona_prompt") or self.default_persona
                        new_spk = ctrl.get("speaker_id") or self.default_speaker_id
                        if "ref_wav_path" in ctrl:
                            # Empty string explicitly clears reference WAV to use preset voice_caption
                            raw_ref = str(ctrl.get("ref_wav_path") or "").strip()
                            new_ref = raw_ref if raw_ref else None
                        else:
                            new_ref = self.default_ref_wav_path
                        if "enable_aec" in ctrl:
                            audio_io.enable_aec = bool(ctrl["enable_aec"])
                        if (
                            new_ref
                            and new_ref != self.default_ref_wav_path
                            and isinstance(self.engine.tts_backend, SpeechCppZeroShotTTSBackend)
                        ):
                            try:
                                await asyncio.to_thread(
                                    self.engine.tts_backend.register_reference_wav,
                                    new_ref,
                                )
                            except Exception as exc:
                                await ws.send_json({"event": "error", "message": f"参照WAV切替失敗: {exc}"})
                        audio_io.aec.reset()
                        session.close()
                        session = await asyncio.to_thread(
                            self.engine.start_session,
                            persona_prompt=new_persona,
                            speaker_id=new_spk,
                            ref_wav_path=new_ref,
                        )
                        last_latency_count = len(session.turn_latency_logs)
                        await ws.send_json(
                            {
                                "event": "session_reset",
                                "speaker_id": session.speaker_profile.speaker_id,
                                "persona_prompt": session.persona_prompt,
                                "enable_aec": audio_io.enable_aec,
                            }
                        )
                    elif cmd == "set_aec":
                        audio_io.enable_aec = bool(ctrl.get("enable_aec", True))
                        audio_io.aec.reset()
                        await ws.send_json(
                            {
                                "event": "aec_updated",
                                "enable_aec": audio_io.enable_aec,
                            }
                        )
                    elif cmd == "ping":
                        await ws.send_json({"event": "pong", "ts": ctrl.get("ts")})
                    continue

                if msg.type == WSMsgType.BINARY:
                    t0 = time.perf_counter()
                    raw = msg.data
                    pcm_1d = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
                    spf = self.engine.samples_per_frame
                    if pcm_1d.numel() != spf:
                        if pcm_1d.numel() < spf:
                            pcm_1d = torch.nn.functional.pad(pcm_1d, (0, spf - pcm_1d.numel()))
                        else:
                            pcm_1d = pcm_1d[:spf]

                    step_res, is_dt = await asyncio.to_thread(
                        audio_io.step_io_frame,
                        session=session,
                        raw_mic_pcm=pcm_1d.view(1, 1, spf),
                        block_on_generation=False,
                    )
                    proc_ms = (time.perf_counter() - t0) * 1000.0

                    out_bytes = (
                        step_res.ai_pcm_frame.detach().cpu().float().view(-1).numpy().tobytes()
                    )

                    new_latency: Optional[Dict[str, float]] = None
                    if len(session.turn_latency_logs) > last_latency_count:
                        new_latency = session.turn_latency_logs[-1]
                        last_latency_count = len(session.turn_latency_logs)

                    has_event = bool(
                        step_res.text_piece
                        or step_res.barge_in_triggered
                        or step_res.backchannel_triggered
                        or step_res.backchannel_text
                        or step_res.user_backchannel_text
                        or step_res.recognized_user_text
                        or step_res.dispatched_tool_call
                        or new_latency is not None
                        or is_dt
                    )
                    meta_payload: Optional[Dict[str, Any]] = None
                    if has_event or (step_res.frame_index % 5 == 0):
                        style_info = None
                        if step_res.ai_style_directive is not None:
                            style_info = {
                                "style": step_res.ai_style_directive.style,
                                "speaking_rate": step_res.ai_style_directive.speaking_rate,
                            }
                        meta_payload = {
                            "event": "frame_metadata",
                            "frame_index": step_res.frame_index,
                            "text_piece": step_res.text_piece,
                            "is_muted": step_res.is_muted,
                            "is_backchannel_frame": step_res.is_backchannel_frame,
                            "barge_in_triggered": step_res.barge_in_triggered,
                            "backchannel_triggered": step_res.backchannel_triggered,
                            "backchannel_text": step_res.backchannel_text,
                            "user_backchannel_text": step_res.user_backchannel_text,
                            "double_talk": bool(is_dt),
                            "recognized_user_text": step_res.recognized_user_text,
                            "user_paralinguistics": (
                                step_res.user_paralinguistics.to_prompt_tag()
                                if step_res.user_paralinguistics
                                else None
                            ),
                            "ai_style_directive": style_info,
                            "dispatched_tool_call": step_res.dispatched_tool_call,
                            "turn_latency": new_latency,
                            "server_step_ms": round(proc_ms, 2),
                        }

                    # Barge-in 時は先に clear_playback 通知を送ってから 5ms フェードアウトフレームを送出する
                    if step_res.barge_in_triggered and meta_payload is not None:
                        await ws.send_json(meta_payload)
                        await ws.send_bytes(out_bytes)
                    else:
                        await ws.send_bytes(out_bytes)
                        if meta_payload is not None:
                            await ws.send_json(meta_payload)
                elif msg.type == WSMsgType.ERROR:
                    print(f"[WS] connection error: {ws.exception()}", flush=True)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"[WS] session exception: {exc}", flush=True)
        finally:
            session.close()
            my_done.set()
            if self._active_ws is ws:
                self._active_ws = None
                self._active_session_done = None

        return ws

    def create_app(self) -> web.Application:
        app = web.Application(client_max_size=50 * 1024 * 1024)
        app.router.add_get("/", self.handle_index)
        app.router.add_get("/api/info", self.handle_info)
        app.router.add_post("/api/upload_ref_wav", self.handle_upload_ref_wav)
        app.router.add_get("/ws", self.handle_ws)
        app.router.add_static("/static", WEB_DIR, show_index=False)
        return app


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexKit Local Web UI & Full-Duplex Server")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--llm-backend", choices=["hf", "openai_compat", "llama_cpp", "mock"], default="llama_cpp")
    parser.add_argument("--tts-backend", choices=["speech_cpp", "wsl_irodori", "http", "formant_mock", "local_miotts"], default="speech_cpp")
    parser.add_argument("--llm-model", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--speaker-id", type=str, default="spk_bright_assistant")
    default_ref_candidate = ROOT_DIR / "voice" / "sample_voice.wav"
    parser.add_argument(
        "--ref-wav",
        type=str,
        default=str(default_ref_candidate) if default_ref_candidate.is_file() else None,
    )
    parser.add_argument("--server-aec", action="store_true", help="サーバー側NLMS AECを初期有効化 (ブラウザAEC無効クライアント向け)")
    parser.add_argument("--no-aec", action="store_true", help="(互換用) サーバー側NLMS AECを無効化")
    parser.add_argument("--streaming-kv", action="store_true", help="Route-B: ストリーミングKV追記型(llama.dll+mtmd.dll)全二重エンジンを使用")
    parser.add_argument("--mock", action="store_true", help="軽量モックLLM+フォルマントTTSで動作確認")
    args = parser.parse_args()

    config = DuplexKitConfig(
        llm_backend="mock" if args.mock else args.llm_backend,
        llm_model_name_or_path=args.llm_model,
        tts_backend="formant_mock" if args.mock else args.tts_backend,
        default_speaker_id=args.speaker_id,
    )
    if args.streaming_kv and not args.mock:
        print(
            f"[DuplexKit Web] Initializing Route-B Streaming KV Duplex Engine (tts={config.tts_backend})...",
            flush=True,
        )
        engine = StreamingKVDuplexEngine(config=config)
    else:
        print(
            f"[DuplexKit Web] Initializing Route-A Native Audio Duplex Engine (llm={config.llm_backend}, tts={config.tts_backend})...",
            flush=True,
        )
        engine = NativeAudioDuplexEngine(config=config)
    engine.tool_executor.register_tool(
        name="get_weather",
        description="指定都市の天気予報を取得する",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}},
        handler=get_weather_tool,
    )

    server = FullDuplexWebServer(
        engine=engine,
        default_persona=SPEAKER_PRESETS[0]["persona"],
        default_speaker_id=args.speaker_id,
        default_ref_wav_path=args.ref_wav,
        enable_aec=bool(args.server_aec and not args.no_aec),
    )
    app = server.create_app()

    print(f"[DuplexKit Web] Ready! Open http://127.0.0.1:{args.port} in your browser.", flush=True)
    try:
        web.run_app(app, host=args.host, port=args.port, print=None)
    except KeyboardInterrupt:
        pass
    finally:
        engine.tool_executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
