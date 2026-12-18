import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path
import sys
from typing import Any, Optional

_WSL_PY_OVERRIDES = Path("/home/ayame/universal_moshi_workspace/py_overrides")
try:
    _tf_major = int(importlib.metadata.version("transformers").split(".", 1)[0])
except Exception:
    _tf_major = 0
if _tf_major < 5 and _WSL_PY_OVERRIDES.exists():
    sys.path.insert(0, str(_WSL_PY_OVERRIDES))

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.realtime_demo import get_weather_tool
from duplex_kit import (
    LocalFullDuplexAudioIO,
    RealtimeFullDuplexEngine,
    DuplexKitConfig,
)


class WebSocketFullDuplexServer:
    """
    クライアントと 80ms (1,920サンプル @ 24kHz, Float32 リトルエンディアン PCM) の
    双方向バイナリストリームを送受信し、`AdaptiveEchoCanceller` + `RealtimeFullDuplexEngine`
    で完全学習フリー・ゼロショット音声クローンの全二重対話を提供する WebSocket サーバー.
    """

    def __init__(
        self,
        engine: RealtimeFullDuplexEngine,
        default_persona: str,
        default_speaker_id: str = "spk_bright_assistant",
        default_ref_wav_path: Optional[str] = None,
        enable_aec: bool = True,
    ):
        self.engine = engine
        self.default_persona = default_persona
        self.default_speaker_id = default_speaker_id
        self.default_ref_wav_path = default_ref_wav_path
        self.enable_aec = enable_aec

    async def handle_client(self, websocket: Any) -> None:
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

        await websocket.send(
            json.dumps(
                {
                    "event": "session_started",
                    "sample_rate": self.engine.config.sample_rate,
                    "samples_per_frame": self.engine.samples_per_frame,
                    "speaker_id": session.speaker_profile.speaker_id,
                },
                ensure_ascii=False,
            )
        )

        try:
            async for message in websocket:
                if isinstance(message, str):
                    ctrl = json.loads(message)
                    if ctrl.get("command") == "reset":
                        new_persona = ctrl.get("persona_prompt", self.default_persona)
                        new_spk = ctrl.get("speaker_id", self.default_speaker_id)
                        new_ref = ctrl.get("ref_wav_path", self.default_ref_wav_path)
                        audio_io.aec.reset()
                        session.close()
                        session = await asyncio.to_thread(
                            self.engine.start_session,
                            persona_prompt=new_persona,
                            speaker_id=new_spk,
                            ref_wav_path=new_ref,
                        )
                        await websocket.send(
                            json.dumps(
                                {
                                    "event": "session_reset",
                                    "speaker_id": session.speaker_profile.speaker_id,
                                },
                                ensure_ascii=False,
                            )
                        )
                    continue

                if isinstance(message, (bytes, bytearray)):
                    pcm_1d = torch.frombuffer(bytearray(message), dtype=torch.float32).clone()
                    if pcm_1d.numel() != self.engine.samples_per_frame:
                        if pcm_1d.numel() < self.engine.samples_per_frame:
                            pcm_1d = torch.nn.functional.pad(
                                pcm_1d, (0, self.engine.samples_per_frame - pcm_1d.numel())
                            )
                        else:
                            pcm_1d = pcm_1d[: self.engine.samples_per_frame]

                    step_res, is_dt = await asyncio.to_thread(
                        audio_io.step_io_frame,
                        session=session,
                        raw_mic_pcm=pcm_1d.view(1, 1, self.engine.samples_per_frame),
                        block_on_generation=False,
                    )
                    out_bytes = (
                        step_res.ai_pcm_frame.detach().cpu().float().view(-1).numpy().tobytes()
                    )
                    await websocket.send(out_bytes)

                    if (
                        step_res.text_piece
                        or step_res.barge_in_triggered
                        or step_res.backchannel_triggered
                        or step_res.backchannel_text
                        or step_res.user_backchannel_text
                        or step_res.recognized_user_text
                        or step_res.dispatched_tool_call
                    ):
                        await websocket.send(
                            json.dumps(
                                {
                                    "event": "frame_metadata",
                                    "frame_index": step_res.frame_index,
                                    "text_piece": step_res.text_piece,
                                    "is_muted": step_res.is_muted,
                                    "is_backchannel_frame": step_res.is_backchannel_frame,
                                    "barge_in_triggered": step_res.barge_in_triggered,
                                    "backchannel_triggered": step_res.backchannel_triggered,
                                    "backchannel_text": step_res.backchannel_text,
                                    "user_backchannel_text": step_res.user_backchannel_text,
                                    "double_talk": is_dt,
                                    "recognized_user_text": step_res.recognized_user_text,
                                    "user_paralinguistics": (
                                        step_res.user_paralinguistics.to_prompt_tag()
                                        if step_res.user_paralinguistics
                                        else None
                                    ),
                                    "dispatched_tool_call": step_res.dispatched_tool_call,
                                },
                                ensure_ascii=False,
                            )
                        )
        except Exception:
            pass
        finally:
            session.close()

    async def serve(self, host: str, port: int) -> None:
        try:
            import websockets
        except ImportError as exc:
            raise RuntimeError("websockets パッケージが必要です (`pip install websockets`).") from exc

        async with websockets.serve(self.handle_client, host, port):
            print(f"WebSocketFullDuplexServer listening on ws://{host}:{port}", flush=True)
            await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexKit Modular Full-Duplex WebSocket Server")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--llm-backend", choices=["hf", "openai_compat", "llama_cpp", "mock"], default="llama_cpp")
    parser.add_argument("--llm-model", type=str, default="google/gemma-4-E4B-it")
    parser.add_argument("--speaker-id", type=str, default="spk_bright_assistant")
    parser.add_argument("--ref-wav", type=str, default=None)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    config = DuplexKitConfig(
        llm_backend="mock" if args.mock else args.llm_backend,
        llm_model_name_or_path=args.llm_model,
        tts_backend="formant_mock" if args.mock else "wsl_irodori",
        default_speaker_id=args.speaker_id,
    )
    engine = RealtimeFullDuplexEngine(config=config)
    engine.tool_executor.register_tool(
        name="get_weather",
        description="指定都市の天気予報を取得する",
        parameters={"type": "object", "properties": {"location": {"type": "string"}}},
        handler=get_weather_tool,
    )

    server = WebSocketFullDuplexServer(
        engine=engine,
        default_persona="あなたは明るく親しみやすいAIアシスタント『アイ』です。",
        default_speaker_id=args.speaker_id,
        default_ref_wav_path=args.ref_wav,
    )
    try:
        asyncio.run(server.serve(args.host, args.port))
    except KeyboardInterrupt:
        pass
    finally:
        engine.tool_executor.shutdown(wait=False)


if __name__ == "__main__":
    main()
