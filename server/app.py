"""
DuplexKit OpenAI-Compatible API Server (aiohttp).

Single-process server hosting:
  - In-process Single-Model Multi-Seq TextKV Brain (`seq_id=0` foreground, `seq_id=1` overlap, `seq_id=2` thinker)
  - Full-Duplex Runtime (`StreamingKVDuplexEngine`)
  - OpenAI Realtime API compatible WebSocket (`GET /v1/realtime`)
  - OpenAI-compatible REST endpoints (`GET /v1/models`, `POST /v1/chat/completions`)
  - DuplexKit metadata & voice upload helpers (`GET /health`, `GET /v1/duplex/info`, `POST /v1/duplex/voices`)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, Optional
import uuid
import os

from duplex_kit.agent.coordinator import AgentSession

from aiohttp import WSMsgType, web
import numpy as np
import torch

from duplex_kit.config import (
    apply_model_preset,
    apply_runtime_config_updates,
    detect_active_model_preset,
    get_model_presets_info,
    get_runtime_config_items,
    save_config_toml,
)
from duplex_kit import (
    DuplexKitConfig,
    LocalFullDuplexAudioIO,
    SpeechCppZeroShotTTSBackend,
    StreamingKVDuplexEngine,
    create_duplex_engine,
    load_config,
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _pcm16_bytes_to_f32(raw: bytes) -> np.ndarray:
    if not raw:
        return np.zeros(0, dtype=np.float32)
    usable = len(raw) - (len(raw) % 2)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    arr_i16 = np.frombuffer(raw[:usable], dtype="<i2")
    return (arr_i16.astype(np.float32) / 32768.0).copy()


def _f32_tensor_to_pcm16_b64(pcm_tensor: torch.Tensor) -> str:
    arr = pcm_tensor.detach().cpu().float().view(-1).numpy()
    arr_i16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    return base64.b64encode(arr_i16.tobytes()).decode("ascii")


class DuplexAPIServer:
    """OpenAI Realtime + REST API server wrapping a single-model multi-seq TextKV engine."""

    def __init__(self, config: DuplexKitConfig, engine: StreamingKVDuplexEngine):
        self.config = config
        self.engine = engine
        self.upload_dir = Path(tempfile.gettempdir()) / "duplex_kit_voices"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._created_ts = int(time.time())

        # Single active Realtime WebSocket guard (protects single-session KV cache)
        self._ws_lock = asyncio.Lock()
        self._active_ws: Optional[web.WebSocketResponse] = None
        self._active_session_done: Optional[asyncio.Event] = None
        self._model_reload_lock = asyncio.Lock()

    def _agent_allowed(self, request):
        port = int(os.getenv("DUPLEX_UI_PORT", self.config.ui.port))
        return request.remote in ("127.0.0.1", "::1") and request.headers.get("Origin") in {
            f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"http://[::1]:{port}"
        }

    @property
    def active_model_id(self) -> str:
        if self.engine.is_mock:
            return "duplexkit-mock"
        brain = getattr(self.engine, "kv_brain", None)
        if brain is not None and getattr(brain, "model_name", ""):
            return str(brain.model_name)
        p = Path(self.config.llm.resolved_model_path())
        return p.stem or "duplexkit-textkv"

    def _cors_headers(self) -> Dict[str, str]:
        return {
            "Access-Control-Allow-Origin": self.config.server.cors_allow_origin or "*",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type, Authorization, OpenAI-Beta",
        }

    @web.middleware
    async def cors_middleware(self, request: web.Request, handler: Any) -> web.StreamResponse:
        if request.method == "OPTIONS":
            return web.Response(status=204, headers=self._cors_headers())
        resp = await handler(request)
        if not isinstance(resp, web.WebSocketResponse):
            for k, v in self._cors_headers().items():
                resp.headers[k] = v
        return resp

    # ------------------------------------------------------------------
    # REST Endpoints (OpenAI-compatible + DuplexKit helpers)
    # ------------------------------------------------------------------
    async def handle_health(self, request: web.Request) -> web.Response:
        in_mode = getattr(self.engine, "active_input_mode", "text_only")
        srv_mode = (
            "mock"
            if self.engine.is_mock
            else ("single_model_audio_kv" if in_mode != "text_only" else "single_model_text_kv")
        )
        return web.json_response(
            {
                "status": "ok",
                "mode": srv_mode,
                "input_mode": in_mode,
                "model": self.active_model_id,
                "thinker_enabled": bool(self.engine.split_brain_enabled),
            }
        )

    async def handle_models(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": self.active_model_id,
                        "object": "model",
                        "created": self._created_ts,
                        "owned_by": "duplexkit",
                    }
                ],
            }
        )

    async def handle_duplex_info(self, request: web.Request) -> web.Response:
        default_spk = self.config.get_speaker(self.config.tts.default_speaker_id)
        return web.json_response(
            {
                "sample_rate": self.config.sample_rate,
                "samples_per_frame": self.engine.samples_per_frame,
                "frame_duration_ms": round(self.engine.frame_duration_sec * 1000.0, 2),
                "mode": (
                    "mock"
                    if self.engine.is_mock
                    else (
                        "single_model_audio_kv"
                        if getattr(self.engine, "active_input_mode", "text_only") != "text_only"
                        else "single_model_text_kv"
                    )
                ),
                "input_mode": getattr(self.engine, "active_input_mode", "text_only"),
                "model": self.active_model_id,
                "tts_backend": "mock" if self.engine.is_mock else "speech_cpp",
                "asr_backend": "mock" if self.engine.is_mock else "speech_cpp",
                "thinker_enabled": bool(self.engine.split_brain_enabled),
                "thinker_model": (
                    getattr(getattr(self.engine, "thinker", None), "model_name", "")
                    if self.engine.split_brain_enabled
                    else ""
                ),
                "default_speaker_id": default_spk.id,
                "default_persona": default_spk.persona,
                "default_ref_wav_path": self.config.tts.resolved_ref_wav(),
                "server_aec": bool(self.config.server.server_aec),
                "presets": [s.to_dict() for s in self.config.speakers],
            }
        )

    async def handle_get_config(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "config_source": self.config.config_source or "defaults",
                "active_model": self.active_model_id,
                "active_model_preset": detect_active_model_preset(self.config, self.active_model_id),
                "model_presets": get_model_presets_info(self.config),
                "items": get_runtime_config_items(self.config),
            }
        )

    async def handle_apply_model_preset(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)

        preset_id = str((body or {}).get("preset_id") or "").strip()
        save_to_file = bool((body or {}).get("save_to_file", False))
        if not preset_id:
            return web.json_response({"ok": False, "error": "preset_id is required"}, status=400)

        if self._active_ws is not None and not self._active_ws.closed:
            return web.json_response(
                {
                    "ok": False,
                    "error": "Cannot switch model preset during an active call. End the call first.",
                },
                status=409,
            )

        async with self._model_reload_lock:
            try:
                res = apply_model_preset(self.config, preset_id)
                reload_needed = bool(res["model_changed"] or res["prompt_changed"])
                if reload_needed:
                    await asyncio.to_thread(
                        self.engine.reload_llm,
                        bool(res["model_changed"]),
                    )
                else:
                    self.engine.apply_runtime_config()

                saved_path: Optional[str] = None
                if save_to_file:
                    saved_path = str(save_config_toml(self.config))

                return web.json_response(
                    {
                        "ok": True,
                        "preset_id": preset_id,
                        "active_model": self.active_model_id,
                        "active_model_preset": detect_active_model_preset(
                            self.config, self.active_model_id
                        ),
                        "input_mode": getattr(self.engine, "active_input_mode", "text_only"),
                        "model_reloaded": bool(res["model_changed"]),
                        "applied": res["applied"],
                        "saved_path": saved_path,
                        "model_presets": get_model_presets_info(self.config),
                        "items": get_runtime_config_items(self.config),
                    }
                )
            except FileNotFoundError as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=404)
            except Exception as exc:
                return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_update_config(self, request: web.Request) -> web.Response:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"ok": False, "error": "Invalid JSON body"}, status=400)

        updates = body.get("values") if isinstance(body, dict) and "values" in body else body
        if not isinstance(updates, dict):
            return web.json_response({"ok": False, "error": "Expected a key/value object"}, status=400)

        try:
            applied = apply_runtime_config_updates(self.config, updates)
            self.engine.apply_runtime_config()
            saved_path: Optional[str] = None
            if bool(body.get("save_to_file", False)):
                saved_path = str(save_config_toml(self.config))
            return web.json_response(
                {
                    "ok": True,
                    "applied": applied,
                    "saved_path": saved_path,
                    "items": get_runtime_config_items(self.config),
                }
            )
        except Exception as exc:
            return web.json_response({"ok": False, "error": str(exc)}, status=400)

    async def handle_upload_voice(self, request: web.Request) -> web.Response:
        reader = await request.multipart()
        field = await reader.next()
        if field is None:
            return web.json_response({"error": "No file uploaded."}, status=400)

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
                    {"ok": False, "error": f"Failed to encode reference WAV: {exc}"},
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

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except Exception:
            return web.json_response({"error": {"message": "Invalid JSON body"}}, status=400)

        messages = body.get("messages") or []
        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") if body.get("temperature") is not None else self.config.llm.temperature)
        ctk = body.get("chat_template_kwargs") or {}
        enable_thinking = bool(ctk.get("enable_thinking", self.config.thinker.enable_thinking))
        think_max_tokens = int(body.get("think_max_tokens") or self.config.thinker.committed_think_tokens)
        stream = bool(body.get("stream", False))
        completion_id = _new_id("chatcmpl")
        created = int(time.time())
        model_id = self.active_model_id

        if self.engine.is_mock or self.engine.kv_brain is None:
            user_text = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    user_text = str(m.get("content") or "")
                    break
            reply = f"[mock] Received: {user_text[:120]}"
            if stream:
                resp = web.StreamResponse(
                    status=200,
                    headers={
                        "Content-Type": "text/event-stream; charset=utf-8",
                        "Cache-Control": "no-cache",
                        **self._cors_headers(),
                    },
                )
                await resp.prepare(request)
                chunk_obj = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                done_obj = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                await resp.write(f"data: {json.dumps(done_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
                await resp.write(b"data: [DONE]\n\n")
                await resp.write_eof()
                return resp
            return web.json_response(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
                    ],
                }
            )

        brain = self.engine.kv_brain
        if not stream:
            full_text = await asyncio.to_thread(
                lambda: "".join(
                    brain.think_chat_stream(
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        enable_thinking=enable_thinking,
                        think_max_tokens=think_max_tokens,
                    )
                )
            )
            return web.json_response(
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_id,
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": "stop"}
                    ],
                }
            )

        resp = web.StreamResponse(
            status=200,
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                **self._cors_headers(),
            },
        )
        await resp.prepare(request)
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def _producer() -> None:
            try:
                for tok in brain.think_chat_stream(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    think_max_tokens=think_max_tokens,
                ):
                    loop.call_soon_threadsafe(q.put_nowait, tok)
            finally:
                loop.call_soon_threadsafe(q.put_nowait, None)

        prod_task = asyncio.to_thread(_producer)
        asyncio.create_task(prod_task)
        try:
            while True:
                tok = await q.get()
                if tok is None:
                    break
                chunk_obj = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_id,
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                await resp.write(f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            done_obj = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            await resp.write(f"data: {json.dumps(done_obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            await resp.write(b"data: [DONE]\n\n")
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            try:
                await resp.write_eof()
            except Exception:
                pass
        return resp

    # ------------------------------------------------------------------
    # OpenAI Realtime API Compatible WebSocket: GET /v1/realtime
    # ------------------------------------------------------------------
    async def handle_realtime_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0, max_msg_size=8 * 1024 * 1024)
        await ws.prepare(request)

        # Single active session guard to protect single-session KV cache
        async with self._ws_lock:
            prev_ws = self._active_ws
            prev_done = self._active_session_done
            if prev_ws is not None and not prev_ws.closed:
                try:
                    await prev_ws.send_json(
                        {
                            "type": "error",
                            "event_id": _new_id("evt"),
                            "error": {
                                "type": "session_replaced",
                                "message": "A new Realtime client connected; closing previous session.",
                            },
                        }
                    )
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

        default_spk = self.config.get_speaker(self.config.tts.default_speaker_id)
        default_ref_wav = self.config.tts.resolved_ref_wav()
        session_id = _new_id("sess")
        agent = None

        audio_io = LocalFullDuplexAudioIO(
            engine=self.engine,
            enable_aec=bool(self.config.server.server_aec),
        )
        session = await asyncio.to_thread(
            self.engine.start_session,
            persona_prompt=default_spk.persona,
            speaker_id=default_spk.id,
            ref_wav_path=default_ref_wav,
        )

        spf = self.engine.samples_per_frame
        in_pcm_buf = np.zeros(0, dtype=np.float32)
        last_latency_count = len(session.turn_latency_logs)
        active_response_id: Optional[str] = None
        active_item_id: Optional[str] = None
        active_transcript_parts: list[str] = []
        was_ai_speaking = False

        def _session_object() -> Dict[str, Any]:
            eff_eagerness = getattr(session, "turn_eagerness", None) or getattr(
                self.engine, "turn_eagerness", "medium"
            )
            return {
                "id": session_id,
                "object": "realtime.session",
                "model": self.active_model_id,
                "modalities": ["audio", "text"],
                "instructions": session.persona_prompt,
                "voice": session.speaker_profile.speaker_id,
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "turn_detection": {"type": "semantic_vad", "eagerness": eff_eagerness},
                "duplex": {
                    "sample_rate": self.config.sample_rate,
                    "samples_per_frame": spf,
                    "thinker_enabled": bool(self.engine.split_brain_enabled),
                    "server_aec": bool(audio_io.enable_aec),
                    "turn_eagerness": eff_eagerness,
                },
            }

        await ws.send_json(
            {
                "type": "session.created",
                "event_id": _new_id("evt"),
                "session": _session_object(),
            }
        )

        async def _finish_response_if_active() -> None:
            nonlocal active_response_id, active_item_id, active_transcript_parts
            if active_response_id is None:
                return
            full_tr = "".join(active_transcript_parts)
            rid = active_response_id
            iid = active_item_id or _new_id("item")
            active_response_id = None
            active_item_id = None
            active_transcript_parts = []
            await ws.send_json(
                {
                    "type": "response.audio_transcript.done",
                    "event_id": _new_id("evt"),
                    "response_id": rid,
                    "item_id": iid,
                    "output_index": 0,
                    "content_index": 0,
                    "transcript": full_tr,
                }
            )
            await ws.send_json(
                {
                    "type": "response.audio.done",
                    "event_id": _new_id("evt"),
                    "response_id": rid,
                    "item_id": iid,
                    "output_index": 0,
                    "content_index": 0,
                }
            )
            await ws.send_json(
                {
                    "type": "response.done",
                    "event_id": _new_id("evt"),
                    "response": {
                        "id": rid,
                        "object": "realtime.response",
                        "status": "completed",
                    },
                }
            )

        async def _process_80ms_frame(frame_f32: np.ndarray) -> None:
            nonlocal last_latency_count, active_response_id, active_item_id, was_ai_speaking
            t0 = time.perf_counter()
            pcm_tensor = torch.from_numpy(frame_f32).view(1, 1, spf)
            step_res, is_dt = await asyncio.to_thread(
                audio_io.step_io_frame,
                session=session,
                raw_mic_pcm=pcm_tensor,
                block_on_generation=False,
            )
            proc_ms = (time.perf_counter() - t0) * 1000.0
            if agent:
                if step_res.barge_in_triggered:
                    agent.cancel()
                if step_res.recognized_user_text:
                    agent.start(step_res.recognized_user_text, capture=step_res.screen_requested,
                                action=step_res.panel_action)

            new_latency: Optional[Dict[str, float]] = None
            if len(session.turn_latency_logs) > last_latency_count:
                new_latency = session.turn_latency_logs[-1]
                last_latency_count = len(session.turn_latency_logs)

            # 2. User ASR partial / final -> standard Realtime transcription events
            if step_res.user_asr_partial:
                await ws.send_json(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "event_id": _new_id("evt"),
                        "item_id": _new_id("item"),
                        "content_index": 0,
                        "delta": step_res.user_asr_partial,
                    }
                )
            if step_res.recognized_user_text:
                await ws.send_json(
                    {
                        "type": "conversation.item.input_audio_transcription.completed",
                        "event_id": _new_id("evt"),
                        "item_id": _new_id("item"),
                        "content_index": 0,
                        "transcript": step_res.recognized_user_text,
                    }
                )

            # 3. AI Audio & Transcript deltas -> standard Realtime `response.audio.delta`
            # Keep streaming inter-clause pause silence frames while the turn is active (including
            # brief TTS synthesis gaps while `speak_in_flight` is True) so the browser AudioWorklet
            # ring buffer does not underrun and multi-sentence turns are not split into multiple responses.
            kv_st = self.engine._get_kv_state(session) if hasattr(self.engine, "_get_kv_state") else None
            turn_still_generating = session.vocal_buffer.is_speaking_turn or bool(
                getattr(kv_st, "speak_in_flight", False)
            )
            in_active_turn_pause = was_ai_speaking and turn_still_generating
            ai_active = (
                (not step_res.is_muted)
                or bool(step_res.text_piece)
                or step_res.barge_in_triggered
                or in_active_turn_pause
            )
            if ai_active and (not step_res.barge_in_triggered or active_response_id is not None):
                if step_res.tts_timing:
                    step_res.tts_timing.mark("dispatch")
                if active_response_id is None and not step_res.is_backchannel_frame:
                    active_response_id = _new_id("resp")
                    active_item_id = _new_id("item")
                    active_transcript_parts.clear()
                    await ws.send_json(
                        {
                            "type": "response.created",
                            "event_id": _new_id("evt"),
                            "response": {
                                "id": active_response_id,
                                "object": "realtime.response",
                                "status": "in_progress",
                            },
                        }
                    )
                delta_b64 = _f32_tensor_to_pcm16_b64(step_res.ai_pcm_frame)
                await ws.send_json(
                    {
                        "type": "response.audio.delta",
                        "event_id": _new_id("evt"),
                        "response_id": active_response_id or _new_id("bc"),
                        "item_id": active_item_id or _new_id("bc_item"),
                        "output_index": 0,
                        "content_index": 0,
                        "delta": delta_b64,
                        "is_backchannel": bool(step_res.is_backchannel_frame),
                    }
                )
                if step_res.tts_timing:
                    step_res.tts_timing.mark("ws_send", frame=step_res.frame_index, response=active_response_id)
                    step_res.tts_timing.emit("sent")
                if step_res.text_piece:
                    active_transcript_parts.append(step_res.text_piece)
                    await ws.send_json(
                        {
                            "type": "response.audio_transcript.delta",
                            "event_id": _new_id("evt"),
                            "response_id": active_response_id or _new_id("bc"),
                            "item_id": active_item_id or _new_id("bc_item"),
                            "output_index": 0,
                            "content_index": 0,
                            "delta": step_res.text_piece,
                        }
                    )
                was_ai_speaking = not step_res.is_backchannel_frame
            elif was_ai_speaking and not turn_still_generating:
                was_ai_speaking = False
                await _finish_response_if_active()

            # Deliver the faded tail under the interrupted response before clearing playback.
            if step_res.barge_in_triggered:
                await ws.send_json(
                    {
                        "type": "input_audio_buffer.speech_started",
                        "event_id": _new_id("evt"),
                        "audio_start_ms": int(step_res.frame_index * self.engine.frame_duration_sec * 1000),
                        "item_id": _new_id("item"),
                        "barge_in": True,
                    }
                )
                was_ai_speaking = False
                await _finish_response_if_active()

            # 4. DuplexKit extension events (`duplex.*`) for rich UI observability
            if step_res.backchannel_triggered or step_res.backchannel_text:
                await ws.send_json(
                    {
                        "type": "duplex.backchannel",
                        "event_id": _new_id("evt"),
                        "role": "assistant",
                        "text": step_res.backchannel_text or "",
                    }
                )
            if step_res.user_backchannel_text:
                await ws.send_json(
                    {
                        "type": "duplex.backchannel",
                        "event_id": _new_id("evt"),
                        "role": "user",
                        "text": step_res.user_backchannel_text,
                    }
                )
            if step_res.thought_board is not None:
                await ws.send_json(
                    {
                        "type": "duplex.thought_board",
                        "event_id": _new_id("evt"),
                        "board": step_res.thought_board,
                    }
                )

            has_signal = bool(
                step_res.barge_in_triggered
                or step_res.backchannel_triggered
                or new_latency is not None
                or is_dt
            )
            if has_signal or (step_res.frame_index % 5 == 0):
                style_info = None
                if step_res.ai_style_directive is not None:
                    style_info = {
                        "style": step_res.ai_style_directive.style,
                        "speaking_rate": step_res.ai_style_directive.speaking_rate,
                    }
                await ws.send_json(
                    {
                        "type": "duplex.telemetry",
                        "event_id": _new_id("evt"),
                        "frame_index": step_res.frame_index,
                        "is_muted": step_res.is_muted,
                        "is_backchannel_frame": step_res.is_backchannel_frame,
                        "barge_in_triggered": step_res.barge_in_triggered,
                        "backchannel_triggered": step_res.backchannel_triggered,
                        "double_talk": bool(is_dt),
                        "ai_style_directive": style_info,
                        "turn_latency": new_latency,
                        "server_step_ms": round(proc_ms, 2),
                    }
                )

        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    evt = json.loads(msg.data)
                except json.JSONDecodeError:
                    await ws.send_json(
                        {
                            "type": "error",
                            "event_id": _new_id("evt"),
                            "error": {"type": "invalid_request_error", "message": "Invalid JSON message"},
                        }
                    )
                    continue

                evt_type = str(evt.get("type") or "")

                if evt_type.startswith("agent."):
                    if not self._agent_allowed(request):
                        await ws.send_json({"type": "agent.error", "message": "Agent requires the local UI origin"})
                        continue
                    if evt_type == "agent.configure" and not agent:
                        agent = AgentSession(self.engine, session, ws.send_json)
                    if agent:
                        await agent.handle(evt)
                elif evt_type == "input_audio_buffer.append":
                    audio_b64 = evt.get("audio") or ""
                    if not audio_b64:
                        continue
                    try:
                        chunk_f32 = _pcm16_bytes_to_f32(base64.b64decode(audio_b64))
                    except Exception:
                        continue
                    if chunk_f32.size == 0:
                        continue
                    in_pcm_buf = np.concatenate([in_pcm_buf, chunk_f32]) if in_pcm_buf.size > 0 else chunk_f32
                    while in_pcm_buf.size >= spf:
                        frame = in_pcm_buf[:spf]
                        in_pcm_buf = in_pcm_buf[spf:]
                        await _process_80ms_frame(frame)

                elif evt_type == "session.update":
                    sess_cfg = evt.get("session") or {}
                    new_persona = str(sess_cfg.get("instructions") or "").strip() or session.persona_prompt
                    new_spk = str(sess_cfg.get("voice") or "").strip() or session.speaker_profile.speaker_id
                    duplex_ext = sess_cfg.get("duplex") or {}
                    if "ref_wav_path" in duplex_ext:
                        raw_ref = str(duplex_ext.get("ref_wav_path") or "").strip()
                        new_ref = raw_ref if raw_ref else None
                    else:
                        new_ref = default_ref_wav
                    if "server_aec" in duplex_ext:
                        audio_io.enable_aec = bool(duplex_ext["server_aec"])

                    # OpenAI Realtime compatible turn_detection.eagerness ("low" | "medium" | "high" | "auto")
                    td_cfg = sess_cfg.get("turn_detection")
                    if not isinstance(td_cfg, dict):
                        td_cfg = ((sess_cfg.get("audio") or {}).get("input") or {}).get("turn_detection")
                    req_eagerness = None
                    if isinstance(td_cfg, dict) and td_cfg.get("eagerness"):
                        req_eagerness = str(td_cfg["eagerness"])
                    elif "turn_eagerness" in duplex_ext:
                        req_eagerness = str(duplex_ext["turn_eagerness"])
                    new_eagerness = (
                        self.engine._normalize_eagerness(req_eagerness)
                        if req_eagerness
                        else getattr(session, "turn_eagerness", None)
                    )

                    if (
                        new_ref
                        and new_ref != default_ref_wav
                        and isinstance(self.engine.tts_backend, SpeechCppZeroShotTTSBackend)
                    ):
                        try:
                            await asyncio.to_thread(self.engine.tts_backend.register_reference_wav, new_ref)
                        except Exception as exc:
                            await ws.send_json(
                                {
                                    "type": "error",
                                    "event_id": _new_id("evt"),
                                    "error": {"type": "voice_error", "message": f"Reference WAV switch failed: {exc}"},
                                }
                            )

                    await _finish_response_if_active()
                    in_pcm_buf = np.zeros(0, dtype=np.float32)
                    audio_io.aec.reset()
                    if agent:
                        agent.close()
                        agent = None
                    session.close()
                    session = await asyncio.to_thread(
                        self.engine.start_session,
                        persona_prompt=new_persona,
                        speaker_id=new_spk,
                        ref_wav_path=new_ref,
                    )
                    if new_eagerness:
                        session.turn_eagerness = new_eagerness
                    last_latency_count = len(session.turn_latency_logs)
                    was_ai_speaking = False
                    await ws.send_json(
                        {
                            "type": "session.updated",
                            "event_id": _new_id("evt"),
                            "session": _session_object(),
                        }
                    )

                elif evt_type == "input_audio_buffer.clear":
                    in_pcm_buf = np.zeros(0, dtype=np.float32)
                    session.vad.reset_buffer()
                    await ws.send_json({"type": "input_audio_buffer.cleared", "event_id": _new_id("evt")})

                elif evt_type == "response.cancel":
                    if agent:
                        agent.cancel()
                    with session.state_lock:
                        session.generation_epoch += 1
                    session.vocal_buffer.interrupt_barge_in()
                    was_ai_speaking = False
                    await _finish_response_if_active()

                elif evt_type == "duplex.ping":
                    await ws.send_json({"type": "duplex.pong", "event_id": _new_id("evt"), "ts": evt.get("ts")})

        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"[Realtime WS] session exception: {exc}", flush=True)
        finally:
            if agent:
                agent.close()
            session.close()
            my_done.set()
            if self._active_ws is ws:
                self._active_ws = None
                self._active_session_done = None

        return ws

    def create_app(self) -> web.Application:
        app = web.Application(
            middlewares=[self.cors_middleware],
            client_max_size=50 * 1024 * 1024,
        )
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_post("/v1/chat/completions", self.handle_chat_completions)
        app.router.add_get("/v1/realtime", self.handle_realtime_ws)
        app.router.add_get("/v1/duplex/info", self.handle_duplex_info)
        app.router.add_get("/v1/duplex/config", self.handle_get_config)
        app.router.add_post("/v1/duplex/config", self.handle_update_config)
        app.router.add_post("/v1/duplex/model-preset", self.handle_apply_model_preset)
        app.router.add_post("/v1/duplex/voices", self.handle_upload_voice)
        return app


def create_app(config: Optional[DuplexKitConfig] = None) -> web.Application:
    cfg = config or load_config()
    engine = create_duplex_engine(cfg)
    srv = DuplexAPIServer(config=cfg, engine=engine)
    app = srv.create_app()

    async def _on_cleanup(_app: web.Application) -> None:
        engine.close()

    app.on_cleanup.append(_on_cleanup)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexKit OpenAI-Compatible Realtime & REST API Server")
    parser.add_argument("--config", type=str, default=None, help="Path to config.toml")
    parser.add_argument("--host", type=str, default=None, help="Bind host (overrides config.toml)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (overrides config.toml)")
    parser.add_argument("--model", type=str, default=None, help="GGUF model path (overrides config.toml)")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Recommended model preset ID (e.g. gemma4_12b_q4, gemma4_e4b_q4)",
    )
    parser.add_argument("--ref-wav", type=str, default=None, help="Reference WAV path (overrides config.toml)")
    parser.add_argument("--mock", action="store_true", help="Run in lightweight mock mode (no GPU/LLM/TTS required)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.mock:
        cfg.mock = True
    if args.preset:
        apply_model_preset(cfg, args.preset)
    if args.host:
        cfg.server.host = args.host
    if args.port:
        cfg.server.port = args.port
    if args.model:
        cfg.llm.model_path = args.model
    if args.ref_wav:
        cfg.tts.ref_wav = args.ref_wav

    print(
        f"[DuplexKit API] Starting Single-Model Multi-Seq TextKV Server "
        f"(mock={cfg.mock}, config={cfg.config_source or 'defaults'})...",
        flush=True,
    )
    app = create_app(cfg)
    print(
        f"[DuplexKit API] Ready on http://{cfg.server.host}:{cfg.server.port} "
        f"(Realtime WS: ws://127.0.0.1:{cfg.server.port}/v1/realtime)",
        flush=True,
    )
    web.run_app(app, host=cfg.server.host, port=cfg.server.port, print=None)


if __name__ == "__main__":
    main()
