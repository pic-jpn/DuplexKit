"""Full-Duplex-Bench-JA adapter for DuplexKit (/v1/realtime WebSocket).

Streams 24 kHz PCM16 audio in 80 ms frames (1,920 samples) to a running
DuplexKit API server and records the returned audio frames on fdbja's
``ResponseTimeline`` (compatible with ``playout`` / ``legacy`` rules,
``fdbja infer``, ``fdbja check-responses``, ``fdbja score-offline``, etc.).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Optional

import numpy as np

from fdbja.adapters._timeline import (
    DEFAULT_TIMELINE,
    RECEIVE_END,
    SESSION,
    ResponseTimeline,
    resolve_rule,
    text_id,
)
from fdbja.adapters.base import DialogueResponse, ModelAdapter

WIRE_SR = 24000
CHUNK_MS = 80
CHUNK_SAMPLES = int(WIRE_SR * CHUNK_MS / 1000)  # 1,920 samples (DuplexKit native frame)
AUDIO_DELTAS = ("response.output_audio.delta", "response.audio.delta")
SPEECH_STARTED = "input_audio_buffer.speech_started"
_NOTE_KEYS = ("item_id", "response_id", "content_index", "audio_start_ms", "audio_end_ms")

DEFAULT_INSTRUCTIONS = (
    "あなたは日本語の自然な対話相手です。相手の話に合わせて適切に相槌を打ち、"
    "話し終えたら自然なテンポで短くわかりやすく応答してください。"
    "必ず日本語のみで応答してください。"
)


def _to_wire_i16(audio: np.ndarray, sr: int) -> np.ndarray:
    a = np.asarray(audio)
    if a.ndim == 2:
        a = a[0]
    if a.dtype != np.float32:
        a = a.astype(np.float32)
    if sr != WIRE_SR:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(sr), WIRE_SR)
        a = resample_poly(a, WIRE_SR // g, int(sr) // g).astype(np.float32)
    return np.clip(a * 32768.0, -32768, 32767).astype(np.int16)


class DuplexKitRealtimeAdapter(ModelAdapter):
    """fdbja ModelAdapter talking to DuplexKit's ``/v1/realtime`` WebSocket."""

    name = "duplexkit"

    def __init__(
        self,
        url: str = "ws://127.0.0.1:8000/v1/realtime",
        voice: str = "spk_bright_assistant",
        instructions: str = DEFAULT_INSTRUCTIONS,
        ref_wav_path: Optional[str] = None,
        server_aec: bool = False,
        eagerness: Optional[str] = None,
        silence_after_s: float = 5.0,
        timeline: str = DEFAULT_TIMELINE,
        max_retries: int = 3,
        retry_wait_s: float = 3.0,
        **_,
    ):
        self.url = url
        self.voice = voice
        self.instructions = instructions
        self.ref_wav_path = ref_wav_path
        self.server_aec = bool(server_aec)
        self.eagerness = str(eagerness).strip().lower() if eagerness else None
        self.silence_after_s = float(silence_after_s)
        self.timeline = timeline
        self.rule = resolve_rule(timeline, legacy_rule="arrival")
        self.max_retries = int(max_retries)
        self.retry_wait_s = float(retry_wait_s)

    def infer(self, input_audio: np.ndarray, sample_rate: int) -> DialogueResponse:
        input_pcm = _to_wire_i16(input_audio, sample_rate)
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                output_pcm, tl, events = asyncio.run(self._stream(input_pcm))
                return DialogueResponse(
                    input_audio=input_pcm.astype(np.float32) / 32768.0,
                    response_audio=output_pcm.astype(np.float32) / 32768.0,
                    sample_rate=WIRE_SR,
                    events=events,
                    received_audio=tl.received_audio().astype(np.float32) / 32768.0,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt >= self.max_retries:
                    raise
                wait = self.retry_wait_s * (attempt + 1)
                print(
                    f"[{self.name}] {type(exc).__name__} "
                    f"(attempt {attempt + 1}/{self.max_retries}), retrying in {wait:.1f}s: {exc}"
                )
                time.sleep(wait)
        assert last_err is not None
        raise last_err

    def _session_update_payload(self) -> dict:
        duplex_ext: dict = {"server_aec": self.server_aec}
        if self.ref_wav_path is not None:
            duplex_ext["ref_wav_path"] = self.ref_wav_path
        session_obj: dict = {
            "voice": self.voice,
            "instructions": self.instructions,
            "duplex": duplex_ext,
        }
        if self.eagerness:
            session_obj["turn_detection"] = {
                "type": "semantic_vad",
                "eagerness": self.eagerness,
            }
        return {
            "type": "session.update",
            "session": session_obj,
        }

    async def _stream(self, input_pcm: np.ndarray):
        import websockets

        total = len(input_pcm)
        total_dur = total / WIRE_SR
        deadline = total_dur + self.silence_after_s + 2.5
        tl = ResponseTimeline(WIRE_SR, adapter=self.name)
        tl.note(
            0.0,
            SESSION,
            url=self.url,
            voice=self.voice,
            server_aec=self.server_aec,
            instructions=text_id(self.instructions),
        )
        playout = self.rule == "playout"
        send_done = [False]

        async with websockets.connect(
            self.url,
            max_size=16 * 1024 * 1024,
            ping_interval=None,
        ) as ws:
            # Wait briefly for session.created, then apply session.update and wait for session.updated
            try:
                raw_init = await asyncio.wait_for(ws.recv(), timeout=10.0)
                _ = json.loads(raw_init)
            except asyncio.TimeoutError:
                pass

            await ws.send(json.dumps(self._session_update_payload()))
            setup_deadline = time.monotonic() + 30.0
            while time.monotonic() < setup_deadline:
                try:
                    raw_msg = await asyncio.wait_for(
                        ws.recv(), timeout=max(0.1, setup_deadline - time.monotonic())
                    )
                except asyncio.TimeoutError:
                    break
                msg = json.loads(raw_msg)
                if msg.get("type") == "session.updated":
                    break
                if msg.get("type") == "error":
                    raise RuntimeError(f"{self.name}: session.update error: {msg}")

            t0 = time.monotonic()

            async def send_audio():
                silence = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
                n_sil = int(round(self.silence_after_s * 1000.0 / CHUNK_MS))
                n_chunks = (total + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
                for k in range(n_chunks + n_sil):
                    dt = k * (CHUNK_MS / 1000.0) - (time.monotonic() - t0)
                    if dt > 0:
                        await asyncio.sleep(dt)
                    if k < n_chunks:
                        chunk = input_pcm[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]
                        if len(chunk) < CHUNK_SAMPLES:
                            chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
                    else:
                        chunk = silence
                    await ws.send(
                        json.dumps(
                            {
                                "type": "input_audio_buffer.append",
                                "audio": base64.b64encode(chunk.tobytes()).decode("ascii"),
                            }
                        )
                    )
                send_done[0] = True

            async def recv_audio():
                reason = await receive()
                tl.note(time.monotonic() - t0, RECEIVE_END, reason=reason)

            async def receive() -> str:
                while True:
                    remaining = deadline - (time.monotonic() - t0)
                    if remaining <= 0:
                        return "deadline"
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=remaining)
                    except asyncio.TimeoutError:
                        return "deadline"
                    except websockets.exceptions.ConnectionClosed:
                        return "closed"
                    msg = json.loads(raw)
                    mtype = msg.get("type", "")
                    at = time.monotonic() - t0
                    if mtype in AUDIO_DELTAS:
                        pcm = np.frombuffer(
                            base64.b64decode(msg["delta"]), dtype=np.int16
                        )
                        tl.add_audio(
                            at,
                            pcm,
                            item=msg.get("item_id"),
                            response=msg.get("response_id"),
                        )
                    elif mtype == SPEECH_STARTED:
                        tl.interrupt(
                            at,
                            source=mtype,
                            audio_start_ms=msg.get("audio_start_ms"),
                        )
                    elif mtype == "error":
                        raise RuntimeError(f"{self.name}: server error: {msg}")
                    elif mtype == "response.done":
                        resp = msg.get("response") or {}
                        tl.note(
                            at,
                            mtype,
                            response_id=resp.get("id"),
                            status=resp.get("status"),
                        )
                        if send_done[0]:
                            return "response_done"
                    elif not mtype.endswith(".delta") and not mtype.startswith("duplex."):
                        tl.note(at, mtype, **{k: msg.get(k) for k in _NOTE_KEYS})

            await asyncio.gather(send_audio(), recv_audio())

        n = int((total_dur + self.silence_after_s) * WIRE_SR)
        max_samples = None if playout else n
        out = tl.render(self.rule, min_samples=n, max_samples=max_samples)
        events = tl.record(self.timeline, self.rule, min_samples=n, max_samples=max_samples)
        return out, tl, events
