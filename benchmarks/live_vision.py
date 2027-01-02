"""Paired local Realtime benchmark. Run with speech.cpp up, and two synthetic Studio screenshots."""
import argparse
import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from benchmarks.suite.cases import UtteranceSegment, _synthesize_segment_f32
from benchmarks.suite.runner import voiced
from duplex_kit.agent import vision
from duplex_kit.config import load_config, apply_model_preset
from server.app import create_app

QUESTIONS = [
    "この画面に出ているのは何？", "今の画面を説明して", "画面を見てください",
    "この画面には何が表示されていますか？", "画面の内容を読んで", "今の画面を確認して",
]


def encode(path):
    with Image.open(path) as im:
        im.thumbnail((1280, 1280))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=75)
        return base64.b64encode(buf.getvalue()).decode()


def speech(text, endpoint):
    arr = _synthesize_segment_f32(UtteranceSegment(text), Path(".cache/vision-wav"), endpoint)
    pcm = (arr * 32767).astype("<i2")
    frames = np.pad(pcm, (0, -len(pcm) % 1920)).reshape(-1, 1920)
    end = max(i for i, frame in enumerate(frames) if voiced(frame))
    return [base64.b64encode(f.tobytes()).decode() for f in frames[:end+1]]


async def trial(client, origin, audio, image, enabled):
    async with client.ws_connect("/v1/realtime", origin=origin, max_msg_size=4_000_000) as ws:
        hello = await ws.receive_json(timeout=40)
        assert hello["type"] == "session.created"
        await ws.send_json(dict(type="agent.configure", web=False, images=False,
                                openai=False, policy="deny", voice_screen=enabled))
        ready = await ws.receive_json()
        assert ready.get("vision") and ready["thinker"], ready
        output = dict(errors=[], asr="", sent=0, vision=[], vision_started=0,
                      preemptions=0, reply="", interrupted=0)
        original_capture = vision.capture_screen
        def capture(size):
            output["sent"] += 1
            return "data:image/jpeg;base64," + image
        vision.capture_screen = capture
        original = vision.describe
        started = time.perf_counter()
        output["start"] = time.time_ns() // 1_000_000

        async def measure(*a):
            before = time.perf_counter()
            brain = a[1]
            state = brain._vision
            assert state.seq_id == 3 and brain._has_vision_seq
            generation = state.generation
            output["vision_started"] += 1
            result = await original(*a)
            interrupted = state.abort.is_set() or state.generation != generation + 1
            output["vision"].append([round(1000*(before-started)), round(1000*(time.perf_counter()-before)),
                                     bool(result), interrupted])
            return result

        vision.describe = measure
        first = None
        lead = 16
        done = asyncio.Event()
        steps, arrivals, times, delivery = [], [], [], []
        silence = base64.b64encode(bytes(3840)).decode()

        async def receive():
            nonlocal first
            while True:
                e = await ws.receive_json()
                now = time.perf_counter()
                kind = e["type"]
                if kind == "response.audio.delta" and not e.get("is_backchannel"):
                    delivery.append(now)
                    if voiced(np.frombuffer(base64.b64decode(e["delta"]), dtype="<i2")):
                        if first is None:
                            first = now
                        arrivals.append(now)
                elif kind == "conversation.item.input_audio_transcription.completed":
                    output["asr"] = e["transcript"]
                elif kind == "response.audio_transcript.delta":
                    output["reply"] += e["delta"]
                elif kind == "input_audio_buffer.speech_started" and e.get("barge_in"):
                    output["interrupted"] += 1
                elif kind == "duplex.telemetry":
                    steps.append(e["server_step_ms"])
                elif kind == "agent.observation":
                    output["preemptions"] += 1
                elif kind in {"error","agent.error"}:
                    output["errors"].append(e.get("message",kind))
                elif kind == "response.done" and first:
                    done.set()

        reader = asyncio.create_task(receive())
        try:
            for i in range(len(audio)+300):
                await asyncio.sleep(max(0, started+i*.08-time.perf_counter()))
                if reader.done():
                    reader.result()
                j = i-lead
                times.append(time.perf_counter())
                await ws.send_json(dict(type="input_audio_buffer.append",
                                        audio=audio[j] if 0 <= j < len(audio) else silence))
                if j >= len(audio) and first and (done.is_set() or times[-1]-first > 4):
                    break
            end = times[lead-1+len(audio)]
            output.update(end=time.time_ns()//1_000_000, voice_end_ms=round((end-started)*1000),
                          ttfa_ms=round((first-end)*1000) if first else None,
                          step_max_ms=max(steps,default=None), voiced_frames=len(arrivals),
                          send_gap_ms=round(max(np.diff(times))*1000),
                          output_gap_ms=round(max(np.diff(delivery),default=0)*1000))
        finally:
            vision.capture_screen = original_capture
            vision.describe = original
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        return output


async def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if os.getenv("DUPLEX_VISION_MODEL"):
        raise ValueError("This benchmark requires native Gemma vision")
    args.output.with_suffix(".pid").write_text(str(os.getpid()), encoding="ascii")
    frames = [encode(path) for path in args.frames]
    samples = [speech(q, load_config().tts.resolved_endpoint_url())
               for q in QUESTIONS[:args.count]]
    for model in args.models:
        cfg = load_config()
        apply_model_preset(cfg, f"gemma4_{model}_q4_vision")
        origin = "http://127.0.0.1:" + os.getenv("DUPLEX_UI_PORT", str(cfg.ui.port))
        async with TestClient(TestServer(create_app(cfg))) as client:
            for i in range(-1,len(samples)):
                for flag in ([False,True] if i%2 == 0 else [True,False]):
                    out = await trial(client, origin, samples[max(0,i)], frames[max(0,i) % len(frames)], flag)
                    out.update(model=model, monitor=flag, question=i, warmup=i<0, pid=os.getpid())
                    line = json.dumps(out,ensure_ascii=False)
                    print("TRIAL",line,flush=True)
                    with args.output.open("a",encoding="utf-8") as f:
                        f.write(line+"\n")
                    await asyncio.sleep(.4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--frames",nargs="+",default=[".cache/agent-work.png",".cache/agent-studio.png"])
    p.add_argument("--models",nargs="+",default=["e4b","12b"])
    p.add_argument("--count",type=int,default=6)
    asyncio.run(main(p.parse_args()))
