"""Run local voice turns on a single Realtime connection per model, with a fixture instead of desktop access."""
import argparse
import asyncio
import base64
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from benchmarks.live_vision import encode, speech, voiced
from duplex_kit.agent import vision
from duplex_kit.config import load_config, apply_model_preset
from server.app import create_app

CASES = [
    ("talk", "日本の首都はどこですか？"),
    ("screen", "この画面に出ているのは何？"),
    ("followup", "その画像には何が写っていますか？"),
    ("dismiss", "もう閉じていいよ"),
    ("web", "富士山の高さをネットで調べて"),
    ("followup", "その検索結果では何メートルですか？"),
    ("dismiss", "元に戻して"),
    ("report", "太陽光発電の仕組みをレポートにまとめて"),
    ("followup", "そのレポートの要点は何ですか？"),
    ("dismiss", "もう閉じていいよ"),
    ("web", "東京タワーの高さをネットで調べて"),
    ("followup", "その検索結果では何メートルですか？"),
    ("dismiss", "元に戻して"),
    ("web", "東京スカイツリーの高さをネットで調べて"),
    ("followup", "その検索結果では何メートルですか？"),
    ("dismiss", "元に戻して"),
]


async def turn(ws, audio):
    silence = base64.b64encode(bytes(3840)).decode()
    start = time.monotonic()
    data = dict(asr="", reply="", events=[], voiced=0)
    last = start
    async def read():
        nonlocal last
        while True:
            event = await ws.receive_json()
            k = event["type"]
            if k == "conversation.item.input_audio_transcription.completed":
                data["asr"] = event["transcript"]
            elif k == "response.audio_transcript.delta":
                data["reply"] += event["delta"]
            elif k == "response.audio.delta" and not event.get("is_backchannel"):
                if voiced(np.frombuffer(base64.b64decode(event["delta"]), dtype="<i2")):
                    data["voiced"] += 1
                    last = time.monotonic()
            elif k.startswith("agent.") or k == "error":
                data["events"].append({key:v for key,v in event.items() if key != "image"})
                last = time.monotonic()
    reader = asyncio.create_task(read())
    try:
        for i in range(1500):
            await asyncio.sleep(max(0, start+i*.08-time.monotonic()))
            if reader.done():
                reader.result()
            j = i-8
            await ws.send_json(dict(type="input_audio_buffer.append", audio=audio[j] if 0<=j<len(audio) else silence))
            types = [e["type"] for e in data["events"]]
            if j >= len(audio) and time.monotonic()-last > 1.6:
                if "agent.panel.dismissed" in types or "agent.error" in types:
                    break
                if data["voiced"] and ("agent.report.pending" not in types or "agent.report" in types):
                    break
                if (j-len(audio)) > 160 and not types:
                    break
    finally:
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
    return data


def check_turn(data):
    """Check the transport and panel signals. Inspect reply text separately for correctness."""
    task = data["expected"]
    events = data["events"]
    tags = {e["type"] for e in events}
    if not data["asr"] or tags & {"agent.error", "error"}:
        return "missing ASR or agent error"
    if data["captures"] != int(task == "screen"):
        return "unexpected capture count"
    if task == "dismiss":
        return "ok" if "agent.panel.dismissed" in tags and not data["voiced"] else "dismiss failed"
    if not data["voiced"] or not data["reply"]:
        return "missing spoken reply"
    if task == "missing_key":
        return "ok" if not tags and "OpenAIのAPIキーが設定されていない" in data["reply"] else "missing key notice failed"
    if task in ("talk", "followup") and tags - {"agent.emotion"}:
        return "unexpected panel event"
    if task == "screen" and not {"agent.screenshot", "agent.observation"} <= tags:
        return "missing screenshot or observation"
    if task == "web" and not any(e.get("name") == "web" and e.get("rows") for e in events):
        return "no web results"
    if task == "report" and not any(e["type"] == "agent.report" and e.get("text") for e in events):
        return "missing report"
    return "ok"


async def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    failures = 0
    image = "data:image/jpeg;base64," + encode(args.image)
    cases = CASES[args.start:args.end]
    if args.expect_missing_key:
        if os.getenv("OPENAI_API_KEY", "").strip():
            raise ValueError("Unset OPENAI_API_KEY for this test")
        cases = [("missing_key" if kind == "web" else kind, text) for kind, text in cases]
    if args.repeat_report:
        cases += CASES[7:10]
    audio = [speech(text,load_config().tts.resolved_endpoint_url()) for _, text in cases]
    with patch.object(vision, "capture_screen", return_value=image) as grab:
        for model in args.models:
            cfg = load_config()
            apply_model_preset(cfg, f"gemma4_{model}_q4_vision")
            origin = "http://127.0.0.1:" + os.getenv("DUPLEX_UI_PORT", str(cfg.ui.port))
            async with TestClient(TestServer(create_app(cfg))) as client:
                async with client.ws_connect("/v1/realtime", origin=origin, max_msg_size=4000000) as ws:
                    assert (await ws.receive_json(timeout=90))["type"]=="session.created"
                    await ws.send_json(dict(type="agent.configure", voice_screen=True, web=True, images=False, openai=False))
                    assert (await ws.receive_json())["voice_screen"]
                    for (expected, question), frames in zip(cases, audio):
                        before = grab.call_count
                        result = await turn(ws, frames)
                        result.update(model=model, expected=expected, question=question, captures=grab.call_count-before)
                        result["check"] = check_turn(result)
                        failures += int(result["check"] != "ok")
                        line = json.dumps(result,ensure_ascii=False)
                        print("CHECK",line[:260],flush=True)
                        with args.output.open("a",encoding="utf8") as f:
                            f.write(line+"\n")

    if failures:
        raise SystemExit(f"{failures} turn checks failed. See {args.output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--image",type=Path,default=Path(".cache/agent-work.png"))
    parser.add_argument("--models",nargs="+",default=["e4b","12b"])
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--end",type=int,default=len(CASES))
    parser.add_argument("--repeat-report", action="store_true")
    parser.add_argument("--expect-missing-key", action="store_true")
    asyncio.run(main(parser.parse_args()))
