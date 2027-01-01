import asyncio
import base64
import json
import tempfile
import unittest
import wave
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestServer

import numpy as np

from benchmarks.suite.cases import CASES_BY_ID, SynthesizedStepAudio
from benchmarks.suite.runner import is_yield_fade, match_reaction, reaction_variants, run_case, voiced
from benchmarks.suite.scorer import (
    AIResponseRecord, CaseRunRecord, StepTimeline, score_case, write_suite_reports,
)


def record(case_id):
    spec = CASES_BY_ID[case_id]
    return CaseRunRecord(case_id, spec.category, spec.title, "medium", 15,
                         steps=[StepTimeline(i, step.label, step.trigger, i * 4, i * 4 + 2)
                                for i, step in enumerate(spec.steps)])


class SuiteTests(unittest.TestCase):
    def test_yield_fade_is_not_a_new_answer(self):
        self.assertTrue(is_yield_fade(10.2501, "", 1, [10.25]))
        self.assertFalse(is_yield_fade(10.2501, "はい", 1, [10.25]))
        self.assertFalse(is_yield_fade(10.2501, "", 2, [10.25]))
        self.assertFalse(is_yield_fade(11.0, "", 1, [10.25]))
        self.assertFalse(is_yield_fade(10.2501, "", 1, []))

    def test_select_first_spoken_destination(self):
        step = CASES_BY_ID["B5"].steps[1]
        variants = reaction_variants(step)
        self.assertIsNone(match_reaction(step, "まずは鎌"))
        for place in ("日光", "箱根", "鎌倉"):
            key = match_reaction(step, f"まずは{place}です。次は箱根")
            self.assertEqual(key, place)
            self.assertIn(place, variants[key].segments[0].text)

    def test_continuation_and_post_selection_only(self):
        rec = record("B5")
        rec.steps[1].topic = "鎌倉"
        rec.ai_responses = [AIResponseRecord(2.5, 10, "鎌倉です。鎌倉なら")]
        rec.spoken_parts = [(3, "鎌倉です。"), (7, "鎌倉なら")]
        score = score_case(CASES_BY_ID["B5"], rec)
        self.assertTrue(score.passed, score.failures)
        self.assertIsNone(score.metrics["ttfa_ms"])
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path, _ = write_suite_reports(Path(tmp), "medium", [rec], [score])
            stats = json.loads(path.read_text(encoding="utf8"))["summary"]["normal_ttfa_ms"]
            self.assertEqual(stats, dict(count=1, p50=500, p90=500, p95=500))
        rec.spoken_parts[-1] = (7, "次は日光です")
        self.assertFalse(score_case(CASES_BY_ID["B5"], rec).passed)

    def test_selection_requires_specific_evidence_after_choice(self):
        rec = record("B5")
        for place, detail in [("箱根", "強羅や宮ノ下"), ("鎌倉", "鶴岡八幡宮"), ("日光", "中禅寺湖")]:
            rec.steps[1].topic = place
            for answer, expected in [(detail, True), ("おすすめですよ。", False),
                                     ("", False), (detail + "次は小町通りと東照宮", False)]:
                with self.subTest(place=place, answer=answer):
                    rec.spoken_parts = [(3, place + "です。"), (7, answer)]
                    rec.ai_responses = [AIResponseRecord(2.5, 10, place + "です。" + answer)]
                    self.assertEqual(score_case(CASES_BY_ID["B5"], rec).passed, expected)

    def test_rejection_and_switch_follow_the_first_spoken_destination(self):
        for cid in ("B5N", "B5R", "B5S"):
            step = CASES_BY_ID[cid].steps[1]
            for place, alternative in (("箱根", "鎌倉"), ("鎌倉", "日光"), ("日光", "箱根")):
                user = reaction_variants(step)[place].segments[0].text
                self.assertIn(place, user)
                self.assertEqual(alternative in user, cid == "B5S")
                rec = record(cid)
                rec.steps[1].topic = place
                for target in step.topics:
                    rec.spoken_parts = [(3, place), (7, target)]
                    rec.ai_responses = [AIResponseRecord(2.5, 10, place + target)]
                    expected = target == alternative if cid == "B5S" else target != place
                    self.assertEqual(score_case(CASES_BY_ID[cid], rec).passed, expected)

    def test_unmet_trigger(self):
        rec = record("B4")
        rec.steps.pop()
        rec.ai_responses = [AIResponseRecord(2.5, 5, "はい")]
        rec.trigger_errors.append("timeout")
        score = score_case(CASES_BY_ID["B4"], rec)
        self.assertFalse(score.passed)
        self.assertEqual(score.metrics["ttfa_kind"], "invalid")

    def test_voiced_anchor_and_early_start(self):
        self.assertFalse(voiced(np.zeros(1920, dtype=np.int16)))
        self.assertTrue(voiced(np.full(1920, -1000, dtype=np.int16)))
        rec = record("A1")
        rec.steps[0].last_voiced_sec = 1.6
        rec.ai_responses = [AIResponseRecord(2.1, 3, "東京")]
        self.assertEqual(score_case(CASES_BY_ID["A1"], rec).metrics["ttfa_ms"], 500)
        rec.ai_responses[0].start_sec = 1.5
        score = score_case(CASES_BY_ID["A1"], rec)
        self.assertFalse(score.passed)
        self.assertIsNone(score.metrics["ttfa_ms"])
        self.assertEqual(score.metrics["ttfa_kind"], "early")

    def test_recall_excludes_future_audio(self):
        rec = record("D2")
        rec.spoken_parts = [(3, "姫路城"), (11, "富士山")]
        rec.barge_ins = [4.5]
        rec.ai_responses = [AIResponseRecord(2.5, 4.5, "姫路城"),
                            AIResponseRecord(6.3, 7, "はい"),
                            AIResponseRecord(10.5, 12, "姫路城です")]
        self.assertTrue(score_case(CASES_BY_ID["D2"], rec).passed)
        rec.ai_responses[-1].transcript = "姫路城と富士山です"
        self.assertFalse(score_case(CASES_BY_ID["D2"], rec).passed)


class WireTests(unittest.IsolatedAsyncioTestCase):
    async def test_missed_overlap_records_long_reply_to_last_pcm(self):
        # Advance the runner's frame clock without changing the event loop clock.
        now = 0.0
        sleep = asyncio.sleep

        async def advance(seconds):
            nonlocal now
            now += seconds
            await sleep(.003)

        async def handler(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({"type": "session.created"})
            await ws.receive_json()
            await ws.send_json({"type": "session.updated"})
            frames = 0
            async for frame in ws:
                audio = frame.json()["audio"]
                if not frames:
                    if not any(base64.b64decode(audio)):
                        continue
                    await ws.send_json({"type": "response.created"})
                    await ws.send_json({"type": "response.audio_transcript.delta", "delta": "まずは"})
                frames += 1
                if frames > 400:
                    continue
                pcm = np.full(1920, 4000 if frames == 400 else 1000, dtype=np.int16)
                await ws.send_json({"type": "response.audio.delta", "delta": base64.b64encode(pcm).decode()})
                if frames == 400:
                    await ws.send_json({"type": "response.audio_transcript.done", "transcript": "まずは箱根です。"})
            return ws

        app = web.Application()
        app.router.add_get("/", handler)
        spec = CASES_BY_ID["B6"]
        spec = replace(spec, steps=(replace(spec.steps[0], response_timeout_sec=3), spec.steps[1]))
        synth = SynthesizedStepAudio(np.full(1920, 1000, dtype=np.int16), .08)
        async with TestServer(app) as server:
            with (tempfile.TemporaryDirectory(dir=".") as tmp,
                  patch("benchmarks.suite.runner.build_step_audio", return_value=synth),
                  patch("benchmarks.suite.runner.time") as clock,
                  patch("benchmarks.suite.runner.asyncio.sleep", advance)):
                clock.monotonic.side_effect = lambda: now
                url = str(server.make_url("/").with_scheme("ws"))
                rec, score = await run_case(spec, url, "", Path(tmp), Path(tmp), "medium")
                with wave.open(rec.stereo_wav) as wav:
                    right = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")[1::2]
                self.assertGreater(right.max(), 3500)
        self.assertFalse(score.passed)
        self.assertEqual(len(rec.steps), 1)
        self.assertIn("overlap trigger not reached", rec.trigger_errors[0])
        self.assertEqual(rec.ai_responses[0].transcript, "まずは箱根です。")
        self.assertGreater(rec.ai_responses[0].done_sec, 28)

    async def test_live_topic_controls_transmitted_pcm(self):
        sent = []

        def synth(step, **kwargs):
            amplitude = 2000 if "あ、日光" in step.segments[0].text else 1000
            return SynthesizedStepAudio(np.full(1920, amplitude, dtype=np.int16), 0.08)

        async def handler(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({"type": "session.created"})
            await ws.receive_json()
            await ws.send_json({"type": "session.updated"})
            async for frame in ws:
                msg = frame.json()
                sample = np.frombuffer(base64.b64decode(msg["audio"]), dtype=np.int16)[0]
                if not sample:
                    continue
                sent.append(sample)
                if len(sent) == 1:
                    await ws.send_json({"type": "response.created"})
                    await ws.send_json({"type": "response.audio.delta", "delta": msg["audio"]})
                    await ws.send_json({"type": "response.audio_transcript.delta", "delta": "まずは日光です。"})
                    await ws.send_json({"type": "duplex.telemetry", "turn_latency": {"probe_ms": 42}})
                else:
                    await asyncio.sleep(0.7)
                    await ws.send_json({"type": "response.audio_transcript.delta", "delta": "日光なら東照宮です"})
                    await ws.send_json({"type": "response.audio_transcript.done"})
            return ws

        app = web.Application()
        app.router.add_get("/", handler)
        async with TestServer(app) as server:
            with tempfile.TemporaryDirectory(dir=".") as tmp, patch("benchmarks.suite.runner.build_step_audio", synth):
                url = str(server.make_url("/").with_scheme("ws"))
                rec, score = await run_case(CASES_BY_ID["B5"], url, "", Path(tmp), Path(tmp), "medium")
        self.assertEqual(sent, [1000, 2000])
        self.assertEqual(rec.latency_events[0]["probe_ms"], 42)
        self.assertTrue(score.passed, score.failures)
