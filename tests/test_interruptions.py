import unittest
from unittest.mock import Mock

import torch
from aiohttp.test_utils import TestClient, TestServer

from duplex_kit.config import DuplexKitConfig
from duplex_kit.runtime.duplex_engine import create_duplex_engine
from duplex_kit.tts.zero_shot_tts import StreamingVocalCordBuffer
from server.app import create_app


class InterruptionTests(unittest.IsolatedAsyncioTestCase):
    def test_pending_steer_pauses_before_next_clause_and_can_resume(self):
        buf = StreamingVocalCordBuffer(DuplexKitConfig(mock=True))
        for text in ("箱根です。", "次は鎌倉です。"):
            buf.enqueue_clause_waveform(torch.full((24000,), 0.1), text)
        buf.pop_next_frame()
        buf.pause_after_current_clause()
        for _ in range(40):
            buf.pop_next_frame()
            if buf.is_held:
                break
        self.assertTrue(buf.is_held)
        self.assertEqual(buf.spoken_assistant_text, "箱根です。")
        self.assertEqual(buf.get_playback_status()["unplayed_text"], "次は鎌倉です。")
        buf.set_hold(False)
        while buf.is_speaking_turn:
            buf.pop_next_frame()
        self.assertEqual(buf.spoken_assistant_text, "箱根です。次は鎌倉です。")

    def test_steer_fade_is_emitted_once_without_advancing_text(self):
        buf = StreamingVocalCordBuffer(DuplexKitConfig(mock=True))
        buf.enqueue_clause_waveform(torch.full((24000,), 0.1), "まだ続く説明です。")
        buf.pop_next_frame()
        heard = buf.spoken_assistant_text
        self.assertEqual(buf.interrupt_steer(), heard)
        audio, text, muted, _ = buf.pop_next_frame()
        self.assertFalse(muted)
        self.assertEqual(text, "")
        self.assertEqual(buf.spoken_assistant_text, heard)
        samples = audio.flatten()
        self.assertGreater(samples[0], 0)
        self.assertAlmostEqual(float(samples[720] / samples[0]), 0.5, places=2)
        self.assertTrue(torch.all(samples[1:] <= samples[:-1]))
        self.assertEqual(torch.count_nonzero(samples[1440:]), 0)
        self.assertTrue(buf.pop_next_frame()[2])

    def test_steer_finishes_only_the_started_clause(self):
        buf = StreamingVocalCordBuffer(DuplexKitConfig(mock=True))
        for text in ("箱根です。", "次は鎌倉です。"):
            buf.enqueue_clause_waveform(torch.full((24000,), 0.1), text)
        buf.pop_next_frame()
        committed, frames = buf.truncate_after_current_clause()
        self.assertEqual(committed, "箱根です。")
        for _ in range(frames):
            audio, *_ = buf.pop_next_frame()
        self.assertEqual(float(audio.flatten()[-1]), 0)
        self.assertEqual(buf.spoken_assistant_text, committed)
        self.assertTrue(buf.pop_next_frame()[2])

    async def test_realtime_cancel_keeps_session_open(self):
        async with TestClient(TestServer(create_app(DuplexKitConfig(mock=True)))) as client:
            async with client.ws_connect("/v1/realtime") as ws:
                self.assertEqual((await ws.receive_json(timeout=5))["type"], "session.created")
                await ws.send_json({"type": "response.cancel"})
                await ws.send_json({"type": "duplex.ping"})
                self.assertEqual((await ws.receive_json(timeout=5))["type"], "duplex.pong")

    def test_mock_barge_in_clears_playback(self):
        engine = create_duplex_engine(DuplexKitConfig(mock=True))
        self.addCleanup(engine.close)
        session = engine.start_session(persona_prompt="test")
        self.addCleanup(session.close)
        session.vocal_buffer.enqueue_clause_waveform(torch.ones(24000) * 0.1, "こんにちは")
        session.vad = Mock(active_speech_frames=3)
        session.vad.step.return_value = (True, 0.1)
        epoch = session.generation_epoch
        result = engine.step_waveform(session, torch.zeros(engine.samples_per_frame))
        self.assertTrue(result.barge_in_triggered)
        self.assertEqual(session.generation_epoch, epoch + 1)
        self.assertFalse(session.vocal_buffer.is_speaking_turn)
