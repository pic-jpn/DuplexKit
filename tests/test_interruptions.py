import unittest
from unittest.mock import Mock

import torch
from aiohttp.test_utils import TestClient, TestServer

from duplex_kit.config import DuplexKitConfig
from duplex_kit.runtime.duplex_engine import create_duplex_engine
from server.app import create_app


class InterruptionTests(unittest.IsolatedAsyncioTestCase):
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
