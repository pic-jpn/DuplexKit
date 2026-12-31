import io
import unittest
from unittest.mock import Mock, patch

import torch

from duplex_kit.audio.audio_utils import AudioNormalizer
from duplex_kit.audio.tts_timing import current_timing, profile_clause
from duplex_kit.config import load_config
from duplex_kit.tts.zero_shot_tts import SpeakerProfile, StreamingVocalCordBuffer, create_tts_backend


class TimingTests(unittest.TestCase):
    def test_disabled(self):
        with patch.dict("os.environ", DUPLEX_TTS_TIMING="0"), profile_clause("stream") as trace:
            self.assertIsNone(trace)

    def test_wav_and_first_frame(self):
        cfg = load_config()
        backend = create_tts_backend(cfg)
        audio = AudioNormalizer.encode_wav_bytes(torch.sin(torch.arange(24000) * 0.1), 48000)
        response = io.BytesIO(audio)
        response.status = 200
        backend._http_conn = Mock(sock=None)
        backend._http_conn.getresponse.return_value = response
        speaker = SpeakerProfile()
        with profile_clause("bench") as trace:
            wav = backend.synthesize_clause("hello", speaker, use_cache=True)
        self.assertIsNone(current_timing())
        self.assertEqual(trace.data["wav_bytes"], len(audio))
        self.assertEqual(trace.data["input_rate"], 48000)
        self.assertAlmostEqual(sum(v for k, v in trace.data.items() if k.endswith("_ms") and k != "tts_ms"),
                               trace.data["tts_ms"], delta=0.001)
        with profile_clause("bench") as hit:
            backend.synthesize_clause("hello", speaker, use_cache=True)
        self.assertEqual(hit.data["cache"], "hit")
        self.assertNotIn("headers_ms", hit.data)
        buf = StreamingVocalCordBuffer(cfg)
        buf.enqueue_clause_waveform(wav, "hello", timing=trace)
        buf.pop_next_frame()
        self.assertIs(buf.popped_timing, trace)
        self.assertIn("queue_ms", trace.data)
        buf.pop_next_frame()
        self.assertIs(buf.popped_timing, trace)
        self.assertEqual(trace.data["skipped_frames"], 1)
        trace.mark("ws_send")
        buf.pop_next_frame()
        self.assertIsNone(buf.popped_timing)
