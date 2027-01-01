import io
import json
from threading import Event, Thread, current_thread
import unittest
from unittest.mock import Mock, patch

import torch

from duplex_kit.audio.audio_utils import AudioNormalizer
from duplex_kit.audio.tts_timing import ClauseTiming, TurnTiming, _TimingWriter, current_timing, profile_clause
from duplex_kit.config import load_config
from duplex_kit.tts.zero_shot_tts import SpeakerProfile, StreamingVocalCordBuffer, create_tts_backend


class TimingTests(unittest.TestCase):
    def test_disabled(self):
        with patch.dict("os.environ", DUPLEX_TTS_TIMING="0"), profile_clause("stream") as trace:
            self.assertIsNone(trace)

    def test_turn_and_clause_events_do_not_wait_for_stdout(self):
        blocked = Event()
        release = Event()
        submitted = Event()
        lines = []

        def print_blocked(text, *, flush):
            lines.append((text, flush, current_thread().name))
            blocked.set()
            release.wait(timeout=5)

        def submit():
            turn.emit("worker")
            clause.data["chars"] = 3
            clause.emit("sent")
            clause.data["chars"] = 9
            submitted.set()

        with patch("duplex_kit.audio.tts_timing.print", side_effect=print_blocked, create=True), \
                patch.dict("os.environ", DUPLEX_TTS_TIMING="1"):
            writer = _TimingWriter()
            with patch("duplex_kit.audio.tts_timing._writer", writer):
                turn = TurnTiming()
                clause = ClauseTiming("stream")
                caller = Thread(target=submit)
                caller.start()
                try:
                    self.assertTrue(blocked.wait(2))
                    self.assertTrue(submitted.wait(2))
                    self.assertEqual(len(lines), 1)
                finally:
                    release.set()
                    caller.join(2)
                    writer.close()

        self.assertEqual([line.split(" ", 1)[0] for line, _, _ in lines],
                         ["[Turn-Timing]", "[TTS-Timing]"])
        self.assertTrue(all(flush and name == "duplex-timing-writer" for _, flush, name in lines))
        written_clause = json.loads(lines[1][0].split(" ", 1)[1])
        self.assertEqual(written_clause["event"], "sent")
        self.assertEqual(written_clause["chars"], 3)
        self.assertEqual(written_clause["ns"], clause.last)

    def test_full_timing_queue_drops_without_waiting(self):
        blocked = Event()
        release = Event()
        submitted = Event()
        lines = []

        def slow_print(text, *, flush):
            lines.append(text)
            blocked.set()
            release.wait(timeout=5)

        def submit():
            writer.emit("Turn", {"event": "queued"})
            writer.emit("Turn", {"event": "discarded"})
            submitted.set()

        with patch("duplex_kit.audio.tts_timing.print", side_effect=slow_print, create=True), \
                patch.object(_TimingWriter, "_warn") as warn:
            writer = _TimingWriter(max_pending=1)
            writer.emit("Turn", {"event": "blocked"})
            caller = Thread(target=submit)
            try:
                self.assertTrue(blocked.wait(2))
                caller.start()
                self.assertTrue(submitted.wait(2))
            finally:
                release.set()
                if caller.ident is not None:
                    caller.join(2)
                writer.close()

        self.assertEqual([json.loads(line.split(" ", 1)[1])["event"] for line in lines], ["blocked", "queued"])
        warn.assert_called_once()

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
