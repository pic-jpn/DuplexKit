import unittest
from unittest.mock import patch

from benchmarks.turn_latency import analyze
from duplex_kit.audio.tts_timing import TurnTiming


def event(ms, name, **fields):
    return dict(turn=1, ns=ms * 1_000_000, event=name, **fields)


def commit(ms, spec=None):
    return event(ms, "commit", voiced_ns=100_000_000, spec=spec, silence=3, in_flight=False)


class TurnTimingTests(unittest.TestCase):
    def test_off_by_default(self):
        with patch.dict("os.environ", DUPLEX_TTS_TIMING="0"), patch("builtins.print") as log:
            TurnTiming().emit("worker")
            log.assert_not_called()

    def test_prefetch_after_invalidated_attempt(self):
        result = analyze([
            event(10, "attempt", spec=1), event(50, "invalidate", spec=1, reason="resumed"),
            event(60, "attempt_end", spec=1), event(120, "attempt", spec=3),
            event(190, "candidate", spec=3, chars=5), event(240, "ready", spec=3),
            event(250, "attempt_end", spec=3), commit(340, 3),
            event(350, "token"), event(400, "sent", tts_ms=48),
        ])
        self.assertEqual(result["summary"]["outcomes"], {"resumed": 1, "used": 1})
        t = result["turns"][0]
        self.assertEqual(t["ready_wait_ms"], 100)
        self.assertEqual(t["candidate_wait_ms"], 150)
        self.assertEqual(t["commit_clause_ms"], -150)
        self.assertIsNone(t["first_output_ms"])

    def test_late_prefetch_is_not_counted_as_used(self):
        result = analyze([
            event(40, "silence", voiced_ns=1), event(180, "silence", voiced_ns=100_000_000),
            event(200, "attempt", spec=4), commit(340), event(365, "attempt_end", spec=4),
            event(390, "token"), event(510, "clause", chars=9),
        ])
        self.assertEqual(result["summary"]["outcomes"], {"in_flight_at_commit": 1})
        t = result["turns"][0]
        self.assertEqual(t["first_silence_ms"], 80)
        self.assertEqual(t["first_output_ms"], 50)
        self.assertEqual(t["output_clause_ms"], 120)
        self.assertIsNone(t["send_ms"])
