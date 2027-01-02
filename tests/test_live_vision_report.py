import contextlib
import io
import unittest

from benchmarks.live_vision_report import summarize


class LiveVisionReportTests(unittest.TestCase):
    def test_exclude_boundary_intervals_and_early_reply(self):
        sample = dict(appMiB=8192, speechMiB=2048, totalMiB=10240, peak=40)
        counters = [dict(sample, time=i*1000) for i in range(10)]
        counters[1]["peak"] = counters[5]["peak"] = 100
        counters[2]["peak"] = 1e14
        run = dict(model="e4b", warmup=False, question=0, errors=[], ttfa_ms=750,
                   monitor=False, start=500, end=3100, sent=0, vision=[], vision_started=0, voice_end_ms=2100,
                   preemptions=0, output_gap_ms=85, send_gap_ms=84, asr="", reply="")
        shared = dict(run, start=4500, end=7200, monitor=True, ttfa_ms=-230, sent=4, vision_started=3,
                      vision=[[1000,500,True,True], [2200,800,True,False]])
        with contextlib.redirect_stdout(io.StringIO()):
            turns, gpu, stats = summarize([dict(run,warmup=True),run,shared], counters)
        self.assertEqual(len(gpu), 3)
        self.assertEqual(stats[0]["gpu_peak"], 40)
        self.assertEqual(stats[0]["median_ms"], 750)
        self.assertEqual(stats[1]["gpu_peak"], 40)
        self.assertEqual(stats[1]["early"], 1)
        self.assertIsNone(stats[1]["median_ms"])
        self.assertEqual(turns[1]["vision_nonempty_uninterrupted"], 1)
        self.assertEqual(turns[1]["vision_overlap"], 1)
        self.assertEqual(turns[1]["vision_unreturned"], 1)
        self.assertEqual(stats[1]["vram_peak"], 8)
        self.assertEqual(stats[1]["vram_mean"], 8)
        self.assertEqual(stats[1]["vision_completion_pct"], 33.3)
        self.assertIsNone(stats[0]["vision_completion_pct"])
