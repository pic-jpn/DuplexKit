import unittest

from benchmarks.asr_focus import revision, summarize


class AsrFocusTests(unittest.TestCase):
    def test_only_retracted_characters_count(self):
        self.assertEqual(revision("京都", "京都駅"), 0)
        self.assertEqual(revision("京都駅", "京都"), 1)
        self.assertEqual(revision("京都", "今日"), 2)

    def test_interim_hit_is_not_final_stop(self):
        row = dict(model="test", kind="other", key="other-1", ref_stop=False, chars=6,
                   empty=False, ms=12)
        result = summarize([dict(row, final=False, stop=True), dict(row, final=False, stop=True),
                            dict(row, final=True, stop=False, errors=0)])["test"]
        self.assertEqual(result["other_early_stop"], 1)
        self.assertEqual(result["other"]["stops"], 0)
        self.assertEqual(result["other"]["clips"], 1)
