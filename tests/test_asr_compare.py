import unittest

from benchmarks.asr_compare import distance, normalize, summarize


class AsrCompareTests(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize(" １５万、円！\n"), "15万円")
        self.assertNotEqual(normalize("十五"), normalize("15"))

    def test_character_edits(self):
        self.assertEqual(distance("日光", "二個"), 2)
        self.assertEqual(distance("京都", "京都駅"), 1)
        self.assertEqual(distance("京都", ""), 2)

    def test_weighted_cer_excludes_partial_inputs(self):
        rows = [
            dict(kind="full", sec=2, case="a", ms=20, chars=2, errors=1),
            dict(kind="full", sec=5, case="b", ms=40, chars=8, errors=0),
            dict(kind="2s", sec=2, case="b", ms=15),
        ]
        result = summarize([dict(row, iteration=0, model="cohere") for row in rows])["cohere"]
        self.assertEqual(result["full"]["cer_pct"], 10)
        self.assertEqual(result["short"]["cer_pct"], 50)
        self.assertNotIn("cer_pct", result["prefix"])
