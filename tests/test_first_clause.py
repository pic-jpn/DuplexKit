import unittest
from unittest.mock import patch

import torch

from duplex_kit.config import load_config
from duplex_kit.tts.zero_shot_tts import StreamingVocalCordBuffer, trim_first_clause


class FirstClauseTests(unittest.TestCase):
    def test_keep_weak_initial_consonant_and_guard(self):
        wav = torch.zeros(24000)
        wav[6000] = -0.00031
        wav[9000:] = 0.1
        before = wav.clone()
        out = trim_first_clause(wav, 24000)
        self.assertTrue(torch.equal(out, before[6000 - 1152:]))
        self.assertTrue(torch.equal(wav, before))

    def test_silence_immediate_onset_and_short_input(self):
        for wav in (torch.empty(0), torch.zeros(24000), torch.ones(120), torch.full((5000,), 0.0001)):
            self.assertTrue(torch.equal(wav, trim_first_clause(wav, 24000)))

    def test_max_cut(self):
        wav = torch.zeros(24000)
        wav[11000] = 0.1
        self.assertEqual(trim_first_clause(wav, 24000).numel(), 24000 - 7680)

    def test_only_complete_first_clause(self):
        cfg = load_config()
        wav = torch.cat([torch.zeros(6000), torch.ones(9000) * 0.1])
        with patch("duplex_kit.tts.zero_shot_tts.trim_first_clause", wraps=trim_first_clause) as trim:
            for flags in ({}, {"is_backchannel": True}, {"is_filler": True}, {"is_stream_chunk": True}):
                buf = StreamingVocalCordBuffer(cfg)
                buf.enqueue_clause_waveform(wav, "test", first_clause=bool(flags), **flags)
            trim.assert_not_called()
            buf = StreamingVocalCordBuffer(cfg)
            buf.enqueue_clause_waveform(wav, "test", first_clause=True)
            trim.assert_called_once()
            pcm, _, muted, _ = buf.pop_next_frame()
            self.assertFalse(muted)
            self.assertEqual(int(torch.nonzero(pcm.flatten())[0].item()), 1152)
