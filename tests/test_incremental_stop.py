from threading import Lock
import unittest
from unittest.mock import Mock, patch

import torch

from duplex_kit.config import ASRConfig
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState
from duplex_kit.runtime.text_cues import IncrementalTranscript, StopProbe, is_explicit_stop


class IncrementalStopTests(unittest.TestCase):
    def test_model_selection(self):
        with patch.dict("os.environ", DUPLEX_ASR_MODEL=""):
            self.assertEqual(ASRConfig().resolved_model(), "cohere-transcribe-2.0-nano")
        with patch.dict("os.environ", DUPLEX_ASR_MODEL="custom"):
            self.assertEqual(ASRConfig().resolved_model(), "custom")

    def test_stable_prefix_can_be_retracted(self):
        stream = IncrementalTranscript()
        self.assertEqual(stream.update("１.５万円。"), "")
        self.assertEqual(stream.update("1.5万円の予算"), "1.5万円")
        self.assertEqual(stream.update("15万円"), "1")
        self.assertEqual(stream.update(""), "")
        self.assertEqual(stream.update("別の質問"), "")

    def test_stop_phrases(self):
        for text in ("一旦止めて。", "いったんとめて", "ちょっと待ってね！", "ストップ、そこまでで大丈夫だよ"):
            self.assertTrue(is_explicit_stop(text), text)
        for text in ("ストップという言葉", "そこまでの道を教えて", "待ってるよ", "止めてと言われた", "止めてほしくない"):
            self.assertFalse(is_explicit_stop(text), text)

    def test_early_boundary_needs_pause_and_current_audio(self):
        probe = StopProbe(sampled_voiced=4)
        probe.observe("ストップ！")
        self.assertFalse(probe.early_boundary(4, 2))
        self.assertFalse(probe.early_boundary(5, 3))
        self.assertTrue(probe.early_boundary(4, 3))
        probe.observe("ストップ。")
        self.assertFalse(probe.early_boundary(4, 1))
        self.assertTrue(probe.early_boundary(4, 2))
        probe.observe("ストップという言葉")
        self.assertFalse(probe.early_boundary(4, 6))
        probe.observe("ストップ")
        self.assertFalse(probe.early_boundary(4, 2))

    def test_partial_ducks_then_retracts_without_yield(self):
        engine = Mock(active_input_mode="audio_stream", overlap_duck_gain=0.55)
        session = Mock(closed=False, state_lock=Lock(), generation_epoch=2)
        state = _StreamingKVState(overlap_active=True, overlap_voiced_frames=4,
                                  overlap_last_action="CONTINUE", overlap_pcm_history=[torch.ones(7680)])
        engine._sb_asr.transcribe_pcm_f32.side_effect = ["ストップ", "ストップという言葉"]
        with patch("duplex_kit.runtime.duplex_engine.Thread") as worker:
            worker.side_effect = lambda target, **kw: Mock(start=target)
            StreamingKVDuplexEngine._sample_overlap_stop(engine, session, state, 2)
            session.vocal_buffer.set_provisional_duck.assert_called_once_with(True, duck_gain=0.20)
            state.overlap_voiced_frames += 4
            StreamingKVDuplexEngine._sample_overlap_stop(engine, session, state, 2)
            session.vocal_buffer.set_provisional_duck.assert_called_with(False, duck_gain=0.55)
        engine._trigger_yield_and_handoff.assert_not_called()
        self.assertEqual(state.overlap_last_asr_text, "")

    def test_late_partial_cannot_affect_another_overlap(self):
        engine = Mock(active_input_mode="audio_stream")
        session = Mock(closed=False, state_lock=Lock(), generation_epoch=2)
        state = _StreamingKVState(overlap_active=True, overlap_voiced_frames=4,
                                  overlap_pcm_history=[torch.ones(7680)])
        engine._sb_asr.transcribe_pcm_f32.return_value = "ストップ"
        with patch("duplex_kit.runtime.duplex_engine.Thread") as worker:
            StreamingKVDuplexEngine._sample_overlap_stop(engine, session, state, 2)
            state.stop_probe = StopProbe()
            worker.call_args.kwargs["target"]()
        session.vocal_buffer.set_provisional_duck.assert_not_called()
