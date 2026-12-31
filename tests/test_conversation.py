import unittest
from unittest.mock import Mock

from duplex_kit.runtime.conversation import ConversationState
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState


class ConversationTests(unittest.TestCase):
    def test_revision_and_source_change(self):
        state = ConversationState()
        source = (False, 2)
        state.observe(source, "試験に受かった")
        self.assertFalse(state.cue)
        state.observe(source, "試験に受かったんだ")
        self.assertEqual(state.cue, "おおっ")
        state.observe(source, "試験に落ちた")
        self.assertFalse(state.cue)
        self.assertEqual(state.observe((True, 12), "試験に落ちた"), "")

    def test_overlap_thought_is_rate_limited(self):
        engine = Mock(split_brain_enabled=True)
        st = _StreamingKVState(last_frame_idx=20)
        for _ in range(3):
            StreamingKVDuplexEngine._observe_speech(
                engine, Mock(), st, 1, "もっと詳しく教えて", overlap=True)
        engine.thinker.submit_provisional.assert_called_once()
        self.assertTrue(engine.thinker.submit_provisional.call_args.kwargs["idle_only"])
        engine._launch_kv_backchannel.assert_not_called()
