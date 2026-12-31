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

    def test_throttle_tracks_live_overlap(self):
        engine = object.__new__(StreamingKVDuplexEngine)
        engine.lookahead_throttle_sec = 3.5
        st = _StreamingKVState(last_frame_idx=40)
        session = Mock(closed=False, generation_epoch=1, _streaming_kv_state=st)
        session.vocal_buffer.buffered_turn_seconds = 0.6
        throttle = engine._make_lookahead_throttle_fn(session, 1)
        self.assertFalse(throttle())
        st.overlap_active = True
        self.assertTrue(throttle())
        session.generation_epoch += 1
        self.assertFalse(throttle())

    def test_feedback_and_resume(self):
        from duplex_kit.runtime.conversation import reaction_plan
        state = ConversationState()
        state.feedback("えっ？", 12)
        self.assertEqual(state.style, "gentle")
        self.assertEqual(state.horizon(2, 14, False), 0.85)
        self.assertEqual(state.horizon(2, 40, False), 2)
        plan = reaction_plan("ちなみに無料ですか？", "一つ目", "二つ目")
        self.assertIn("一つ目", plan)
        self.assertIn("未発話", plan)
        self.assertIn("二つ目", plan)
        self.assertFalse(reaction_plan("止めて", "一つ目", "二つ目"))

    def test_completion_waits_for_personal_pause(self):
        state = ConversationState()
        state.observe((False, 3), "ほら音声を文字にするやつ、なんだっけ")
        self.assertFalse(state.completion(2, "medium"))
        self.assertEqual(state.completion(3, "medium"), "音声認識？")
        self.assertFalse(state.completion(6, "low"))
        state.resumed(11)
        self.assertFalse(state.completion(3, "medium"))
        self.assertEqual(state.completion(5, "medium"), "音声認識？")
        state.observe((False, 3), "音声を文字にするやつ、なんだっけ、思い出した")
        self.assertFalse(state.completion(6, "medium"))

    def test_model_candidate_must_match_context(self):
        from duplex_kit.llm.thought_board import parse_thought_board
        state = ConversationState()
        text = "東京の赤い塔の名前なんだっけ"
        state.observe((False, 1), text)
        board = parse_thought_board("[candidate] 東京タワー\n[intent] recall", transcript=text)
        state.suggest(text, "長文です。")
        self.assertFalse(state.completion(4, "medium"))
        state.suggest(board.transcript, board.candidate)
        self.assertEqual(state.completion(4, "medium"), "東京タワー？")
        state.observe((False, 1), "大阪の塔の名前なんだっけ")
        self.assertFalse(state.completion(4, "medium"))

    def test_clarification_checks_units_and_order(self):
        from duplex_kit.runtime.conversation import clarification
        self.assertTrue(clarification("500円以上で300円以下"))
        self.assertFalse(clarification("300円以上で500円以下"))
        self.assertFalse(clarification("500円以上で3人以下"))
