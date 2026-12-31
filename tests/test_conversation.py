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
        state.observe(source, "試験に受かった")
        state.observe(source, "試験に受かったら")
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

    def test_auto_uses_only_within_turn_pauses(self):
        state = ConversationState()
        for _ in range(4):
            state.resumed(20)
        self.assertEqual(state.eagerness("auto"), "medium")
        for _ in range(4):
            state.resumed(7)
        self.assertEqual(state.eagerness("auto"), "low")
        self.assertEqual(state.eagerness("high"), "high")
        for _ in range(12):
            state.resumed(2)
        self.assertEqual(state.eagerness("auto"), "high")

    def test_live_interjection_revalidates_asr_before_playout(self):
        from threading import Lock
        from unittest.mock import patch
        import torch
        from duplex_kit.runtime.turn_policy import TurnPolicy

        engine = object.__new__(StreamingKVDuplexEngine)
        engine.enable_listening_backchannel = True
        engine.split_brain_enabled = False
        engine.turn_policy = TurnPolicy()
        engine.vap_detector = None
        engine.config = Mock(backchannel_gain=0.72)
        engine._synthesize_backchannel_wav = Mock(return_value=torch.ones(1920))
        session = Mock(state_lock=Lock(), closed=False, generation_epoch=1, turn_eagerness="medium")
        session.vocal_buffer.is_speaking = False
        for correction in (True, False):
            st = _StreamingKVState(turn_active=True, turn_voiced_frames=20, last_frame_idx=20)
            with patch("duplex_kit.runtime.duplex_engine.Thread") as worker:
                engine._observe_speech(session, st, 1, "試験に合格した")
                worker.assert_not_called()
                engine._observe_speech(session, st, 1, "試験に合格したんだ")
                play = worker.call_args.kwargs["target"]
                st.turn_voiced_frames += 1
                if correction:
                    engine._observe_speech(session, st, 1, "試験に落ちた")
                play()
                self.assertEqual(st.conversation.reacted, not correction)
        session.vocal_buffer.enqueue_clause_waveform.assert_called_once()
        self.assertEqual(st.turn_bc_texts, ["おおっ"])

    def test_short_audio_without_kv_row_can_steer(self):
        from threading import Lock
        import torch
        engine = Mock(active_input_mode="audio_stream", vap_detector=None)
        engine.kv_client.overlap_push_probe.return_value = dict(probed=False, n_rows=0)
        engine._sb_asr.transcribe_pcm_f32.return_value = "ちなみに無料ですか？"
        session = Mock(state_lock=Lock(), closed=False, generation_epoch=1, overlap_events=[])
        session.vocal_buffer.is_held = False
        session.vocal_buffer.buffered_turn_seconds = 0.4
        session.vocal_buffer.get_current_and_remaining_text.return_value = ("まずは", "設定します")
        state = _StreamingKVState(overlap_active=True, overlap_voiced_frames=4,
                                  overlap_silence_frames=6, overlap_pcm_history=[torch.ones(7680)])
        StreamingKVDuplexEngine._launch_kv_overlap_probe(
            engine, session, state, None, 1, is_first=False, user_finished=True)
        session.overlap_thread.join(timeout=5)
        self.assertEqual(session.overlap_events[-1]["action"], "STEER")
        engine._launch_kv_planner_reaction_merge.assert_called_once()
        engine._trigger_yield_and_handoff.assert_not_called()
