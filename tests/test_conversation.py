import unittest
from unittest.mock import Mock

from duplex_kit.runtime.conversation import ConversationState
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState


class ConversationTests(unittest.TestCase):
    def test_revision_and_source_change(self):
        state = ConversationState()
        source = (False, 2)
        state.observe(source, "試験に受かった")
        state.listener_frame = 10
        state.observe(source, "試験に受かったんだ")
        self.assertTrue(state.current(source, "試験に受かった", 12))
        self.assertFalse(state.current(source, "試験に受かった", 25))
        state.observe(source, "試験に落ちた")
        self.assertFalse(state.current(source, "試験に受かった", 13))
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

    def test_listener_protocol(self):
        from duplex_kit.llm.listener import parse_listener_output
        for raw in ("W", "R|", "C|<tag>", "X|え", "Q|x\ny", "R|" + "あ"*17):
            self.assertIsNone(parse_listener_output(raw))
        for tag in "RCQ":
            self.assertEqual(parse_listener_output(tag + "|任意の語"), (tag, "任意の語"))

    def test_listener_cannot_delay_next_turn_or_wait_indefinitely(self):
        state = ConversationState(source=(False, 1), listener_frame=20)
        self.assertTrue(state.defer_reply(1, 21, 1))
        self.assertFalse(state.defer_reply(1, 27, 2))
        self.assertFalse(state.defer_reply(2, 21, 1))
        state.synthesizing = True
        self.assertTrue(state.defer_reply(1, 29, 8))
        self.assertFalse(state.defer_reply(1, 35, 8))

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
        engine.split_brain_enabled = True
        engine.thinker = Mock()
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
                engine.thinker.submit_listener.call_args.args[1]("R|おおっ")
                play = worker.call_args.kwargs["target"]
                st.turn_voiced_frames += 1
                st.last_frame_idx += 6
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

    def test_listener_uses_idle_worker_without_mutating_thought_board(self):
        from duplex_kit.llm.thought_board import SplitBrainThinker
        from threading import Event

        release = Event()
        started = Event()

        def model(**kwargs):
            started.set()
            release.wait(2)
            yield "C|候補？"

        brain = Mock(model_name="test")
        brain.think_chat_stream.side_effect = model
        thinker = SplitBrainThinker(in_process_brain=brain)
        self.addCleanup(thinker.close)
        values = []
        self.assertTrue(thinker.submit_listener("発話途中", values.append))
        self.assertTrue(started.wait(1))
        self.assertFalse(thinker.submit_listener("後続", values.append))
        release.set()
        self.assertTrue(thinker.wait_for_idle(2))
        self.assertEqual(values, ["C|候補？"])
        self.assertIsNone(thinker.board_mgr.provisional_board)
        self.assertTrue(brain.think_chat_stream.call_args.kwargs["listener"])
        self.assertFalse(brain.think_chat_stream.call_args.kwargs["enable_thinking"])

    def test_clarification_is_grounded_in_playout_and_scoped_to_one_turn(self):
        state = ConversationState()
        state.observe((False, 5), "予定を変更したい")
        self.assertEqual(state.response_memo(5, "メモ"), "メモ")
        state.clarification = "どちらの日付ですか？"
        self.assertIn(state.clarification, state.response_memo(5, ""))
        self.assertEqual(state.response_memo(6, "メモ"), "メモ")
        state.observe((False, 6), "新しい話題")
        self.assertFalse(state.clarification)

    def test_live_cases_do_not_change_default_suite(self):
        from benchmarks.suite.cases import ALL_CASES, CASES_BY_ID, LISTENER_CASES
        self.assertEqual(len(LISTENER_CASES), 4)
        for case in LISTENER_CASES:
            self.assertNotIn(case, ALL_CASES)
            self.assertEqual(CASES_BY_ID[case.case_id], case)

    def test_punctuation_reaches_model_but_does_not_cancel_prefix(self):
        engine = Mock(split_brain_enabled=True, enable_listening_backchannel=True)
        st = _StreamingKVState(turn_active=True, turn_voiced_frames=20, last_frame_idx=25)
        text = "あの現象の名前は？"
        StreamingKVDuplexEngine._observe_speech(engine, Mock(), st, 1, text)
        self.assertEqual(engine.thinker.submit_listener.call_args.args[0], text)
        self.assertEqual(st.conversation.listener_text, text[:-1])
        st.conversation.observe((False, 0), "あの現象の名前は、という話で")
        self.assertTrue(st.conversation.current((False, 0), st.conversation.listener_text, 27))

    def test_stale_listener_callback_does_not_start_tts(self):
        from threading import Lock
        engine = Mock(split_brain_enabled=True, enable_listening_backchannel=True)
        st = _StreamingKVState(turn_active=True, turn_voiced_frames=20, last_frame_idx=25)
        session = Mock(generation_epoch=1, closed=False, state_lock=Lock())
        StreamingKVDuplexEngine._observe_speech(engine, session, st, 1, "話の途中の認識結果")
        session.generation_epoch += 1
        engine.thinker.submit_listener.call_args.args[1]("C|候補？")
        engine._offer_interjection.assert_not_called()
