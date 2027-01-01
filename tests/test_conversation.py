import unittest
from unittest.mock import Mock

from duplex_kit.runtime.conversation import ConversationState
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState


class ConversationTests(unittest.TestCase):
    def test_preference_direction(self):
        from duplex_kit.llm.listener import preference_intent
        self.assertEqual(preference_intent("箱根がいいね。そこを詳しく教えて"), "select")
        self.assertEqual(preference_intent("箱根はいまいちだな"), "reject")
        self.assertEqual(preference_intent("箱根じゃなくて鎌倉がいいね"), "switch")
        self.assertEqual(preference_intent("うんうん、なるほど"), "")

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
        from duplex_kit.llm.listener import reaction_context
        state = ConversationState()
        state.feedback(12, style="gentle")
        self.assertEqual(state.style, "gentle")
        self.assertEqual(state.horizon(2, 14, False), 0.85)
        self.assertEqual(state.horizon(2, 40, False), 2)
        plan = reaction_context("一つ目", "二つ目", "手順を三つ")
        self.assertIn("手順を三つ", plan)
        self.assertIn("一つ目", plan)
        self.assertIn("二つ目", plan)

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

    def test_numbered_choice_uses_only_heard_options(self):
        from duplex_kit.llm.listener import unpresented_choice
        self.assertTrue(unpresented_choice("あん1がいいね。", "週末の"))
        self.assertTrue(unpresented_choice("案２にします", "案1は箱根です"))
        self.assertFalse(unpresented_choice("案1がいいね", "一つ目は箱根です"))
        self.assertFalse(unpresented_choice("箱根がいいね", "まずは箱根"))
        self.assertFalse(unpresented_choice("案1を教えて", ""))

    def test_final_transcript_probe_without_new_audio_rows(self):
        from threading import Lock
        from duplex_kit.llm.streaming_kv_brain import StreamingKVBrain

        brain = object.__new__(StreamingKVBrain)
        brain._lock = Lock()
        brain.overlap_active = brain.support_stream = True
        brain.pos1, brain._seq_ovl = 10, 1
        brain._remaining_seq1 = lambda: 1024
        brain.probe_tokens = brain.feedback_prefix = [7]
        brain._feeder = Mock()
        brain._feeder.push_and_sync.return_value = (10, 0, {})
        brain.profile = Mock(user_suffix="end", assistant_prefix="assistant", thought_suppress_prefix="",
                             assistant_suffix="end", user_prefix="user")
        brain.profile.audio_close.return_value = "audio_end"
        brain.profile.calibration.overlap_int_threshold = 0.6
        brain.driver = Mock()
        brain.driver.tokenize.return_value = [7]
        brain.driver.decode_tokens.return_value = 13
        brain.overlap_tags = dict(C=1, H=2, Y=3, T=4)
        brain.feedback_styles = {"": 5, "gentle": 6}
        for tag, expected in [(1, "CONTINUE"), (4, "STEER"), (3, "YIELD")]:
            brain.driver.get_logits_subset.side_effect = [
                {i: 10 if i == tag else 0 for i in range(1, 5)}, {5: 0, 6: 10}]
            result = brain.overlap_push_probe(user_finished=True, final_transcript="ちなみに無料ですか？")
            self.assertEqual(result["action"], expected)
            self.assertEqual(result["style"], "" if tag == 3 else "gentle")
            brain.driver.seq_rm.assert_called_with(1, 10, -1)
        boundary, data, suffix = brain.driver.tokenize.call_args_list[-3:]
        self.assertIn("audio_endendassistant[H]enduser", boundary.args[0])
        self.assertIn("ちなみに無料ですか？", data.args[0])
        self.assertFalse(data.kwargs["parse_special"])
        self.assertTrue(suffix.kwargs["parse_special"])

        brain._feeder.push_and_sync.return_value = (10, 1, {})
        brain.driver.get_logits_subset.side_effect = [{1: 0, 2: 10, 3: 0, 4: 0}]
        result = brain.overlap_push_probe(partial_transcript="あの")
        self.assertEqual(result["action"], "HOLD")
        self.assertIn("途中までの発話", brain.driver.tokenize.call_args_list[-2].args[0])

        brain.driver.get_logits_subset.side_effect = RuntimeError("probe failed")
        brain.driver.seq_rm.reset_mock()
        with self.assertRaises(RuntimeError):
            brain.overlap_push_probe(user_finished=True, final_transcript="新しい話題")
        brain.driver.seq_rm.assert_called_once_with(1, 10, -1)
        self.assertEqual(brain.pos1, 10)

    def test_same_question_preserves_model_action(self):
        for action in ("CONTINUE", "STEER"):
            with self.subTest(action=action):
                self._check_question_action(action)

    def test_overlap_uses_first_voiced_frame_not_queued_clause(self):
        for onset in ("", "まずは"):
            with self.subTest(onset=onset):
                self._check_question_action("CONTINUE", onset=onset)

    def _check_question_action(self, action, onset=None):
        from threading import Lock
        import torch
        engine = Mock(active_input_mode="audio_stream", vap_detector=None)
        engine.kv_client.overlap_push_probe.return_value = dict(probed=True, n_rows=0, action=action, style="gentle")
        engine._sb_asr.transcribe_pcm_f32.return_value = "ちなみに無料ですか？"
        session = Mock(state_lock=Lock(), closed=False, generation_epoch=1, overlap_events=[])
        session.vocal_buffer.is_held = False
        session.vocal_buffer.buffered_turn_seconds = 0.4
        session.current_planned_assistant_text = "まずは設定します。次に保存します。"
        session.vocal_buffer.get_playback_status.return_value = {
            "spoken_text": "まずは設", "unplayed_text": "定します。",
        }
        state = _StreamingKVState(overlap_active=True, overlap_voiced_frames=4,
                                  overlap_onset_spoken_text=onset,
                                  overlap_silence_frames=6, overlap_pcm_history=[torch.ones(7680)])
        StreamingKVDuplexEngine._launch_kv_overlap_probe(
            engine, session, state, None, 1, is_first=onset is not None, user_finished=True)
        session.overlap_thread.join(timeout=5)
        if onset is not None:
            engine.kv_client.overlap_begin.assert_called_once_with(
                ai_spoken=onset, ai_remaining=session.current_planned_assistant_text[len(onset):])
        self.assertEqual(session.overlap_events[-1]["action"], action)
        self.assertEqual(state.conversation.style, "gentle")
        self.assertEqual(engine.kv_client.overlap_push_probe.call_args.kwargs["final_transcript"], "ちなみに無料ですか？")
        if action == "STEER":
            engine._launch_kv_planner_reaction_merge.assert_called_once()
        else:
            engine._launch_kv_planner_reaction_merge.assert_not_called()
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
        from duplex_kit.llm.listener import response_memo
        self.assertEqual(response_memo(state, 5, "メモ"), "メモ")
        state.reacted = True
        self.assertIn("後半", response_memo(state, 5, ""))
        self.assertEqual(response_memo(state, 6, "メモ"), "メモ")
        state.clarification = "どちらの日付ですか？"
        self.assertIn(state.clarification, response_memo(state, 5, ""))
        self.assertEqual(response_memo(state, 6, "メモ"), "メモ")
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
