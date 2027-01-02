from dataclasses import replace
from threading import Lock
from unittest.mock import Mock, patch
import unittest

import torch

from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState
from duplex_kit.runtime.turn_policy import TurnPolicy, TurnProbeInput


class FrameTurnTests(unittest.TestCase):
    def setUp(self):
        self.engine = object.__new__(StreamingKVDuplexEngine)
        self.engine.active_input_mode = "audio_stream"
        self.engine.turn_eagerness = "medium"
        self.engine.turn_policy = TurnPolicy()
        self.engine.vap_detector = Mock()
        self.engine.vap_detector.snapshot.return_value = (0.6, 0.7, True)
        self.engine._launch_kv_prefetch_first_clause = Mock()
        self.state = _StreamingKVState(turn_active=True, turn_start_frame=1, turn_voiced_frames=20,
                                       last_frame_idx=23, turn_wait_probe_frame=21, turn_wait_probe_voiced=20,
                                       turn_silence_frames=2, turn_last_p_s=0.1)

    def tick(self):
        self.engine._check_frame_prefetch_locked(None, self.state, 1)

    def test_new_vap_without_another_probe_can_launch_once(self):
        self.engine.vap_detector.snapshot.return_value = (0.4, 0.5, True)
        self.tick()
        self.engine._launch_kv_prefetch_first_clause.assert_not_called()
        self.state.last_frame_idx += 1
        self.engine.vap_detector.snapshot.return_value = (0.6, 0.7, True)
        self.tick()
        self.assertTrue(self.state.spec_prefetch_in_flight)
        self.assertTrue(self.state.turn_active)
        self.assertFalse(self.state.speak_in_flight)
        self.tick()
        self.state.spec_prefetch_in_flight = False
        self.tick()
        self.engine._launch_kv_prefetch_first_clause.assert_called_once()

    def test_reject_stale_or_ineligible_wait(self):
        original = self.state
        for key, value in dict(turn_active=False, turn_silence_frames=0, stop_requested=True,
                               turn_probe_in_flight=True, overlap_sync_in_flight=True,
                               spec_prefetch_in_flight=True, spec_first_clause={}, speak_in_flight=True,
                               last_frame_idx=30, turn_voiced_frames=21, turn_wait_probe_frame=0).items():
            with self.subTest(key=key):
                self.state = replace(original, **{key: value})
                self.tick()
                self.engine._launch_kv_prefetch_first_clause.assert_not_called()

    def test_commit_wait_is_bounded_and_only_for_current_synthesis(self):
        state = _StreamingKVState(turn_active=True, turn_silence_frames=9,
                                  spec_prefetch_in_flight=True, spec_tts_epoch=4,
                                  spec_prefetch_epoch=4, last_frame_idx=100)
        waiting = self.engine._awaiting_first_audio
        self.assertTrue(waiting(state))
        self.assertFalse(waiting(replace(state, spec_prefetch_epoch=5)))
        self.assertFalse(waiting(replace(state, spec_first_clause={"spec": 4})))
        self.assertFalse(waiting(replace(state, turn_silence_frames=0)))
        state.last_frame_idx += 3
        self.assertFalse(waiting(state))

    def test_long_pause_threshold_uses_current_frame(self):
        self.state.turn_voiced_frames = self.state.turn_wait_probe_voiced = 95
        self.state.turn_silence_frames = 11
        self.tick()
        self.engine._launch_kv_prefetch_first_clause.assert_not_called()
        self.state.turn_silence_frames += 1
        self.state.last_frame_idx += 1
        self.tick()
        self.engine._launch_kv_prefetch_first_clause.assert_called_once()

    def recheck(self):
        self.engine._recheck_listening_turn_locked(self.session, self.state, 1, source="frame")

    def test_frame_recheck_commits_without_prefetched_audio(self):
        self.session = Mock(turn_eagerness="medium")
        self.engine._launch_kv_speak_stream = Mock()
        self.state.last_asr_text = "今日は晴れです"
        self.state.turn_last_p_s = .96
        self.engine.vap_detector.snapshot.return_value = (.35, .55, True)
        self.recheck()
        self.engine._launch_kv_speak_stream.assert_not_called()

        self.state.last_frame_idx += 1
        self.state.turn_silence_frames += 1
        self.engine.vap_detector.snapshot.return_value = (.6, .8, True)
        self.recheck()
        self.recheck()
        self.assertFalse(self.state.turn_active)
        self.assertTrue(self.state.speak_in_flight)
        self.session.pending_events.put.assert_called_once_with({"type": "asr_final", "text": "今日は晴れです"})
        self.engine._launch_kv_speak_stream.assert_called_once_with(
            self.session, 1, probe_ms=0.0, recent_bc=[], prefetched=None,
            silence_frames=3, user_transcript="今日は晴れです",
        )

    def test_screen_question_discards_speculative_reply(self):
        self.session = Mock(voice_screen=True)
        self.engine.kv_client = Mock()
        self.engine._launch_kv_speak_stream = Mock()
        self.state.last_asr_text = "この画面に出ているのは何？"
        self.state.spec_first_clause = {"spoken_text": "先読み"}
        self.engine._commit_listening_turn_locked(self.session, self.state, 1, probe_ms=0)
        self.session.pending_events.put.assert_called_once_with(
            {"type": "asr_final", "text": "この画面に出ているのは何？", "screen": True})
        self.engine.kv_client.turn_cancel.assert_called_once()
        self.engine._launch_kv_speak_stream.assert_not_called()
        self.assertIsNone(self.state.spec_first_clause)
        self.assertFalse(self.state.speak_in_flight)

    def test_voice_dismiss_uses_final_asr_without_playing_prefetch(self):
        self.session = Mock(agent_enabled=True, panel_open=True, voice_screen=True)
        self.engine.kv_client = Mock()
        self.engine._launch_kv_speak_stream = Mock()
        self.state.last_asr_text = "元に戻る。"
        self.engine._commit_listening_turn_locked(self.session, self.state, 1, probe_ms=0)
        self.session.pending_events.put.assert_called_once_with(
            {"type":"asr_final", "text":"元に戻る。", "panel_action":"dismiss"})
        self.engine.kv_client.turn_cancel.assert_called_once()
        self.engine._launch_kv_speak_stream.assert_not_called()

    def test_frame_recheck_protects_current_utterance(self):
        self.session = Mock(turn_eagerness="medium")
        self.engine._launch_kv_speak_stream = Mock()
        self.engine.vap_detector.snapshot.return_value = (.6, .8, True)
        original = replace(self.state, turn_last_p_s=.96)
        for override in (
            dict(turn_voiced_frames=21), dict(last_frame_idx=30), dict(turn_start_frame=22),
            dict(turn_silence_frames=1), dict(turn_wait_probe_vowel_stretch=True),
            dict(turn_probe_in_flight=True), dict(spec_prefetch_in_flight=True),
            dict(overlap_sync_in_flight=True), dict(stop_requested=True),
        ):
            with self.subTest(override=override):
                self.state = replace(original, **override)
                self.recheck()
                self.assertTrue(self.state.turn_active)
                self.engine._launch_kv_speak_stream.assert_not_called()

    def test_frame_recheck_preserves_narrative_pause(self):
        self.session = Mock(turn_eagerness="medium")
        self.engine._launch_kv_speak_stream = Mock()
        self.state.turn_voiced_frames = self.state.turn_wait_probe_voiced = 100
        self.state.turn_silence_frames = 18
        self.recheck()
        self.engine._launch_kv_speak_stream.assert_not_called()
        self.state.last_frame_idx += 1
        self.state.turn_silence_frames += 1
        self.recheck()
        self.engine._launch_kv_speak_stream.assert_called_once()


class Gemma12TextTests(unittest.TestCase):
    def setUp(self):
        self.policy = TurnPolicy(gemma12_text=True)
        self.pause = TurnProbeInput(
            p_w=.66, p_b=.08, p_s=.26, p_i=0, vap_p_now=.75, vap_p_fut=.59,
            vap_ready=True, voiced_frames=31, silence_frames=11, turn_age_frames=48,
            has_asr_text=True, has_fresh_bc_segment=False, bc_count=0,
            frames_since_last_bc=100,
        )

    def test_stalled_semantics_require_acoustic_shift(self):
        decide = self.policy.decide_listening_turn
        self.assertEqual(decide(self.pause, "medium").reason, "text_acoustic_handover")
        for changes in (dict(vap_ready=False), dict(vap_p_fut=.3), dict(silence_frames=7),
                        dict(has_asr_text=False), dict(p_i=.9), dict(voiced_frames=100)):
            self.assertEqual(decide(replace(self.pause, **changes), "medium").action, "WAIT")
        self.assertEqual(TurnPolicy().decide_listening_turn(self.pause, "medium").action, "WAIT")

    def test_incomplete_phrase_and_clear_question(self):
        p = replace(self.pause, p_s=.99, p_w=.01, p_b=0, silence_frames=2, vap_p_fut=.66)
        self.assertEqual(self.policy.decide_listening_turn(p, "medium").action, "WAIT")
        self.assertEqual(self.policy.decide_listening_turn(replace(p, vap_p_fut=.85), "medium").action, "SPEAK")

    def test_reading_pause_with_prefetched_answer(self):
        p = replace(self.pause, p_s=1, p_w=0, p_b=0, voiced_frames=500, turn_age_frames=700,
                    silence_frames=16, vap_p_fut=.85, first_clause_ready=True)
        self.assertEqual(self.policy.decide_listening_turn(p, "medium").action, "WAIT")
        self.assertEqual(self.policy.decide_listening_turn(replace(p, silence_frames=20), "medium").action, "SPEAK")


class StreamingAudioTests(unittest.TestCase):
    def setUp(self):
        self.policy = TurnPolicy()
        self.pause = TurnProbeInput(
            p_w=1, p_b=0, p_s=0, p_i=0, vap_p_now=.85, vap_p_fut=.78,
            vap_ready=True, voiced_frames=50, silence_frames=7, turn_age_frames=60,
            has_asr_text=False, has_fresh_bc_segment=True, bc_count=0,
            frames_since_last_bc=100, audio_stream=True,
        )

    def action(self, **changes):
        return self.policy.decide_listening_turn(replace(self.pause, **changes), "medium").action

    def test_silent_encoder_wait(self):
        self.assertEqual(self.action(), "SPEAK")
        self.assertEqual(self.action(silence_frames=6), "WAIT")
        self.assertEqual(self.action(audio_stream=False), "WAIT")
        self.assertEqual(self.action(vap_ready=False), "WAIT")
        self.assertEqual(self.action(p_i=1, p_w=0), "WAIT")
        self.assertEqual(self.action(vap_p_now=.2, silence_frames=13), "SPEAK")

    def test_listener_can_prepare_early_without_taking_the_floor(self):
        args = dict(voiced_frames=100, silence_frames=7, p_w=.98, p_b=0, p_s=.02,
                    is_text_only=False, vap_ready=True, vap_p_fut=.3)
        self.assertFalse(self.policy.should_prefetch_first_clause(**args))
        self.assertTrue(self.policy.should_prefetch_first_clause(**args, listener_reacted=True))
        self.assertEqual(self.action(voiced_frames=100, silence_frames=7, first_clause_ready=True), "WAIT")

    def test_ready_clause_shortens_sustained_wait_without_cutting_short_pauses(self):
        for length, boundary in ((50, 9), (100, 12)):
            base = dict(voiced_frames=length, vap_p_now=.2, vap_p_fut=.3, first_clause_ready=True)
            self.assertEqual(self.action(**base, silence_frames=boundary - 1), "WAIT")
            self.assertEqual(self.action(**base, silence_frames=boundary), "SPEAK")
            self.assertEqual(self.action(**base, silence_frames=boundary, vowel_stretch=True), "WAIT")
            self.assertEqual(self.action(**base, silence_frames=boundary, p_i=.9), "WAIT")

    def test_narrative_pause(self):
        self.assertEqual(self.action(voiced_frames=100, silence_frames=14), "WAIT")
        self.assertEqual(self.action(voiced_frames=100, silence_frames=19), "SPEAK")
        self.assertEqual(self.action(voiced_frames=100, silence_frames=16, p_s=.46, p_w=.51), "WAIT")

    def test_acoustic_continuer(self):
        args = dict(voiced=100, silence=3, since_bc=150, count=0,
                    p_s=.01, p_i=0, vap_now=.7, vap_future=.6, eagerness="medium")
        self.assertTrue(self.policy.acoustic_continuer(**args))
        for override in (dict(voiced=20), dict(since_bc=50), dict(vap_future=.1),
                         dict(p_s=.9), dict(silence=0), dict(count=1)):
            self.assertFalse(self.policy.acoustic_continuer(**(args | override)))

    def test_prefetch_waits_for_boundary(self):
        args = dict(voiced_frames=40, silence_frames=2, p_s=.01, p_w=.99,
                    p_b=0, is_text_only=False, vap_ready=True, vap_p_fut=.8)
        self.assertTrue(self.policy.should_prefetch_first_clause(**args))
        for override in (dict(silence_frames=0), dict(voiced_frames=100), dict(vap_p_fut=.25)):
            self.assertFalse(self.policy.should_prefetch_first_clause(**(args | override)))

    def test_overlap_honors_model_even_for_stop_words(self):
        for text, action in (
            ("ストップ。", "YIELD"), ("ストップ。", "CONTINUE"),
            ("うん、なるほど。", "CONTINUE"),
        ):
            engine = Mock(active_input_mode="audio_stream", vap_detector=None, turn_policy=self.policy)
            engine.kv_client.overlap_push_probe.return_value = dict(probed=True, n_rows=1, action=action, p_y=float(action == "YIELD"))
            engine._sb_asr.transcribe_pcm_f32.return_value = text
            session = Mock(state_lock=Lock(), closed=False, generation_epoch=1, overlap_events=[])
            session.vocal_buffer.get_current_and_remaining_text.return_value = ("まずは", "京都です")
            state = _StreamingKVState(overlap_active=True, overlap_voiced_frames=3,
                                      overlap_silence_frames=6, overlap_pcm_history=[torch.ones(5760)])
            StreamingKVDuplexEngine._launch_kv_overlap_probe(
                engine, session, state, None, 1, is_first=False, user_finished=True
            )
            session.overlap_thread.join(timeout=5)
            self.assertEqual(session.overlap_events[-1]["action"], action)
            if action == "YIELD":
                engine._trigger_yield_and_handoff.assert_called_once_with(session, state, reason="YIELD")
            else:
                engine._trigger_yield_and_handoff.assert_not_called()

    def test_gemma12_skips_repeated_backchannel_before_synthesis(self):
        engine = Mock(turn_policy=TurnPolicy(gemma12_text=True))
        session = Mock(state_lock=Lock())
        session.vocal_buffer.is_speaking = False
        state = _StreamingKVState(turn_active=True, turn_bc_texts=["はい", "ええ"])
        with patch("duplex_kit.runtime.duplex_engine.Thread") as thread:
            StreamingKVDuplexEngine._launch_kv_backchannel(
                engine, session, state, 1, pregenerated_text="ええ"
            )
            thread.call_args.kwargs["target"]()
        engine._synthesize_backchannel_wav.assert_not_called()
        self.assertFalse(state.bc_in_flight)

    def test_backchannel_rechecks_pause_before_enqueue(self):
        engine = Mock(vap_detector=None)
        engine.config.backchannel_gain = .72
        engine._synthesize_backchannel_wav.return_value = torch.ones(1920)
        session = Mock(state_lock=Lock(), closed=False, generation_epoch=1)
        session.vocal_buffer.is_speaking = False
        state = _StreamingKVState(turn_active=True, last_frame_idx=100, turn_silence_frames=3)

        def schedule():
            with patch("duplex_kit.runtime.duplex_engine.Thread") as thread:
                StreamingKVDuplexEngine._launch_kv_backchannel(
                    engine, session, state, 1, pregenerated_text="はい", bc_tier="neutral"
                )
                return thread.call_args.kwargs["target"]

        expired = schedule()
        state.last_frame_idx += 5
        expired()
        resumed = schedule()
        state.turn_voiced_frames += 1
        resumed()
        session.vocal_buffer.enqueue_clause_waveform.assert_not_called()
        self.assertFalse(state.bc_in_flight)
        self.assertEqual(state.last_bc_frame, -100)
        self.assertEqual(state.turn_bc_texts, [])
        schedule()()
        session.vocal_buffer.enqueue_clause_waveform.assert_called_once()
        self.assertEqual(state.last_bc_frame, 105)
        self.assertEqual(state.turn_bc_texts, ["はい"])
