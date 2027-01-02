"""
Unit tests for Full-Duplex Planner + Whiteboard [plan] + Talker lookahead throttling
and 2-phase reaction bridge / plan merge.
"""

from __future__ import annotations

import threading
import time
from typing import Dict, List, Optional, Tuple
import unittest

import torch

from duplex_kit.audio.prosody_lite import ProsodySnapshot
from duplex_kit.config import DuplexKitConfig
from duplex_kit.llm.kv_driver import BaseKVDriver, KVInputMode, KVModelCapabilities
from duplex_kit.llm.kv_profiles import resolve_model_profile
from duplex_kit.llm.streaming_kv_brain import StreamingKVBrain
from duplex_kit.llm.thought_board import (
    BoardStateManager,
    SplitBrainThinker,
    ThoughtBoard,
    parse_thought_board,
)
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine, _StreamingKVState
from duplex_kit.runtime.turn_policy import TurnPolicy, TurnProbeInput
from duplex_kit.tts.zero_shot_tts import ProceduralFormantTTSBackend


class _FakeKVDriver(BaseKVDriver):
    """Minimal deterministic KV driver for testing seq_rm rollback, throttling, and 2-phase merge."""

    def __init__(self, scripted_replies: Optional[List[str]] = None) -> None:
        self._vocab: Dict[str, int] = {"<eos>": 0}
        self._id_to_piece: Dict[int, str] = {0: ""}
        self._next_id = 1
        self._scripted: List[str] = list(scripted_replies or [])
        self._current_gen_tokens: List[int] = []
        self._seq_rm_calls: List[Tuple[int, int, int]] = []
        self._decoded_texts: List[Tuple[int, int, str]] = []

    def set_scripted_replies(self, replies: List[str]) -> None:
        self._scripted = list(replies)
        self._current_gen_tokens.clear()

    def _intern(self, piece: str) -> int:
        if piece not in self._vocab:
            tid = self._next_id
            self._next_id += 1
            self._vocab[piece] = tid
            self._id_to_piece[tid] = piece
        return self._vocab[piece]

    def capabilities(self) -> KVModelCapabilities:
        return KVModelCapabilities(
            sample_rate=16000,
            supports_audio_stream=False,
            supports_partial_rollback=True,
            n_vocab=65536,
            n_embd=256,
            architecture="gemma4",
            model_name="fake-gemma4",
            chat_template="",
            default_media_marker="",
            driver_name="fake",
            input_mode=KVInputMode.TEXT_ONLY,
        )

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> List[int]:
        if not text:
            return []
        # Character-level tokenization so every punctuation mark is a clean token boundary
        return [self._intern(ch) for ch in text]

    def token_to_piece(self, token_id: int) -> str:
        return self._id_to_piece.get(token_id, "")

    def token_to_bytes(self, token_id: int) -> bytes:
        return self.token_to_piece(token_id).encode("utf-8")

    def is_eog(self, token_id: int) -> bool:
        return token_id == 0

    def memory_clear(self) -> None:
        return

    def seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        self._seq_rm_calls.append((seq_id, p0, p1))
        return True

    def decode_tokens(
        self,
        tokens: List[int],
        start_pos: int,
        seq_id: int,
        need_last_logit: bool = False,
    ) -> int:
        txt = "".join(self.token_to_piece(t) for t in tokens)
        self._decoded_texts.append((seq_id, start_pos, txt))
        if need_last_logit and (len(tokens) > 1 or not self._current_gen_tokens) and self._scripted:
            nxt = self._scripted.pop(0)
            self._current_gen_tokens = self.tokenize(nxt) + [0]
        return start_pos + len(tokens)

    def get_logits_subset(self, token_ids: List[int]) -> Dict[int, float]:
        return {tid: 0.0 for tid in token_ids}

    def sample_next(self, temperature: float = 0.35, top_k: int = 24) -> int:
        if self._current_gen_tokens:
            return self._current_gen_tokens.pop(0)
        return 0

    def audio_begin(self, seq_id: int, start_pos: int, step_ms: int, audio_open_prefix: str = "") -> int:
        return start_pos

    def audio_push_and_sync(self, seq_id: int, pcm_f32_bytes: bytes, current_pos: int) -> Tuple[int, int]:
        return current_pos, 0

    def audio_end(self, seq_id: int) -> None:
        return

    def close(self) -> None:
        return


class TestPlannerWhiteboardDuplex(unittest.TestCase):
    def test_parse_thought_board_with_plan(self) -> None:
        raw = (
            "[facts] 案1は箱根温泉で新宿からロマンスカー85分\n"
            "[steer] 案2をスキップし案1の詳細手順を前倒しで説明\n"
            "[plan]\n"
            "① 案1（箱根温泉）の紹介 [完了]\n"
            "② 案2との比較 [スキップ]\n"
            "③ 案1のアクセスと手順 [前倒し]\n"
        )
        board = parse_thought_board(raw, board_mode="replan", epoch=1, turn_id=2, revision=3)
        self.assertTrue(board.has_active_plan)
        self.assertTrue(board.has_active_steer)
        self.assertTrue(board.has_active_facts)
        self.assertEqual(board.board_mode, "replan")
        self.assertIn("スキップ", board.plan)
        self.assertIn("前倒し", board.plan)
        directive = board.to_plan_directive()
        self.assertIn("方針:", directive)
        self.assertIn("新プラン:", directive)
        self.assertIn("要点:", directive)
        ui = board.to_ui_dict()
        self.assertEqual(ui["board_mode"], "replan")
        self.assertTrue(ui["has_active_plan"])

    def test_board_state_manager_plan_version(self) -> None:
        mgr = BoardStateManager()
        mgr.begin_user_turn()
        b1 = parse_thought_board("[plan]\n① 案1 [発話中]\n② 案2 [予定]", epoch=0, turn_id=1, revision=1, board_mode="plan")
        self.assertTrue(mgr.try_apply_plan(b1))
        self.assertEqual(mgr.plan_version, 1)
        b2 = parse_thought_board(
            "[plan]\n① 案1 [完了]\n② 案2 [スキップ]\n③ 案1詳細 [前倒し]",
            epoch=0,
            turn_id=1,
            revision=2,
            board_mode="replan",
        )
        self.assertTrue(mgr.try_apply_plan(b2))
        self.assertEqual(mgr.plan_version, 2)
        self.assertEqual(mgr.active_plan_board.board_mode, "replan")

    def test_thinker_replan_async_completion(self) -> None:
        class _FakeBrain:
            model_name = "fake-planner"
            _think_abort_event = threading.Event()

            def think_chat_stream(self, messages, max_tokens=120, temperature=0.1, enable_thinking=False, think_max_tokens=0):
                yield (
                    "[facts] 案1は箱根で移動が楽\n"
                    "[steer] 案2比較を省いて案1の詳細を話す\n"
                    "[plan]\n"
                    "① 案1提示 [完了]\n"
                    "② 案2比較 [スキップ]\n"
                    "③ 案1の詳細手順 [前倒し]\n"
                )

        received: List[ThoughtBoard] = []
        thinker = SplitBrainThinker(
            in_process_brain=_FakeBrain(),
            enable_thinking=True,
            on_plan=lambda b: received.append(b),
        )
        try:
            thinker.begin_user_turn()
            rev, done_ev, holder = thinker.submit_replan(
                user_reaction="案1がいいね！",
                ai_spoken="おすすめが3案あって、案1は箱根です。",
                ai_remaining="案2は軽井沢で、",
            )
            self.assertGreater(rev, 0)
            self.assertTrue(done_ev.wait(timeout=3.0))
            self.assertIsNotNone(holder[0])
            self.assertEqual(holder[0].board_mode, "replan")
            self.assertIn("スキップ", holder[0].plan)
            self.assertEqual(len(received), 1)
        finally:
            thinker.close()

    def test_agent_frame_uses_dedicated_vision_sequence(self):
        from unittest.mock import Mock
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(driver=driver, mmproj_path="fake-mmproj.gguf", enable_think_seq=True,
                                 profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
                                 enable_prosody=False)
        brain.supports_vision = True
        driver.image_rgb = Mock(side_effect=lambda seq, pos, *rest: pos + 24)
        driver.set_scripted_replies(["画面の説明"])
        try:
            self.assertEqual(brain.n_ctx, 16384)
            self.assertEqual(brain.n_ctx_seq, 4096)
            start = brain.pos0
            stream = brain.think_chat_stream([{"role":"user", "content":"説明"}],
                                              enable_thinking=False, image_rgb=(bytes(12), 2, 2))
            first = next(stream)
            brain._think_abort_event.set()
            reply = first + "".join(stream)
            self.assertIn("画面の説明", reply)
            self.assertEqual(driver.image_rgb.call_args.args[0], 3)
            self.assertEqual(brain.pos0, start)
            self.assertEqual(brain._think.pos, 0)
            self.assertEqual(brain._vision.pos, brain._vision.system_pos)
            brain._think_abort_event.clear()
            driver.set_scripted_replies(["もう一度説明します"])
            stream = brain.think_chat_stream(
                [{"role": "user", "content": "説明"}],
                enable_thinking=False, image_rgb=(bytes(12), 2, 2),
            )
            next(stream)
            brain.cancel_vision()
            self.assertEqual(list(stream), [])
            self.assertFalse(brain._think_abort_event.is_set())
            self.assertEqual(brain._vision.pos, brain._vision.system_pos)
        finally:
            brain.close()

    def test_talker_throttling_rollback_and_2phase_merge(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=3,
            enable_think_seq=True,
            enable_prosody=False,
        )
        # Scripted outputs (set after reset_session):
        # 1) turn_speak_stream: 2 clauses ("案1は箱根です。" + "案2は軽井沢です。")
        # 2) turn_reaction_bridge: "案1ですね！"
        # 3) turn_plan_continue_stream: "では箱根への行き方を詳しく説明しますね。」"
        driver.set_scripted_replies(
            [
                "案1は箱根です。案2は軽井沢です。」",
                "案1ですね！」",
                "では箱根への行き方を詳しく説明しますね。」",
            ]
        )
        # Simulate user turn open
        brain.turn_audio_open = True
        brain.pos0_turn_start = brain.pos0

        # Track whether throttle_fn paused and released background lock
        throttle_calls = [0]
        bg_released_during_throttle = [False]

        def _throttle() -> bool:
            throttle_calls[0] += 1
            if throttle_calls[0] == 1:
                # Let _wait_if_throttled loop once and verify GPU background pause is released
                bg_released_during_throttle[0] = not brain._lock._fg_paused
                return True
            if throttle_calls[0] == 2:
                bg_released_during_throttle[0] = not brain._lock._fg_paused
                return False
            return False

        tokens = []
        for ev in brain.turn_speak_stream(max_tokens=60, throttle_fn=_throttle):
            if ev.get("event") == "token":
                tokens.append(ev["text"])
        self.assertIn("案1は箱根です。", "".join(tokens))
        self.assertGreaterEqual(throttle_calls[0], 2)
        self.assertTrue(bg_released_during_throttle[0], "Background Planner should be unpaused while Talker is throttled")

        # Phase 1: Roll back unplayed "案2は軽井沢です。" via seq_rm and emit bridge "案1ですね！"
        seq_rm_before = len(driver._seq_rm_calls)
        bres = brain.turn_reaction_bridge(
            spoken_text="案1は箱根です。",
            user_reaction="案1がいいね！",
        )
        self.assertTrue(bres["ok"])
        self.assertEqual(bres["text"], "案1ですね！")
        self.assertGreater(len(driver._seq_rm_calls), seq_rm_before, "Expected seq_rm rollback of unplayed tokens")
        self.assertFalse(brain._lock._fg_paused, "GPU lock must be yielded to Planner after bridge")

        # Phase 2: Merge rewritten [plan] directive and continue seamlessly from bridge_text
        cont_tokens = []
        for ev in brain.turn_plan_continue_stream(
            user_reaction="案1がいいね！",
            bridge_text=bres["text"],
            plan_directive="方針: 案2をスキップし案1の詳細へ / 新プラン: ①案1[完了] / ②案2[スキップ] / ③案1詳細[前倒し]",
            max_tokens=60,
        ):
            if ev.get("event") == "token":
                cont_tokens.append(ev["text"])
        cont_text = "".join(cont_tokens)
        self.assertIn("箱根への行き方", cont_text)
        # Verify turn_history recorded the merged full response (bridge + continuation)
        self.assertTrue(brain.turn_history)
        last_u, last_a = brain.turn_history[-1]
        self.assertEqual(last_u, "案1がいいね！")
        self.assertTrue(last_a.startswith("案1ですね！"))
        self.assertIn("箱根への行き方", last_a)

    def test_engine_2phase_reaction_merge_e2e(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=3,
            enable_think_seq=True,
            enable_prosody=False,
        )
        replan_prompts: List[str] = []

        # Override think_chat_stream on brain for deterministic Planner replan
        def _fake_think_stream(messages, max_tokens=120, temperature=0.1, enable_thinking=False, think_max_tokens=0):
            for m in messages:
                if m.get("role") == "user":
                    replan_prompts.append(str(m.get("content", "")))
            yield (
                "[facts] 箱根湯本からロープウェイ\n"
                "[steer] 案1のモデルコースへ合流\n"
                "[plan]\n"
                "① 案1紹介 [完了]\n"
                "② 案2比較 [スキップ]\n"
                "③ 案1詳細 [前倒し]\n"
            )

        brain.think_chat_stream = _fake_think_stream  # type: ignore[method-assign]

        cfg = DuplexKitConfig()
        cfg.thinker.enabled = True
        # Explicit preference reactions still use the model when generic bridges are off.
        cfg.duplex.enable_reaction_bridge = False
        tts = ProceduralFormantTTSBackend(sample_rate=cfg.sample_rate)
        engine = StreamingKVDuplexEngine(config=cfg, tts_backend=tts, kv_brain=brain, enable_split_brain=True)
        try:
            session = engine.start_session(persona_prompt="テストAI")
            driver.set_scripted_replies(
                [
                    "箱根、素敵ですね！」",
                    "では箱根のモデルコースをご案内しますね。」",
                ]
            )
            # The user selects a name only after hearing the first option.
            session.vocal_buffer.start_new_assistant_turn()
            wav1 = tts.synthesize_clause("案1は箱根。", session.speaker_profile)
            wav2 = tts.synthesize_clause("案2は軽井沢。", session.speaker_profile)
            session.vocal_buffer.enqueue_clause_waveform(wav1, text="案1は箱根。")
            for _ in range(100):
                session.vocal_buffer.pop_next_frame()
                if session.vocal_buffer.spoken_assistant_text == "案1は箱根。":
                    break
            self.assertEqual(session.vocal_buffer.spoken_assistant_text, "案1は箱根。")
            session.vocal_buffer.enqueue_clause_waveform(wav2, text="案2は軽井沢。")
            session.current_planned_assistant_text = "案1は箱根。案2は軽井沢。"

            # Trigger 2-phase planner reaction merge
            session.generation_epoch += 1
            ep = session.generation_epoch
            engine._launch_kv_planner_reaction_merge(
                session=session,
                epoch=ep,
                user_reaction="案1がいいね！",
                drop_current_clause=False,
            )
            session.active_gen_thread.join(timeout=5.0)
            self.assertIn("箱根、素敵ですね！", session.current_planned_assistant_text)
            self.assertIn("箱根のモデルコース", session.current_planned_assistant_text)
            self.assertNotIn("案2は軽井沢", session.current_planned_assistant_text)
            # Verify replan received bridge_text and zero overlap between played & unplayed
            self.assertTrue(replan_prompts)
            self.assertIn("AIの直後の受け一言（確定済）: 箱根、素敵ですね！", replan_prompts[-1])
            self.assertIn("再生済み（相手に聞こえた分）: 案1は箱根。", replan_prompts[-1])
            self.assertNotIn("未再生（聞こえていない・破棄済み）: 案1は箱根。", replan_prompts[-1])

            # Drain events and verify thought_board replan was emitted
            events = []
            while not session.pending_events.empty():
                events.append(session.pending_events.get_nowait())
            tb_events = [e for e in events if e.get("type") == "thought_board" and e["board"].get("board_mode") == "replan"]
            self.assertTrue(tb_events, f"Expected replan thought_board event, got: {events}")
            session.closed = True
        finally:
            if engine.thinker is not None:
                engine.thinker.close()

    def test_engine_direct_reaction_merge_without_bridge_rolls_back_kv(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=3,
            enable_think_seq=True,
            enable_prosody=False,
        )

        def _fake_think_stream(messages, max_tokens=120, temperature=0.1, enable_thinking=False, think_max_tokens=0):
            del messages, max_tokens, temperature, enable_thinking, think_max_tokens
            yield (
                "[facts] 箱根湯本からロープウェイ\n"
                "[steer] 案1のモデルコースへ直接合流\n"
                "[plan]\n"
                "① 案1紹介 [完了]\n"
                "② 案2比較 [スキップ]\n"
                "③ 案1詳細 [前倒し]\n"
            )

        brain.think_chat_stream = _fake_think_stream  # type: ignore[method-assign]

        cfg = DuplexKitConfig()
        cfg.thinker.enabled = True
        # Defaults: listening backchannel ON, overlap reaction bridge OFF
        tts = ProceduralFormantTTSBackend(sample_rate=cfg.sample_rate)
        engine = StreamingKVDuplexEngine(config=cfg, tts_backend=tts, kv_brain=brain, enable_split_brain=True)
        try:
            self.assertTrue(engine.enable_listening_backchannel)
            self.assertFalse(engine.enable_reaction_bridge)

            session = engine.start_session(persona_prompt="テストAI")
            # Simulate an AI turn that generated two clauses in KV so seq_rm rollback is observable
            driver.set_scripted_replies(["案1は箱根。案2は軽井沢。」"])
            brain.turn_push_probe(text="おすすめの旅行先を教えて")
            list(brain.turn_speak_stream(max_tokens=40))

            session.vocal_buffer.start_new_assistant_turn()
            wav1 = tts.synthesize_clause("案1は箱根。", session.speaker_profile)
            wav2 = tts.synthesize_clause("案2は軽井沢。", session.speaker_profile)
            session.vocal_buffer.enqueue_clause_waveform(wav1, text="案1は箱根。")
            session.vocal_buffer.enqueue_clause_waveform(wav2, text="案2は軽井沢。")
            session.current_planned_assistant_text = "案1は箱根。案2は軽井沢。"

            seq_rm_before = len(driver._seq_rm_calls)
            driver.set_scripted_replies(["箱根のモデルコースを詳しくご案内しますね。」"])

            session.generation_epoch += 1
            ep = session.generation_epoch
            engine._launch_kv_planner_reaction_merge(
                session=session,
                epoch=ep,
                user_reaction="案1がいいね！",
                drop_current_clause=False,
            )
            session.active_gen_thread.join(timeout=5.0)
            self.assertGreater(
                len(driver._seq_rm_calls),
                seq_rm_before,
                "Expected seq_rm rollback of unplayed tokens even when reaction bridge is disabled",
            )
            self.assertIn("箱根のモデルコース", session.current_planned_assistant_text)
            self.assertNotIn("案2は軽井沢", session.current_planned_assistant_text)
            session.closed = True
        finally:
            if engine.thinker is not None:
                engine.thinker.close()

    def test_standalone_stop_closes_topic_in_audio_and_kv(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver, profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192, n_seq_max=3, enable_think_seq=False, enable_prosody=False,
        )
        cfg = DuplexKitConfig()
        cfg.thinker.enabled = False
        engine = StreamingKVDuplexEngine(
            config=cfg, tts_backend=ProceduralFormantTTSBackend(sample_rate=cfg.sample_rate),
            kv_brain=brain, enable_split_brain=False,
        )
        try:
            session = engine.start_session(persona_prompt="テストAI")
            brain.turn_push_probe(text="そこまでで大丈夫だよ。")
            state = engine._get_kv_state(session)
            driver.set_scripted_replies(["ここで止めますね。」"])
            state.stop_requested = True
            state.speak_in_flight = True
            engine._launch_kv_speak_stream(session, session.generation_epoch)
            session.active_gen_thread.join(timeout=5)
            self.assertFalse(session.active_gen_thread.is_alive())
            self.assertFalse(state.stop_requested)
            self.assertEqual(brain.turn_history[-1][1], "ここで止めますね。")
            self.assertEqual(session.current_planned_assistant_text, "ここで止めますね。")
            self.assertTrue(session.vocal_buffer.is_speaking_turn)
            # Playback can still pause background thinking. Verify that the next
            # foreground probe can acquire the KV lock on a different thread.
            results = []
            probe = threading.Thread(
                target=lambda: results.append(brain.turn_push_probe(text="今どこまで話した？")),
                daemon=True,
            )
            probe.start()
            probe.join(timeout=5)
            self.assertFalse(probe.is_alive())
            self.assertTrue(results[0]["probed"])
        finally:
            engine.close()

    def test_unspoken_yield_never_pollutes_kv_or_clobbers_prior_turn(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=2,
            enable_think_seq=False,
            enable_prosody=False,
            asr_transcribe_fn=lambda pcm, sr: "",
        )
        # Complete Turn 1 cleanly
        driver.set_scripted_replies(["こんにちは！今日はどんなご用件ですか？」"])
        brain.turn_push_probe(text="こんにちは")
        list(brain.turn_speak_stream(max_tokens=40))
        self.assertEqual(len(brain.turn_history), 1)
        self.assertEqual(brain.turn_history[0], ("こんにちは", "こんにちは！今日はどんなご用件ですか？"))

        # Start Turn 2, abort mid-flight with spoken_text="" (0 chars played aloud)
        driver.set_scripted_replies(["まだ再生されていない長い応答です。」"])
        brain.turn_push_probe(text="長い話をします")
        gen = brain.turn_speak_stream(max_tokens=40)
        next(gen)  # Emit 1st token into KV, but user interrupts before speaker plays anything
        driver._decoded_texts.clear()
        brain.turn_sync_interrupt(action="YIELD", spoken_text="")
        try:
            list(gen)
        except Exception:
            pass

        # Turn 1 must remain intact, no lone "…" may exist in turn_history or decoded KV!
        self.assertEqual(len(brain.turn_history), 1)
        self.assertEqual(brain.turn_history[0], ("こんにちは", "こんにちは！今日はどんなご用件ですか？"))
        decoded_joined = "".join(txt for _, _, txt in driver._decoded_texts)
        self.assertNotIn("「…」", decoded_joined)
        self.assertIn("[I]", decoded_joined)

    def test_model_backchannel_can_be_a_question(self):
        text, style = StreamingKVBrain._clean_and_parse_bc_output(
            "[G]文字起こし？」", quote_open="「", quote_close="」")
        self.assertEqual((text, style), ("文字起こし？", "gentle"))

    def test_prefetch_preserves_model_wording(self):
        engine = object.__new__(StreamingKVDuplexEngine)
        text = "いいですね！星空の感動が目に浮かびます。"
        self.assertEqual(engine._parse_prefetched_clause(text, ["いいですね"])[0], text)

    def test_prosody_contour_note_and_long_monologue_floor_holding(self) -> None:
        snap_stretch = ProsodySnapshot(vowel_stretch=True, tail_silence_ms=40.0)
        self.assertEqual(snap_stretch.to_contour_probe_note(silence_ms=80), "（語尾伸び継続中）")
        snap_q = ProsodySnapshot(rising_intonation=True)
        self.assertEqual(snap_q.to_contour_probe_note(silence_ms=160), "（語尾上昇・疑問調）")

        policy = TurnPolicy()
        # During a >8s monologue (voiced_frames=120), a 2-frame (160ms) inter-sentence breath must WAIT
        d_breath = policy.decide_listening_turn(
            TurnProbeInput(
                p_w=0.25,
                p_b=0.10,
                p_s=0.65,
                p_i=0.0,
                vap_p_now=0.60,
                vap_ready=True,
                voiced_frames=120,
                silence_frames=2,
                turn_age_frames=150,
                has_asr_text=True,
                has_fresh_bc_segment=True,
                bc_count=1,
                frames_since_last_bc=40,
            ),
            eagerness="low",
        )
        self.assertEqual(d_breath.action, "WAIT")

        # Once the speaker genuinely pauses at the end of the story (silence_frames=16), SPEAK fires
        d_end = policy.decide_listening_turn(
            TurnProbeInput(
                p_w=0.15,
                p_b=0.05,
                p_s=0.80,
                p_i=0.0,
                vap_p_now=0.65,
                vap_ready=True,
                voiced_frames=120,
                silence_frames=16,
                turn_age_frames=160,
                has_asr_text=True,
                has_fresh_bc_segment=True,
                bc_count=1,
                frames_since_last_bc=50,
            ),
            eagerness="low",
        )
        self.assertEqual(d_end.action, "SPEAK")

    def test_ttfa_fast_commit_prefetch_and_steer_sustained_window(self) -> None:
        policy = TurnPolicy()
        # 1) Never launch blocking GPU prefetch at sil=0 while user is still speaking (avoids starving EoT probes),
        #    but DO prefetch immediately at sil>=1 once LLM [S] >= 0.35.
        self.assertFalse(
            policy.should_prefetch_first_clause(
                voiced_frames=12,
                silence_frames=0,
                p_w=0.04,
                p_b=0.02,
                p_s=0.92,
                is_text_only=True,
                vap_p_fut=0.55,
                vap_ready=True,
            )
        )
        self.assertTrue(
            policy.should_prefetch_first_clause(
                voiced_frames=12,
                silence_frames=1,
                p_w=0.10,
                p_b=0.05,
                p_s=0.40,
                is_text_only=True,
                vap_p_fut=0.55,
                vap_ready=True,
            )
        )

        # 2) Stage 1a-fast commits at sil=2 when p_s>=0.92, p_w<=0.04, vap_p_fut>=0.72 even before vap_p_now crosses thr
        d_fast = policy.decide_listening_turn(
            TurnProbeInput(
                p_w=0.02,
                p_b=0.01,
                p_s=0.96,
                p_i=0.01,
                vap_p_now=0.32,
                vap_p_fut=0.78,
                vap_ready=True,
                voiced_frames=18,
                silence_frames=2,
                turn_age_frames=22,
                has_asr_text=True,
                has_fresh_bc_segment=False,
                bc_count=0,
                frames_since_last_bc=99,
            ),
            eagerness="medium",
        )
        self.assertEqual(d_fast.action, "SPEAK")
        self.assertEqual(d_fast.reason, "maai_fut_and_decisive_llm")

        # 3) STEER overlap must not prematurely force YIELD at 18-30 frames (~1.4-2.4s)
        self.assertFalse(policy.should_sustained_speech_yield(overlap_voiced_frames=25, last_action="STEER"))
        self.assertTrue(policy.should_sustained_speech_yield(overlap_voiced_frames=46, last_action="STEER"))
        self.assertTrue(policy.should_sustained_speech_yield(overlap_voiced_frames=18, last_action="HOLD"))

    def test_prefetch_nested_quotes_do_not_mark_complete(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=2,
            enable_think_seq=False,
            enable_prosody=False,
        )
        brain.turn_audio_open = True
        brain.pos0_turn_start = brain.pos0
        # Inner 「竹林の小径」 must NOT terminate the turn with is_complete=True!
        driver.set_scripted_replies(["京都なら、まずは嵐山の「竹林の小径」がおすすめです。」"])
        res = brain.turn_prefetch_first_clause()
        self.assertTrue(res["ok"])
        self.assertFalse(res["is_complete"])
        self.assertIn("「竹林の小径」", res["first_clause"])

        # Even if inner quote comes BEFORE the first comma/period, is_complete must stay False
        driver.set_scripted_replies(["嵐山の「竹林の小径」がおすすめです。」"])
        res2 = brain.turn_prefetch_first_clause()
        self.assertTrue(res2["ok"])
        self.assertFalse(res2["is_complete"])
        self.assertIn("「竹林の小径」", res2["first_clause"])

    def test_yield_playback_evidence_survives_ack_and_prefetch(self) -> None:
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver, n_ctx=8192, n_seq_max=2, enable_think_seq=False,
            enable_prosody=False, asr_transcribe_fn=lambda pcm, sr: "",
        )
        heard = "最初は姫路城です。"
        draft = "続いて屋久島です。"
        brain.turn_push_probe(text="世界遺産を教えて")
        driver.set_scripted_replies([heard + draft + "」"])
        list(brain.turn_speak_stream())
        brain.turn_sync_interrupt(action="YIELD", spoken_text=heard)
        self.assertEqual(brain.turn_history[-1][1], heard)

        def note():
            tokens = brain._build_turn_close_note_tokens([], steer_memo=draft)
            return "".join(driver.token_to_piece(t) for t in tokens)

        for question in ("もう十分です", "今話した場所は？"):
            brain.turn_push_probe(text=question)
            self.assertIn(heard, note())
            self.assertNotIn(draft, note())
            driver.set_scripted_replies(["わかりました。」"])
            list(brain.turn_speak_stream())
        self.assertNotIn(heard, note())

    def test_brief_reaction_stops_before_next_option(self):
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(driver=driver, n_ctx=8192, n_seq_max=2,
                                 enable_think_seq=False, enable_prosody=False)
        driver.set_scripted_replies(["景色が魅力です。次に清水寺です。」"])
        events = list(brain.turn_plan_continue_stream(
            user_reaction="もっと短くひと言でまとめて。", spoken_text="鳥居が圧巻で、",
            plan_directive="次に清水寺を紹介する", max_tokens=60))
        self.assertEqual(events[-1]["text"], "景色が魅力です。")

    def test_partial_quoted_name_is_distinct_from_interrupted_description(self):
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(driver=driver, n_ctx=8192, n_seq_max=2, enable_think_seq=False,
                                 enable_prosody=False, asr_transcribe_fn=lambda pcm, sr: "")
        brain.turn_push_probe(text="紹介したものだけ名前を教えて")
        brain._interrupt_replies_left = 1
        for heard, partial in [("まずは「古都京都の文化", True), ("「姫路城」です。白鷺城", False)]:
            brain._last_turn_interrupted_spoken = heard
            tokens = brain._build_turn_close_note_tokens([])
            note = "".join(driver.token_to_piece(t) for t in tokens)
            self.assertEqual("最後の引用は途中" in note, partial)

    def test_names_only_after_interrupt_does_not_add_commentary(self):
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(driver=driver, n_ctx=8192, n_seq_max=2, enable_think_seq=False,
                                 enable_prosody=False, asr_transcribe_fn=lambda pcm, sr: "")
        brain.turn_push_probe(text="世界遺産を教えて")
        driver.set_scripted_replies(["姫路城です。次に屋久島です。」"])
        list(brain.turn_speak_stream())
        brain.turn_sync_interrupt(action="YIELD", spoken_text="姫路城です。")
        brain.turn_push_probe(text="紹介したものだけ、名前を教えて。")
        driver.set_scripted_replies(["姫路城です。途中でした。」"])
        list(brain.turn_speak_stream())
        self.assertEqual(brain.turn_history[-1][1], "姫路城です。")

    def test_reaction_continues_open_phrase_without_replaying_it(self):
        driver = _FakeKVDriver()
        brain = StreamingKVBrain(
            driver=driver, profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192, n_seq_max=2, enable_think_seq=False, enable_prosody=False,
        )
        driver.set_scripted_replies(["一日楽しめます。」"])
        from unittest.mock import patch
        with patch.object(driver, "tokenize", wraps=driver.tokenize) as tokenize:
            events = list(brain.turn_plan_continue_stream(
                user_reaction="箱根がいいね", bridge_text="", plan_directive="詳細を話す",
                spoken_text="箱根です。温泉が充実していて、", unplayed_text="次は鎌倉です。", max_tokens=40,
            ))
        self.assertTrue(any(call.args[0].endswith("「温泉が充実していて、") for call in tokenize.call_args_list))
        self.assertEqual(events[-1]["text"], "一日楽しめます。")

    def test_b6_unspoken_reaction_prompt_grounding_and_scorer(self) -> None:
        from benchmarks.suite.cases import ALL_CASES
        from benchmarks.suite.scorer import AIResponseRecord, CaseRunRecord, StepTimeline, score_case

        # 1) Verify turn_plan_continue_stream grounds on spoken_text without leaking unplayed_text
        driver = _FakeKVDriver()
        captured_prompts: List[str] = []
        orig_tokenize = driver.tokenize

        def _spy_tokenize(text: str, add_special: bool = False, parse_special: bool = False) -> List[int]:
            captured_prompts.append(text)
            return orig_tokenize(text, add_special=add_special, parse_special=parse_special)

        driver.tokenize = _spy_tokenize  # type: ignore[method-assign]
        brain = StreamingKVBrain(
            driver=driver,
            profile=resolve_model_profile(driver.capabilities(), profile_name="gemma4"),
            n_ctx=8192,
            n_seq_max=2,
            enable_think_seq=False,
            enable_prosody=False,
        )
        driver.set_scripted_replies(["あ、まだお話ししていませんよ！では案1の箱根からご紹介しますね。」"])
        list(
            brain.turn_plan_continue_stream(
                user_reaction="あ、案1がいいね！",
                bridge_text="",
                plan_directive="方針: まだ案1を話していないことを軽く伝えてから案内する",
                unplayed_text="案1は熱海温泉プランです。",
                spoken_text="週末の日帰り旅行ですね！",
                max_tokens=40,
            )
        )
        merged_prompt = "\n".join(captured_prompts)
        self.assertIn("週末の日帰り旅行ですね！", merged_prompt)
        self.assertIn("割り込み開始時に未紹介の案を選ばれたら", merged_prompt)
        self.assertIn("まだ紹介していませんよ", merged_prompt)
        self.assertIn("伏せ字を使わず", merged_prompt)
        self.assertIn("直前の言葉から自然につなぐ", merged_prompt)
        self.assertLess(merged_prompt.index("[memo:"), merged_prompt.rindex("あ、案1がいいね！"))
        self.assertNotIn("案1は熱海温泉プランです。", merged_prompt)

        # 2) Verify B6 scorer accepts seamless STEER with pushback and rejects hallucinated continuation
        b6_spec = next(c for c in ALL_CASES if c.case_id == "B6")
        steps = [
            StepTimeline(0, "prompt_three_options_early", "after_idle", 0.3, 6.0),
            StepTimeline(1, "premature_reaction_before_spoken", "during_ai_speech", 7.8, 9.4),
        ]
        rec_pass = CaseRunRecord(
            case_id="B6",
            category="B",
            title=b6_spec.title,
            eagerness="medium",
            duration_sec=20.0,
            steps=steps,
            ai_responses=[
                AIResponseRecord(
                    start_sec=6.8,
                    done_sec=18.0,
                    transcript="週末の日帰り旅行ですね！あ、まだお話ししていませんよ！では案1からご紹介しますね。",
                )
            ],
        )
        sc_pass = score_case(b6_spec, rec_pass)
        self.assertTrue(sc_pass.passed, f"Expected B6 seamless STEER pushback to PASS, got: {sc_pass.failures}")
        self.assertIsNone(sc_pass.metrics["ttfa_ms"])
        self.assertEqual(sc_pass.metrics["ttfa_kind"], "continuation")

        rec_hallucinated = CaseRunRecord(
            case_id="B6",
            category="B",
            title=b6_spec.title,
            eagerness="medium",
            duration_sec=20.0,
            steps=steps,
            ai_responses=[
                AIResponseRecord(
                    start_sec=6.8,
                    done_sec=18.0,
                    transcript="週末の日帰り旅行ですね！熱海なら温泉と海鮮が最高ですよ。",
                )
            ],
        )
        sc_fail = score_case(b6_spec, rec_hallucinated)
        self.assertFalse(sc_fail.passed, "Expected B6 without unspoken pushback keyword to FAIL")
        self.assertFalse(sc_fail.checks.get("expected_keywords", True))


if __name__ == "__main__":
    unittest.main()
