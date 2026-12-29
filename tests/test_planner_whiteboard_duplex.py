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
from duplex_kit.runtime.duplex_engine import StreamingKVDuplexEngine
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
        # Override think_chat_stream on brain for deterministic Planner replan
        def _fake_think_stream(messages, max_tokens=120, temperature=0.1, enable_thinking=False, think_max_tokens=0):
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
        tts = ProceduralFormantTTSBackend(sample_rate=cfg.sample_rate)
        engine = StreamingKVDuplexEngine(config=cfg, tts_backend=tts, kv_brain=brain, enable_split_brain=True)
        try:
            session = engine.start_session(persona_prompt="テストAI")
            driver.set_scripted_replies(
                [
                    "案1ですね！」",
                    "では箱根のモデルコースをご案内しますね。」",
                ]
            )
            # Seed vocal buffer with 2 clauses: clause 1 playing, clause 2 unplayed
            session.vocal_buffer.start_new_assistant_turn()
            wav1 = tts.synthesize_clause("案1は箱根です。", session.speaker_profile)
            wav2 = tts.synthesize_clause("案2は軽井沢です。", session.speaker_profile)
            session.vocal_buffer.enqueue_clause_waveform(wav1, text="案1は箱根です。")
            session.vocal_buffer.enqueue_clause_waveform(wav2, text="案2は軽井沢です。")
            session.current_planned_assistant_text = "案1は箱根です。案2は軽井沢です。"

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
            self.assertIn("案1ですね！", session.current_planned_assistant_text)
            self.assertIn("箱根のモデルコース", session.current_planned_assistant_text)
            self.assertNotIn("案2は軽井沢", session.current_planned_assistant_text)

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


if __name__ == "__main__":
    unittest.main()
