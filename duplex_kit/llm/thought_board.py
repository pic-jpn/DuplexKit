"""
Independent Background Thought-Board Client (`SplitBrainThinker`) for DuplexKit `-SplitBrain` mode.

Decouples Cognition (Thinker model on a separate OpenAI-compatible `llama-server`, e.g. Qwen3-8B on :8081)
from Perception+Generation (Foreground Streaming KV model on :8080).

Features:
  - Two-tier host working memory: `committed_board` (stable multi-turn memory) and
    `provisional_board` (mid-utterance intent & steering cue with `revision`).
  - Strict `(epoch, turn_id, revision)` stale-result rejection.
  - Non-blocking background worker thread with active HTTP stream abort when superseded by a
    newer `revision` or `committed` job.
  - Zero third-party dependencies (stdlib `http.client` + `json` + `threading`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import http.client
import json
import re
import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from duplex_kit.llm.listener import LISTENER_PROMPT

THINKER_SYSTEM_PROMPT = """あなたはリアルタイム全二重音声対話AIの裏側で動く「独立思考ボード・プランナー（Planner / Thinker-model）」です。
表側の発話モデル（Talker-model）が賢く・正確に・全二重の自然な掛け合いで応答できるよう、これまでの確定ボード（記憶）、現在の進行予定（[plan]）、ユーザーの最新発話・反応、AIの既発話・予定内容をもとに、指定されたタグ形式だけで簡潔にホワイトボードを更新してください。

厳守ルール:
1. ユーザーが話の途中で条件・話題・要望を変更・選択・反応した場合は、古い計画に固執せず最新の意図へ即座にリプランすること。
2. `[facts]` には、表のモデルが回答に使える「具体的な事実・固有名詞・理由・答えるべき要点（60文字以内）」を1行で書くこと。雑談や特別な知識・具体例が不要、または発話が途中切れで曖昧な場合は `NONE` とだけ書くこと。
3. `[steer]` には、表の応答AIへ渡す「1行の具体的な応答方針メモ（45文字以内）」を書くこと。不要・曖昧な場合は `NONE` とだけ書くこと。
4. `[plan]` には、複数案の提示や手順・説明など段階的に話す内容があるとき、2〜4ステップの進行予定を箇条書きで書くこと（各行に `[発話中]` `[予定]` `[完了]` `[スキップ]` `[前倒し]` の状態タグを添える）。短い挨拶や1文雑談で計画が不要な場合は `NONE` とだけ書くこと。
5. 直前のAI発話が途中で中断されている場合、声に出した部分だけを既出として記録し、未発話の続きを既出扱いしないこと。
6. 余計な前置き・挨拶・マークダウン記号・思考過程（`<think>` 等）は一切出力せず、指定タグのみを出力すること。"""

_TAG_LINE_RE = re.compile(r"^\s*\[(transcript|acoustic|summary|intent|facts|steer|plan)\]\s*(.*)$", re.IGNORECASE)
_CONFIDENCE_RE = re.compile(r"\b(high|mid|low|unknown)\b", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(
    r"(?:<think>.*?</think>|<\|channel>thought.*?<channel\|>)",
    flags=re.DOTALL | re.IGNORECASE,
)


@dataclass
class ThoughtBoard:
    transcript: str = ""
    acoustic: str = "特記なし"
    summary: str = ""
    intent: str = ""
    intent_confidence: str = "unknown"
    facts: str = "NONE"
    steer: str = "NONE"
    plan: str = "NONE"

    epoch: int = 0
    turn_id: int = 0
    revision: int = 0
    is_provisional: bool = False
    board_mode: str = "committed"  # "provisional" | "plan" | "replan" | "committed"
    source_voiced_frames: int = 0
    gen_ms: float = 0.0
    model_name: str = ""
    raw_output: str = ""

    @property
    def has_active_facts(self) -> bool:
        f = (self.facts or "").strip()
        if not f:
            return False
        if f.upper().startswith(("NONE", "N/A", "NULL")) or f in ("なし", "特になし", "不要"):
            return False
        return True

    @property
    def has_active_steer(self) -> bool:
        s = (self.steer or "").strip()
        if not s:
            return False
        if s.upper().startswith(("NONE", "N/A", "NULL")) or s in ("なし", "特になし", "不要"):
            return False
        return True

    @property
    def has_active_plan(self) -> bool:
        p = (self.plan or "").strip()
        if not p:
            return False
        first = p.splitlines()[0].strip()
        if first.upper().startswith(("NONE", "N/A", "NULL")) or first in ("なし", "特になし", "不要"):
            return False
        return True

    def to_compact_context(self) -> str:
        lines: List[str] = []
        if self.summary.strip():
            lines.append(f"[summary]\n{self.summary.strip()}")
        else:
            lines.append("[summary] （会話開始直後・確定事項なし）")
        if self.intent.strip():
            lines.append(f"[intent] {self.intent.strip()}")
        if self.has_active_plan:
            lines.append(f"[plan]\n{self.plan.strip()}")
        return "\n".join(lines)

    def to_memo_note(self) -> str:
        parts: List[str] = []
        if self.has_active_facts:
            f_clean = self.facts.strip().splitlines()[0].strip()
            parts.append(f"要点: {f_clean}")
        if self.has_active_steer:
            s_clean = self.steer.strip().splitlines()[0].strip()
            parts.append(f"方針: {s_clean}")
        if self.has_active_plan:
            p_lines = [ln.strip() for ln in self.plan.strip().splitlines() if ln.strip()][:4]
            if p_lines:
                parts.append(f"進行予定: {' / '.join(p_lines)}")
        if not parts:
            return ""
        return f"[memo: {' / '.join(parts)}]"

    def to_plan_directive(self) -> str:
        """Compact in-flight plan directive injected into Talker (seq_id=0) on replan merge."""
        parts: List[str] = []
        if self.has_active_steer:
            parts.append(f"方針: {self.steer.strip().splitlines()[0].strip()}")
        if self.has_active_plan:
            p_lines = [ln.strip() for ln in self.plan.strip().splitlines() if ln.strip()][:4]
            if p_lines:
                parts.append(f"新プラン: {' / '.join(p_lines)}")
        if self.has_active_facts:
            parts.append(f"要点: {self.facts.strip().splitlines()[0].strip()}")
        return " / ".join(parts)

    def to_ui_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "turn_id": self.turn_id,
            "revision": self.revision,
            "is_provisional": self.is_provisional,
            "board_mode": self.board_mode,
            "transcript": self.transcript,
            "acoustic": self.acoustic,
            "summary": self.summary,
            "intent": self.intent,
            "intent_confidence": self.intent_confidence,
            "facts": self.facts,
            "steer": self.steer,
            "plan": self.plan,
            "has_active_plan": self.has_active_plan,
            "has_active_steer": self.has_active_steer or self.has_active_facts or self.has_active_plan,
            "gen_ms": round(self.gen_ms, 1),
            "model_name": self.model_name,
        }


def parse_thought_board(
    raw_text: str,
    prior_committed: Optional[ThoughtBoard] = None,
    transcript: str = "",
    acoustic: str = "",
    epoch: int = 0,
    turn_id: int = 0,
    revision: int = 0,
    is_provisional: bool = False,
    board_mode: str = "",
    gen_ms: float = 0.0,
    model_name: str = "",
) -> ThoughtBoard:
    cleaned = _THINK_BLOCK_RE.sub("", raw_text or "").strip()
    sections: Dict[str, List[str]] = {}
    current_tag: Optional[str] = None

    for line in cleaned.splitlines():
        m = _TAG_LINE_RE.match(line)
        if m:
            current_tag = m.group(1).lower()
            rest = m.group(2).strip()
            sections.setdefault(current_tag, [])
            if rest:
                sections[current_tag].append(rest)
        elif current_tag is not None:
            s = line.strip()
            if s:
                sections[current_tag].append(s)

    resolved_transcript = " ".join(sections.get("transcript", [])).strip() or (transcript or "").strip()
    resolved_acoustic = " ".join(sections.get("acoustic", [])).strip() or (acoustic or "").strip() or "特記なし"
    if "summary" in sections and sections["summary"]:
        summary = "\n".join(sections["summary"]).strip()
    elif prior_committed is not None:
        summary = prior_committed.summary
    else:
        summary = ""

    intent = " ".join(sections.get("intent", [])).strip()
    conf_m = _CONFIDENCE_RE.search(intent)
    conf = conf_m.group(1).lower() if conf_m else "unknown"

    facts_raw = " ".join(sections.get("facts", [])).strip()
    facts = facts_raw if facts_raw else "NONE"
    if facts.upper().startswith("NONE"):
        facts = "NONE"

    steer_raw = " ".join(sections.get("steer", [])).strip()
    steer = steer_raw if steer_raw else "NONE"
    if steer.upper().startswith("NONE"):
        steer = "NONE"

    plan_lines = [ln.strip() for ln in sections.get("plan", []) if ln.strip()]
    plan_raw = "\n".join(plan_lines[:5]).strip()
    plan = plan_raw if plan_raw else "NONE"
    if plan.upper().startswith("NONE"):
        plan = "NONE"

    resolved_mode = board_mode or ("provisional" if is_provisional else "committed")
    return ThoughtBoard(
        transcript=resolved_transcript,
        acoustic=resolved_acoustic,
        summary=summary,
        intent=intent,
        intent_confidence=conf,
        facts=facts,
        steer=steer,
        plan=plan,
        epoch=epoch,
        turn_id=turn_id,
        revision=revision,
        is_provisional=is_provisional,
        board_mode=resolved_mode,
        gen_ms=gen_ms,
        model_name=model_name,
        raw_output=cleaned,
    )


@dataclass
class BoardStateManager:
    """Host-side working memory lifecycle manager (`epoch` / `turn_id` / `revision` / `plan_version`)."""

    epoch: int = 0
    turn_id: int = 0
    revision: int = 0
    plan_version: int = 0
    committed_board: ThoughtBoard = field(default_factory=ThoughtBoard)
    provisional_board: Optional[ThoughtBoard] = None
    active_plan_board: Optional[ThoughtBoard] = None

    def reset(self) -> None:
        self.epoch = 0
        self.turn_id = 0
        self.revision = 0
        self.plan_version = 0
        self.committed_board = ThoughtBoard()
        self.provisional_board = None
        self.active_plan_board = None

    def begin_user_turn(self) -> Tuple[int, int]:
        self.turn_id += 1
        self.revision = 0
        self.provisional_board = None
        self.active_plan_board = None
        return self.epoch, self.turn_id

    def next_provisional_ticket(self) -> Tuple[int, int, int]:
        self.revision += 1
        return self.epoch, self.turn_id, self.revision

    def try_apply_provisional(self, board: ThoughtBoard) -> bool:
        if board.epoch != self.epoch or board.turn_id != self.turn_id:
            return False
        if self.provisional_board is not None and board.revision < self.provisional_board.revision:
            return False
        self.provisional_board = board
        if board.has_active_plan:
            self.plan_version += 1
            self.active_plan_board = board
        return True

    def try_apply_plan(self, board: ThoughtBoard) -> bool:
        if board.epoch != self.epoch:
            return False
        if self.active_plan_board is not None and board.revision < self.active_plan_board.revision:
            return False
        self.plan_version += 1
        self.active_plan_board = board
        return True

    def try_apply_committed(self, board: ThoughtBoard) -> bool:
        if board.epoch != self.epoch:
            return False
        self.epoch += 1
        board.epoch = self.epoch
        board.is_provisional = False
        board.board_mode = "committed"
        self.committed_board = board
        self.provisional_board = None
        self.active_plan_board = None
        return True


@dataclass
class _ThinkJob:
    job_id: int
    mode: str  # "provisional" | "plan" | "replan" | "committed"
    epoch: int
    turn_id: int
    revision: int
    user_transcript: str
    acoustic_hint: str
    ai_response_text: str = ""
    ai_spoken_text: str = ""
    ai_remaining_text: str = ""
    ai_bridge_text: str = ""
    current_plan: str = ""
    user_reaction: str = ""
    max_tokens: int = 96
    source_voiced_frames: int = 0
    done_event: Optional[threading.Event] = None
    result_holder: Optional[List[Optional[ThoughtBoard]]] = None
    listener: Optional[Callable[[str], None]] = None


class SplitBrainThinker:
    """
    Asynchronous background Thought-Board updater backed by an independent OpenAI-compatible
    `llama-server` (e.g. `http://127.0.0.1:8081` running Qwen3-8B-Q4_K_M).
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8081",
        model_name: str = "",
        timeout_sec: float = 12.0,
        enable_thinking: bool = False,
        provisional_think_tokens: int = 72,
        committed_think_tokens: int = 128,
        system_prompt: Optional[str] = None,
        in_process_brain: Optional[Any] = None,
        on_provisional: Optional[Callable[[ThoughtBoard], None]] = None,
        on_committed: Optional[Callable[[ThoughtBoard], None]] = None,
        on_plan: Optional[Callable[[ThoughtBoard], None]] = None,
    ) -> None:
        parsed = urlparse(base_url)
        self.base_url = base_url.rstrip("/")
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or (443 if parsed.scheme == "https" else 8081)
        self.timeout_sec = float(timeout_sec)
        self.enable_thinking = bool(enable_thinking)
        self.provisional_think_tokens = int(provisional_think_tokens)
        self.committed_think_tokens = int(committed_think_tokens)
        self.system_prompt = (system_prompt or "").strip() or THINKER_SYSTEM_PROMPT
        self._in_process_brain = in_process_brain
        self.model_name = model_name
        self.on_provisional = on_provisional
        self.on_committed = on_committed
        self.on_plan = on_plan

        self.board_mgr = BoardStateManager()
        self._cond = threading.Condition()
        self._next_job_id = 1
        self._pending_job: Optional[_ThinkJob] = None
        self._active_job_id = 0
        self._abort_flag = False
        self._active_conn: Optional[http.client.HTTPConnection] = None
        self._closed = False

        if not self.model_name:
            if self._in_process_brain is not None:
                self.model_name = str(getattr(self._in_process_brain, "model_name", "") or "thinker")
            else:
                self.model_name = self._detect_model_name() or "thinker"

        self._worker = threading.Thread(target=self._worker_loop, name="duplex-thinker", daemon=True)
        self._worker.start()

    def _detect_model_name(self) -> str:
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=2.0)
            conn.request("GET", "/v1/models")
            resp = conn.getresponse()
            raw = resp.read()
            conn.close()
            if resp.status == 200:
                data = json.loads(raw.decode("utf-8", "replace"))
                items = data.get("data") or []
                if items and isinstance(items[0], dict):
                    return str(items[0].get("id", "")).strip()
        except Exception:
            pass
        return ""

    def is_healthy(self) -> bool:
        try:
            conn = http.client.HTTPConnection(self.host, self.port, timeout=1.5)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            _ = resp.read()
            conn.close()
            return resp.status == 200
        except Exception:
            return False

    def reset_session(self) -> None:
        with self._cond:
            self._pending_job = None
            self._abort_flag = True
            self._abort_active_conn_locked()
            self.board_mgr.reset()
            self._cond.notify_all()

    def begin_user_turn(self) -> Tuple[int, int]:
        with self._cond:
            if self._pending_job is not None and self._pending_job.mode in ("provisional", "listener"):
                self._pending_job = None
            self._abort_flag = True
            self._abort_active_conn_locked()
            ep, tid = self.board_mgr.begin_user_turn()
            self._cond.notify_all()
            return ep, tid

    def submit_listener(self, transcript: str, callback: Callable[[str], None]) -> bool:
        """Do not interrupt a plan or queue stale audio behind other work."""
        with self._cond:
            if self._closed or self._active_job_id or self._pending_job is not None:
                return False
            self._pending_job = _ThinkJob(
                self._next_job_id, "listener", self.board_mgr.epoch, self.board_mgr.turn_id,
                0, transcript, "", listener=callback)
            self._next_job_id += 1
            self._cond.notify_all()
            return True

    def submit_provisional(
        self,
        user_transcript: str,
        acoustic_hint: str = "",
        max_tokens: int = 80,
        source_voiced_frames: int = 0,
        idle_only: bool = False,
    ) -> Optional[int]:
        clean_t = (user_transcript or "").strip()
        if len(clean_t) < 3:
            return None
        with self._cond:
            if idle_only and (self._active_job_id or self._pending_job is not None):
                return None
            ep, tid, rev = self.board_mgr.next_provisional_ticket()
            job = _ThinkJob(
                job_id=self._next_job_id,
                mode="provisional",
                epoch=ep,
                turn_id=tid,
                revision=rev,
                user_transcript=clean_t,
                acoustic_hint=(acoustic_hint or "").strip() or "特記なし",
                max_tokens=int(max_tokens),
                source_voiced_frames=int(source_voiced_frames or 0),
            )
            self._next_job_id += 1
            self._pending_job = job
            self._abort_flag = True
            self._abort_active_conn_locked()
            self._cond.notify_all()
            return rev

    def submit_committed(
        self,
        user_transcript: str,
        ai_response_text: str,
        acoustic_hint: str = "",
        max_tokens: int = 180,
    ) -> int:
        with self._cond:
            job = _ThinkJob(
                job_id=self._next_job_id,
                mode="committed",
                epoch=self.board_mgr.epoch,
                turn_id=self.board_mgr.turn_id,
                revision=self.board_mgr.revision + 1,
                user_transcript=(user_transcript or "").strip() or "（ユーザー発話）",
                acoustic_hint=(acoustic_hint or "").strip() or "特記なし",
                ai_response_text=(ai_response_text or "").strip(),
                max_tokens=int(max_tokens),
            )
            self._next_job_id += 1
            self._pending_job = job
            self._abort_flag = True
            self._abort_active_conn_locked()
            self._cond.notify_all()
            return job.job_id

    def submit_initial_plan(
        self,
        user_transcript: str,
        ai_spoken_so_far: str = "",
        acoustic_hint: str = "",
        max_tokens: int = 110,
    ) -> Optional[int]:
        """Asynchronously draft an initial `[plan]` right as AI starts speaking if none is ready yet."""
        clean_u = (user_transcript or "").strip()
        if len(clean_u) < 4:
            return None
        with self._cond:
            if self._pending_job is not None and self._pending_job.mode == "replan":
                return None
            ep, tid, rev = self.board_mgr.next_provisional_ticket()
            job = _ThinkJob(
                job_id=self._next_job_id,
                mode="plan",
                epoch=ep,
                turn_id=tid,
                revision=rev,
                user_transcript=clean_u,
                acoustic_hint=(acoustic_hint or "").strip() or "特記なし",
                ai_spoken_text=(ai_spoken_so_far or "").strip(),
                max_tokens=int(max_tokens),
            )
            self._next_job_id += 1
            self._pending_job = job
            self._abort_flag = True
            self._abort_active_conn_locked()
            self._cond.notify_all()
            return rev

    def submit_replan(
        self,
        user_reaction: str,
        ai_spoken: str,
        ai_remaining: str = "",
        ai_bridge_text: str = "",
        user_transcript: str = "",
        max_tokens: int = 72,
    ) -> Tuple[int, threading.Event, List[Optional[ThoughtBoard]]]:
        """
        Highest-priority in-flight replan triggered when the user reacts during AI speech.
        Returns `(revision, done_event, result_holder)` so Talker can emit a quick reaction bridge
        and then merge into the rewritten `[plan]` seamlessly.
        """
        done_ev = threading.Event()
        holder: List[Optional[ThoughtBoard]] = [None]
        with self._cond:
            cur_plan = ""
            if self.board_mgr.active_plan_board is not None and self.board_mgr.active_plan_board.has_active_plan:
                cur_plan = self.board_mgr.active_plan_board.plan
            elif self.board_mgr.provisional_board is not None and self.board_mgr.provisional_board.has_active_plan:
                cur_plan = self.board_mgr.provisional_board.plan
            # Release any previous waiter if a superseded replan was pending
            if self._pending_job is not None and self._pending_job.done_event is not None:
                self._pending_job.done_event.set()
            ep, tid, rev = self.board_mgr.next_provisional_ticket()
            job = _ThinkJob(
                job_id=self._next_job_id,
                mode="replan",
                epoch=ep,
                turn_id=tid,
                revision=rev,
                user_transcript=(user_transcript or "").strip(),
                acoustic_hint="AI発話中のユーザー反応",
                ai_spoken_text=(ai_spoken or "").strip(),
                ai_remaining_text=(ai_remaining or "").strip(),
                ai_bridge_text=(ai_bridge_text or "").strip(),
                current_plan=cur_plan,
                user_reaction=(user_reaction or "").strip(),
                max_tokens=int(max_tokens),
                done_event=done_ev,
                result_holder=holder,
            )
            self._next_job_id += 1
            self._pending_job = job
            self._abort_flag = True
            self._abort_active_conn_locked()
            self._cond.notify_all()
            return rev, done_ev, holder

    def get_active_plan_snapshot(self) -> Tuple[int, Optional[ThoughtBoard]]:
        """Non-blocking snapshot of `(plan_version, active_plan_board)`."""
        with self._cond:
            return self.board_mgr.plan_version, self.board_mgr.active_plan_board

    def get_ready_steer_memo(
        self,
        current_voiced_frames: Optional[int] = None,
        max_lag_voiced_frames: int = 16,
    ) -> str:
        """Non-blocking snapshot of the latest fresh provisional 1-line `[memo: ...]`.

        Automatically drops stale provisional cues if the user kept speaking significantly
        (`> max_lag_voiced_frames`, ~1.28s) after the provisional snapshot was taken.
        """
        with self._cond:
            prov = self.board_mgr.provisional_board
            if prov is None or not (prov.has_active_steer or prov.has_active_facts or prov.has_active_plan):
                return ""
            if (
                current_voiced_frames is not None
                and prov.source_voiced_frames > 0
                and (int(current_voiced_frames) - int(prov.source_voiced_frames)) > int(max_lag_voiced_frames)
            ):
                return ""
            return prov.to_memo_note()

    def is_thinking_active(self) -> bool:
        with self._cond:
            return self._active_job_id != 0 or self._pending_job is not None

    def wait_for_idle(self, timeout_sec: float = 10.0) -> bool:
        deadline = time.perf_counter() + timeout_sec
        with self._cond:
            while (self._pending_job is not None or self._active_job_id != 0) and time.perf_counter() < deadline:
                self._cond.wait(timeout=0.05)
            return self._pending_job is None and self._active_job_id == 0

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending_job = None
            self._abort_flag = True
            self._abort_active_conn_locked()
            self._cond.notify_all()
        self._worker.join(timeout=3.0)

    def _abort_active_conn_locked(self) -> None:
        if self._in_process_brain is not None:
            ev = getattr(self._in_process_brain, "_think_abort_event", None)
            if ev is not None:
                ev.set()
        conn = self._active_conn
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._active_conn = None

    def _build_user_prompt(self, job: _ThinkJob, committed_snap: ThoughtBoard) -> str:
        ctx = committed_snap.to_compact_context()
        if job.mode == "provisional":
            return (
                f"これまでの確定ボード:\n{ctx}\n\n"
                f"【発話中のユーザー音声（暫定書き起こし）】\n{job.user_transcript}\n"
                f"【観測された声の特徴】{job.acoustic_hint}\n\n"
                "以下の4項目を簡潔に出力してください:\n"
                "[intent] 現時点の目的・条件・関心（末尾に確信度: high / mid / low / unknown）\n"
                "[facts] 表のAIが答えるための具体的な固有名詞・知識・要点（60文字以内。不要・途中切れなら NONE）\n"
                "[steer] 表の応答AIへの1行方針メモ（45文字以内。不要・根拠弱なら NONE）\n"
                "[plan] 複数案の提示や段階的説明が必要な場合の進行予定（①〜③を各1行・状態タグ[予定]付き。短い雑談・不要なら NONE）"
            )
        if job.mode == "plan":
            return (
                f"これまでの確定ボード:\n{ctx}\n\n"
                f"【直前のユーザー発話】\n{job.user_transcript}\n"
                f"【AIが今話し始めた内容】\n{job.ai_spoken_text or '（発話開始直後）'}\n\n"
                "AIのこれからの発話進行予定をホワイトボードに起票してください:\n"
                "[steer] 続きを話す際の方針メモ（45文字以内。不要なら NONE）\n"
                "[plan] 進行予定2〜4ステップ（例: ① 結論・案1の提示 [発話中] / ② 案2との比較 [予定] / ③ 手順説明 [予定]。1文で完結する短い応答なら NONE）"
            )
        if job.mode == "replan":
            cur_plan_block = job.current_plan.strip() if job.current_plan.strip() else "（未作成）"
            bridge_line = f"AIの直後の受け一言（確定済）: {job.ai_bridge_text}\n" if job.ai_bridge_text else ""
            return (
                f"現在[plan]: {cur_plan_block}\n"
                f"再生済み（相手に聞こえた分）: {job.ai_spoken_text or '（まだ何も再生していない）'}\n"
                f"未再生（聞こえていない・破棄済み）: {job.ai_remaining_text[:80] or '（なし）'}\n"
                f"ユーザー反応: {job.user_reaction}\n"
                f"{bridge_line}\n"
                "重要: 「再生済み」にまだ一度も出ていない案や具体名にユーザーが先走り反応した場合は、"
                "話したふりを絶対にせず「まだお話ししていないことを軽くツッコミを入れてから改めて案内する」方針を [steer] に明記すること。"
                "すでに「再生済み」に出た内容への反応なら不要項目を[スキップ]・選択項目を[前倒し]にし、受け一言と矛盾しないように2項目だけ出力:\n"
                "[steer] 直後に続ける合流方針（40文字以内）\n"
                "[plan] 更新後の予定（2〜3行、各行に[完了]/[スキップ]/[前倒し]/[予定]）"
            )
        return (
            f"これまでの確定ボード:\n{ctx}\n\n"
            f"【当ターンのユーザー発話】\n{job.user_transcript}\n"
            f"【観測された声の特徴】{job.acoustic_hint}\n"
            f"【当ターンの確定AI応答】\n{job.ai_response_text or '（応答なし）'}\n\n"
            "当ターンを踏まえて確定思考ボードを以下の4項目で出力してください:\n"
            "[summary] これまでの会話の要点・確定事項・ユーザー条件（箇条書き2〜4行）\n"
            "[intent] 現時点で推定される目的・未解決点（末尾に確信度: high / mid / low / unknown）\n"
            "[facts] 今後参照すべき確定知識・固有名詞のメモ（不要なら NONE）\n"
            "[steer] 次ターンの応答方針への1行ヒント（不要なら NONE）"
        )

    def _call_thinker_stream(
        self,
        user_prompt: str,
        max_tokens: int,
        think_max_tokens: int = 128,
        enable_thinking_override: Optional[bool] = None,
        listener: bool = False,
    ) -> Tuple[str, bool]:
        use_thinking = self.enable_thinking if enable_thinking_override is None else bool(enable_thinking_override)
        sys_prompt = LISTENER_PROMPT if listener else self.system_prompt
        if use_thinking:
            sys_prompt = sys_prompt.replace(
                "6. 余計な前置き・挨拶・マークダウン記号・思考過程（`<think>` 等）は一切出力せず、指定タグのみを出力すること。",
                "6. 思考チャンネル内でユーザーの真意・ASR誤認識の補正・具体的な知識候補を簡潔に推論してから、最終出力では指定タグのみを出力すること。",
            )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        # Fast in-process path: call StreamingKVBrain seq_id=2 directly (zero HTTP overhead)
        if self._in_process_brain is not None:
            parts: List[str] = []
            aborted = False
            with self._cond:
                if self._abort_flag or self._closed:
                    return "", True
            for chunk_txt in self._in_process_brain.think_chat_stream(
                messages=messages,
                max_tokens=int(max_tokens),
                temperature=0.1,
                enable_thinking=use_thinking,
                think_max_tokens=int(think_max_tokens),
                **({"listener": True} if listener else {}),
            ):
                if self._abort_flag or self._closed:
                    aborted = True
                    break
                if chunk_txt:
                    parts.append(chunk_txt)
            return "".join(parts), aborted

        payload = {
            "model": self.model_name or "thinker",
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": int(max_tokens),
            "think_max_tokens": int(think_max_tokens),
            "stream": True,
            "chat_template_kwargs": {"enable_thinking": use_thinking},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
        with self._cond:
            if self._abort_flag or self._closed:
                return "", True
            self._active_conn = conn

        parts: List[str] = []
        aborted = False
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "Content-Length": str(len(body)),
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status >= 400:
                err_txt = resp.read().decode("utf-8", "replace")[:200]
                raise RuntimeError(f"Thinker HTTP {resp.status}: {err_txt}")

            while True:
                if self._abort_flag or self._closed:
                    aborted = True
                    break
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if not data_s or data_s == "[DONE]":
                    break
                try:
                    obj = json.loads(data_s)
                    choices = obj.get("choices") or []
                    if choices:
                        delta = choices[0].get("delta") or {}
                        tok = delta.get("content") or ""
                        if tok:
                            parts.append(tok)
                except Exception:
                    continue
        except Exception:
            if self._abort_flag or self._closed:
                aborted = True
            else:
                raise
        finally:
            with self._cond:
                if self._active_conn is conn:
                    self._active_conn = None
            try:
                conn.close()
            except Exception:
                pass
        return "".join(parts), aborted

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_job is None and not self._closed:
                    self._cond.wait(timeout=0.1)
                if self._closed:
                    return
                job = self._pending_job
                self._pending_job = None
                assert job is not None
                self._active_job_id = job.job_id
                self._abort_flag = False
                committed_snap = self.board_mgr.committed_board

            t0 = time.perf_counter()
            applied_board: Optional[ThoughtBoard] = None
            try:
                if job.listener is not None:
                    raw, aborted = self._call_thinker_stream(
                        job.user_transcript, max_tokens=16, think_max_tokens=0,
                        enable_thinking_override=False, listener=True)
                    if not aborted:
                        job.listener(raw)
                    continue
                prompt = self._build_user_prompt(job, committed_snap)
                if job.mode == "replan":
                    # Ultra-low-latency replan while Talker speaks its 1-clause bridge
                    think_budget = 0
                    enable_think_ov: Optional[bool] = False
                elif job.mode == "plan":
                    think_budget = 0
                    enable_think_ov = False
                elif job.mode == "committed":
                    think_budget = self.committed_think_tokens
                    enable_think_ov = None
                else:
                    think_budget = self.provisional_think_tokens
                    enable_think_ov = None

                raw_out, aborted = self._call_thinker_stream(
                    prompt,
                    max_tokens=job.max_tokens,
                    think_max_tokens=think_budget,
                    enable_thinking_override=enable_think_ov,
                )
                gen_ms = (time.perf_counter() - t0) * 1000.0
                if not aborted and raw_out.strip():
                    board = parse_thought_board(
                        raw_out,
                        prior_committed=committed_snap,
                        transcript=job.user_reaction if job.mode == "replan" else job.user_transcript,
                        acoustic=job.acoustic_hint,
                        epoch=job.epoch,
                        turn_id=job.turn_id,
                        revision=job.revision,
                        is_provisional=(job.mode != "committed"),
                        board_mode=job.mode,
                        gen_ms=gen_ms,
                        model_name=self.model_name,
                    )
                    board.source_voiced_frames = job.source_voiced_frames
                    with self._cond:
                        if job.mode == "committed":
                            if self.board_mgr.try_apply_committed(board):
                                applied_board = board
                        elif job.mode in ("plan", "replan"):
                            if self.board_mgr.try_apply_plan(board):
                                applied_board = board
                        else:
                            if self.board_mgr.try_apply_provisional(board):
                                applied_board = board
            except Exception as exc:
                print(f"[SplitBrainThinker] job({job.mode}) error: {exc}", flush=True)
            finally:
                if job.result_holder is not None:
                    job.result_holder[0] = applied_board
                if job.done_event is not None:
                    job.done_event.set()
                with self._cond:
                    self._active_job_id = 0
                    self._cond.notify_all()

            if applied_board is not None:
                if job.mode == "committed":
                    cb = self.on_committed
                elif job.mode in ("plan", "replan"):
                    cb = self.on_plan or self.on_provisional
                else:
                    cb = self.on_provisional
                if cb is not None:
                    try:
                        cb(applied_board)
                    except Exception as exc:
                        print(f"[SplitBrainThinker] callback error: {exc}", flush=True)
