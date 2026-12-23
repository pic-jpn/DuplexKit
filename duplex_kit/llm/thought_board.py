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

THINKER_SYSTEM_PROMPT = """あなたはリアルタイム全二重音声対話AIの裏側で動く「独立思考ボード更新器（Thinker-model）」です。
表側の軽量な発話モデル（Interaction-model）が賢く・正確に・自然な話し言葉で応答できるよう、これまでの確定ボード（記憶）、ユーザーの最新発話テキスト、声の特徴（韻律）、AI発話をもとに、指定されたタグ形式だけで簡潔に思考ボードを更新してください。

厳守ルール:
1. ユーザーが話の途中で条件・話題・要望を変更または訂正した場合は、古い意図に固執せず最新の意図へ上書きすること。
2. `[facts]` には、表の軽量モデルが回答に使える「具体的な事実・固有名詞・理由・答えるべき要点（60文字以内）」を1行で書くこと。雑談や特別な知識・具体例が不要、または発話が途中切れで曖昧な場合は `NONE` とだけ書くこと。
3. `[steer]` には、表の応答AIへ渡す「1行の具体的な応答方針メモ（45文字以内）」を書くこと。特別な軌道修正・条件絞り込み・簡潔化が不要、または書き起こしが文の途中で切れていて文意がまだ曖昧な場合は、推測で先走った方針を書かず必ず `NONE` とだけ書くこと。
4. 直前のAI発話が途中で中断されている場合、声に出した部分だけを既出として記録し、未発話の続きを既出扱いしないこと。
5. 余計な前置き・挨拶・マークダウン記号・思考過程（`<think>` 等）は一切出力せず、指定タグのみを出力すること。"""

_TAG_LINE_RE = re.compile(r"^\s*\[(transcript|acoustic|summary|intent|facts|steer)\]\s*(.*)$", re.IGNORECASE)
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

    epoch: int = 0
    turn_id: int = 0
    revision: int = 0
    is_provisional: bool = False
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

    def to_compact_context(self) -> str:
        lines: List[str] = []
        if self.summary.strip():
            lines.append(f"[summary]\n{self.summary.strip()}")
        else:
            lines.append("[summary] （会話開始直後・確定事項なし）")
        if self.intent.strip():
            lines.append(f"[intent] {self.intent.strip()}")
        return "\n".join(lines)

    def to_memo_note(self) -> str:
        parts: List[str] = []
        if self.has_active_facts:
            f_clean = self.facts.strip().splitlines()[0].strip()
            parts.append(f"要点: {f_clean}")
        if self.has_active_steer:
            s_clean = self.steer.strip().splitlines()[0].strip()
            parts.append(f"方針: {s_clean}")
        if not parts:
            return ""
        return f"[memo: {' / '.join(parts)}]"

    def to_ui_dict(self) -> Dict[str, Any]:
        return {
            "epoch": self.epoch,
            "turn_id": self.turn_id,
            "revision": self.revision,
            "is_provisional": self.is_provisional,
            "transcript": self.transcript,
            "acoustic": self.acoustic,
            "summary": self.summary,
            "intent": self.intent,
            "intent_confidence": self.intent_confidence,
            "facts": self.facts,
            "steer": self.steer,
            "has_active_steer": self.has_active_steer or self.has_active_facts,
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

    return ThoughtBoard(
        transcript=resolved_transcript,
        acoustic=resolved_acoustic,
        summary=summary,
        intent=intent,
        intent_confidence=conf,
        facts=facts,
        steer=steer,
        epoch=epoch,
        turn_id=turn_id,
        revision=revision,
        is_provisional=is_provisional,
        gen_ms=gen_ms,
        model_name=model_name,
        raw_output=cleaned,
    )


@dataclass
class BoardStateManager:
    """Host-side two-tier board lifecycle manager (`epoch` / `turn_id` / `revision`)."""

    epoch: int = 0
    turn_id: int = 0
    revision: int = 0
    committed_board: ThoughtBoard = field(default_factory=ThoughtBoard)
    provisional_board: Optional[ThoughtBoard] = None

    def reset(self) -> None:
        self.epoch = 0
        self.turn_id = 0
        self.revision = 0
        self.committed_board = ThoughtBoard()
        self.provisional_board = None

    def begin_user_turn(self) -> Tuple[int, int]:
        self.turn_id += 1
        self.revision = 0
        self.provisional_board = None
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
        return True

    def try_apply_committed(self, board: ThoughtBoard) -> bool:
        if board.epoch != self.epoch:
            return False
        self.epoch += 1
        board.epoch = self.epoch
        board.is_provisional = False
        self.committed_board = board
        self.provisional_board = None
        return True


@dataclass
class _ThinkJob:
    job_id: int
    mode: str  # "provisional" | "committed"
    epoch: int
    turn_id: int
    revision: int
    user_transcript: str
    acoustic_hint: str
    ai_response_text: str = ""
    max_tokens: int = 96
    source_voiced_frames: int = 0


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
            if self._pending_job is not None and self._pending_job.mode == "provisional":
                self._pending_job = None
            self._abort_flag = True
            self._abort_active_conn_locked()
            ep, tid = self.board_mgr.begin_user_turn()
            self._cond.notify_all()
            return ep, tid

    def submit_provisional(
        self,
        user_transcript: str,
        acoustic_hint: str = "",
        max_tokens: int = 80,
        source_voiced_frames: int = 0,
    ) -> Optional[int]:
        clean_t = (user_transcript or "").strip()
        if len(clean_t) < 3:
            return None
        with self._cond:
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
            if prov is None or not (prov.has_active_steer or prov.has_active_facts):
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
                "以下の3項目のみを各1行で簡潔に出力してください:\n"
                "[intent] 現時点の目的・条件・関心（末尾に確信度: high / mid / low / unknown）\n"
                "[facts] 表の軽量AIが答えるための具体的な固有名詞・知識・要点（60文字以内。不要・途中切れなら NONE）\n"
                "[steer] 表の応答AIへの1行方針メモ（45文字以内。不要・根拠弱なら NONE）"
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
    ) -> Tuple[str, bool]:
        sys_prompt = self.system_prompt
        if self.enable_thinking:
            sys_prompt = sys_prompt.replace(
                "5. 余計な前置き・挨拶・マークダウン記号・思考過程（`<think>` 等）は一切出力せず、指定タグのみを出力すること。",
                "5. 思考チャンネル内でユーザーの真意・ASR誤認識の補正・具体的な知識候補を簡潔に推論してから、最終出力では指定タグのみを出力すること。",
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
                enable_thinking=self.enable_thinking,
                think_max_tokens=int(think_max_tokens),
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
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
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
                prompt = self._build_user_prompt(job, committed_snap)
                think_budget = (
                    self.committed_think_tokens if job.mode == "committed" else self.provisional_think_tokens
                )
                raw_out, aborted = self._call_thinker_stream(
                    prompt,
                    max_tokens=job.max_tokens,
                    think_max_tokens=think_budget,
                )
                gen_ms = (time.perf_counter() - t0) * 1000.0
                if not aborted and raw_out.strip():
                    board = parse_thought_board(
                        raw_out,
                        prior_committed=committed_snap,
                        transcript=job.user_transcript,
                        acoustic=job.acoustic_hint,
                        epoch=job.epoch,
                        turn_id=job.turn_id,
                        revision=job.revision,
                        is_provisional=(job.mode == "provisional"),
                        gen_ms=gen_ms,
                        model_name=self.model_name,
                    )
                    board.source_voiced_frames = job.source_voiced_frames
                    with self._cond:
                        if job.mode == "committed":
                            if self.board_mgr.try_apply_committed(board):
                                applied_board = board
                        else:
                            if self.board_mgr.try_apply_provisional(board):
                                applied_board = board
            except Exception as exc:
                print(f"[SplitBrainThinker] job({job.mode}) error: {exc}", flush=True)
            finally:
                with self._cond:
                    self._active_job_id = 0
                    self._cond.notify_all()

            if applied_board is not None:
                cb = self.on_committed if job.mode == "committed" else self.on_provisional
                if cb is not None:
                    try:
                        cb(applied_board)
                    except Exception as exc:
                        print(f"[SplitBrainThinker] callback error: {exc}", flush=True)
