from dataclasses import dataclass
import http.client
import json
import re
import socket
import threading
import time
import urllib.request
from typing import Literal, Optional, Tuple

from ..models.config import DuplexKitConfig

_PUNCT_SPACE_RE = re.compile(r"[\s、。，・！!？?….,]+")
_ELONG_MULTI_RE = re.compile(r"ー{2,}")

_USER_BC_UNIT = (
    r"(?:うーん|うん+|んー|ん+|はい+|ええ+|え[ーえぇ]?|"
    r"へ[ーえぇ]+|ふーん|ふん+|ふむ+|"
    r"なるほど(?:ね[ーえぇ]?)?|そっか[ーあぁ]?|そうか[ーあぁ]?|そうそう|"
    r"そうだ(?:ね[ーえぇ]?|よね[ーえぇ]?|な[ーあぁ]?)|"
    r"そうです(?:ね[ーえぇ]?|よね[ーえぇ]?)|"
    r"そうなんだ[ーあぁ]?|そうなんです(?:ね[ーえぇ]?)|"
    r"たしかに[ーいぃ]?|確かに[ーいぃ]?|"
    r"わかる[ーうぅ]?|わかります[ーうぅ]?|"
    r"ほんと(?:に|ですか)?|本当(?:に|ですか)?|"
    r"まじ(?:で|ですか)?|マジ(?:で|ですか)?|"
    r"すごー?い|いいね[ーえぇ]?|いいじゃん|"
    r"おお+|おー|ああ+|あー|あっ|あ|"
    r"いや[ーあぁ]?|そう|りょうかい|了解|さようですか|左様ですか)"
)
_USER_BACKCHANNEL_FULL_RE = re.compile(rf"^(?:{_USER_BC_UNIT})+$")
_USER_BC_PARTIAL_TAIL = (
    r"(?:そう|そうで|そうです|そうなん|そうなんです|そっ|たしか|確|なるほ|わか|わかり|"
    r"ほん|ほんと|本当|まじ|マジ|すご|いい|いや|りょう|りょうか|了|さよ|左|左様|"
    r"へぇ|へえ|へ|ふ|ふー|ふむ|う|うん|うー|ん|あ|あー|ああ|お|おー|おお|え|えー|ええ|は|はい)"
)
_USER_BACKCHANNEL_PREFIX_FULL_RE = re.compile(rf"^(?:{_USER_BC_UNIT})*(?:{_USER_BC_PARTIAL_TAIL})$")
_EXPLICIT_BARGE_IN_CUE_RE = re.compile(
    r"(?:ちょっと待って|待って|ストップ|やめて|違う|ちがう|そうじゃなくて|じゃなくて|"
    r"ごめん|すみません|すいません|あのさ|あのね|ところで|その前に|先に|教えて|調べて|"
    r"なんで|何で|どうして|どこで|誰が)"
)
_EXPLICIT_ITSU_RE = re.compile(r"(?:^|[、。，\s])いつ(?:$|[、。，？?\s]|から|まで|頃|ごろ|に|の|です|か)")


def _normalize_jp_backchannel_surface(text: str) -> str:
    """句読点・空白のみを除去し、長音記号「ー」「〜」を保持・正規化した表層文字列を返す."""
    s = _PUNCT_SPACE_RE.sub("", text or "")
    if not s:
        return ""
    s = s.replace("〜", "ー")
    return _ELONG_MULTI_RE.sub("ー", s)


def has_explicit_barge_in_cue(text: str) -> bool:
    """ユーザー発話に明確な割り込み・停止・訂正・質問要求のキューが含まれるかを判定する."""
    raw = (text or "").strip()
    if not raw:
        return False
    if _EXPLICIT_ITSU_RE.search(raw):
        return True
    norm = _normalize_jp_backchannel_surface(raw)
    return bool(_EXPLICIT_BARGE_IN_CUE_RE.search(norm))


def is_pure_user_backchannel(text: str) -> bool:
    """単独または複合の日本語聞き手相槌（「あー」「そうですねぇ」「あ〜、確かに…」等）かを判定する."""
    if has_explicit_barge_in_cue(text):
        return False
    norm = _normalize_jp_backchannel_surface(text)
    if not norm:
        return False
    return bool(_USER_BACKCHANNEL_FULL_RE.match(norm))


def is_user_backchannel_prefix(text: str) -> bool:
    """途中発話が聞き手相槌（またはその自然な語頭）で構成されているかを判定する (明確な割り込みキュー時はFalse)."""
    if has_explicit_barge_in_cue(text):
        return False
    norm = _normalize_jp_backchannel_surface(text)
    if not norm:
        return True
    if _USER_BACKCHANNEL_FULL_RE.match(norm):
        return True
    return bool(_USER_BACKCHANNEL_PREFIX_FULL_RE.match(norm))


@dataclass(frozen=True)
class TurnGateDecision:
    """System-1 超軽量ローカル判定器 (1トークン推論) の判定結果."""

    action: Literal["continue_ai", "barge_in", "wait_user", "respond", "bc_now"]
    latency_ms: float = 0.0
    raw: str = ""
    used_ai: bool = False


class System1TurnGate:
    """
    Jev 型 System-1 ローカル判定器.
    専用ポート (既定 8081) の軽量日本語 LLM (`sarashina2.2-3b-instruct-q4_k_m.gguf`) に対して
    `max_tokens=1` / `temperature=0.0` で 1 ステップ問い合わせを行い、約 25〜45ms で
    1. AI 発話中のユーザー発話が「聞き手の相槌 (continue_ai)」か「本気の割り込み (barge_in)」か
    2. ユーザー発話が「まだ途中・相槌への頷きのみ (wait_user)」か「AI 応答待ち (respond)」か
    を文脈ベースで判定する.
    専用サーバー未起動時は自動で安全なルールベースへフォールバックする.
    """

    _SYS_AI_SPEAKING = (
        "あなたは日本語音声対話の割り込み判定器です。AIが話している最中にユーザーが発した言葉を判定し、"
        "必ず「A」または「B」の1文字のみ出力してください。\n"
        "A = 聞き手の相槌・同意・感想（うん/あー/へー/なるほど/そうですねぇ/あ〜、確かに…/すごいですね等）→ AIはそのまま話し続ける\n"
        "B = 本気の割り込み（質問/訂正/話題転換/停止要求/新しい用件）→ AIは話を止めて応答する\n"
        "例1) AI:「明日は晴れです。」 ユーザー:「へえ」 → A\n"
        "例2) AI:「まず構成ですが…」 ユーザー:「あ、ちょっと待って」 → B\n"
        "例3) AI:「手順を説明しますね。」 ユーザー:「あ〜、確かに…そうですねぇ」 → A\n"
        "例4) AI:「企画書について…」 ユーザー:「その前に予定を教えて」 → B"
    )

    _SYS_USER_TURN = (
        "あなたは日本語音声対話のターン完了判定器です。ユーザーの発話がAIの応答を待っているか判定し、"
        "必ず「A」または「B」の1文字のみ出力してください。\n"
        "A = まだ話の途中・言い淀み・AIの相槌への短い頷きのみで続きがありそう → 待機する\n"
        "B = 発話完了・報告・質問・依頼・AIの質問への返答（「うん」「はい」等）→ AIが応答を生成する\n"
        "例1) AI:「どうしました？」 ユーザー:「最近ずっと残業続きで」 → A\n"
        "例2) AI:「予定を確認しましょうか？」 ユーザー:「うん」 → B\n"
        "例3) AI:「（相槌: さようでございますか）」 ユーザー:「新しい企画を任されたんだけど、うん」 → A\n"
        "例4) AI:「はい、どうぞ！」 ユーザー:「明日の天気を教えてくれる？」 → B\n"
        "例5) AI:「そうなんですね」 ユーザー:「来月も新しい企画を任されることになったんだ！」 → B\n"
        "例6) AI:「確認しましょうか？」 ユーザー:「ん」 → B"
    )

    _SYS_BC_TIMING = (
        "あなたは日本語音声対話の全二重リスナー判定器です。話し手が現在話している途中のテキストを見て、"
        "今まさに無音を待たずに自然な相槌・短い共感を重ねて入れるべきか判定し、必ず「A」または「B」の1文字のみ出力してください。\n"
        "A = 今が自然な相槌ポイント（出来事・感情・状況のひとまとまりが出た、継続節で話が続いている）\n"
        "B = 今は打たない（まだ話題の導入・前置きだけ、単語の途中、質問・依頼の文末、言い切り）\n"
        "例1) 発話:「最近のAI音声対話技術の進歩について」 → B\n"
        "例2) 発話:「最近ずっと残業続きで、正直かなり疲れが溜まってるんだけど」 → A\n"
        "例3) 発話:「ねえ聞いてよ、今日のプレゼンが大成功してすごく嬉しかったんだけど」 → A\n"
        "例4) 発話:「明日の東京の天気を教えてくれますか」 → B\n"
        "例5) 発話:「昨日友達と新しいカフェに行ってさ」 → A\n"
        "例6) 発話:「あのね、最近新しいプロジェクトの」 → B\n"
        "例7) 発話:「ねえ聞いてよ、昨日」 → B"
    )

    _SYS_FAST_BC_PLAN = (
        "あなたは日本語音声対話のリアルタイム傾聴相槌器です。話し手の途中発話・声の調子・ペルソナを見て、"
        "相手の話を邪魔せず空気と語彙に合う自然な短い相槌・共感フレーズ（2〜14文字）を `絵文字|相槌|話速|音量` の1行のみで出力してください。"
        "質問・依頼の途中や数文字の導入だけで打つべきでない時は `SKIP` のみ出力してください。\n"
        "絵文字: 😊(温か) 😆(明るい) 🫶(寄り添い) 😥(心配) 😲(驚き) 🤔(共感・納得) 👌(落ち着き)\n"
        "厳守:\n"
        "1. 単調な一語（「うん」「はい」等）の連発を避け、文脈に合う豊かな相槌（「あ〜、確かに…」「そうですねぇ」「うんうん、なるほど」「いやぁ、大変だ…」「へぇ〜、すごい！」等）を自然に使い分ける。\n"
        "2. 質問への本編回答や会話の主導権奪取は禁止。疑問・依頼（「〜教えて」「〜ですか」等）や冒頭数文字の時は必ず `SKIP`。\n"
        "3. 【感情価の安全策】疲労・困りごと・失敗・愚痴などのネガティブな話題では、話し手の声が大きくても絶対に明るい `😆` を使わず `🫶` `😥` `🤔` を使う。\n"
        "4. ペルソナの口調（敬語・執事・丁寧語なら「そうですねぇ」「ええ、確かに…」「なるほど」「左様でございますか」等、タメ口禁止）を厳守。\n"
        "5. `重複禁止` にある直近表現は絶対に使わない。\n"
        "出力例:\n"
        "😊|そうですねぇ|0.96|0.46\n"
        "🤔|あ〜、確かに…|0.94|0.45\n"
        "🫶|いやぁ、大変だ…|0.90|0.44\n"
        "😆|へぇ〜、すごい！|1.04|0.48\n"
        "👌|ええ、なるほど|0.98|0.45\n"
        "SKIP"
    )

    def __init__(self, config: DuplexKitConfig):
        self.config = config
        self.host = "127.0.0.1"
        self.port = int(config.turn_gate_port)
        self.model_name = config.turn_gate_model_name
        self.timeout_sec = float(config.turn_gate_timeout_sec)
        self._lock = threading.Lock()
        self._conn: Optional[http.client.HTTPConnection] = None
        self._bg_lock = threading.Lock()
        self._bg_conn: Optional[http.client.HTTPConnection] = None
        self._available: bool = False
        self._last_health_check: float = 0.0
        if config.enable_system1_turn_gate and config.llm_backend != "mock":
            self._check_health(force=True)
            if self._available:
                self._warmup_prefixes()

    @property
    def is_available(self) -> bool:
        if not self.config.enable_system1_turn_gate or self.config.llm_backend == "mock":
            return False
        if not self._available and (time.monotonic() - self._last_health_check) > 10.0:
            self._check_health(force=True)
        return self._available

    def _check_health(self, force: bool = False) -> bool:
        now = time.monotonic()
        if not force and (now - self._last_health_check) < 5.0:
            return self._available
        self._last_health_check = now
        try:
            req = urllib.request.Request(f"http://{self.host}:{self.port}/health", method="GET")
            with urllib.request.urlopen(req, timeout=0.6) as resp:
                self._available = resp.status == 200
        except Exception:
            self._available = False
        return self._available

    def _warmup_prefixes(self) -> None:
        """3並列スロット分のシステムプロンプト KV キャッシュを事前ウォームアップする."""
        try:
            self._query_single_token(self._SYS_AI_SPEAKING, "AI:「テスト」 ユーザー:「うん」 → ")
            self._query_single_token(self._SYS_USER_TURN, "AI:「テスト」 ユーザー:「うん」 → ")
            self.plan_backchannel("AI", "テストだけど", "テストだけど", "標準", "なし")
        except Exception:
            pass

    def plan_backchannel(
        self,
        persona_short: str,
        partial_text: str,
        new_segment: str,
        prosody_str: str,
        recent_bc_str: str,
    ) -> Tuple[Optional[str], float]:
        """専用 System-1 サーバー (port 8081, 独立スロット) で 1 ホップ (~125ms) で相槌選択と SKIP 判定を同時実行する."""
        if not self.is_available:
            return None, 0.0
        user_msg = (
            f"ペルソナ:{persona_short}\n"
            f"途中発話:「{self._clean_snippet(partial_text, 90)}」\n"
            f"新規追加:「{self._clean_snippet(new_segment, 45)}」\n"
            f"声:{prosody_str}\n"
            f"重複禁止:{recent_bc_str}"
        )
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": self._SYS_FAST_BC_PLAN},
                    {"role": "user", "content": user_msg},
                ],
                "temperature": 0.45,
                "max_tokens": 24,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        t0 = time.perf_counter()
        with self._bg_lock:
            for _ in range(2):
                try:
                    if self._bg_conn is None:
                        self._bg_conn = http.client.HTTPConnection(self.host, self.port, timeout=0.8)
                    else:
                        self._bg_conn.timeout = 0.8
                        if self._bg_conn.sock is not None:
                            self._bg_conn.sock.settimeout(0.8)
                    self._bg_conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
                    if self._bg_conn.sock is not None:
                        try:
                            self._bg_conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    resp = self._bg_conn.getresponse()
                    raw_bytes = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"TurnGate BC HTTP {resp.status}")
                    data = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
                    content = str(data["choices"][0]["message"].get("content") or "").strip()
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return content, ms
                except Exception:
                    if self._bg_conn is not None:
                        try:
                            self._bg_conn.close()
                        except Exception:
                            pass
                        self._bg_conn = None
        return None, round((time.perf_counter() - t0) * 1000.0, 1)

    def _query_single_token(self, system_prompt: str, user_prompt: str) -> Optional[str]:
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.0,
                "max_tokens": 3,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        with self._lock:
            for _ in range(2):
                try:
                    if self._conn is None:
                        self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_sec)
                    else:
                        self._conn.timeout = self.timeout_sec
                        if self._conn.sock is not None:
                            self._conn.sock.settimeout(self.timeout_sec)
                    self._conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
                    if self._conn.sock is not None:
                        try:
                            self._conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    resp = self._conn.getresponse()
                    raw_bytes = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"TurnGate HTTP {resp.status}")
                    data = json.loads(raw_bytes.decode("utf-8", errors="ignore"))
                    content = str(data["choices"][0]["message"].get("content") or "").strip().upper()
                    m = re.search(r"[AB]", content)
                    return m.group(0) if m else (content[:1] if content else None)
                except Exception:
                    if self._conn is not None:
                        try:
                            self._conn.close()
                        except Exception:
                            pass
                        self._conn = None
            return None

    @staticmethod
    def _clean_snippet(text: str, max_len: int = 80) -> str:
        s = re.sub(r"\s+", " ", (text or "")).strip()
        return (s[-max_len:] if len(s) > max_len else s) or "なし"

    def decide_during_ai_speech(
        self,
        ai_spoken_text: str,
        user_text: str,
    ) -> TurnGateDecision:
        """
        AI 本編発話中に検出されたユーザー発話が「聞き手の相槌 (continue_ai)」か
        「本気の割り込み (barge_in)」かを判定する.
        """
        clean_u = re.sub(r"\s+", "", user_text or "")
        if not clean_u:
            return TurnGateDecision(action="continue_ai", latency_ms=0.0, raw="EMPTY", used_ai=False)

        # 典型的な単独・複合相槌（「うん」「あー」「そうですねぇ」「あ〜、確かに…」等）は 0ms で確実に聞き手相槌として扱う
        if is_pure_user_backchannel(user_text):
            return TurnGateDecision(action="continue_ai", latency_ms=0.0, raw="LEXICAL_BC_A", used_ai=False)

        if self.is_available:
            t0 = time.perf_counter()
            u_prompt = f"AI:「{self._clean_snippet(ai_spoken_text)}」 ユーザー:「{self._clean_snippet(user_text)}」 → "
            tok = self._query_single_token(self._SYS_AI_SPEAKING, u_prompt)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if tok == "A":
                return TurnGateDecision(action="continue_ai", latency_ms=ms, raw="A", used_ai=True)
            if tok == "B":
                return TurnGateDecision(action="barge_in", latency_ms=ms, raw="B", used_ai=True)

        # 安全フォールバック (専用サーバー未起動時 / タイムアウト時: デフォルトは明確な割り込みキュー以外はAI継続)
        if has_explicit_barge_in_cue(user_text):
            return TurnGateDecision(action="barge_in", latency_ms=0.0, raw="FALLBACK_B", used_ai=False)
        return TurnGateDecision(action="continue_ai", latency_ms=0.0, raw="FALLBACK_A", used_ai=False)

    def decide_user_turn_complete(
        self,
        ai_last_text: str,
        user_text: str,
        after_ai_backchannel: bool = False,
    ) -> TurnGateDecision:
        """
        ユーザー発話が無音に入った際、AI が応答生成に進むべき (respond) か
        まだ話の途中・相槌への短い頷きのみで待機すべき (wait_user) かを判定する.
        """
        clean_u = re.sub(r"\s+", "", user_text or "")
        if not clean_u:
            return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="EMPTY", used_ai=False)

        ai_ctx = f"（相槌: {self._clean_snippet(ai_last_text, 30)}）" if after_ai_backchannel else self._clean_snippet(ai_last_text)
        if self.is_available:
            t0 = time.perf_counter()
            u_prompt = f"AI:「{ai_ctx}」 ユーザー:「{self._clean_snippet(user_text)}」 → "
            tok = self._query_single_token(self._SYS_USER_TURN, u_prompt)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if tok == "A":
                return TurnGateDecision(action="wait_user", latency_ms=ms, raw="A", used_ai=True)
            if tok == "B":
                return TurnGateDecision(action="respond", latency_ms=ms, raw="B", used_ai=True)

        # フォールバック: AI が疑問文で終わった直後の「うん」「はい」等は応答へ、相槌直後は待機へ
        if after_ai_backchannel and is_pure_user_backchannel(clean_u):
            return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="FALLBACK_A", used_ai=False)
        if (ai_last_text or "").rstrip().endswith(("?", "？", "か", "か。", "ね", "ね？")):
            return TurnGateDecision(action="respond", latency_ms=0.0, raw="FALLBACK_B", used_ai=False)
        if is_pure_user_backchannel(clean_u):
            return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="FALLBACK_A", used_ai=False)
        return TurnGateDecision(action="respond", latency_ms=0.0, raw="FALLBACK_B", used_ai=False)

    def decide_backchannel_now(
        self,
        partial_text: str,
        new_segment: str = "",
    ) -> TurnGateDecision:
        """
        ユーザー発話中に無音を待たず、今この瞬間に相槌・短い共感を重ねて打つべき (bc_now) か
        まだ待つべき (wait_user) かを 1 トークン (~30ms) で判定する.
        """
        clean_p = re.sub(r"\s+", "", partial_text or "")
        if len(clean_p) < 6:
            return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="TOO_SHORT", used_ai=False)
        if clean_p.endswith(("?", "？", "!", "！", "。")):
            return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="END_PUNCT", used_ai=False)

        if self.is_available:
            t0 = time.perf_counter()
            snippet = self._clean_snippet(partial_text, max_len=90)
            if new_segment and new_segment != partial_text:
                u_prompt = f"発話:「{snippet}」（直近追加:「{self._clean_snippet(new_segment, 40)}」） → "
            else:
                u_prompt = f"発話:「{snippet}」 → "
            tok = self._query_single_token(self._SYS_BC_TIMING, u_prompt)
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if tok == "A":
                return TurnGateDecision(action="bc_now", latency_ms=ms, raw="A", used_ai=True)
            if tok == "B":
                return TurnGateDecision(action="wait_user", latency_ms=ms, raw="B", used_ai=True)

        return TurnGateDecision(action="wait_user", latency_ms=0.0, raw="FALLBACK_WAIT", used_ai=False)
