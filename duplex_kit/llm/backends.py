from dataclasses import dataclass, field
import http.client
import json
from pathlib import Path
from queue import Queue
import re
import socket
import subprocess
from threading import Lock, Thread
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import torch

from ..models.config import DuplexKitConfig


STYLE_PRESETS: Dict[str, Tuple[float, float, float, float, float]] = {
    # style_name -> (duration_scale: 小さいほど速い, pause_after_sec: 句点後の自然な間, gain, cfg_scale_text, cfg_scale_speaker)
    "natural": (1.00, 0.48, 1.00, 2.95, 5.0),
    "cheerful": (0.96, 0.42, 1.02, 3.10, 4.9),
    "gentle": (1.04, 0.56, 0.97, 2.80, 5.1),
    "calm": (1.03, 0.52, 0.98, 2.85, 5.1),
    "apologetic": (1.04, 0.54, 0.96, 2.80, 5.1),
    "empathetic": (1.05, 0.58, 0.97, 2.80, 5.1),
}


@dataclass
class SpeechStyleDirective:
    """
    双方向パラ言語ブリッジの出力側ディレクティブ.
    LLMが出力したスタイル指定 (`[C]/[G]/[E]/[N]`, `[style: gentle]` 等) や文脈ポーズ指定 (`[p:s]/[p:m]/[p:l]`) を保持し、
    ゼロショットTTS (`Irodori-TTS`) の話速・抑揚CFG・文間ポーズ・声量をリアルタイム制御する.
    """

    style: str = "natural"
    duration_scale: float = 1.00
    pause_after_sec: float = 0.30
    gain: float = 1.00
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    explicit_pause: bool = False

    @property
    def speaking_rate(self) -> float:
        """話速倍率 (= 1.0 / duration_scale). 1.0 より大きいほど速い."""
        return round(1.0 / max(1e-3, float(self.duration_scale)), 3)

    @classmethod
    def from_name(cls, name: str, speed_override: Optional[float] = None) -> "SpeechStyleDirective":
        key = name.strip().lower()
        dur, pause, gain, cfg_t, cfg_s = STYLE_PRESETS.get(key, STYLE_PRESETS["natural"])
        if speed_override is not None:
            # speed_override > 1.0 は速め (= duration_scale 小), < 1.0 はゆっくり (= duration_scale 大)
            dur = float(max(0.75, min(1.35, 1.0 / max(0.5, speed_override))))
        return cls(
            style=key if key in STYLE_PRESETS else "natural",
            duration_scale=round(dur, 3),
            pause_after_sec=round(pause, 3),
            gain=round(gain, 3),
            cfg_scale_text=round(cfg_t, 2),
            cfg_scale_speaker=round(cfg_s, 2),
            explicit_pause=False,
        )


@dataclass
class LLMStreamEvent:
    """プラガブルLLMストリームから文節単位で送出されるイベント."""

    kind: Literal["clause", "tool_call_start", "tool_call", "done"]
    text: str = ""
    style: SpeechStyleDirective = field(default_factory=SpeechStyleDirective)
    tool_name: Optional[str] = None
    tool_arguments: Optional[Dict[str, Any]] = None


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def strip_thinking_blocks(text: str) -> str:
    """アシスタント応答テキストから `<think>...</think>`（未閉鎖含む）を除去する."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


class ClauseStreamParser:
    """
    LLMのトークンストリームをリアルタイムに受け取り、
    1. `[style: gentle]` / `<style tone="gentle" speed="0.9">` 等のパラ言語スタイルタグを抽出・除去
    2. `<tool_call>{"name": ..., "arguments": ...}</tool_call>` を検出してツールイベントとして分離
    3. 発話テキストを自然な文節・句読点単位に分割して順次 TTS へ送出するパーサ.
    """

    _STYLE_BRACKET_RE = re.compile(
        r"\[(?:style|tone|emotion)\s*:\s*([a-zA-Z_]+)(?:\s*,\s*speed\s*=\s*([0-9.]+))?[^\]]*\]",
        re.IGNORECASE,
    )
    _STYLE_XML_RE = re.compile(
        r"<\s*style[^>]*?(?:tone|name)\s*=\s*['\"]([a-zA-Z_]+)['\"][^>]*?>",
        re.IGNORECASE,
    )
    _STYLE_CLOSE_XML_RE = re.compile(r"</\s*style\s*>", re.IGNORECASE)
    _SHORT_TONE_RE = re.compile(r"\[([CGEN])\]", re.IGNORECASE)
    _PAUSE_TAG_RE = re.compile(r"\[p\s*:\s*([sml])\]", re.IGNORECASE)
    _SHORT_TONE_MAP = {"C": "cheerful", "G": "gentle", "E": "empathetic", "N": "natural"}
    _PAUSE_TAG_MAP = {"s": 0.24, "m": 0.48, "l": 0.72}
    _MD_SYMBOLS_RE = re.compile(r"[\*\#`_~]+")
    _EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf]")
    _BRACKET_RE = re.compile(r"\[[^\]]*\]")
    _SENTENCE_END = set("。！？!?\n")
    _CLAUSE_PUNCT = set("、，,")

    def __init__(
        self,
        default_style: Optional[SpeechStyleDirective] = None,
        first_clause_min_comma_len: int = 6,
        second_clause_min_comma_len: int = 22,
        comma_pause_after_sec: float = 0.04,
    ):
        self.current_style = default_style or SpeechStyleDirective()
        self.first_clause_min_comma_len = int(first_clause_min_comma_len)
        self.second_clause_min_comma_len = int(second_clause_min_comma_len)
        self.comma_pause_after_sec = float(comma_pause_after_sec)
        self.buffer = ""
        self.in_think = False
        self.think_buffer = ""
        self.collected_thinking = ""
        self.in_tool_call = False
        self.tool_buffer = ""
        self.emitted_clause_count = 0

    def feed(self, token_chunk: str) -> List[LLMStreamEvent]:
        events: List[LLMStreamEvent] = []
        self.buffer += token_chunk

        while self.buffer:
            if self.in_think:
                end_idx = self.buffer.find("</think>")
                if end_idx == -1:
                    # 末尾に `</think>` の先頭断片が来かけている場合だけ残す
                    lt_pos = self.buffer.rfind("<")
                    if lt_pos != -1 and len(self.buffer) - lt_pos < 9:
                        self.think_buffer += self.buffer[:lt_pos]
                        self.buffer = self.buffer[lt_pos:]
                    else:
                        self.think_buffer += self.buffer
                        self.buffer = ""
                    break
                self.think_buffer += self.buffer[:end_idx]
                self.buffer = self.buffer[end_idx + len("</think>") :]
                if self.think_buffer.strip():
                    self.collected_thinking = (
                        f"{self.collected_thinking}\n{self.think_buffer.strip()}".strip()
                        if self.collected_thinking
                        else self.think_buffer.strip()
                    )
                self.think_buffer = ""
                self.in_think = False
                continue

            if self.in_tool_call:
                end_idx = self.buffer.find("</tool_call>")
                if end_idx == -1:
                    self.tool_buffer += self.buffer
                    self.buffer = ""
                    break
                self.tool_buffer += self.buffer[:end_idx]
                self.buffer = self.buffer[end_idx + len("</tool_call>") :]
                self.in_tool_call = False
                ev = self._parse_tool_json(self.tool_buffer)
                self.tool_buffer = ""
                if ev is not None:
                    events.append(ev)
                continue

            # `<think>` と `<tool_call>` のうち先に出現する開始タグを検出
            th_idx = self.buffer.find("<think>")
            tc_idx = self.buffer.find("<tool_call>")
            if th_idx != -1 and (tc_idx == -1 or th_idx < tc_idx):
                before = self.buffer[:th_idx]
                self.buffer = self.buffer[th_idx + len("<think>") :]
                if before:
                    events.extend(self._extract_clauses(before, flush_all=True))
                self.in_think = True
                self.think_buffer = ""
                continue

            if tc_idx != -1:
                before = self.buffer[:tc_idx]
                self.buffer = self.buffer[tc_idx + len("<tool_call>") :]
                events.extend(self._extract_clauses(before, flush_all=True))
                events.append(LLMStreamEvent(kind="tool_call_start", style=self.current_style))
                self.in_tool_call = True
                self.tool_buffer = ""
                continue

            # まだ `<think>` / `<tool_call>` タグの途中かもしれない末尾 (`<` を含む場合) は保持
            lt_pos = self.buffer.rfind("<")
            if lt_pos != -1 and len(self.buffer) - lt_pos < 14:
                safe_part = self.buffer[:lt_pos]
                self.buffer = self.buffer[lt_pos:]
                events.extend(self._extract_clauses(safe_part, flush_all=False))
                break

            events.extend(self._extract_clauses_from_buffer(flush_all=False))
            break

        return events

    def finalize(self) -> List[LLMStreamEvent]:
        events: List[LLMStreamEvent] = []
        if self.in_think:
            rem_think = (self.think_buffer + self.buffer).strip()
            if rem_think:
                self.collected_thinking = (
                    f"{self.collected_thinking}\n{rem_think}".strip()
                    if self.collected_thinking
                    else rem_think
                )
            self.think_buffer = ""
            self.buffer = ""
            self.in_think = False
        if self.in_tool_call and self.tool_buffer.strip():
            ev = self._parse_tool_json(self.tool_buffer)
            if ev is not None:
                events.append(ev)
            self.in_tool_call = False
            self.tool_buffer = ""
        if self.buffer.strip():
            events.extend(self._extract_clauses_from_buffer(flush_all=True))
        events.append(LLMStreamEvent(kind="done", style=self.current_style))
        return events

    def _consume_style_tags(self, text: str) -> str:
        def _on_bracket(m: re.Match) -> str:
            st_name = m.group(1)
            spd = float(m.group(2)) if m.group(2) else None
            self.current_style = SpeechStyleDirective.from_name(st_name, speed_override=spd)
            return ""

        def _on_xml(m: re.Match) -> str:
            st_name = m.group(1)
            self.current_style = SpeechStyleDirective.from_name(st_name)
            return ""

        text = self._STYLE_BRACKET_RE.sub(_on_bracket, text)
        text = self._STYLE_XML_RE.sub(_on_xml, text)
        return self._STYLE_CLOSE_XML_RE.sub("", text)

    def _consume_leading_inline_tags(self) -> None:
        """バッファ先頭のインライン感情タグ `[C]/[G]/[E]/[N]` を現在スタイルへ反映して消費する."""
        while True:
            stripped = self.buffer.lstrip()
            m = self._SHORT_TONE_RE.match(stripped)
            if not m:
                break
            st_name = self._SHORT_TONE_MAP.get(m.group(1).upper(), "natural")
            self.current_style = SpeechStyleDirective.from_name(st_name)
            self.buffer = stripped[m.end() :]

    def _consume_trailing_pause_tag(self) -> Optional[float]:
        """文末直後に続く `[p:s]/[p:m]/[p:l]` があれば消費してポーズ秒数を返す."""
        stripped = self.buffer.lstrip()
        m = self._PAUSE_TAG_RE.match(stripped)
        if not m:
            return None
        sec = self._PAUSE_TAG_MAP.get(m.group(1).lower(), 0.30)
        self.buffer = stripped[m.end() :]
        return sec

    @classmethod
    def _clean_spoken_text(cls, text: str) -> str:
        # マークダウン記号や絵文字・孤立カッコを除去し、TTSが自然に発音できる日本語文に整える
        t = cls._MD_SYMBOLS_RE.sub("", text)
        t = cls._EMOJI_RE.sub("", t)
        t = cls._BRACKET_RE.sub("", t)
        return t.strip()

    def _extract_clauses(self, raw_chunk: str, flush_all: bool) -> List[LLMStreamEvent]:
        prev_buf = self.buffer
        self.buffer = raw_chunk
        evs = self._extract_clauses_from_buffer(flush_all=flush_all)
        rem = self.buffer
        self.buffer = rem + prev_buf if not flush_all else prev_buf
        return evs

    def _extract_clauses_from_buffer(self, flush_all: bool) -> List[LLMStreamEvent]:
        self.buffer = self._consume_style_tags(self.buffer)
        # 未完了の `[style:...` が末尾にある場合は待つ
        if not flush_all:
            lb = self.buffer.rfind("[")
            rb = self.buffer.rfind("]")
            if lb != -1 and lb > rb and len(self.buffer) - lb < 36:
                return []

        events: List[LLMStreamEvent] = []
        while self.buffer:
            self._consume_leading_inline_tags()
            if not self.buffer:
                break
            split_pos = -1
            is_comma_split = False
            explicit_pause_sec: Optional[float] = None

            # 文中にある感情切替タグ `[C]/[G]/[E]/[N]` や明示ポーズタグ `[p:s]/[p:m]/[p:l]` の直前で区切る
            m_pause = self._PAUSE_TAG_RE.search(self.buffer)
            m_tone = self._SHORT_TONE_RE.search(self.buffer)

            if self.emitted_clause_count == 0:
                min_comma_len = self.first_clause_min_comma_len
            elif self.emitted_clause_count == 1 and self.second_clause_min_comma_len < 999:
                min_comma_len = min(10, self.second_clause_min_comma_len)
            else:
                min_comma_len = self.second_clause_min_comma_len

            for idx, ch in enumerate(self.buffer):
                if ch in self._SENTENCE_END and idx >= 3:
                    split_pos = idx + 1
                    is_comma_split = False
                    break
                if ch in self._CLAUSE_PUNCT and idx >= min_comma_len:
                    split_pos = idx + 1
                    is_comma_split = True
                    break

            # 明示ポーズタグ `[p:...]` が通常区切りより前にある場合はそこで区切る
            if m_pause is not None and (split_pos == -1 or m_pause.start() < split_pos):
                piece = self.buffer[: m_pause.start()]
                explicit_pause_sec = self._PAUSE_TAG_MAP.get(m_pause.group(1).lower(), 0.30)
                self.buffer = self.buffer[m_pause.end() :]
                cleaned = self._clean_spoken_text(piece)
                if cleaned:
                    self.emitted_clause_count += 1
                    clause_style = SpeechStyleDirective(
                        style=self.current_style.style,
                        duration_scale=self.current_style.duration_scale,
                        pause_after_sec=explicit_pause_sec,
                        gain=self.current_style.gain,
                        cfg_scale_text=self.current_style.cfg_scale_text,
                        cfg_scale_speaker=self.current_style.cfg_scale_speaker,
                        explicit_pause=True,
                    )
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=clause_style))
                continue

            # 文中トーン切替タグ `[C]/[G]/[E]/[N]` が通常区切りより前にある場合は直前までを現在トーンでフラッシュ
            if m_tone is not None and m_tone.start() > 0 and (split_pos == -1 or m_tone.start() < split_pos):
                piece = self.buffer[: m_tone.start()]
                self.buffer = self.buffer[m_tone.start() :]
                cleaned = self._clean_spoken_text(piece)
                if cleaned:
                    self.emitted_clause_count += 1
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=self.current_style))
                continue

            if split_pos != -1:
                # 直後に `[p:...]` が来かけている場合は次チャンクまで少し待つ
                rem_after = self.buffer[split_pos:].lstrip()
                if not flush_all and rem_after.startswith("[") and "]" not in rem_after and len(rem_after) < 8:
                    break
                piece = self.buffer[:split_pos]
                self.buffer = self.buffer[split_pos:]
                explicit_pause_sec = self._consume_trailing_pause_tag()
                cleaned = self._clean_spoken_text(piece)
                if cleaned:
                    self.emitted_clause_count += 1
                    if explicit_pause_sec is not None:
                        clause_style = SpeechStyleDirective(
                            style=self.current_style.style,
                            duration_scale=self.current_style.duration_scale,
                            pause_after_sec=explicit_pause_sec,
                            gain=self.current_style.gain,
                            cfg_scale_text=self.current_style.cfg_scale_text,
                            cfg_scale_speaker=self.current_style.cfg_scale_speaker,
                            explicit_pause=True,
                        )
                    elif is_comma_split:
                        clause_style = SpeechStyleDirective(
                            style=self.current_style.style,
                            duration_scale=self.current_style.duration_scale,
                            pause_after_sec=self.comma_pause_after_sec,
                            gain=self.current_style.gain,
                            cfg_scale_text=self.current_style.cfg_scale_text,
                            cfg_scale_speaker=self.current_style.cfg_scale_speaker,
                            explicit_pause=False,
                        )
                    else:
                        clause_style = self.current_style
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=clause_style))
            else:
                break

        if flush_all and self.buffer.strip():
            cleaned = self._clean_spoken_text(self.buffer)
            self.buffer = ""
            if cleaned:
                self.emitted_clause_count += 1
                events.append(LLMStreamEvent(kind="clause", text=cleaned, style=self.current_style))

        return events

    def _parse_tool_json(self, raw: str) -> Optional[LLMStreamEvent]:
        clean = raw.strip()
        try:
            parsed = json.loads(clean)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", clean, re.S)
            if m is None:
                return None
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return None
        if isinstance(parsed, dict) and "name" in parsed:
            args = parsed.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            return LLMStreamEvent(
                kind="tool_call",
                style=self.current_style,
                tool_name=str(parsed["name"]),
                tool_arguments=args if isinstance(args, dict) else {},
            )
        return None


def build_duplex_system_prompt(
    persona_prompt: str,
    tools: Optional[Sequence[Dict[str, Any]]] = None,
    enable_paralinguistic_bridge: bool = True,
    enable_kana_reading_assist: bool = False,
) -> str:
    """任意のプラグインLLM向けに、全二重音声対話・パラ言語制御・ツール呼び出し規約を伝える簡潔なシステムプロンプトを構築する."""
    lines = [
        persona_prompt.strip(),
        "通常時は出力がそのまま音声合成(TTS)で読み上げられるため、記号・箇条書き・絵文字・過度な感嘆符「！」は使わず、自然な位置に読点「、」や句点「。」を入れた落ち着いた話し言葉1〜2文で簡潔にキャッチボールしてください（直前に相槌を打った場合は「なるほど」「はい」などを繰り返さず自然に本題へ繋げてください。詳しく説明を求められた時のみ丁寧に詳しく答えてください）。",
    ]
    if enable_kana_reading_assist:
        lines.append(
            "【音声読み上げ用・ひらがな優先ルール】読み方が文脈で変わる同形異音語（辛い=からい/つらい、人気=にんき/ひとけ、一日=ついたち/いちにち、市場=いちば/しじょう、生物=なまもの/せいぶつ、降水=こうすい、昨日=きのう、今日=きょう）や難読漢字を使うときは、漢字を使わず最初からひらがなで書いてください。「漢字(かな)」のような括弧つきふりがなや、「おかし菓子」「からい辛い」のような漢字とかなの重複併記は絶対に使わず、該当語だけをひらがなに置き換えてください。特に「辛い」は文脈に応じて必ず「からい」または「つらい」とひらがなで書き、漢字の「辛い」は出力しないでください。"
        )
    if enable_paralinguistic_bridge:
        lines.append(
            "入力の `[User Audio Style: ...]` から声の調子(元気・疲労等)も汲み取り、`[style: ...]` 等のタグは出力せず共感的な話し言葉で応答してください。"
        )
    if tools:
        tools_list = list(tools)
        tools_json = json.dumps(tools_list, ensure_ascii=False)
        first_tool = tools_list[0]
        ex_name = str(first_tool.get("name") or "tool_name")
        raw_desc = str(first_tool.get("description") or ex_name).strip().rstrip("。.")
        props = ((first_tool.get("parameters") or {}).get("properties") or {})
        ex_args: Dict[str, Any] = {}
        first_str_val = ""
        for k, spec in list(props.items())[:2]:
            p_type = (spec or {}).get("type", "string")
            if p_type in ("integer", "number"):
                ex_args[k] = 5
            elif p_type == "boolean":
                ex_args[k] = True
            else:
                val = "横浜" if ("loc" in k.lower() or "city" in k.lower() or "都市" in str(spec)) else "サンプル"
                ex_args[k] = val
                if not first_str_val:
                    first_str_val = val
        ex_call = json.dumps({"name": ex_name, "arguments": ex_args}, ensure_ascii=False)
        core_topic = re.sub(r"^(?:指定された|指定の|任意の)?[^\s、。]{1,6}の", "", raw_desc)
        core_topic = re.sub(r"を?(?:取得する|調べる|検索する|実行する|確認する|計算する)$", "", core_topic).strip() or raw_desc
        ex_user_utt = (
            f"明日の{first_str_val}の{core_topic}を調べて教えてくれますか"
            if first_str_val
            else f"{core_topic}を調べて教えてくれますか"
        )
        all_descs = " / ".join(
            f"{t.get('name')}（{t.get('description', '')}）" for t in tools_list if t.get("name")
        )
        lines.extend(
            [
                f"利用可能ツール: {tools_json}",
                f"【例外】ユーザーの発話が登録ツールの説明（{all_descs}）に該当する質問である場合のみ、返事の文章は一切書かず1文字目から `<tool_call>` タグだけを出力してください（待機フレーズは音声側が自動再生します）:",
                f"ユーザー発話例: {ex_user_utt}",
                f"あなたの出力例: <tool_call>{ex_call}</tool_call>",
                "上記ツールに関係しない話題（予定・紅茶・音楽・雑談など）では `<tool_call>` を絶対に出力しないでください。",
            ]
        )
    return "\n".join(lines)


class BaseLLMBackend:
    """任意の既存LLMを学習ゼロで差し替えるための共通バックエンド基底クラス."""

    def stream_raw_tokens(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.4,
        max_new_tokens: int = 220,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Iterator[str]:
        raise NotImplementedError

    def complete_short(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.5,
        max_new_tokens: int = 48,
        timeout_sec: float = 2.5,
    ) -> str:
        """投機的相槌生成など、極短・非ストリーミングの補助推論を実行する."""
        return "".join(
            self.stream_raw_tokens(
                messages=messages,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
            )
        ).strip()

    def warm_kv_prefix(self, messages: List[Dict[str, str]]) -> float:
        """会話履歴プレフィックスのKVキャッシュを先行プリフィルする (非対応バックエンドは0.0を返す)."""
        del messages
        return 0.0

    def stream_duplex_events(
        self,
        messages: List[Dict[str, str]],
        default_style: Optional[SpeechStyleDirective] = None,
        temperature: float = 0.4,
        max_new_tokens: int = 220,
        first_clause_min_comma_len: int = 6,
        second_clause_min_comma_len: int = 22,
        comma_pause_after_sec: float = 0.06,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Iterator[LLMStreamEvent]:
        parser = ClauseStreamParser(
            default_style=default_style,
            first_clause_min_comma_len=first_clause_min_comma_len,
            second_clause_min_comma_len=second_clause_min_comma_len,
            comma_pause_after_sec=comma_pause_after_sec,
        )
        for chunk in self.stream_raw_tokens(
            messages=messages,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            tools=tools,
        ):
            for ev in parser.feed(chunk):
                yield ev
        for ev in parser.finalize():
            yield ev


class OpenAICompatibleLLMBackend(BaseLLMBackend):
    """
    `llama-server` (llama.cpp GGUF) / Ollama / vLLM / LM Studio / OpenAI API 等の
    `/v1/chat/completions` (SSE ストリーミング) を呼び出すプラグインLLMバックエンド.
    """

    def __init__(
        self,
        api_base_url: str = "http://127.0.0.1:8080/v1",
        api_key: str = "EMPTY",
        model_name: str = "gemma4-e4b",
        timeout_sec: float = 30.0,
    ):
        self.api_base_url = api_base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout_sec = timeout_sec
        self._parsed_url = urllib.parse.urlsplit(self.api_base_url)
        self._http_lock = Lock()
        self._http_conn: Optional[http.client.HTTPConnection] = None
        self._short_http_lock = Lock()
        self._short_http_conn: Optional[http.client.HTTPConnection] = None

    @classmethod
    def from_wsl_llama_cpp(
        cls,
        config: DuplexKitConfig,
        auto_start: bool = True,
    ) -> "OpenAICompatibleLLMBackend":
        url = f"http://127.0.0.1:{config.llm_port}/v1"
        backend = cls(api_base_url=url, api_key=config.llm_api_key, model_name="gemma4-e4b")
        if auto_start and not backend.is_healthy():
            backend._start_wsl_llama_server(config)
        elif backend.is_healthy():
            backend._warmup_server()
        return backend

    @staticmethod
    def _win_to_wsl_path(win_path: str) -> Optional[Path]:
        if len(win_path) >= 3 and win_path[1] == ":" and win_path[2] in ("\\", "/"):
            drive = win_path[0].lower()
            rest = win_path[3:].replace("\\", "/")
            return Path(f"/mnt/{drive}/{rest}")
        return None

    def is_healthy(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.api_base_url}/models", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def _warmup_server(self) -> None:
        """Vulkan/ROCm パイプラインと KV スロットの初回コンパイルをセッション開始前に完了させる."""
        try:
            for _ in self.stream_raw_tokens(
                messages=[{"role": "user", "content": "こんにちは"}],
                temperature=0.01,
                max_new_tokens=2,
            ):
                pass
        except Exception:
            pass

    def _start_wsl_llama_server(self, config: DuplexKitConfig) -> None:
        win_exe = getattr(
            config,
            "llama_vulkan_exe",
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "DuplexKit", "llama-vulkan", "llama-server.exe"),
        )
        win_local_gguf = getattr(
            config,
            "llama_local_gguf_win_path",
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "DuplexKit", "models", "gemma4-e4b-q4_k_m.gguf"),
        )
        in_wsl = Path("/proc/version").exists()
        exe_exists = (
            (self._win_to_wsl_path(win_exe) or Path(win_exe)).exists()
            if in_wsl
            else Path(win_exe).exists()
        )

        launched = False
        try:
            if exe_exists:
                gguf_win = None
                if win_local_gguf:
                    gguf_check = (self._win_to_wsl_path(win_local_gguf) or Path(win_local_gguf)) if in_wsl else Path(win_local_gguf)
                    if gguf_check.exists():
                        gguf_win = win_local_gguf
                if gguf_win is None:
                    g = config.gguf_model_path
                    if g.startswith("/"):
                        gguf_win = f"\\\\wsl.localhost\\{config.wsl_distro}" + g.replace("/", "\\")
                    else:
                        gguf_win = g

                ctx_size = int(getattr(config, "llm_ctx_size", 6144))
                n_slots = int(getattr(config, "llm_parallel_slots", 2))
                srv_args = [
                    "-m", gguf_win,
                    "--host", "127.0.0.1",
                    "--port", str(config.llm_port),
                    "-c", str(ctx_size),
                    "-np", str(n_slots),
                    "-ngl", "99",
                    "-fa", "on",
                    "--reasoning", "off",
                    "--cache-reuse", "256",
                ]
                if not in_wsl:
                    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    subprocess.Popen(
                        [win_exe, *srv_args],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    launched = True
                else:
                    ps_exe = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
                    if Path(ps_exe).exists():
                        cmd_line = " ".join(
                            f'"{a}"' if (" " in a or "\\" in a or ":" in a) else a
                            for a in [win_exe, *srv_args]
                        )
                        escaped_cmd = cmd_line.replace("'", "''")
                        ps_cmd = (
                            f"$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
                            f"-Arguments @{{CommandLine='{escaped_cmd}'}}; "
                            f"if ($r.ReturnValue -ne 0) {{ exit 1 }}"
                        )
                        try:
                            res = subprocess.run(
                                [ps_exe, "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                                stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                close_fds=True,
                                start_new_session=True,
                                timeout=10,
                                check=False,
                            )
                            launched = res.returncode == 0
                        except (OSError, subprocess.TimeoutExpired):
                            launched = False

            if not launched:
                rocm_bin = f"/home/{config.wsl_user}/llama.cpp/build-rocm/bin/llama-server"
                cpu_bin = f"/home/{config.wsl_user}/llama.cpp/build/bin/llama-server"
                srv_bin = rocm_bin if Path(rocm_bin).exists() else (cpu_bin if Path(cpu_bin).exists() else None)
                if srv_bin is not None:
                    cmd = (
                        f"nohup '{srv_bin}' -m '{config.gguf_model_path}' --port {config.llm_port} "
                        f"--ctx-size {int(getattr(config, 'llm_ctx_size', 6144))} "
                        f"-np {int(getattr(config, 'llm_parallel_slots', 2))} -ngl 99 -fa on --reasoning off --cache-reuse 256 "
                        f">/tmp/duplex_kit_llama_server.log 2>&1 &"
                    )
                    if in_wsl:
                        subprocess.run(["bash", "-c", cmd], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                        launched = True
                    else:
                        subprocess.run(["wsl", "-d", config.wsl_distro, "-u", config.wsl_user, "bash", "-c", cmd], check=False)
                        launched = True

            if not launched:
                raise RuntimeError(
                    f"llama-server failed to start automatically on {self.api_base_url} "
                    f"(WSLInterop unavailable or Windows Vulkan exe missing). Start Windows Vulkan server via scripts/manage_win_llama_vulkan.ps1."
                )

            for _ in range(90):
                if self.is_healthy():
                    self._warmup_server()
                    return
                time.sleep(0.5)
        except Exception:
            if not self.is_healthy():
                raise

    def _open_sse_stream(self, payload_bytes: bytes) -> Tuple[Any, bool]:
        """Keep-Alive + TCP_NODELAY 付きの `/chat/completions` ストリーム接続を開く."""
        parsed = self._parsed_url
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Connection": "keep-alive",
        }
        if parsed.scheme == "http" and parsed.hostname:
            base_path = parsed.path.rstrip("/")
            req_path = f"{base_path}/chat/completions"
            host = parsed.hostname
            port = parsed.port or 80
            for _ in range(2):
                try:
                    if self._http_conn is None:
                        self._http_conn = http.client.HTTPConnection(host, port, timeout=self.timeout_sec)
                    self._http_conn.request("POST", req_path, body=payload_bytes, headers=headers)
                    if self._http_conn.sock is not None:
                        try:
                            self._http_conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    resp = self._http_conn.getresponse()
                    return resp, True
                except (http.client.HTTPException, OSError, TimeoutError):
                    if self._http_conn is not None:
                        try:
                            self._http_conn.close()
                        except Exception:
                            pass
                        self._http_conn = None

        req = urllib.request.Request(
            f"{self.api_base_url}/chat/completions",
            data=payload_bytes,
            headers={k: v for k, v in headers.items() if k != "Connection"},
            method="POST",
        )
        return urllib.request.urlopen(req, timeout=self.timeout_sec), False

    def stream_raw_tokens(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.4,
        max_new_tokens: int = 220,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Iterator[str]:
        req_obj: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": max(0.01, float(temperature)),
            "max_tokens": int(max_new_tokens),
            "stream": True,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if tools:
            req_obj["tools"] = [{"type": "function", "function": dict(t)} for t in tools]
        payload = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")

        with self._http_lock:
            resp, is_keepalive = self._open_sse_stream(payload)
            acc = ""
            early_closed = False
            saw_done = False
            tool_name: Optional[str] = None
            tool_args_buf: List[str] = []
            try:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(data_str)
                        choice = chunk["choices"][0]
                        delta = choice.get("delta", {})
                        content = delta.get("content")
                        if content:
                            s = str(content)
                            acc += s
                            yield s
                            if "</tool_call>" in acc:
                                early_closed = True
                                break
                        tc_list = delta.get("tool_calls")
                        if isinstance(tc_list, list) and tc_list:
                            fn = tc_list[0].get("function") or {}
                            if fn.get("name"):
                                tool_name = str(fn["name"])
                            if fn.get("arguments"):
                                tool_args_buf.append(str(fn["arguments"]))
                        if choice.get("finish_reason") == "tool_calls" and tool_name:
                            args_str = "".join(tool_args_buf) or "{}"
                            yield f'<tool_call>{{"name": {json.dumps(tool_name)}, "arguments": {args_str}}}</tool_call>'
                            tool_name = None
                            tool_args_buf.clear()
                    except Exception:
                        continue
                if tool_name:
                    args_str = "".join(tool_args_buf) or "{}"
                    yield f'<tool_call>{{"name": {json.dumps(tool_name)}, "arguments": {args_str}}}</tool_call>'
            finally:
                if saw_done and not early_closed and is_keepalive:
                    # 残余ストリームを完全に読み切って keep-alive ソケットを再利用可能にする
                    try:
                        resp.read()
                    except Exception:
                        if self._http_conn is not None:
                            try:
                                self._http_conn.close()
                            except Exception:
                                pass
                            self._http_conn = None
                else:
                    try:
                        resp.close()
                    except Exception:
                        pass
                    if is_keepalive and self._http_conn is not None:
                        try:
                            self._http_conn.close()
                        except Exception:
                            pass
                        self._http_conn = None

    def complete_short(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.5,
        max_new_tokens: int = 48,
        timeout_sec: float = 2.5,
    ) -> str:
        """
        メイン発話ストリーム (`_http_lock`) と独立した Keep-Alive 接続で極短 JSON 等を高速取得する.
        投機的相槌生成が EoT 時の本編応答をブロックしないための専用経路.
        """
        payload = json.dumps(
            {
                "model": self.model_name,
                "messages": messages,
                "temperature": max(0.01, float(temperature)),
                "max_tokens": int(max_new_tokens),
                "stream": False,
                "cache_prompt": True,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            ensure_ascii=False,
        ).encode("utf-8")

        parsed = self._parsed_url
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Connection": "keep-alive",
        }
        if parsed.scheme != "http" or not parsed.hostname:
            req = urllib.request.Request(
                f"{self.api_base_url}/chat/completions",
                data=payload,
                headers={k: v for k, v in headers.items() if k != "Connection"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                return str(data["choices"][0]["message"].get("content") or "").strip()

        base_path = parsed.path.rstrip("/")
        req_path = f"{base_path}/chat/completions"
        host = parsed.hostname
        port = parsed.port or 80

        with self._short_http_lock:
            for _ in range(2):
                try:
                    if self._short_http_conn is None:
                        self._short_http_conn = http.client.HTTPConnection(host, port, timeout=timeout_sec)
                    else:
                        self._short_http_conn.timeout = timeout_sec
                        if self._short_http_conn.sock is not None:
                            self._short_http_conn.sock.settimeout(timeout_sec)
                    self._short_http_conn.request("POST", req_path, body=payload, headers=headers)
                    if self._short_http_conn.sock is not None:
                        try:
                            self._short_http_conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    resp = self._short_http_conn.getresponse()
                    raw = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"LLM short HTTP {resp.status}: {raw[:160]!r}")
                    data = json.loads(raw.decode("utf-8", errors="ignore"))
                    return str(data["choices"][0]["message"].get("content") or "").strip()
                except (http.client.HTTPException, OSError, TimeoutError, ValueError):
                    if self._short_http_conn is not None:
                        try:
                            self._short_http_conn.close()
                        except Exception:
                            pass
                        self._short_http_conn = None
            return ""

    def warm_kv_prefix(self, messages: List[Dict[str, str]]) -> float:
        """Keep-Alive ソケット経由で共有会話プレフィックスのKVキャッシュを先行プリフィルする."""
        if not messages:
            return 0.0
        t0 = time.perf_counter()
        try:
            _ = self.complete_short(
                messages=messages,
                temperature=0.0,
                max_new_tokens=1,
                timeout_sec=1.5,
            )
            return round((time.perf_counter() - t0) * 1000.0, 2)
        except Exception:
            return 0.0


class HuggingFaceLLMBackend(BaseLLMBackend):
    """
    任意の HuggingFace CausalLM (`google/gemma-4-E4B-it`, `Qwen`, `Llama` 等) を
    無学習でそのままロードし、`TextIteratorStreamer` で非同期ストリーミング生成するバックエンド.
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        model: Optional[Any] = None,
        tokenizer: Optional[Any] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            from transformers import AutoTokenizer

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(config.llm_model_name_or_path)
            except AttributeError:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    config.llm_model_name_or_path, extra_special_tokens={}
                )

        if model is not None:
            self.model = model
        else:
            from transformers import AutoModelForCausalLM

            dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                config.llm_model_name_or_path,
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            # テキストLLM対話で使用しないマルチモーダルエンコーダ (vision_tower / audio_tower 等) を解放し、
            # 16GB級GPUで TTS・ASR と同居時に WDDM ページスラッシングを防ぐため 1GB 超の PLE テーブルは CPU ピンメモリへ退避する
            self._offload_per_layer_embeddings_if_needed()
            self.model = self.model.to(self.device).eval()
            self._warmup_gpu_kernels()

    def _warmup_gpu_kernels(self) -> None:
        if self.device.type != "cuda":
            return
        try:
            warmup_msgs = [
                {"role": "system", "content": build_duplex_system_prompt("あなたは親切なAIアシスタントです。")},
                {"role": "user", "content": "[User Audio Style: 自然な発話] こんにちは、今日の予定を相談してもいいですか？"},
            ]
            for _ in self.stream_raw_tokens(warmup_msgs, temperature=0.0, max_new_tokens=6):
                pass
            torch.cuda.synchronize()
        except Exception:
            pass

    def _offload_per_layer_embeddings_if_needed(self) -> None:
        inner = getattr(self.model, "model", self.model)
        # テキスト対話で不使用の Vision / Audio タワー (~1.5GB VRAM) を事前に CPU 退避または削除
        for tower_attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
            if hasattr(inner, tower_attr) and getattr(inner, tower_attr) is not None:
                try:
                    setattr(inner, tower_attr, None)
                except Exception:
                    pass
        lang = getattr(inner, "language_model", inner)
        ple = getattr(lang, "embed_tokens_per_layer", None)
        if ple is None or not hasattr(ple, "weight"):
            return
        ple_bytes = ple.weight.numel() * 2
        if ple_bytes <= 1_000_000_000:
            return

        w_cpu = ple.weight.detach().to(torch.bfloat16).cpu().contiguous()
        if torch.cuda.is_available():
            try:
                w_cpu = w_cpu.pin_memory()
            except Exception:
                pass
        scale = float(getattr(ple, "scalar_embed_scale", 1.0))
        pad_idx = getattr(ple, "padding_idx", 0)

        class _CPUOffloadPLE(torch.nn.Module):
            def __init__(self, weight_cpu: torch.Tensor, embed_scale: float, padding_idx: int):
                super().__init__()
                self.weight_cpu = weight_cpu
                self.embed_scale = embed_scale
                self.padding_idx = padding_idx

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                ids_cpu = input_ids.detach().to("cpu")
                out = self.weight_cpu[ids_cpu].to(device=input_ids.device, non_blocking=True)
                return out * self.embed_scale

        setattr(lang, "embed_tokens_per_layer", _CPUOffloadPLE(w_cpu, scale, pad_idx))

    def _build_prompt_ids(self, messages: List[Dict[str, str]]) -> torch.Tensor:
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                prompt_text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return self.tokenizer(prompt_text, return_tensors="pt")["input_ids"].to(self.device)
            except Exception:
                pass

        formatted = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            formatted.append(f"<|{role}|>\n{content}")
        formatted.append("<|assistant|>\n")
        return self.tokenizer("\n\n".join(formatted), return_tensors="pt")["input_ids"].to(self.device)

    @torch.no_grad()
    def stream_raw_tokens(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.4,
        max_new_tokens: int = 220,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Iterator[str]:
        from transformers.generation.streamers import BaseStreamer
        from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

        text_queue: "Queue[Optional[str]]" = Queue()

        class _InstantTokenStreamer(BaseStreamer):
            """transformers の TextIteratorStreamer と違い、日本語ひらがな・句読点・XMLタグをスペース待ちで遅延させず即座に送出するストリーマ."""

            def __init__(self, tok: Any) -> None:
                self._tok = tok
                self._token_ids: List[int] = []
                self._printed_len = 0
                self._prompt_seen = False
                self.saw_tool_end = False

            def put(self, value: torch.Tensor) -> None:
                if not self._prompt_seen:
                    self._prompt_seen = True
                    return
                self._token_ids.extend(value.reshape(-1).tolist())
                decoded = self._tok.decode(self._token_ids, skip_special_tokens=True)
                if "</tool_call>" in decoded:
                    self.saw_tool_end = True
                if decoded.endswith("\ufffd"):
                    return
                delta = decoded[self._printed_len :]
                if delta:
                    self._printed_len = len(decoded)
                    text_queue.put(delta)

            def end(self) -> None:
                decoded = self._tok.decode(self._token_ids, skip_special_tokens=True)
                delta = decoded[self._printed_len :]
                if delta:
                    text_queue.put(delta)
                text_queue.put(None)

        input_ids = self._build_prompt_ids(messages)
        streamer = _InstantTokenStreamer(self.tokenizer)

        class _StopOnToolEnd(StoppingCriteria):
            def __call__(self, _input_ids: torch.LongTensor, _scores: torch.FloatTensor, **kwargs: Any) -> bool:
                return streamer.saw_tool_end

        # 26万語彙に対する top_p (全要素ソート) は ROCm 上でトークン毎のオーバーヘッドになるため、
        # 低温度 (<=0.5) では高速 Greedy デコードを使用し、高温度時のみ top_k=32 を使用する
        do_sample = float(temperature) > 0.5
        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([_StopOnToolEnd()]),
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_k"] = 32

        thread = Thread(target=self.model.generate, kwargs=gen_kwargs, daemon=True)
        thread.start()
        while True:
            piece = text_queue.get(timeout=30.0)
            if piece is None:
                break
            if piece:
                yield piece
        thread.join(timeout=5.0)


class RuleBasedMockLLMBackend(BaseLLMBackend):
    """
    単体テストやオフライン高速検証 (`--mock`) 用の軽量モックLLMバックエンド.
    入力パラ言語タグへの反応・ツール呼び出し・割り込み後の文脈継続・動的相槌JSON生成をシミュレートする.
    """

    def complete_short(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.5,
        max_new_tokens: int = 48,
        timeout_sec: float = 2.5,
    ) -> str:
        joined = "\n".join(m.get("content", "") for m in messages)
        is_butler = ("執事" in joined) or ("敬語" in joined)
        if any(k in joined for k in ("疲れ", "残業", "しんど", "つらい", "疲労", "小声")):
            return "🫶|ええ…|0.92|0.38" if is_butler else "😥|あ〜…|0.92|0.38"
        if any(k in joined for k in ("嬉し", "大成功", "最高", "明るく元気", "弾んだ")):
            return "😊|ええ！|1.05|0.42" if is_butler else "😆|へぇ〜！|1.08|0.44"
        if any(k in joined for k in ("企画", "プロジェクト", "相談", "部署")):
            return "👌|左様ですか|0.96|0.38" if is_butler else "🤔|なるほど|0.98|0.40"
        return "👌|はい|0.98|0.38" if is_butler else "😊|うんうん|1.00|0.38"

    def stream_raw_tokens(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.4,
        max_new_tokens: int = 220,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Iterator[str]:
        last_user = ""
        sys_prompt = ""
        for m in reversed(messages):
            if m.get("role") == "user" and not last_user:
                last_user = m.get("content", "")
            if m.get("role") == "system" and not sys_prompt:
                sys_prompt = m.get("content", "")

        # 1. ツール結果が返ってきた直後の最終回答
        if "[TOOL_RESULT]" in last_user or "<tool_result>" in last_user:
            if "晴れ" in last_user or "weather" in last_user:
                resp = "[style: cheerful] お待たせしました！明日の東京は晴れ時々曇りで、最高気温は二十一度の予報ですよ。お出かけ日和になりそうですね。"
            else:
                resp = "[style: natural] お待たせいたしました。確認したところ、ご指定の処理が正常に完了しましたよ。"
        # 2. 天気等のツール呼び出しが必要な質問
        elif ("天気" in last_user or "気温" in last_user) and "get_weather" in sys_prompt:
            loc = "渋谷" if "渋谷" in last_user else ("大阪" if "大阪" in last_user else "東京")
            resp = (
                f"[style: natural] はい、{loc}の天気ですね、すぐにお調べしますね。"
                f'<tool_call>{{"name": "get_weather", "arguments": {{"location": "{loc}"}}}}</tool_call>'
            )
        # 3. パラ言語タグで「疲労・元気なし・小声」が検知された場合
        elif "疲労" in last_user or "元気なし" in last_user or "小声" in last_user:
            resp = "[style: gentle] なんだか少しお疲れの声に聞こえますが、無理していませんか？ゆっくり深呼吸して、いつでも頼ってくださいね。"
        # 4. パラ言語タグで「明るく元気」が検知された場合
        elif "明るく元気" in last_user or "弾んだトーン" in last_user:
            resp = "[style: cheerful] とても明るくて元気な声ですね！私もお話ししていて楽しくなってきます。今日も一緒に頑張りましょうね！"
        # 5. 割り込み発話や予定の質問
        elif "予定" in last_user or "スケジュール" in last_user:
            resp = "[style: natural] はい、承知しました！本日の午後は二時からチームミーティングが入っていますよ。準備はバッチリですか？"
        else:
            resp = (
                "[style: natural] はい、もちろんです！私はいつでも皆様のお役に立てるよう待機していますよ。"
                "最近のAI技術の進化はとても目覚ましく、音声での自然な会話もますます快適になってきていますね。"
            )

        chunk_size = 6
        for i in range(0, len(resp), chunk_size):
            yield resp[i : i + chunk_size]


def create_llm_backend(
    config: DuplexKitConfig,
    hf_model: Optional[Any] = None,
    hf_tokenizer: Optional[Any] = None,
) -> BaseLLMBackend:
    """設定に応じたプラガブルLLMバックエンドを生成するファクトリ関数."""
    if config.llm_backend == "mock":
        return RuleBasedMockLLMBackend()
    if config.llm_backend == "openai_compat":
        return OpenAICompatibleLLMBackend(
            api_base_url=config.llm_api_base_url,
            api_key=config.llm_api_key,
            model_name=config.llm_model_name_or_path,
        )
    if config.llm_backend == "llama_cpp":
        return OpenAICompatibleLLMBackend.from_wsl_llama_cpp(config, auto_start=True)
    return HuggingFaceLLMBackend(config=config, model=hf_model, tokenizer=hf_tokenizer)
