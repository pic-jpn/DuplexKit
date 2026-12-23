"""Streaming clause splitter and paralinguistic style directive parser."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Literal, Optional, Tuple


STYLE_PRESETS: Dict[str, Tuple[float, float, float, float, float]] = {
    # style_name -> (duration_scale, pause_after_sec, gain, cfg_scale_text, cfg_scale_speaker)
    "natural": (1.00, 0.48, 1.00, 2.95, 5.0),
    "cheerful": (0.96, 0.42, 1.02, 3.10, 4.9),
    "excited": (0.92, 0.36, 1.04, 3.20, 4.8),
    "surprised": (0.94, 0.38, 1.03, 3.15, 4.85),
    "gentle": (1.04, 0.56, 0.97, 2.80, 5.1),
    "calm": (1.03, 0.52, 0.98, 2.85, 5.1),
    "apologetic": (1.05, 0.56, 0.95, 2.80, 5.1),
    "empathetic": (1.05, 0.58, 0.97, 2.80, 5.1),
}


@dataclass
class SpeechStyleDirective:
    """Output paralinguistic style directive parsed from inline tags and blended with user tension."""

    style: str = "natural"
    duration_scale: float = 1.00
    pause_after_sec: float = 0.30
    gain: float = 1.00
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    explicit_pause: bool = False
    user_tension: str = "mid"
    preserve_exclamation: bool = False

    @property
    def speaking_rate(self) -> float:
        return round(1.0 / max(1e-3, float(self.duration_scale)), 3)

    @classmethod
    def from_name(
        cls,
        name: str,
        speed_override: Optional[float] = None,
        user_tension: str = "mid",
    ) -> "SpeechStyleDirective":
        key = name.strip().lower()
        dur, pause, gain, cfg_t, cfg_s = STYLE_PRESETS.get(key, STYLE_PRESETS["natural"])
        if speed_override is not None:
            dur = float(max(0.75, min(1.35, 1.0 / max(0.5, speed_override))))
        resolved_style = key if key in STYLE_PRESETS else "natural"
        base = cls(
            style=resolved_style,
            duration_scale=round(dur, 3),
            pause_after_sec=round(pause, 3),
            gain=round(gain, 3),
            cfg_scale_text=round(cfg_t, 2),
            cfg_scale_speaker=round(cfg_s, 2),
            explicit_pause=False,
            user_tension="mid",
            preserve_exclamation=resolved_style in ("excited", "surprised"),
        )
        return base.with_user_tension(user_tension)

    def with_user_tension(self, tension_level: str) -> "SpeechStyleDirective":
        t = (tension_level or "mid").strip().lower()
        if t not in ("low", "mid", "high"):
            t = "mid"
        dur = self.duration_scale
        pause = self.pause_after_sec
        gain = self.gain
        preserve_excl = self.style in ("excited", "surprised")

        if t == "high":
            if self.style in ("excited", "surprised", "cheerful", "natural"):
                dur = max(0.84, dur * 0.96)
                pause = max(0.24, pause * 0.92)
                gain = min(1.06, gain * 1.02)
                if self.style in ("excited", "surprised", "cheerful"):
                    preserve_excl = True
        elif t == "low":
            if self.style in ("gentle", "empathetic", "calm", "apologetic", "natural"):
                dur = min(1.16, dur * 1.04)
                pause = min(0.72, pause * 1.08)
                gain = max(0.92, gain * 0.98)
            elif self.style == "cheerful":
                dur = min(1.06, dur * 1.03)
                preserve_excl = False

        return SpeechStyleDirective(
            style=self.style,
            duration_scale=round(dur, 3),
            pause_after_sec=round(pause, 3),
            gain=round(gain, 3),
            cfg_scale_text=self.cfg_scale_text,
            cfg_scale_speaker=self.cfg_scale_speaker,
            explicit_pause=self.explicit_pause,
            user_tension=t,
            preserve_exclamation=preserve_excl,
        )


@dataclass
class LLMStreamEvent:
    """Clause event emitted by ClauseStreamParser."""

    kind: Literal["clause", "done"]
    text: str = ""
    style: SpeechStyleDirective = field(default_factory=SpeechStyleDirective)


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*$", re.IGNORECASE | re.DOTALL)


def strip_thinking_blocks(text: str) -> str:
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _UNCLOSED_THINK_RE.sub("", cleaned)
    return cleaned.strip()


class ClauseStreamParser:
    """Splits streamed LLM tokens into spoken clauses while extracting inline tone/pause tags."""

    _STYLE_BRACKET_RE = re.compile(
        r"\[(?:style|tone|emotion)\s*:\s*([a-zA-Z_]+)(?:\s*,\s*speed\s*=\s*([0-9.]+))?[^\]]*\]",
        re.IGNORECASE,
    )
    _STYLE_XML_RE = re.compile(
        r"<\s*style[^>]*?(?:tone|name)\s*=\s*['\"]([a-zA-Z_]+)['\"][^>]*?>",
        re.IGNORECASE,
    )
    _STYLE_CLOSE_XML_RE = re.compile(r"</\s*style\s*>", re.IGNORECASE)
    _SHORT_TONE_RE = re.compile(r"\[([CHXGEAN])\]", re.IGNORECASE)
    _PAUSE_TAG_RE = re.compile(r"\[p\s*:\s*([sml])\]", re.IGNORECASE)
    _SHORT_TONE_MAP = {
        "C": "cheerful",
        "H": "excited",
        "X": "surprised",
        "G": "gentle",
        "E": "empathetic",
        "A": "apologetic",
        "N": "natural",
    }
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
        self._explicit_style_set = bool(default_style is not None and default_style.style != "natural")
        self.first_clause_min_comma_len = int(first_clause_min_comma_len)
        self.second_clause_min_comma_len = int(second_clause_min_comma_len)
        self.comma_pause_after_sec = float(comma_pause_after_sec)
        self.buffer = ""
        self.in_think = False
        self.think_buffer = ""
        self.collected_thinking = ""
        self.emitted_clause_count = 0

    def feed(self, token_chunk: str) -> List[LLMStreamEvent]:
        events: List[LLMStreamEvent] = []
        self.buffer += token_chunk

        while self.buffer:
            if self.in_think:
                end_idx = self.buffer.find("</think>")
                if end_idx == -1:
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

            th_idx = self.buffer.find("<think>")
            if th_idx != -1:
                before = self.buffer[:th_idx]
                self.buffer = self.buffer[th_idx + len("<think>") :]
                if before:
                    events.extend(self._extract_clauses(before, flush_all=True))
                self.in_think = True
                self.think_buffer = ""
                continue

            lt_pos = self.buffer.rfind("<")
            if lt_pos != -1 and len(self.buffer) - lt_pos < 10:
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
        if self.buffer.strip():
            events.extend(self._extract_clauses_from_buffer(flush_all=True))
        events.append(LLMStreamEvent(kind="done", style=self.current_style))
        return events

    def _consume_style_tags(self, text: str) -> str:
        def _on_bracket(m: re.Match) -> str:
            st_name = m.group(1)
            spd = float(m.group(2)) if m.group(2) else None
            self.current_style = SpeechStyleDirective.from_name(
                st_name,
                speed_override=spd,
                user_tension=self.current_style.user_tension,
            )
            return ""

        def _on_xml(m: re.Match) -> str:
            st_name = m.group(1)
            self.current_style = SpeechStyleDirective.from_name(
                st_name,
                user_tension=self.current_style.user_tension,
            )
            return ""

        text = self._STYLE_BRACKET_RE.sub(_on_bracket, text)
        text = self._STYLE_XML_RE.sub(_on_xml, text)
        return self._STYLE_CLOSE_XML_RE.sub("", text)

    def _consume_leading_inline_tags(self) -> None:
        while True:
            stripped = self.buffer.lstrip()
            m = self._SHORT_TONE_RE.match(stripped)
            if not m:
                break
            st_name = self._SHORT_TONE_MAP.get(m.group(1).upper(), "natural")
            self.current_style = SpeechStyleDirective.from_name(
                st_name,
                user_tension=self.current_style.user_tension,
            )
            self._explicit_style_set = True
            self.buffer = stripped[m.end() :]

    def _consume_trailing_pause_tag(self) -> Optional[float]:
        stripped = self.buffer.lstrip()
        m = self._PAUSE_TAG_RE.match(stripped)
        if not m:
            return None
        sec = self._PAUSE_TAG_MAP.get(m.group(1).lower(), 0.30)
        self.buffer = stripped[m.end() :]
        return sec

    @staticmethod
    def _infer_content_style_name(text: str, user_tension: str = "mid") -> str:
        t = text or ""
        if any(k in t for k in ("申し訳", "ごめん", "すみません", "失礼")):
            return "apologetic"
        if any(k in t for k in ("大丈夫", "びっくり", "驚", "えっ", "うわっ")):
            return "surprised"
        if any(k in t for k in ("おめでとう", "すごい", "やった", "最高", "嬉しい", "わあ", "よかったね", "良かったね", "素敵")):
            return "excited"
        if any(k in t for k in ("大変だった", "つらい", "辛い", "無理しない", "落ち込", "お疲れ", "しんどい", "心配", "そっか")):
            return "empathetic"
        if any(k in t for k in ("ゆっくり", "安心", "落ち着", "リラックス", "優しい")):
            return "gentle"
        if "！" in t or "!" in t:
            return "excited" if user_tension == "high" else "cheerful"
        if user_tension == "low":
            return "gentle"
        return "natural"

    def _resolve_clause_style(
        self,
        cleaned_text: str,
        pause_override: Optional[float] = None,
        explicit_pause: bool = False,
    ) -> SpeechStyleDirective:
        base = self.current_style
        if not self._explicit_style_set and base.style == "natural":
            inferred = self._infer_content_style_name(cleaned_text, user_tension=base.user_tension)
            if inferred != "natural":
                base = SpeechStyleDirective.from_name(inferred, user_tension=base.user_tension)
        if pause_override is None and not explicit_pause:
            return base
        return SpeechStyleDirective(
            style=base.style,
            duration_scale=base.duration_scale,
            pause_after_sec=pause_override if pause_override is not None else base.pause_after_sec,
            gain=base.gain,
            cfg_scale_text=base.cfg_scale_text,
            cfg_scale_speaker=base.cfg_scale_speaker,
            explicit_pause=explicit_pause,
            user_tension=base.user_tension,
            preserve_exclamation=base.preserve_exclamation,
        )

    @classmethod
    def _clean_spoken_text(cls, text: str) -> str:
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
                    end_pos = idx + 1
                    while end_pos < len(self.buffer) and self.buffer[end_pos] in self._SENTENCE_END:
                        end_pos += 1
                    split_pos = end_pos
                    is_comma_split = False
                    break
                if ch in self._CLAUSE_PUNCT and idx >= min_comma_len:
                    split_pos = idx + 1
                    is_comma_split = True
                    break

            if m_pause is not None and (split_pos == -1 or m_pause.start() < split_pos):
                piece = self.buffer[: m_pause.start()]
                explicit_pause_sec = self._PAUSE_TAG_MAP.get(m_pause.group(1).lower(), 0.30)
                self.buffer = self.buffer[m_pause.end() :]
                cleaned = self._clean_spoken_text(piece)
                if cleaned:
                    self.emitted_clause_count += 1
                    clause_style = self._resolve_clause_style(
                        cleaned, pause_override=explicit_pause_sec, explicit_pause=True
                    )
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=clause_style))
                continue

            if m_tone is not None and m_tone.start() > 0 and (split_pos == -1 or m_tone.start() < split_pos):
                piece = self.buffer[: m_tone.start()]
                self.buffer = self.buffer[m_tone.start() :]
                cleaned = self._clean_spoken_text(piece)
                if cleaned:
                    self.emitted_clause_count += 1
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=self._resolve_clause_style(cleaned)))
                continue

            if split_pos != -1:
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
                        clause_style = self._resolve_clause_style(
                            cleaned, pause_override=explicit_pause_sec, explicit_pause=True
                        )
                    elif is_comma_split:
                        clause_style = self._resolve_clause_style(
                            cleaned, pause_override=self.comma_pause_after_sec, explicit_pause=False
                        )
                    else:
                        clause_style = self._resolve_clause_style(cleaned)
                    events.append(LLMStreamEvent(kind="clause", text=cleaned, style=clause_style))
            else:
                break

        if flush_all and self.buffer.strip():
            cleaned = self._clean_spoken_text(self.buffer)
            self.buffer = ""
            if cleaned:
                self.emitted_clause_count += 1
                events.append(LLMStreamEvent(kind="clause", text=cleaned, style=self._resolve_clause_style(cleaned)))

        return events
