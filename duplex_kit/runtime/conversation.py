"""Session-local cues. Call under the audio session lock."""
from dataclasses import dataclass, field
import re

from duplex_kit.runtime.text_cues import IncrementalTranscript


EVENTS = (
    (r"合格した|受かった|優勝した|当選した", "おおっ"),
    (r"びっくりした|驚いた|突然現れた", "えっ"),
    (r"悲しかった|つらかった|辛かった", "そっか"),
)

COMPLETIONS = (
    (r"(?:音声|声)を(?:文字|テキスト)に", "音声認識？"),
    (r"(?:文字|テキスト)を(?:音声|声)に", "音声合成？"),
    (r"(?:話しながら聞|同時に送受信|同時に話せ)", "全二重？"),
    (r"(?:データ|ファイル)の(?:予備|控え|複製)", "バックアップ？"),
)


def clarification(text):
    """Only intervene for two incompatible bounds on the same quantity."""
    match = re.search(r"(\d{1,6})(円|人|分|個)以上[、,]?で?(\d{1,6})\2以下", text)
    if match and int(match[1]) > int(match[3]):
        return "上下限、逆ですか？"
    return ""


@dataclass
class ConversationState:
    source: tuple = ()
    transcript: IncrementalTranscript = field(default_factory=IncrementalTranscript)
    revision: int = 0
    cue: str = ""
    reacted: bool = False
    last_thought: int = -100
    pause_average: float = 3.0
    pause_samples: int = 0
    feedback_frame: int = -100
    style: str = ""
    style_clauses: int = 0
    suggested_word: str = ""
    suggestion_context: str = ""

    def suggest(self, context, word):
        if (len(context) >= 6 and self.transcript.previous.startswith(context)
                and word.upper() != "NONE" and word not in ("不明", "なし", "不要")
                and re.fullmatch(r"[一-龥ァ-ヶーA-Za-z0-9]{2,10}", word)):
            self.suggested_word = word
            self.suggestion_context = context

    def resumed(self, silence):
        if 2 <= silence <= 12:
            self.pause_samples += 1
            self.pause_average = 0.75 * self.pause_average + 0.25 * silence

    def eagerness(self, configured):
        if configured != "auto":
            return configured
        if self.pause_samples >= 4:
            if self.pause_average >= 5:
                return "low"
            if self.pause_average <= 2.4:
                return "high"
        return "medium"

    def completion(self, silence, level):
        wait = min(7, max(2, round(self.pause_average) - int(level == "high")))
        if self.reacted or level == "low" or silence < wait:
            return ""
        text = self.transcript.previous[-48:]
        if not re.search(r"(?:なんだっけ|何だっけ|名前が出てこない|何て言うんだっけ)[…ーなぁ]*$", text):
            return ""
        choices = [phrase for pattern, phrase in COMPLETIONS if re.search(pattern, text)]
        if choices:
            return choices[0] if len(choices) == 1 else ""
        if self.suggested_word and self.transcript.previous.startswith(self.suggestion_context):
            return self.suggested_word + "？"
        return ""

    def observe(self, source, text):
        if source != self.source:
            self.source = source
            self.transcript = IncrementalTranscript()
            self.reacted = False
            self.suggested_word = self.suggestion_context = ""
        stable = self.transcript.update(text)
        self.revision += 1
        self.cue = ""
        if not self.reacted:
            for pattern, phrase in EVENTS:
                match = re.compile(pattern).search(stable, max(0, len(stable) - 20))
                if not match:
                    continue
                suffix = self.transcript.previous[match.end():]
                if not re.match(r"(?:ら|い|わけ|か|と仮定|つもり|んじゃな)", suffix):
                    self.cue = phrase
                    break
        return stable

    def feedback(self, text, frame):
        self.feedback_frame = frame
        self.style_clauses = 2
        if re.fullmatch(r"(?:うん){2,}[、。！!]*", text):
            self.style = "cheerful"
        elif reaction_kind(text) == "clarify":
            self.style = "gentle"
        else:
            self.style = ""

    def horizon(self, ceiling, frame, overlapping):
        if overlapping:
            return min(ceiling, 0.45)
        if frame - self.feedback_frame < 25:
            return min(ceiling, 0.85)
        return ceiling


def reaction_kind(text):
    clean = re.sub(r"[\s、。！？!?]", "", text)
    if re.fullmatch(r"(?:えっ?|どういうこと|もう一度|よくわからない|ゆっくり話して)", clean):
        return "clarify"
    if re.fullmatch(r"(?:そこは|それは|もう)?(?:知ってる|わかってる|分かってる|飛ばして|要点だけ)", clean):
        return "shorten"
    if re.match(r"^(?:ちなみに|因みに|その前に一つ|ついでに)", clean) and (
            text.endswith(("?", "？")) or clean.endswith(("ですか", "ますか", "なの", "いくら"))):
        return "aside"
    return ""


def reaction_plan(text, spoken, remaining):
    kind = reaction_kind(text)
    if kind == "aside":
        return (f"横質問に短く答え、解決したら「{spoken[-60:]}」の続きに戻る。"
                f"未発話の下書き（既出扱い禁止）「{remaining[:100]}」。重複せず必要な部分だけ再開。")
    if kind == "clarify":
        return "直前の説明を一段やさしく短く言い換え、理解を確認する。"
    if kind == "shorten":
        return "既知の説明は省き、まだ伝えていない要点だけを一文で話す。"
    return ""
