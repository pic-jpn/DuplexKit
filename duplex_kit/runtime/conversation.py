"""Session-local cues. Call under the audio session lock."""
from dataclasses import dataclass, field
import re

from duplex_kit.runtime.text_cues import IncrementalTranscript


@dataclass
class ConversationState:
    source: tuple = ()
    transcript: IncrementalTranscript = field(default_factory=IncrementalTranscript)
    revision: int = 0
    listener_frame: int = -100
    listener_text: str = ""
    synthesizing: bool = False
    clarification: str = ""
    reacted: bool = False
    last_thought: int = -100
    pause_average: float = 3.0
    pause_samples: int = 0
    feedback_frame: int = -100
    style: str = ""
    style_clauses: int = 0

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

    def observe(self, source, text):
        if source != self.source:
            self.source = source
            self.transcript = IncrementalTranscript()
            self.listener_text = ""
            self.synthesizing = False
            self.clarification = ""
            self.listener_frame = -100
            self.reacted = False
        self.revision += 1
        return self.transcript.update(text)

    def current(self, source, context, frame):
        return (self.source == source and not self.reacted
                and self.transcript.previous.startswith(context)
                and frame - self.listener_frame <= (13 if self.synthesizing else 10))

    def defer_reply(self, start, frame, silence):
        if self.source != (False, start):
            return False
        if self.synthesizing:
            return frame - self.listener_frame <= 13
        if self.reacted:
            return frame - self.listener_frame <= 10
        return silence < 9 and frame - self.listener_frame <= 6

    def response_memo(self, start, memo):
        if self.source != (False, start) or not self.clarification:
            return memo
        return (f"聴取中に条件の矛盾に気づき「{self.clarification}」と質問した。"
                "その後の発話でも矛盾が解消していなければ、両立できない理由と確認の質問だけを一文で述べ、"
                "そこで返事を待つこと。両立可能と仮定したり、先に提案を進めたりしない。"
                + memo)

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
