"""Session-local cues. Call under the audio session lock."""
from dataclasses import dataclass, field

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

    def feedback(self, frame, *, style):
        self.feedback_frame = frame
        self.style = style
        self.style_clauses = 2 if style else 0

    def horizon(self, ceiling, frame, overlapping):
        if overlapping:
            return min(ceiling, 0.45)
        if frame - self.feedback_frame < 25:
            return min(ceiling, 0.85)
        return ceiling
