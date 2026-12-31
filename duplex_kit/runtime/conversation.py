"""Session-local cues. Call under the audio session lock."""
from dataclasses import dataclass, field
import re

from duplex_kit.runtime.text_cues import IncrementalTranscript


EVENTS = (
    (r"合格した|受かった|優勝した|当選した", "おおっ"),
    (r"びっくりした|驚いた|突然現れた", "えっ"),
    (r"悲しかった|つらかった|辛かった", "そっか"),
)


@dataclass
class ConversationState:
    source: tuple = ()
    transcript: IncrementalTranscript = field(default_factory=IncrementalTranscript)
    revision: int = 0
    cue: str = ""
    reacted: bool = False
    last_thought: int = -100

    def observe(self, source, text):
        if source != self.source:
            self.source = source
            self.transcript = IncrementalTranscript()
            self.reacted = False
        stable = self.transcript.update(text)
        self.revision += 1
        self.cue = ""
        if not self.reacted:
            for pattern, phrase in EVENTS:
                match = re.search(pattern, stable[-20:])
                if match and not re.match(r"(?:ら|い|わけ|か|と仮定|つもり)", stable[-20:][match.end():]):
                    self.cue = phrase
                    break
        return stable
