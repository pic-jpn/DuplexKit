"""Incremental ASR text diff helper."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from os.path import commonprefix


@dataclass
class IncrementalTranscript:
    """One utterance. Only the shared prefix of two revisions is stable."""

    previous: str = ""
    stable: str = ""

    def update(self, text: str) -> str:
        # Keep internal punctuation (in particular decimal points and word boundaries).
        current = unicodedata.normalize("NFKC", text).strip().rstrip("、。,.!?")
        self.stable = commonprefix((self.previous, current))
        self.previous = current
        return self.stable


@dataclass
class StopProbe:
    transcript: IncrementalTranscript = field(default_factory=IncrementalTranscript)
    in_flight: bool = False
    sampled_voiced: int = 0
    pending: bool = False
    repeated: bool = False

    def observe(self, text: str, *, yielding: bool) -> None:
        last = self.transcript.previous
        self.transcript.update(text)
        self.pending = yielding
        self.repeated = self.pending and self.transcript.previous == last

    def early_boundary(self, voiced: int, silence: int) -> bool:
        # A tentative stop may expedite a FINAL probe, never commit a stop itself.
        return (self.pending and not self.in_flight and voiced == self.sampled_voiced
                and silence >= (2 if self.repeated else 3))


def extract_new_segment(prev_text: str, cur_text: str) -> str:
    """Return the newly added suffix between two incremental ASR snapshots."""
    prev = (prev_text or "").strip()
    cur = (cur_text or "").strip()
    if not prev:
        return cur
    if cur.startswith(prev):
        return cur[len(prev) :].strip()
    n = min(len(prev), len(cur))
    i = 0
    while i < n and prev[i] == cur[i]:
        i += 1
    return cur[i:].strip()
