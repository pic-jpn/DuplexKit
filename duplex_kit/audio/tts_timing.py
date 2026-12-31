"""Opt-in speech.cpp WAV timing. Durations are consecutive, not cumulative."""
from contextlib import contextmanager
from contextvars import ContextVar
import itertools
import json
import os
import time


_ids = itertools.count(1)
_active = ContextVar("tts_timing", default=None)
_turn_ids = itertools.count(1)


class TurnTiming:
    """Monotonic clock shared with ClauseTiming, including speculative worker events."""

    def __init__(self):
        self.id = next(_turn_ids) if os.getenv("DUPLEX_TTS_TIMING") == "1" else None

    def emit(self, event, **fields):
        if self.id is not None:
            data = dict(turn=self.id, event=event, ns=time.perf_counter_ns(), **fields)
            print("[Turn-Timing] " + json.dumps(data, ensure_ascii=False), flush=True)


class ClauseTiming:
    def __init__(self, source):
        self.data = {"id": next(_ids), "source": source}
        self.start = self.last = time.perf_counter_ns()

    def mark(self, stage, **fields):
        now = time.perf_counter_ns()
        self.data[stage + "_ms"] = round((now - self.last) / 1e6, 4)
        self.data.update(fields)
        self.last = now

    def finish(self, wav, rate):
        self.mark("output", samples=wav.numel(), rate=rate)
        self.data["tts_ms"] = round((self.last - self.start) / 1e6, 4)
        if self.data["source"] != "bench":
            self.emit("ready")

    def emit(self, event):
        print("[TTS-Timing] " + json.dumps(dict(self.data, event=event, ns=self.last)), flush=True)


@contextmanager
def profile_clause(source):
    timing = ClauseTiming(source) if source == "bench" or os.getenv("DUPLEX_TTS_TIMING") == "1" else None
    token = _active.set(timing)
    try:
        yield timing
    finally:
        _active.reset(token)


def start_wav(chars, background):
    timing = _active.get()
    if timing:
        timing.data.update(chars=chars, background=background)
        timing.start = timing.last = time.perf_counter_ns()
    return timing


def current_timing():
    timing = _active.get()
    return timing if timing and "chars" in timing.data else None
