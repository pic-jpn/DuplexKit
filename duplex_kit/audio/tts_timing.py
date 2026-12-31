"""Opt-in speech.cpp WAV timing. Durations are consecutive, not cumulative."""
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
import itertools
import json
import os
from queue import Full, Queue
import sys
from threading import Event, Thread
import time


_ids = itertools.count(1)
_active = ContextVar("tts_timing", default=None)
_turn_ids = itertools.count(1)


class _TimingWriter:
    """Keep diagnostic output off the audio path, even when stdout is slow."""

    def __init__(self, max_pending: int = 4096):
        self._pending: Queue = Queue(maxsize=max_pending)
        self._overflowed = False
        self._thread = Thread(target=self._run, name="duplex-timing-writer", daemon=True)
        self._thread.start()

    def emit(self, kind, data):
        try:
            self._pending.put_nowait((kind, data))
        except Full:
            self._overflowed = True

    def flush(self, timeout: float = 2.0) -> bool:
        """Wait for preceding events from a non-realtime caller."""
        done = Event()
        if not self._put_control(done, timeout):
            return False
        return done.wait(timeout)

    def close(self):
        if self._put_control(None, 2.0):
            self._thread.join(timeout=2.0)

    def _put_control(self, item, timeout):
        try:
            self._pending.put(item, timeout=timeout)
        except Full:
            return False
        return True

    def _run(self):
        reported_overflow = False
        reported_error = False
        while True:
            item = self._pending.get()
            if item is None:
                return
            if isinstance(item, Event):
                item.set()
                continue
            kind, data = item
            if self._overflowed and not reported_overflow:
                self._warn("Output queue is full. Timing events were dropped.")
                reported_overflow = True
            try:
                print(f"[{kind}-Timing] " + json.dumps(data, ensure_ascii=False), flush=True)
            except (OSError, TypeError, ValueError) as exc:
                if not reported_error:
                    self._warn(f"Cannot write timing event: {exc}")
                    reported_error = True

    @staticmethod
    def _warn(message):
        try:
            print(f"[Timing] {message}", file=sys.stderr, flush=True)
        except (OSError, ValueError):
            pass


# Start once at import, before a session can process its first frame.
_writer = _TimingWriter() if os.getenv("DUPLEX_TTS_TIMING") == "1" else None
if _writer is not None:
    atexit.register(_writer.close)


def flush_timing_logs(timeout: float = 2.0) -> bool:
    """Drain diagnostic output from a non-realtime caller."""
    return _writer is None or _writer.flush(timeout)


class TurnTiming:
    """Monotonic clock shared with ClauseTiming, including speculative worker events."""

    def __init__(self):
        self.id = next(_turn_ids) if os.getenv("DUPLEX_TTS_TIMING") == "1" else None

    def emit(self, event, **fields):
        if self.id is not None:
            data = dict(turn=self.id, event=event, ns=time.perf_counter_ns(), **fields)
            if _writer is not None:
                _writer.emit("Turn", data)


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
        if _writer is not None:
            _writer.emit("TTS", dict(self.data, event=event, ns=self.last))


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
