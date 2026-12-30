"""Optional MaAI (Japanese Voice Activity Projection) acoustic EoT detector.

Runs ``maai`` (Kyoto University VAP, 12.5 Hz / 80 ms frame rate) on CPU in a
dedicated non-blocking background thread so DuplexKit's 80 ms real-time loop
and GPU (LLM / TTS) are never blocked.

Used strictly for acoustic End-of-Turn (Hold vs Shift) signals alongside
DuplexKit's semantic LLM probe. If ``maai`` is not installed, gracefully
disables itself without raising.
"""

from __future__ import annotations

import queue
import threading
from typing import Optional, Tuple

import numpy as np


def _resample_24k_to_16k(frame_24k: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame_24k, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    try:
        from scipy.signal import resample_poly

        return resample_poly(arr, 2, 3).astype(np.float32, copy=False)
    except Exception:
        # Fast pure-NumPy linear fallback (1920 -> 1280)
        n_out = max(1, (arr.size * 2) // 3)
        xp = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x, xp, arr).astype(np.float32, copy=False)


class MaAIVAPDetector:
    """Non-blocking CPU wrapper around MaAI Japanese VAP (12.5 Hz / 80 ms)."""

    def __init__(
        self,
        lang: str = "jp",
        device: str = "cpu",
        frame_rate: float = 12.5,
        context_len_sec: int = 20,
        model_type: str = "normal-ver2",
    ) -> None:
        self.available: bool = False
        self._maai = None
        self._lock = threading.Lock()
        self._p_now_ai: float = 0.5
        self._p_future_ai: float = 0.5
        self._frame_count: int = 0
        self._stop_event = threading.Event()
        self._queue: queue.Queue[Optional[Tuple[np.ndarray, np.ndarray]]] = queue.Queue(maxsize=12)
        self._worker: Optional[threading.Thread] = None

        try:
            from maai import Maai
            from maai.input import Base

            self._maai = Maai(
                mode="vap",
                lang=lang,
                audio_ch1=Base(),
                audio_ch2=Base(),
                frame_rate=frame_rate,
                context_len_sec=context_len_sec,
                device=device,
                model_type=model_type,
            )
            self.available = True
            self._worker = threading.Thread(target=self._run_loop, name="MaAIVAPWorker", daemon=True)
            self._worker.start()
            print(
                f"[MaAIVAP] ready (lang={lang}, device={device}, fps={frame_rate}, model_type={model_type})",
                flush=True,
            )
        except Exception as exc:
            print(f"[MaAIVAP] disabled (optional dependency unavailable): {exc}", flush=True)

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                break
            x1_16k, x2_16k = item
            try:
                with self._lock:
                    m = self._maai
                    if m is None:
                        continue
                    m.process(x1_16k, x2_16k)
                    while not m.result_dict_queue.empty():
                        res = m.result_dict_queue.get_nowait()
                        pn = res.get("p_now")
                        pf = res.get("p_future")
                        if pn is not None and len(pn) >= 2:
                            self._p_now_ai = float(pn[1])
                        if pf is not None and len(pf) >= 2:
                            self._p_future_ai = float(pf[1])
                        self._frame_count += 1
            except Exception as exc:
                print(f"[MaAIVAP] step warning: {exc}", flush=True)

    def push_frame_24k(self, user_24k: np.ndarray, ai_24k: Optional[np.ndarray] = None) -> None:
        if not self.available or self._stop_event.is_set():
            return
        x1 = _resample_24k_to_16k(user_24k)
        if x1.size == 0:
            return
        if ai_24k is not None:
            x2_raw = _resample_24k_to_16k(ai_24k)
            if x2_raw.size == x1.size:
                x2 = x2_raw
            elif x2_raw.size > x1.size:
                x2 = x2_raw[: x1.size]
            else:
                x2 = np.pad(x2_raw, (0, x1.size - x2_raw.size)).astype(np.float32, copy=False)
        else:
            # Default: feed ch2=silence so AI backchannels/playback do not bias p_now[1]
            x2 = np.zeros_like(x1)
        try:
            self._queue.put_nowait((x1, x2))
        except queue.Full:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait((x1, x2))
            except queue.Full:
                pass

    def reset(self) -> None:
        if not self.available:
            return
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._p_now_ai = 0.5
            self._p_future_ai = 0.5
            self._frame_count = 0
            if self._maai is not None:
                try:
                    self._maai.reset_runtime_state()
                except Exception:
                    pass

    def snapshot(self) -> Tuple[float, float, bool]:
        """Return ``(p_now_ai, p_future_ai, ready)``."""
        if not self.available:
            return 0.5, 0.5, False
        with self._lock:
            return self._p_now_ai, self._p_future_ai, (self._frame_count >= 3)

    def close(self) -> None:
        self._stop_event.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout=1.0)
            self._worker = None
