"""
Unified KV Backend Drivers for Streaming KV Full-Duplex Brain.

Provides a model- and OS-agnostic `BaseKVDriver` interface with two implementations:
  1. `CShimKVDriver`: loads the ABI-stable native C/C++ shim (`duplex_kv_shim.dll/.so/.dylib`).
     Zero llama.cpp C-struct definitions in Python.
  2. `DirectCtypesKVDriver`: fallback driver that loads `llama` + `mtmd` shared libraries directly
     when the C++ shim has not been compiled yet.

Both drivers transparently support:
  - Streaming audio encoders (`mtmd_support_audio_stream == True`, e.g. Gemma 4)
  - Non-causal audio encoders (`mtmd_support_audio_stream == False`, e.g. Qwen-Omni, Ultravox)
    via automatic KV rollback + accumulated PCM re-encode behind the exact same API.
  - GGUF metadata inspection (`general.architecture`, `general.name`, `tokenizer.chat_template`).
  - Partial KV rollback capability detection (+ state snapshot extension points for future SSMs).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import ctypes
import math
import os
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Tuple

LLAMA_TOKEN_NULL = -1
DUPLEX_KV_SHIM_API_VERSION = 1


class KVInputMode:
    """Capability-detected input modality mode (no model-name hardcoding)."""

    TEXT_ONLY = "text_only"        # C enum 0: no mmproj or non-audio mmproj (Streaming ASR -> Text KV)
    AUDIO_BATCH = "audio_batch"    # C enum 1: audio mmproj, non-streaming (PCM accumulate + re-encode)
    AUDIO_STREAM = "audio_stream"  # C enum 2: audio mmproj, stateful streaming (e.g. Gemma 4)

    @classmethod
    def from_c_enum(cls, code: int) -> str:
        if code == 2:
            return cls.AUDIO_STREAM
        if code == 1:
            return cls.AUDIO_BATCH
        return cls.TEXT_ONLY


@dataclass(frozen=True)
class KVModelCapabilities:
    sample_rate: int
    supports_audio_stream: bool
    supports_partial_rollback: bool
    n_vocab: int
    n_embd: int
    architecture: str
    model_name: str
    chat_template: str
    default_media_marker: str
    driver_name: str
    input_mode: str = ""
    supports_vision: bool = False
    n_ctx: int = 0
    n_ctx_seq: int = 0

    def __post_init__(self) -> None:
        if not self.input_mode:
            derived = KVInputMode.AUDIO_STREAM if self.supports_audio_stream else KVInputMode.AUDIO_BATCH
            object.__setattr__(self, "input_mode", derived)


class BaseKVDriver(ABC):
    """Abstract low-level KV & multimodal audio driver."""

    @abstractmethod
    def capabilities(self) -> KVModelCapabilities:
        raise NotImplementedError

    @abstractmethod
    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> List[int]:
        raise NotImplementedError

    @abstractmethod
    def token_to_piece(self, token_id: int) -> str:
        raise NotImplementedError

    def token_to_bytes(self, token_id: int) -> bytes:
        return self.token_to_piece(token_id).encode("utf-8", "replace")

    @abstractmethod
    def is_eog(self, token_id: int) -> bool:
        raise NotImplementedError

    @abstractmethod
    def memory_clear(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        raise NotImplementedError

    def state_seq_save(self, seq_id: int) -> bytes:
        """Extension point for future Hybrid SSM / Recurrent state snapshots."""
        raise NotImplementedError("state_seq_save is not implemented by this driver")

    def state_seq_load(self, seq_id: int, data: bytes) -> bool:
        """Extension point for future Hybrid SSM / Recurrent state snapshots."""
        raise NotImplementedError("state_seq_load is not implemented by this driver")

    @abstractmethod
    def decode_tokens(
        self,
        tokens: List[int],
        start_pos: int,
        seq_id: int,
        need_last_logit: bool = False,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_logits_subset(self, token_ids: List[int]) -> Dict[int, float]:
        raise NotImplementedError

    @abstractmethod
    def sample_next(self, temperature: float = 0.35, top_k: int = 24) -> int:
        raise NotImplementedError

    def sample_next_penalized(
        self,
        temperature: float = 0.35,
        top_k: int = 24,
        penalize_tokens: Optional[Dict[int, float]] = None,
    ) -> int:
        return self.sample_next(temperature=temperature, top_k=top_k)

    @abstractmethod
    def audio_begin(
        self,
        seq_id: int,
        start_pos: int,
        step_ms: int,
        audio_open_prefix: str = "",
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    def audio_push_and_sync(
        self,
        seq_id: int,
        pcm_f32_bytes: bytes,
        current_pos: int,
    ) -> Tuple[int, int]:
        """Returns (new_pos, n_rows_emitted)."""
        raise NotImplementedError

    @abstractmethod
    def audio_end(self, seq_id: int) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Incremental Text Turn API (TEXT_ONLY mode / Streaming ASR -> Text KV)
    # Default pure-Python LCP implementation works on any driver/mock;
    # CShimKVDriver overrides this with native duplex_kv_text_* calls.
    # ------------------------------------------------------------------
    def _ensure_py_text_states(self) -> Dict[int, Dict[str, object]]:
        states = getattr(self, "_py_text_states", None)
        if states is None:
            states = {}
            setattr(self, "_py_text_states", states)
        return states

    def text_begin(
        self,
        seq_id: int,
        start_pos: int,
        text_open_prefix: str = "",
    ) -> int:
        cur_pos = int(start_pos)
        if text_open_prefix:
            toks = self.tokenize(text_open_prefix, add_special=False, parse_special=True)
            if toks:
                cur_pos = self.decode_tokens(toks, cur_pos, seq_id=seq_id, need_last_logit=False)
        self._ensure_py_text_states()[int(seq_id)] = {
            "active": True,
            "start_pos": int(start_pos),
            "body_start_pos": cur_pos,
            "tokens": [],
        }
        return cur_pos

    def text_sync(
        self,
        seq_id: int,
        text: str,
        current_pos: int,
    ) -> Tuple[int, int, int]:
        """Returns (new_pos, n_reused, n_decoded) using LCP diff rollback."""
        st = self._ensure_py_text_states().get(int(seq_id))
        if not st or not st.get("active"):
            raise RuntimeError(f"text_sync called without active text turn (seq={seq_id})")

        prev_tokens: List[int] = st["tokens"]  # type: ignore[assignment]
        body_start_pos: int = int(st["body_start_pos"])  # type: ignore[arg-type]
        new_tokens = self.tokenize(text, add_special=False, parse_special=False) if text else []

        lcp = 0
        max_common = min(len(prev_tokens), len(new_tokens))
        while lcp < max_common and prev_tokens[lcp] == new_tokens[lcp]:
            lcp += 1

        keep_end_pos = body_start_pos + lcp
        if lcp == len(prev_tokens) and lcp == len(new_tokens) and int(current_pos) == keep_end_pos:
            return int(current_pos), lcp, 0

        if int(current_pos) > keep_end_pos:
            if not self.seq_rm(seq_id, keep_end_pos, -1):
                raise RuntimeError(f"text_sync partial KV rollback failed (seq={seq_id}, keep_end_pos={keep_end_pos})")

        tail = new_tokens[lcp:]
        new_pos = keep_end_pos
        if tail:
            new_pos = self.decode_tokens(tail, keep_end_pos, seq_id=seq_id, need_last_logit=False)

        st["tokens"] = new_tokens
        return new_pos, lcp, len(tail)

    def text_end(self, seq_id: int) -> None:
        st = self._ensure_py_text_states().get(int(seq_id))
        if st:
            st["active"] = False
            st["tokens"] = []

    def image_rgb(
        self,
        seq_id: int,
        current_pos: int,
        rgb_bytes: bytes,
        width: int,
        height: int,
    ) -> int:
        """Append one packed RGB24 image outside an active audio/text turn; returns next KV pos."""
        raise NotImplementedError("image_rgb is not supported by this driver")

    def warmup_audio(self, step_ms: int = 400) -> None:
        return

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Helpers for cross-platform shared library discovery
# ---------------------------------------------------------------------------
def _lib_filename(stem: str) -> str:
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


def _add_search_dirs(dirs: List[str]) -> None:
    valid = [d for d in dirs if d and os.path.isdir(d)]
    if sys.platform == "win32":
        for d in valid:
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
        if valid:
            os.environ["PATH"] = ";".join(valid) + ";" + os.environ.get("PATH", "")


def find_c_shim_library(llama_dir: str = "", shim_path: str = "") -> Optional[str]:
    if shim_path and os.path.isfile(shim_path):
        return shim_path
    env_path = os.environ.get("DUPLEX_KV_SHIM_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return env_path
    repo_root = Path(__file__).resolve().parents[2]
    sibling_cpp = repo_root.parent / "duplex.cpp"
    candidates: List[Optional[Path]] = []
    for stem in ("duplex", "duplex_kv_shim"):
        fname = _lib_filename(stem)
        candidates.extend([
            Path(llama_dir) / fname if llama_dir else None,
            sibling_cpp / "build" / fname,
            sibling_cpp / "build" / "Release" / fname,
        ])
    for c in candidates:
        if c is not None and c.is_file():
            return str(c)
    return None


# ---------------------------------------------------------------------------
# Driver 1: Native C/C++ Shim Driver (ABI-stable, zero llama structs in Python)
# ---------------------------------------------------------------------------
class CShimKVDriver(BaseKVDriver):
    def __init__(
        self,
        shim_path: str,
        model_path: str,
        mmproj_path: str,
        llama_dir: str = "",
        extra_dll_dirs: Optional[List[str]] = None,
        n_ctx: int = 6144,
        n_seq_max: int = 2,
        n_gpu_layers: int = 99,
        swa_full: bool = True,
        verbose: bool = False,
    ):
        search_dirs = list(extra_dll_dirs or [])
        if llama_dir:
            search_dirs.append(llama_dir)
        search_dirs.append(os.path.dirname(os.path.abspath(shim_path)))
        _add_search_dirs(search_dirs)

        self._lib = ctypes.CDLL(shim_path)
        self._bind()

        ver = int(self._lib.duplex_kv_api_version())
        if ver != DUPLEX_KV_SHIM_API_VERSION:
            raise RuntimeError(
                f"duplex_kv_shim API version mismatch: got {ver}, expected {DUPLEX_KV_SHIM_API_VERSION}"
            )

        err_buf = ctypes.create_string_buffer(512)
        mmproj_bytes = mmproj_path.encode("utf-8") if mmproj_path else b""
        self._h = self._lib.duplex_kv_create(
            model_path.encode("utf-8"),
            mmproj_bytes,
            llama_dir.encode("utf-8") if llama_dir else b"",
            int(n_ctx),
            int(n_seq_max),
            int(n_gpu_layers),
            1 if swa_full else 0,
            1 if verbose else 0,
            err_buf,
            len(err_buf),
        )
        if not self._h:
            raise RuntimeError(
                f"duplex_kv_create failed: {err_buf.value.decode('utf-8', 'replace')}"
            )

        supports_stream = bool(self._lib.duplex_kv_supports_audio_stream(self._h))
        supports_vision = (
            bool(self._lib.duplex_kv_supports_vision(self._h))
            if self._has_vision_api
            else False
        )
        if self._has_input_mode_api:
            input_mode = KVInputMode.from_c_enum(int(self._lib.duplex_kv_get_input_mode(self._h)))
        else:
            input_mode = KVInputMode.AUDIO_STREAM if supports_stream else (
                KVInputMode.AUDIO_BATCH if mmproj_path else KVInputMode.TEXT_ONLY
            )

        n_ctx_actual = int(self._lib.duplex_kv_get_n_ctx(self._h)) if self._has_n_ctx_api else int(n_ctx)
        n_ctx_seq_actual = (
            int(self._lib.duplex_kv_get_n_ctx_seq(self._h))
            if self._has_n_ctx_seq_api
            else max(512, int(n_ctx) // max(1, int(n_seq_max)))
        )

        self._caps = KVModelCapabilities(
            sample_rate=int(self._lib.duplex_kv_get_sample_rate(self._h)),
            supports_audio_stream=supports_stream,
            supports_partial_rollback=bool(self._lib.duplex_kv_supports_partial_rollback(self._h)),
            n_vocab=int(self._lib.duplex_kv_get_n_vocab(self._h)),
            n_embd=int(self._lib.duplex_kv_get_n_embd(self._h)),
            architecture=self._get_meta_str("general.architecture"),
            model_name=self._get_meta_str("general.name"),
            chat_template=self._get_meta_str("tokenizer.chat_template", buf_size=16384),
            default_media_marker=self._get_default_media_marker(),
            driver_name="c_shim",
            input_mode=input_mode,
            supports_vision=supports_vision,
            n_ctx=n_ctx_actual,
            n_ctx_seq=n_ctx_seq_actual,
        )

    def _bind(self) -> None:
        S = self._lib
        S.duplex_kv_api_version.argtypes = []
        S.duplex_kv_api_version.restype = ctypes.c_int32
        S.duplex_kv_create.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_char_p, ctypes.c_int32,
        ]
        S.duplex_kv_create.restype = ctypes.c_void_p
        S.duplex_kv_destroy.argtypes = [ctypes.c_void_p]
        S.duplex_kv_destroy.restype = None

        for fn in (
            "duplex_kv_get_sample_rate",
            "duplex_kv_supports_audio_stream",
            "duplex_kv_supports_partial_rollback",
            "duplex_kv_get_n_vocab",
            "duplex_kv_get_n_embd",
        ):
            getattr(S, fn).argtypes = [ctypes.c_void_p]
            getattr(S, fn).restype = ctypes.c_int32

        S.duplex_kv_get_meta_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int32]
        S.duplex_kv_get_meta_str.restype = ctypes.c_int32
        S.duplex_kv_get_default_media_marker.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        S.duplex_kv_get_default_media_marker.restype = ctypes.c_int32

        S.duplex_kv_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        S.duplex_kv_tokenize.restype = ctypes.c_int32
        S.duplex_kv_token_to_piece.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32]
        S.duplex_kv_token_to_piece.restype = ctypes.c_int32
        S.duplex_kv_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        S.duplex_kv_is_eog.restype = ctypes.c_int32

        S.duplex_kv_memory_clear.argtypes = [ctypes.c_void_p]
        S.duplex_kv_memory_clear.restype = None
        S.duplex_kv_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        S.duplex_kv_seq_rm.restype = ctypes.c_int32

        S.duplex_kv_state_seq_size.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        S.duplex_kv_state_seq_size.restype = ctypes.c_size_t
        S.duplex_kv_state_seq_save.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        S.duplex_kv_state_seq_save.restype = ctypes.c_size_t
        S.duplex_kv_state_seq_load.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        S.duplex_kv_state_seq_load.restype = ctypes.c_size_t

        S.duplex_kv_decode_tokens.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        S.duplex_kv_decode_tokens.restype = ctypes.c_int32
        S.duplex_kv_get_logits_subset.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
        ]
        S.duplex_kv_get_logits_subset.restype = ctypes.c_int32
        S.duplex_kv_sample_next.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_int32, ctypes.c_uint32]
        S.duplex_kv_sample_next.restype = ctypes.c_int32

        S.duplex_kv_audio_begin.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p,
        ]
        S.duplex_kv_audio_begin.restype = ctypes.c_int32
        S.duplex_kv_audio_push_and_sync.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
        ]
        S.duplex_kv_audio_push_and_sync.restype = ctypes.c_int32
        S.duplex_kv_audio_end.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        S.duplex_kv_audio_end.restype = None

        self._has_input_mode_api = hasattr(S, "duplex_kv_get_input_mode")
        if self._has_input_mode_api:
            S.duplex_kv_get_input_mode.argtypes = [ctypes.c_void_p]
            S.duplex_kv_get_input_mode.restype = ctypes.c_int32

        self._has_text_sync_api = hasattr(S, "duplex_kv_text_sync")
        if self._has_text_sync_api:
            S.duplex_kv_text_begin.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p]
            S.duplex_kv_text_begin.restype = ctypes.c_int32
            S.duplex_kv_text_sync.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
            ]
            S.duplex_kv_text_sync.restype = ctypes.c_int32
            S.duplex_kv_text_end.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            S.duplex_kv_text_end.restype = None

        self._has_n_ctx_api = hasattr(S, "duplex_kv_get_n_ctx")
        if self._has_n_ctx_api:
            S.duplex_kv_get_n_ctx.argtypes = [ctypes.c_void_p]
            S.duplex_kv_get_n_ctx.restype = ctypes.c_int32
        self._has_n_ctx_seq_api = hasattr(S, "duplex_kv_get_n_ctx_seq")
        if self._has_n_ctx_seq_api:
            S.duplex_kv_get_n_ctx_seq.argtypes = [ctypes.c_void_p]
            S.duplex_kv_get_n_ctx_seq.restype = ctypes.c_int32

        self._has_vision_api = hasattr(S, "duplex_kv_supports_vision") and hasattr(S, "duplex_kv_image_rgb")
        if self._has_vision_api:
            S.duplex_kv_supports_vision.argtypes = [ctypes.c_void_p]
            S.duplex_kv_supports_vision.restype = ctypes.c_int32
            S.duplex_kv_image_rgb.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_uint8),
                ctypes.c_int32,
                ctypes.c_int32,
            ]
            S.duplex_kv_image_rgb.restype = ctypes.c_int32

    def _get_meta_str(self, key: str, buf_size: int = 512) -> str:
        buf = ctypes.create_string_buffer(buf_size)
        n = int(self._lib.duplex_kv_get_meta_str(self._h, key.encode("utf-8"), buf, buf_size))
        if n <= 0:
            return ""
        return buf.value.decode("utf-8", "replace")

    def _get_default_media_marker(self) -> str:
        buf = ctypes.create_string_buffer(128)
        n = int(self._lib.duplex_kv_get_default_media_marker(self._h, buf, 128))
        if n <= 0:
            return "<__media__>"
        return buf.value.decode("utf-8", "replace")

    def capabilities(self) -> KVModelCapabilities:
        return self._caps

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> List[int]:
        b = text.encode("utf-8")
        cap = max(32, len(b) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = int(self._lib.duplex_kv_tokenize(self._h, b, len(b), buf, cap, int(add_special), int(parse_special)))
        if n < 0:
            cap = -n + 4
            buf = (ctypes.c_int32 * cap)()
            n = int(self._lib.duplex_kv_tokenize(self._h, b, len(b), buf, cap, int(add_special), int(parse_special)))
        return [buf[i] for i in range(max(0, n))]

    def token_to_bytes(self, token_id: int) -> bytes:
        buf = ctypes.create_string_buffer(128)
        n = int(self._lib.duplex_kv_token_to_piece(self._h, int(token_id), buf, 128))
        if n <= 0:
            return b""
        return bytes(buf.raw[:n])

    def token_to_piece(self, token_id: int) -> str:
        return self.token_to_bytes(token_id).decode("utf-8", "replace")

    def is_eog(self, token_id: int) -> bool:
        return bool(self._lib.duplex_kv_is_eog(self._h, int(token_id)))

    def memory_clear(self) -> None:
        self._lib.duplex_kv_memory_clear(self._h)

    def seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        return bool(self._lib.duplex_kv_seq_rm(self._h, int(seq_id), int(p0), int(p1)))

    def state_seq_save(self, seq_id: int) -> bytes:
        sz = int(self._lib.duplex_kv_state_seq_size(self._h, int(seq_id)))
        if sz <= 0:
            return b""
        buf = ctypes.create_string_buffer(sz)
        written = int(self._lib.duplex_kv_state_seq_save(self._h, int(seq_id), buf, sz))
        return buf.raw[:written]

    def state_seq_load(self, seq_id: int, data: bytes) -> bool:
        if not data:
            return False
        loaded = int(self._lib.duplex_kv_state_seq_load(self._h, int(seq_id), data, len(data)))
        return loaded > 0

    def decode_tokens(
        self,
        tokens: List[int],
        start_pos: int,
        seq_id: int,
        need_last_logit: bool = False,
    ) -> int:
        if not tokens:
            return start_pos
        arr = (ctypes.c_int32 * len(tokens))(*tokens)
        new_pos = int(
            self._lib.duplex_kv_decode_tokens(
                self._h, arr, len(tokens), int(start_pos), int(seq_id), int(need_last_logit)
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_decode_tokens failed (seq={seq_id}, rc={new_pos})")
        return new_pos

    def get_logits_subset(self, token_ids: List[int]) -> Dict[int, float]:
        n = len(token_ids)
        if n == 0:
            return {}
        id_arr = (ctypes.c_int32 * n)(*token_ids)
        out_arr = (ctypes.c_float * n)()
        rc = int(self._lib.duplex_kv_get_logits_subset(self._h, id_arr, n, out_arr))
        if rc != 0:
            raise RuntimeError(f"duplex_kv_get_logits_subset failed: rc={rc}")
        return {tid: float(out_arr[i]) for i, tid in enumerate(token_ids)}

    def sample_next(self, temperature: float = 0.35, top_k: int = 24, seed: int = 0) -> int:
        return int(self._lib.duplex_kv_sample_next(self._h, ctypes.c_float(temperature), int(top_k), int(seed)))

    def sample_next_penalized(
        self,
        temperature: float = 0.35,
        top_k: int = 24,
        penalize_tokens: Optional[Dict[int, float]] = None,
    ) -> int:
        """
        Exact penalized softmax sampling over `duplex_kv_sample_next` + `duplex_kv_get_logits_subset`
        without modifying `duplex.cpp`:
          - Common path (first draw not in penalize_tokens): 0 extra C calls.
          - Penalized hit: accepts with probability exp(-penalty / T) (exact penalized distribution),
            redrawing with fresh seeds and widened top_k up to 10 tries, then falling back to
            max(logit - penalty) across observed candidates.
        """
        if not penalize_tokens:
            return self.sample_next(temperature=temperature, top_k=top_k)

        eff_temp = max(0.18, float(temperature))
        eff_k = max(int(top_k), min(64, int(top_k) + len(penalize_tokens) + 8))
        seen: List[int] = []

        # 1st draw uses requested temperature & top_k when temperature > 0.05
        first_tid = self.sample_next(
            temperature=temperature if temperature > 0.05 else eff_temp,
            top_k=max(1, int(top_k)) if temperature > 0.05 else eff_k,
            seed=random.randint(1, 0x7FFFFFFF),
        )
        pen0 = float(penalize_tokens.get(first_tid, 0.0))
        if pen0 <= 0.0:
            return first_tid
        if temperature > 0.05 and random.random() < math.exp(-pen0 / eff_temp):
            return first_tid
        seen.append(first_tid)

        for _ in range(9):
            cand = self.sample_next(
                temperature=eff_temp,
                top_k=eff_k,
                seed=random.randint(1, 0x7FFFFFFF),
            )
            pen = float(penalize_tokens.get(cand, 0.0))
            if pen <= 0.0:
                return cand
            if random.random() < math.exp(-pen / eff_temp):
                return cand
            if cand not in seen:
                seen.append(cand)

        if len(seen) == 1:
            return seen[0]
        logits = self.get_logits_subset(seen)
        return max(seen, key=lambda t: logits.get(t, -1e9) - float(penalize_tokens.get(t, 0.0)))

    def audio_begin(
        self,
        seq_id: int,
        start_pos: int,
        step_ms: int,
        audio_open_prefix: str = "",
    ) -> int:
        new_pos = int(
            self._lib.duplex_kv_audio_begin(
                self._h, int(seq_id), int(start_pos), int(step_ms), audio_open_prefix.encode("utf-8")
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_audio_begin failed (seq={seq_id}, rc={new_pos})")
        return new_pos

    def audio_push_and_sync(
        self,
        seq_id: int,
        pcm_f32_bytes: bytes,
        current_pos: int,
    ) -> Tuple[int, int]:
        n_samples = len(pcm_f32_bytes) // 4
        arr = (ctypes.c_float * n_samples).from_buffer_copy(pcm_f32_bytes) if n_samples > 0 else None
        out_rows = ctypes.c_int32(0)
        new_pos = int(
            self._lib.duplex_kv_audio_push_and_sync(
                self._h, int(seq_id), arr, n_samples, int(current_pos), ctypes.byref(out_rows)
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_audio_push_and_sync failed (seq={seq_id}, rc={new_pos})")
        return new_pos, int(out_rows.value)

    def audio_end(self, seq_id: int) -> None:
        self._lib.duplex_kv_audio_end(self._h, int(seq_id))

    def text_begin(
        self,
        seq_id: int,
        start_pos: int,
        text_open_prefix: str = "",
    ) -> int:
        if not self._has_text_sync_api:
            return super().text_begin(seq_id, start_pos, text_open_prefix=text_open_prefix)
        new_pos = int(
            self._lib.duplex_kv_text_begin(
                self._h, int(seq_id), int(start_pos), text_open_prefix.encode("utf-8")
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_text_begin failed (seq={seq_id}, rc={new_pos})")
        return new_pos

    def text_sync(
        self,
        seq_id: int,
        text: str,
        current_pos: int,
    ) -> Tuple[int, int, int]:
        if not self._has_text_sync_api:
            return super().text_sync(seq_id, text, current_pos)
        b = text.encode("utf-8") if text else b""
        out_reused = ctypes.c_int32(0)
        out_decoded = ctypes.c_int32(0)
        new_pos = int(
            self._lib.duplex_kv_text_sync(
                self._h,
                int(seq_id),
                b,
                len(b),
                int(current_pos),
                ctypes.byref(out_reused),
                ctypes.byref(out_decoded),
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_text_sync failed (seq={seq_id}, rc={new_pos})")
        return new_pos, int(out_reused.value), int(out_decoded.value)

    def text_end(self, seq_id: int) -> None:
        if not self._has_text_sync_api:
            super().text_end(seq_id)
            return
        self._lib.duplex_kv_text_end(self._h, int(seq_id))

    def image_rgb(
        self,
        seq_id: int,
        current_pos: int,
        rgb_bytes: bytes,
        width: int,
        height: int,
    ) -> int:
        if not self._has_vision_api:
            raise RuntimeError("Loaded duplex shim does not expose duplex_kv_image_rgb")
        w = int(width)
        h = int(height)
        expected = w * h * 3
        if w <= 0 or h <= 0 or len(rgb_bytes) != expected:
            raise ValueError(
                f"image_rgb expected {expected} RGB24 bytes for {w}x{h}, got {len(rgb_bytes)}"
            )
        buf = (ctypes.c_uint8 * expected).from_buffer_copy(rgb_bytes)
        new_pos = int(
            self._lib.duplex_kv_image_rgb(
                self._h,
                int(seq_id),
                int(current_pos),
                buf,
                w,
                h,
            )
        )
        if new_pos < 0:
            raise RuntimeError(f"duplex_kv_image_rgb failed (seq={seq_id}, rc={new_pos})")
        return new_pos

    def close(self) -> None:
        if getattr(self, "_h", None):
            self._lib.duplex_kv_destroy(self._h)
            self._h = None


# ---------------------------------------------------------------------------
# Driver 2: Direct ctypes fallback (llama.dll/.so + mtmd.dll/.so)
# ---------------------------------------------------------------------------
class _LlamaModelParams(ctypes.Structure):
    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("load_mode", ctypes.c_int32),
        ("lazy_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.POINTER(ctypes.c_float)),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("load_mtp", ctypes.c_bool),
    ]


class _LlamaContextParams(ctypes.Structure):
    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_rs_seq", ctypes.c_uint32),
        ("n_outputs_max", ctypes.c_uint32),
        ("n_outputs_max_per_seq", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("ctx_type", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("flash_attn_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("moe_cache_size", ctypes.c_size_t),
        ("moe_cache_cpu_share", ctypes.c_float),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("samplers", ctypes.c_void_p),
        ("n_samplers", ctypes.c_size_t),
        ("ctx_other", ctypes.c_void_p),
    ]


class _LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class _MtmdContextParams(ctypes.Structure):
    _fields_ = [
        ("use_gpu", ctypes.c_bool),
        ("device", ctypes.c_void_p),
        ("print_timings", ctypes.c_bool),
        ("n_threads", ctypes.c_int),
        ("image_marker", ctypes.c_char_p),
        ("media_marker", ctypes.c_char_p),
        ("flash_attn_type", ctypes.c_int32),
        ("warmup", ctypes.c_bool),
        ("image_min_tokens", ctypes.c_int),
        ("image_max_tokens", ctypes.c_int),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("batch_max_tokens", ctypes.c_int32),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
    ]


class _MtmdAudioStreamParams(ctypes.Structure):
    _fields_ = [
        ("step_ms", ctypes.c_int32),
        ("prompt", ctypes.POINTER(ctypes.c_int32)),
        ("n_prompt", ctypes.c_size_t),
    ]


class _MtmdInputText(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("add_special", ctypes.c_bool),
        ("parse_special", ctypes.c_bool),
    ]


class _LlamaSamplerChainParams(ctypes.Structure):
    _fields_ = [("no_perf", ctypes.c_bool)]


_LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


@_LOG_CALLBACK
def _noop_log(_level, _text, _user_data):
    return


@dataclass
class _DirectAudioSeqState:
    active: bool = False
    start_pos: int = 0
    step_ms: int = 400
    open_prefix: str = ""
    stream_ptr: Optional[int] = None
    pcm_accum: bytearray = None  # type: ignore[assignment]
    last_encoded_bytes: int = 0

    def __post_init__(self):
        if self.pcm_accum is None:
            self.pcm_accum = bytearray()


class DirectCtypesKVDriver(BaseKVDriver):
    """Fallback driver binding directly to llama + mtmd shared libraries."""

    def __init__(
        self,
        model_path: str,
        mmproj_path: str,
        llama_dir: str,
        extra_dll_dirs: Optional[List[str]] = None,
        n_ctx: int = 6144,
        n_seq_max: int = 2,
        n_gpu_layers: int = 99,
        swa_full: bool = True,
        verbose: bool = False,
    ):
        search_dirs = list(extra_dll_dirs or []) + [llama_dir]
        _add_search_dirs(search_dirs)

        self.ggml_base = ctypes.CDLL(os.path.join(llama_dir, _lib_filename("ggml-base")))
        self.ggml = ctypes.CDLL(os.path.join(llama_dir, _lib_filename("ggml")))
        self.llama = ctypes.CDLL(os.path.join(llama_dir, _lib_filename("llama")))
        self.mtmd = ctypes.CDLL(os.path.join(llama_dir, _lib_filename("mtmd")))
        self._bind()

        if not verbose:
            self.llama.llama_log_set(_noop_log, None)
            self.mtmd.mtmd_log_set(_noop_log, None)

        self.ggml.ggml_backend_load_all_from_path(llama_dir.encode("utf-8"))
        self.llama.llama_backend_init()

        mparams = self.llama.llama_model_default_params()
        mparams.n_gpu_layers = int(n_gpu_layers)
        self.model = self.llama.llama_model_load_from_file(model_path.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load GGUF model: {model_path}")
        self.vocab = self.llama.llama_model_get_vocab(self.model)
        self.n_embd = int(self.llama.llama_model_n_embd_inp(self.model))
        self.n_vocab = int(self.llama.llama_vocab_n_tokens(self.vocab))

        cparams = self.llama.llama_context_default_params()
        cparams.n_ctx = int(n_ctx)
        cparams.n_batch = 1024
        cparams.n_ubatch = 512
        cparams.n_seq_max = int(n_seq_max)
        cparams.flash_attn_type = 1
        cparams.offload_kqv = True
        cparams.swa_full = bool(swa_full)
        self.ctx = self.llama.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("Failed to create llama_context")
        self.mem = self.llama.llama_get_memory(self.ctx)

        supports_rollback = bool(self.llama.llama_memory_seq_rm(self.mem, 0, 0, -1))
        self.llama.llama_memory_clear(self.mem, True)

        mcparams = self.mtmd.mtmd_context_params_default()
        mcparams.use_gpu = True
        mcparams.warmup = True
        if mmproj_path:
            mcparams.print_timings = False
            self.mctx = self.mtmd.mtmd_init_from_file(mmproj_path.encode("utf-8"), self.model, mcparams)
            if not self.mctx:
                raise RuntimeError(f"Failed to load mmproj: {mmproj_path}")

            has_audio = True
            if hasattr(self.mtmd, "mtmd_support_audio"):
                has_audio = bool(self.mtmd.mtmd_support_audio(self.mctx))

            if has_audio:
                self.sample_rate = int(self.mtmd.mtmd_get_audio_sample_rate(self.mctx)) or 16000
                self.support_stream = bool(
                    hasattr(self.mtmd, "mtmd_support_audio_stream")
                    and self.mtmd.mtmd_support_audio_stream(self.mctx)
                )
                input_mode = KVInputMode.AUDIO_STREAM if self.support_stream else KVInputMode.AUDIO_BATCH
            else:
                self.sample_rate = 16000
                self.support_stream = False
                input_mode = KVInputMode.TEXT_ONLY
        else:
            self.mctx = None
            self.sample_rate = 16000
            self.support_stream = False
            input_mode = KVInputMode.TEXT_ONLY

        self._sampler_ptr: Optional[int] = None
        self._sampler_key: Optional[Tuple[float, int]] = None
        self._audio_states: Dict[int, _DirectAudioSeqState] = {}

        n_ctx_actual = int(self.llama.llama_n_ctx(self.ctx)) if hasattr(self.llama, "llama_n_ctx") else int(n_ctx)
        n_ctx_seq_actual = (
            int(self.llama.llama_n_ctx_seq(self.ctx))
            if hasattr(self.llama, "llama_n_ctx_seq")
            else max(512, int(n_ctx) // max(1, int(n_seq_max)))
        )

        self._caps = KVModelCapabilities(
            sample_rate=self.sample_rate,
            supports_audio_stream=self.support_stream,
            supports_partial_rollback=supports_rollback,
            n_vocab=self.n_vocab,
            n_embd=self.n_embd,
            architecture=self._get_meta_str("general.architecture"),
            model_name=self._get_meta_str("general.name"),
            chat_template=self._get_meta_str("tokenizer.chat_template", buf_size=16384),
            default_media_marker=self._get_default_media_marker(),
            driver_name="direct_ctypes",
            input_mode=input_mode,
            n_ctx=n_ctx_actual,
            n_ctx_seq=n_ctx_seq_actual,
        )

    def _bind(self) -> None:
        L, M, G = self.llama, self.mtmd, self.ggml
        G.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        L.llama_log_set.argtypes = [_LOG_CALLBACK, ctypes.c_void_p]
        M.mtmd_log_set.argtypes = [_LOG_CALLBACK, ctypes.c_void_p]
        L.llama_backend_init.argtypes = []
        L.llama_model_default_params.restype = _LlamaModelParams
        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p, _LlamaModelParams]
        L.llama_model_load_from_file.restype = ctypes.c_void_p
        L.llama_model_free.argtypes = [ctypes.c_void_p]
        L.llama_model_get_vocab.argtypes = [ctypes.c_void_p]
        L.llama_model_get_vocab.restype = ctypes.c_void_p
        L.llama_model_n_embd_inp.argtypes = [ctypes.c_void_p]
        L.llama_model_n_embd_inp.restype = ctypes.c_int32
        L.llama_vocab_n_tokens.argtypes = [ctypes.c_void_p]
        L.llama_vocab_n_tokens.restype = ctypes.c_int32
        L.llama_vocab_is_eog.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.llama_vocab_is_eog.restype = ctypes.c_bool
        if hasattr(L, "llama_model_meta_val_str"):
            L.llama_model_meta_val_str.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
            L.llama_model_meta_val_str.restype = ctypes.c_int32

        L.llama_context_default_params.restype = _LlamaContextParams
        L.llama_init_from_model.argtypes = [ctypes.c_void_p, _LlamaContextParams]
        L.llama_init_from_model.restype = ctypes.c_void_p
        L.llama_free.argtypes = [ctypes.c_void_p]
        if hasattr(L, "llama_n_ctx"):
            L.llama_n_ctx.argtypes = [ctypes.c_void_p]
            L.llama_n_ctx.restype = ctypes.c_uint32
        if hasattr(L, "llama_n_ctx_seq"):
            L.llama_n_ctx_seq.argtypes = [ctypes.c_void_p]
            L.llama_n_ctx_seq.restype = ctypes.c_uint32
        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_get_memory.restype = ctypes.c_void_p
        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_memory_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.llama_memory_seq_rm.restype = ctypes.c_bool
        if hasattr(L, "llama_state_seq_get_size"):
            L.llama_state_seq_get_size.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            L.llama_state_seq_get_size.restype = ctypes.c_size_t
            L.llama_state_seq_get_data.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32]
            L.llama_state_seq_get_data.restype = ctypes.c_size_t
            L.llama_state_seq_set_data.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int32]
            L.llama_state_seq_set_data.restype = ctypes.c_size_t

        L.llama_decode.argtypes = [ctypes.c_void_p, _LlamaBatch]
        L.llama_decode.restype = ctypes.c_int32
        L.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
        L.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool,
        ]
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool,
        ]
        L.llama_token_to_piece.restype = ctypes.c_int32

        L.llama_sampler_chain_default_params.argtypes = []
        L.llama_sampler_chain_default_params.restype = _LlamaSamplerChainParams
        L.llama_sampler_chain_init.argtypes = [_LlamaSamplerChainParams]
        L.llama_sampler_chain_init.restype = ctypes.c_void_p
        L.llama_sampler_chain_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.llama_sampler_chain_add.restype = None
        L.llama_sampler_init_top_k.argtypes = [ctypes.c_int32]
        L.llama_sampler_init_top_k.restype = ctypes.c_void_p
        L.llama_sampler_init_temp.argtypes = [ctypes.c_float]
        L.llama_sampler_init_temp.restype = ctypes.c_void_p
        L.llama_sampler_init_dist.argtypes = [ctypes.c_uint32]
        L.llama_sampler_init_dist.restype = ctypes.c_void_p
        L.llama_sampler_init_greedy.argtypes = []
        L.llama_sampler_init_greedy.restype = ctypes.c_void_p
        L.llama_sampler_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        L.llama_sampler_sample.restype = ctypes.c_int32
        L.llama_sampler_free.argtypes = [ctypes.c_void_p]
        L.llama_sampler_free.restype = None

        M.mtmd_context_params_default.restype = _MtmdContextParams
        M.mtmd_init_from_file.argtypes = [ctypes.c_char_p, ctypes.c_void_p, _MtmdContextParams]
        M.mtmd_init_from_file.restype = ctypes.c_void_p
        M.mtmd_free.argtypes = [ctypes.c_void_p]
        M.mtmd_get_audio_sample_rate.argtypes = [ctypes.c_void_p]
        M.mtmd_get_audio_sample_rate.restype = ctypes.c_int
        if hasattr(M, "mtmd_default_marker"):
            M.mtmd_default_marker.argtypes = []
            M.mtmd_default_marker.restype = ctypes.c_char_p
        if hasattr(M, "mtmd_support_audio"):
            M.mtmd_support_audio.argtypes = [ctypes.c_void_p]
            M.mtmd_support_audio.restype = ctypes.c_bool
        if hasattr(M, "mtmd_support_audio_stream"):
            M.mtmd_support_audio_stream.argtypes = [ctypes.c_void_p]
            M.mtmd_support_audio_stream.restype = ctypes.c_bool
            M.mtmd_audio_stream_params_default.restype = _MtmdAudioStreamParams
            M.mtmd_audio_stream_init.argtypes = [ctypes.c_void_p, _MtmdAudioStreamParams]
            M.mtmd_audio_stream_init.restype = ctypes.c_void_p
            M.mtmd_audio_stream_free.argtypes = [ctypes.c_void_p]
            M.mtmd_audio_stream_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
            M.mtmd_audio_stream_push.restype = ctypes.c_int32
            M.mtmd_audio_stream_step.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            M.mtmd_audio_stream_step.restype = ctypes.c_int32
            M.mtmd_audio_stream_get_output_embd.argtypes = [ctypes.c_void_p]
            M.mtmd_audio_stream_get_output_embd.restype = ctypes.POINTER(ctypes.c_float)

        # Non-streaming (re-encode) mtmd bindings
        if hasattr(M, "mtmd_bitmap_init_from_audio"):
            M.mtmd_bitmap_init_from_audio.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)]
            M.mtmd_bitmap_init_from_audio.restype = ctypes.c_void_p
            M.mtmd_bitmap_free.argtypes = [ctypes.c_void_p]
            M.mtmd_input_chunks_init.argtypes = []
            M.mtmd_input_chunks_init.restype = ctypes.c_void_p
            M.mtmd_input_chunks_free.argtypes = [ctypes.c_void_p]
            M.mtmd_input_chunks_size.argtypes = [ctypes.c_void_p]
            M.mtmd_input_chunks_size.restype = ctypes.c_size_t
            M.mtmd_input_chunks_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            M.mtmd_input_chunks_get.restype = ctypes.c_void_p
            M.mtmd_input_chunk_get_type.argtypes = [ctypes.c_void_p]
            M.mtmd_input_chunk_get_type.restype = ctypes.c_int32
            M.mtmd_input_chunk_get_tokens_text.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            M.mtmd_input_chunk_get_tokens_text.restype = ctypes.POINTER(ctypes.c_int32)
            M.mtmd_input_chunk_get_n_tokens.argtypes = [ctypes.c_void_p]
            M.mtmd_input_chunk_get_n_tokens.restype = ctypes.c_size_t
            M.mtmd_tokenize.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_MtmdInputText),
                ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
            ]
            M.mtmd_tokenize.restype = ctypes.c_int32
            M.mtmd_encode_chunk.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            M.mtmd_encode_chunk.restype = ctypes.c_int32
            M.mtmd_get_output_embd.argtypes = [ctypes.c_void_p]
            M.mtmd_get_output_embd.restype = ctypes.POINTER(ctypes.c_float)

    def _get_meta_str(self, key: str, buf_size: int = 512) -> str:
        if not hasattr(self.llama, "llama_model_meta_val_str"):
            return ""
        buf = ctypes.create_string_buffer(buf_size)
        n = int(self.llama.llama_model_meta_val_str(self.model, key.encode("utf-8"), buf, buf_size))
        if n <= 0:
            return ""
        return buf.value.decode("utf-8", "replace")

    def _get_default_media_marker(self) -> str:
        if hasattr(self.mtmd, "mtmd_default_marker"):
            raw = self.mtmd.mtmd_default_marker()
            if raw:
                return raw.decode("utf-8", "replace")
        return "<__media__>"

    def capabilities(self) -> KVModelCapabilities:
        return self._caps

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> List[int]:
        b = text.encode("utf-8")
        cap = max(32, len(b) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = int(self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, add_special, parse_special))
        if n < 0:
            cap = -n + 4
            buf = (ctypes.c_int32 * cap)()
            n = int(self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, add_special, parse_special))
        return [buf[i] for i in range(max(0, n))]

    def token_to_bytes(self, token_id: int) -> bytes:
        buf = ctypes.create_string_buffer(128)
        n = int(self.llama.llama_token_to_piece(self.vocab, int(token_id), buf, 128, 0, True))
        if n <= 0:
            return b""
        return bytes(buf.raw[:n])

    def token_to_piece(self, token_id: int) -> str:
        return self.token_to_bytes(token_id).decode("utf-8", "replace")

    def is_eog(self, token_id: int) -> bool:
        return bool(self.llama.llama_vocab_is_eog(self.vocab, int(token_id)))

    def memory_clear(self) -> None:
        self.llama.llama_memory_clear(self.mem, True)

    def seq_rm(self, seq_id: int, p0: int, p1: int) -> bool:
        return bool(self.llama.llama_memory_seq_rm(self.mem, int(seq_id), int(p0), int(p1)))

    def state_seq_save(self, seq_id: int) -> bytes:
        if not hasattr(self.llama, "llama_state_seq_get_size"):
            raise NotImplementedError("llama_state_seq_get_size not available in loaded llama library")
        sz = int(self.llama.llama_state_seq_get_size(self.ctx, int(seq_id)))
        if sz <= 0:
            return b""
        buf = ctypes.create_string_buffer(sz)
        written = int(self.llama.llama_state_seq_get_data(self.ctx, buf, sz, int(seq_id)))
        return buf.raw[:written]

    def state_seq_load(self, seq_id: int, data: bytes) -> bool:
        if not hasattr(self.llama, "llama_state_seq_set_data"):
            raise NotImplementedError("llama_state_seq_set_data not available in loaded llama library")
        if not data:
            return False
        return int(self.llama.llama_state_seq_set_data(self.ctx, data, len(data), int(seq_id))) > 0

    def decode_tokens(
        self,
        tokens: List[int],
        start_pos: int,
        seq_id: int,
        need_last_logit: bool = False,
    ) -> int:
        n = len(tokens)
        if n == 0:
            return start_pos
        tok_arr = (ctypes.c_int32 * n)(*tokens)
        pos_arr = (ctypes.c_int32 * n)(*(start_pos + i for i in range(n)))
        n_seq_arr = (ctypes.c_int32 * n)(*([1] * n))
        seq_val = ctypes.c_int32(seq_id)
        seq_ptr = ctypes.pointer(seq_val)
        seq_arr = (ctypes.POINTER(ctypes.c_int32) * n)(*([seq_ptr] * n))
        logits_arr = (ctypes.c_int8 * n)(*([0] * n))
        if need_last_logit:
            logits_arr[n - 1] = 1
        batch = _LlamaBatch(n, tok_arr, None, pos_arr, n_seq_arr, seq_arr, logits_arr)
        rc = int(self.llama.llama_decode(self.ctx, batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode(tokens, seq={seq_id}) failed: rc={rc}")
        return start_pos + n

    def _decode_embd(
        self,
        embd_ptr,
        n_rows: int,
        start_pos: int,
        seq_id: int,
        need_last_logit: bool = False,
    ) -> int:
        if n_rows == 0:
            return start_pos
        pos_arr = (ctypes.c_int32 * n_rows)(*(start_pos + i for i in range(n_rows)))
        n_seq_arr = (ctypes.c_int32 * n_rows)(*([1] * n_rows))
        seq_val = ctypes.c_int32(seq_id)
        seq_ptr = ctypes.pointer(seq_val)
        seq_arr = (ctypes.POINTER(ctypes.c_int32) * n_rows)(*([seq_ptr] * n_rows))
        logits_arr = (ctypes.c_int8 * n_rows)(*([0] * n_rows))
        if need_last_logit:
            logits_arr[n_rows - 1] = 1
        batch = _LlamaBatch(n_rows, None, embd_ptr, pos_arr, n_seq_arr, seq_arr, logits_arr)
        rc = int(self.llama.llama_decode(self.ctx, batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode(embd, seq={seq_id}) failed: rc={rc}")
        return start_pos + n_rows

    def get_logits_subset(self, token_ids: List[int]) -> Dict[int, float]:
        logits = self.llama.llama_get_logits_ith(self.ctx, -1)
        return {tid: float(logits[tid]) for tid in token_ids}

    def _free_sampler(self) -> None:
        if self._sampler_ptr:
            self.llama.llama_sampler_free(self._sampler_ptr)
            self._sampler_ptr = None
            self._sampler_key = None

    def _get_sampler(self, temperature: float, top_k: int) -> int:
        temp_q = 0.0 if temperature <= 0.05 else round(float(temperature), 3)
        k_q = max(1, int(top_k))
        key = (temp_q, k_q)
        if self._sampler_ptr is not None and self._sampler_key == key:
            return self._sampler_ptr
        self._free_sampler()
        sparams = self.llama.llama_sampler_chain_default_params()
        sparams.no_perf = True
        chain = self.llama.llama_sampler_chain_init(sparams)
        if temp_q <= 0.0:
            self.llama.llama_sampler_chain_add(chain, self.llama.llama_sampler_init_greedy())
        else:
            self.llama.llama_sampler_chain_add(chain, self.llama.llama_sampler_init_top_k(k_q))
            self.llama.llama_sampler_chain_add(chain, self.llama.llama_sampler_init_temp(ctypes.c_float(temp_q)))
            seed = random.randint(1, 0x7FFFFFFF)
            self.llama.llama_sampler_chain_add(chain, self.llama.llama_sampler_init_dist(ctypes.c_uint32(seed)))
        self._sampler_ptr = chain
        self._sampler_key = key
        return chain

    def sample_next(self, temperature: float = 0.35, top_k: int = 24) -> int:
        sampler = self._get_sampler(temperature=temperature, top_k=top_k)
        return int(self.llama.llama_sampler_sample(sampler, self.ctx, -1))

    def sample_next_penalized(
        self,
        temperature: float = 0.35,
        top_k: int = 24,
        penalize_tokens: Optional[Dict[int, float]] = None,
    ) -> int:
        if not penalize_tokens:
            return self.sample_next(temperature=temperature, top_k=top_k)
        logits = self.llama.llama_get_logits_ith(self.ctx, -1)
        n_vocab = int(self._caps.n_vocab)
        saved: List[Tuple[int, float]] = []
        try:
            for tid, pen in penalize_tokens.items():
                if 0 <= tid < n_vocab and pen:
                    orig = float(logits[tid])
                    saved.append((tid, orig))
                    logits[tid] = orig - float(pen)
            return self.sample_next(temperature=temperature, top_k=top_k)
        finally:
            for tid, orig in saved:
                logits[tid] = orig

    def audio_begin(
        self,
        seq_id: int,
        start_pos: int,
        step_ms: int,
        audio_open_prefix: str = "",
    ) -> int:
        self.audio_end(seq_id)
        st = _DirectAudioSeqState(
            active=True,
            start_pos=start_pos,
            step_ms=max(160, int(step_ms)),
            open_prefix=audio_open_prefix or "",
        )
        self._audio_states[seq_id] = st

        if self.support_stream:
            cur_pos = start_pos
            if st.open_prefix:
                toks = self.tokenize(st.open_prefix, add_special=False, parse_special=True)
                cur_pos = self.decode_tokens(toks, cur_pos, seq_id=seq_id, need_last_logit=False)
            sparams = self.mtmd.mtmd_audio_stream_params_default()
            sparams.step_ms = st.step_ms
            st.stream_ptr = self.mtmd.mtmd_audio_stream_init(self.mctx, sparams)
            if not st.stream_ptr:
                st.active = False
                raise RuntimeError(f"mtmd_audio_stream_init(seq={seq_id}) failed")
            return cur_pos

        # Re-encode mode: prefix + audio marker will be evaluated together on sync
        return start_pos

    def audio_push_and_sync(
        self,
        seq_id: int,
        pcm_f32_bytes: bytes,
        current_pos: int,
    ) -> Tuple[int, int]:
        st = self._audio_states.get(seq_id)
        if st is None or not st.active:
            raise RuntimeError(f"audio_push_and_sync called without active audio turn (seq={seq_id})")

        if self.support_stream:
            n_samples = len(pcm_f32_bytes) // 4
            if n_samples > 0:
                arr = (ctypes.c_float * n_samples).from_buffer_copy(pcm_f32_bytes)
                self.mtmd.mtmd_audio_stream_push(st.stream_ptr, arr, n_samples)
            n_rows = int(self.mtmd.mtmd_audio_stream_step(st.stream_ptr, LLAMA_TOKEN_NULL))
            if n_rows <= 0:
                return current_pos, n_rows
            embd_ptr = self.mtmd.mtmd_audio_stream_get_output_embd(st.stream_ptr)
            new_pos = self._decode_embd(embd_ptr, n_rows, current_pos, seq_id=seq_id, need_last_logit=False)
            return new_pos, n_rows

        # Mode 2: Non-causal re-encode fallback
        if pcm_f32_bytes:
            st.pcm_accum.extend(pcm_f32_bytes)
        min_delta_bytes = int((self.sample_rate * st.step_ms) // 1000) * 4
        if len(st.pcm_accum) - st.last_encoded_bytes < min_delta_bytes:
            return current_pos, 0

        if not self.seq_rm(seq_id, st.start_pos, -1):
            raise RuntimeError(f"Partial KV rollback failed for re-encode audio mode (seq={seq_id})")

        n_total = len(st.pcm_accum) // 4
        pcm_arr = (ctypes.c_float * n_total).from_buffer_copy(st.pcm_accum[: n_total * 4])
        bmp = self.mtmd.mtmd_bitmap_init_from_audio(n_total, pcm_arr)
        if not bmp:
            raise RuntimeError("mtmd_bitmap_init_from_audio failed")

        chunks = self.mtmd.mtmd_input_chunks_init()
        try:
            prompt_str = f"{st.open_prefix}{self._caps.default_media_marker}".encode("utf-8")
            inp = _MtmdInputText(prompt_str, False, True)
            bmp_arr = (ctypes.c_void_p * 1)(bmp)
            rc = int(self.mtmd.mtmd_tokenize(self.mctx, chunks, ctypes.byref(inp), bmp_arr, 1))
            if rc != 0:
                raise RuntimeError(f"mtmd_tokenize(audio) failed: rc={rc}")

            pos = st.start_pos
            n_chunks = int(self.mtmd.mtmd_input_chunks_size(chunks))
            for i in range(n_chunks):
                ch = self.mtmd.mtmd_input_chunks_get(chunks, i)
                ch_type = int(self.mtmd.mtmd_input_chunk_get_type(ch))
                if ch_type == 0:  # MTMD_INPUT_CHUNK_TYPE_TEXT
                    n_tok = ctypes.c_size_t(0)
                    tok_ptr = self.mtmd.mtmd_input_chunk_get_tokens_text(ch, ctypes.byref(n_tok))
                    toks = [int(tok_ptr[j]) for j in range(n_tok.value)]
                    pos = self.decode_tokens(toks, pos, seq_id=seq_id, need_last_logit=False)
                else:  # IMAGE or AUDIO chunk
                    enc_rc = int(self.mtmd.mtmd_encode_chunk(self.mctx, ch))
                    if enc_rc != 0:
                        raise RuntimeError(f"mtmd_encode_chunk failed: rc={enc_rc}")
                    n_embd_rows = int(self.mtmd.mtmd_input_chunk_get_n_tokens(ch))
                    embd_ptr = self.mtmd.mtmd_get_output_embd(self.mctx)
                    pos = self._decode_embd(embd_ptr, n_embd_rows, pos, seq_id=seq_id, need_last_logit=False)
        finally:
            self.mtmd.mtmd_input_chunks_free(chunks)
            self.mtmd.mtmd_bitmap_free(bmp)

        st.last_encoded_bytes = n_total * 4
        return pos, max(1, pos - st.start_pos)

    def audio_end(self, seq_id: int) -> None:
        st = self._audio_states.get(seq_id)
        if st is None:
            return
        if st.stream_ptr:
            self.mtmd.mtmd_audio_stream_free(st.stream_ptr)
            st.stream_ptr = None
        st.pcm_accum.clear()
        st.last_encoded_bytes = 0
        st.active = False

    def warmup_audio(self, step_ms: int = 400) -> None:
        if not self.support_stream:
            return
        sparams = self.mtmd.mtmd_audio_stream_params_default()
        sparams.step_ms = int(step_ms)
        st = self.mtmd.mtmd_audio_stream_init(self.mctx, sparams)
        if st:
            zeros = (ctypes.c_float * int(self.sample_rate * 0.8))()
            self.mtmd.mtmd_audio_stream_push(st, zeros, len(zeros))
            self.mtmd.mtmd_audio_stream_step(st, LLAMA_TOKEN_NULL)
            self.mtmd.mtmd_audio_stream_free(st)

    def close(self) -> None:
        for seq_id in list(self._audio_states.keys()):
            self.audio_end(seq_id)
        self._free_sampler()
        if getattr(self, "mctx", None):
            self.mtmd.mtmd_free(self.mctx)
            self.mctx = None
        if getattr(self, "ctx", None):
            self.llama.llama_free(self.ctx)
            self.ctx = None
        if getattr(self, "model", None):
            self.llama.llama_model_free(self.model)
            self.model = None


class Qwen35TextKV:
    """Rebuild recurrent state on suffix removal, independently per sequence."""

    # Native text_sync decodes internally, bypassing the token history below.
    _ensure_py_text_states = BaseKVDriver._ensure_py_text_states
    text_begin = BaseKVDriver.text_begin
    text_sync = BaseKVDriver.text_sync
    text_end = BaseKVDriver.text_end

    def __init__(self, driver: BaseKVDriver):
        self._driver = driver
        self._history: Dict[int, List[int]] = {}

    def __getattr__(self, name):
        return getattr(self._driver, name)

    def capabilities(self):
        from dataclasses import replace
        caps = self._driver.capabilities()
        return replace(caps, supports_partial_rollback=True, driver_name=caps.driver_name + "+replay")

    def memory_clear(self):
        self._driver.memory_clear()
        self._history.clear()
        self._ensure_py_text_states().clear()

    def decode_tokens(self, tokens, start_pos, seq_id, need_last_logit=False):
        history = self._history.setdefault(seq_id, [])
        if start_pos != len(history):
            raise RuntimeError(f"Sequence {seq_id}: expected position {len(history)}, got {start_pos}")
        pos = self._driver.decode_tokens(tokens, start_pos, seq_id, need_last_logit)
        history.extend(tokens)
        return pos

    def seq_rm(self, seq_id, p0, p1):
        history = self._history.setdefault(seq_id, [])
        if p1 != -1 or not 0 <= p0 <= len(history):
            raise ValueError(f"Invalid suffix removal: {seq_id=} {p0=} {p1=}")
        if p0 == len(history):
            return True
        if not self._driver.seq_rm(seq_id, 0, -1):
            raise RuntimeError(f"Cannot reset sequence {seq_id}")
        del history[p0:]
        if history:
            self._driver.decode_tokens(history, 0, seq_id, False)
        return True


def create_kv_driver(
    model_path: str,
    mmproj_path: str,
    llama_dir: str,
    extra_dll_dirs: Optional[List[str]] = None,
    shim_path: str = "",
    prefer_c_shim: bool = True,
    n_ctx: int = 6144,
    n_seq_max: int = 2,
    n_gpu_layers: int = 99,
    swa_full: bool = True,
    verbose: bool = False,
) -> BaseKVDriver:
    """Create the best available KV driver (C/C++ shim if built, else direct ctypes)."""
    if prefer_c_shim:
        found_shim = find_c_shim_library(llama_dir=llama_dir, shim_path=shim_path)
        if found_shim:
            driver = CShimKVDriver(
                shim_path=found_shim,
                model_path=model_path,
                mmproj_path=mmproj_path,
                llama_dir=llama_dir,
                extra_dll_dirs=extra_dll_dirs,
                n_ctx=n_ctx,
                n_seq_max=n_seq_max,
                n_gpu_layers=n_gpu_layers,
                swa_full=swa_full,
                verbose=verbose,
            )

            caps = driver.capabilities()
            if caps.architecture == "qwen35" and not mmproj_path:
                return Qwen35TextKV(driver)
            return driver

    return DirectCtypesKVDriver(
        model_path=model_path,
        mmproj_path=mmproj_path,
        llama_dir=llama_dir,
        extra_dll_dirs=extra_dll_dirs,
        n_ctx=n_ctx,
        n_seq_max=n_seq_max,
        n_gpu_layers=n_gpu_layers,
        swa_full=swa_full,
        verbose=verbose,
    )
