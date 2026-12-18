"""
PoC: Streaming Audio-Chunk KV-Append + 1-Token Logit Probe + KV Rollback
directly on Windows native ROCm llama.dll + mtmd.dll (Gemma 4 E4B).

No HTTP llama-server, no silence-duration timer:
  Every step_ms (default 400ms), audio embeddings are incrementally appended
  to the LLM KV cache. A lightweight probe suffix is temporarily decoded to
  read P(W=WAIT/SILENT), P(B=BACKCHANNEL), P(S=SPEAK), P(I=IGNORE) directly
  from the 1st-token logits, then rolled back via llama_memory_seq_rm so the
  audio stream stays contiguous in KV.
"""

import argparse
import array
import ctypes
import math
import os
import sys
import time
import wave

ROCM_BIN = r"C:\Program Files\AMD\ROCm\7.2\bin"
_LOCAL = os.path.join(os.environ.get("LOCALAPPDATA", ""), "DuplexKit")
LLAMA_DIR = os.path.join(_LOCAL, "llama-rocm")
DEFAULT_MODEL = os.path.join(_LOCAL, "models", "gemma-4-E4B-it-Q8_0.gguf")
DEFAULT_MMPROJ = os.path.join(_LOCAL, "models", "mmproj-gemma-4-E4B-it-BF16.gguf")

LLAMA_TOKEN_NULL = -1


# ---------------------------------------------------------------------------
# Exact C struct definitions matching llama.h / mtmd.h (commit 08c00f2be)
# ---------------------------------------------------------------------------
class LlamaModelParams(ctypes.Structure):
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


class LlamaContextParams(ctypes.Structure):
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


class LlamaBatch(ctypes.Structure):
    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class MtmdContextParams(ctypes.Structure):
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


class MtmdInputText(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("text_len", ctypes.c_size_t),
        ("add_special", ctypes.c_bool),
        ("parse_special", ctypes.c_bool),
    ]


class MtmdAudioStreamParams(ctypes.Structure):
    _fields_ = [
        ("step_ms", ctypes.c_int32),
        ("prompt", ctypes.POINTER(ctypes.c_int32)),
        ("n_prompt", ctypes.c_size_t),
    ]


LOG_CALLBACK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p)


@LOG_CALLBACK
def _noop_log(_level, _text, _user_data):
    return


# ---------------------------------------------------------------------------
# DLL loader & bindings
# ---------------------------------------------------------------------------
class NativeLlamaMtmd:
    def __init__(self, model_path: str, mmproj_path: str, n_ctx: int = 4096, verbose: bool = False):
        if os.path.isdir(ROCM_BIN):
            os.add_dll_directory(ROCM_BIN)
        os.add_dll_directory(LLAMA_DIR)
        os.environ["PATH"] = f"{ROCM_BIN};{LLAMA_DIR};" + os.environ.get("PATH", "")

        self.ggml_base = ctypes.CDLL(os.path.join(LLAMA_DIR, "ggml-base.dll"))
        self.ggml = ctypes.CDLL(os.path.join(LLAMA_DIR, "ggml.dll"))
        self.llama = ctypes.CDLL(os.path.join(LLAMA_DIR, "llama.dll"))
        self.mtmd = ctypes.CDLL(os.path.join(LLAMA_DIR, "mtmd.dll"))
        self._bind()

        if not verbose:
            self.llama.llama_log_set(_noop_log, None)
            self.mtmd.mtmd_log_set(_noop_log, None)

        self.ggml.ggml_backend_load_all_from_path(LLAMA_DIR.encode("utf-8"))
        self.llama.llama_backend_init()

        mparams = self.llama.llama_model_default_params()
        mparams.n_gpu_layers = 99
        t0 = time.perf_counter()
        self.model = self.llama.llama_model_load_from_file(model_path.encode("utf-8"), mparams)
        if not self.model:
            raise RuntimeError(f"Failed to load model: {model_path}")
        self.vocab = self.llama.llama_model_get_vocab(self.model)
        self.n_embd = self.llama.llama_model_n_embd_inp(self.model)
        self.n_vocab = self.llama.llama_vocab_n_tokens(self.vocab)

        cparams = self.llama.llama_context_default_params()
        cparams.n_ctx = n_ctx
        cparams.n_batch = 1024
        cparams.n_ubatch = 512
        cparams.n_seq_max = 2
        cparams.flash_attn_type = 1  # LLAMA_FLASH_ATTN_TYPE_ENABLED
        cparams.offload_kqv = True
        cparams.swa_full = True
        self.ctx = self.llama.llama_init_from_model(self.model, cparams)
        if not self.ctx:
            raise RuntimeError("Failed to create llama_context")
        self.mem = self.llama.llama_get_memory(self.ctx)

        mcparams = self.mtmd.mtmd_context_params_default()
        mcparams.use_gpu = True
        mcparams.warmup = True
        mcparams.print_timings = False
        self.mctx = self.mtmd.mtmd_init_from_file(mmproj_path.encode("utf-8"), self.model, mcparams)
        if not self.mctx:
            raise RuntimeError(f"Failed to load mmproj: {mmproj_path}")

        self.sample_rate = self.mtmd.mtmd_get_audio_sample_rate(self.mctx)
        self.support_stream = bool(self.mtmd.mtmd_support_audio_stream(self.mctx))
        self.marker = self.mtmd.mtmd_default_marker().decode("utf-8")
        print(
            f"[INIT] loaded in {(time.perf_counter()-t0)*1000:.0f} ms | "
            f"n_embd={self.n_embd} n_vocab={self.n_vocab} sr={self.sample_rate} "
            f"audio_stream={self.support_stream}"
        )

    def _bind(self):
        L, M, G = self.llama, self.mtmd, self.ggml
        G.ggml_backend_load_all_from_path.argtypes = [ctypes.c_char_p]
        L.llama_log_set.argtypes = [LOG_CALLBACK, ctypes.c_void_p]
        M.mtmd_log_set.argtypes = [LOG_CALLBACK, ctypes.c_void_p]
        L.llama_backend_init.argtypes = []
        L.llama_model_default_params.restype = LlamaModelParams
        L.llama_model_load_from_file.argtypes = [ctypes.c_char_p, LlamaModelParams]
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
        L.llama_context_default_params.restype = LlamaContextParams
        L.llama_init_from_model.argtypes = [ctypes.c_void_p, LlamaContextParams]
        L.llama_init_from_model.restype = ctypes.c_void_p
        L.llama_free.argtypes = [ctypes.c_void_p]
        L.llama_get_memory.argtypes = [ctypes.c_void_p]
        L.llama_get_memory.restype = ctypes.c_void_p
        L.llama_memory_clear.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        L.llama_memory_seq_rm.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        L.llama_memory_seq_rm.restype = ctypes.c_bool
        L.llama_decode.argtypes = [ctypes.c_void_p, LlamaBatch]
        L.llama_decode.restype = ctypes.c_int32
        L.llama_get_logits_ith.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.llama_get_logits_ith.restype = ctypes.POINTER(ctypes.c_float)
        L.llama_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_bool, ctypes.c_bool
        ]
        L.llama_tokenize.restype = ctypes.c_int32
        L.llama_token_to_piece.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_bool
        ]
        L.llama_token_to_piece.restype = ctypes.c_int32

        M.mtmd_context_params_default.restype = MtmdContextParams
        M.mtmd_init_from_file.argtypes = [ctypes.c_char_p, ctypes.c_void_p, MtmdContextParams]
        M.mtmd_init_from_file.restype = ctypes.c_void_p
        M.mtmd_free.argtypes = [ctypes.c_void_p]
        M.mtmd_support_audio_stream.argtypes = [ctypes.c_void_p]
        M.mtmd_support_audio_stream.restype = ctypes.c_bool
        M.mtmd_get_audio_sample_rate.argtypes = [ctypes.c_void_p]
        M.mtmd_get_audio_sample_rate.restype = ctypes.c_int
        M.mtmd_default_marker.restype = ctypes.c_char_p
        M.mtmd_bitmap_init_from_audio.argtypes = [ctypes.c_size_t, ctypes.POINTER(ctypes.c_float)]
        M.mtmd_bitmap_init_from_audio.restype = ctypes.c_void_p
        M.mtmd_bitmap_free.argtypes = [ctypes.c_void_p]
        M.mtmd_input_chunks_init.restype = ctypes.c_void_p
        M.mtmd_input_chunks_size.argtypes = [ctypes.c_void_p]
        M.mtmd_input_chunks_size.restype = ctypes.c_size_t
        M.mtmd_input_chunks_get.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        M.mtmd_input_chunks_get.restype = ctypes.c_void_p
        M.mtmd_input_chunks_free.argtypes = [ctypes.c_void_p]
        M.mtmd_input_chunk_get_type.argtypes = [ctypes.c_void_p]
        M.mtmd_input_chunk_get_type.restype = ctypes.c_int
        M.mtmd_input_chunk_get_n_tokens.argtypes = [ctypes.c_void_p]
        M.mtmd_input_chunk_get_n_tokens.restype = ctypes.c_size_t
        M.mtmd_tokenize.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(MtmdInputText),
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t
        ]
        M.mtmd_tokenize.restype = ctypes.c_int32
        M.mtmd_encode_chunk.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        M.mtmd_encode_chunk.restype = ctypes.c_int32
        M.mtmd_get_output_embd.argtypes = [ctypes.c_void_p]
        M.mtmd_get_output_embd.restype = ctypes.POINTER(ctypes.c_float)

        M.mtmd_audio_stream_params_default.restype = MtmdAudioStreamParams
        M.mtmd_audio_stream_init.argtypes = [ctypes.c_void_p, MtmdAudioStreamParams]
        M.mtmd_audio_stream_init.restype = ctypes.c_void_p
        M.mtmd_audio_stream_free.argtypes = [ctypes.c_void_p]
        M.mtmd_audio_stream_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        M.mtmd_audio_stream_push.restype = ctypes.c_int32
        M.mtmd_audio_stream_flush.argtypes = [ctypes.c_void_p, ctypes.c_bool]
        M.mtmd_audio_stream_flush.restype = ctypes.c_int32
        M.mtmd_audio_stream_step.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        M.mtmd_audio_stream_step.restype = ctypes.c_int32
        M.mtmd_audio_stream_get_output_embd.argtypes = [ctypes.c_void_p]
        M.mtmd_audio_stream_get_output_embd.restype = ctypes.POINTER(ctypes.c_float)

    def tokenize(self, text: str, add_special: bool = False, parse_special: bool = True) -> list[int]:
        b = text.encode("utf-8")
        cap = max(32, len(b) + 16)
        buf = (ctypes.c_int32 * cap)()
        n = self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, add_special, parse_special)
        if n < 0:
            cap = -n + 4
            buf = (ctypes.c_int32 * cap)()
            n = self.llama.llama_tokenize(self.vocab, b, len(b), buf, cap, add_special, parse_special)
        return [buf[i] for i in range(n)]

    def token_to_piece(self, tid: int) -> str:
        buf = ctypes.create_string_buffer(128)
        n = self.llama.llama_token_to_piece(self.vocab, tid, buf, 128, 0, True)
        if n < 0:
            return f"<{tid}>"
        return buf.raw[:n].decode("utf-8", "replace")

    def decode_tokens(self, tokens: list[int], start_pos: int, seq_id: int = 0, need_last_logit: bool = False) -> int:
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
        batch = LlamaBatch(n, tok_arr, None, pos_arr, n_seq_arr, seq_arr, logits_arr)
        rc = self.llama.llama_decode(self.ctx, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode(tokens) failed: rc={rc}")
        return start_pos + n

    def decode_embd(self, embd_ptr, n_rows: int, start_pos: int, seq_id: int = 0, need_last_logit: bool = False) -> int:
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
        batch = LlamaBatch(n_rows, None, embd_ptr, pos_arr, n_seq_arr, seq_arr, logits_arr)
        rc = self.llama.llama_decode(self.ctx, batch)
        if rc != 0:
            raise RuntimeError(f"llama_decode(embd) failed: rc={rc}")
        return start_pos + n_rows

    def encode_audio_window(self, pcm_f32: list[float]):
        n = len(pcm_f32)
        arr = (ctypes.c_float * n)(*pcm_f32)
        bmp = self.mtmd.mtmd_bitmap_init_from_audio(n, arr)
        chunks = self.mtmd.mtmd_input_chunks_init()
        prompt_b = self.marker.encode("utf-8")
        inp = MtmdInputText(prompt_b, len(prompt_b), False, True)
        bmps = (ctypes.c_void_p * 1)(bmp)
        rc = self.mtmd.mtmd_tokenize(self.mctx, chunks, ctypes.byref(inp), bmps, 1)
        if rc != 0:
            self.mtmd.mtmd_input_chunks_free(chunks)
            self.mtmd.mtmd_bitmap_free(bmp)
            raise RuntimeError(f"mtmd_tokenize failed: {rc}")
        n_chunks = self.mtmd.mtmd_input_chunks_size(chunks)
        embd_copy = None
        n_tok = 0
        for i in range(n_chunks):
            ch = self.mtmd.mtmd_input_chunks_get(chunks, i)
            if self.mtmd.mtmd_input_chunk_get_type(ch) == 2:
                n_tok = self.mtmd.mtmd_input_chunk_get_n_tokens(ch)
                erc = self.mtmd.mtmd_encode_chunk(self.mctx, ch)
                if erc != 0:
                    raise RuntimeError(f"mtmd_encode_chunk failed: {erc}")
                ptr = self.mtmd.mtmd_get_output_embd(self.mctx)
                total = n_tok * self.n_embd
                embd_copy = (ctypes.c_float * total)()
                ctypes.memmove(embd_copy, ptr, total * ctypes.sizeof(ctypes.c_float))
                break
        self.mtmd.mtmd_input_chunks_free(chunks)
        self.mtmd.mtmd_bitmap_free(bmp)
        return embd_copy, n_tok

    def greedy_generate(self, start_pos: int, first_token: int, max_tokens: int = 64, seq_id: int = 0) -> str:
        out_tokens = [first_token]
        pos = self.decode_tokens([first_token], start_pos, seq_id=seq_id, need_last_logit=True)
        for _ in range(max_tokens - 1):
            logits = self.llama.llama_get_logits_ith(self.ctx, -1)
            # Fast argmax in Python over vocab? Actually scanning 262k in pure Python takes ~15ms/tok;
            # fine for offline PoC verification (only run once at end of clip).
            best_id = 0
            best_v = logits[0]
            # Use ctypes slice to list for much faster max()
            vals = logits[: self.n_vocab]
            best_v = max(vals)
            best_id = vals.index(best_v)
            if self.llama.llama_vocab_is_eog(self.vocab, best_id):
                break
            out_tokens.append(best_id)
            pos = self.decode_tokens([best_id], pos, seq_id=seq_id, need_last_logit=True)
        return "".join(self.token_to_piece(t) for t in out_tokens)

    def close(self):
        if self.mctx:
            self.mtmd.mtmd_free(self.mctx)
        if self.ctx:
            self.llama.llama_free(self.ctx)
        if self.model:
            self.llama.llama_model_free(self.model)


# ---------------------------------------------------------------------------
# Audio helpers (pure stdlib)
# ---------------------------------------------------------------------------
def load_wav_16k_f32(path: str, target_sr: int = 16000) -> list[float]:
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        n_frames = w.getnframes()
        raw = w.readframes(n_frames)
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got sampwidth={sw}")
    samples = array.array("h")
    samples.frombytes(raw)
    if ch > 1:
        mono = [samples[i] / 32768.0 for i in range(0, len(samples), ch)]
    else:
        mono = [s / 32768.0 for s in samples]
    if sr == target_sr:
        return mono
    # Linear resample to target_sr
    ratio = sr / target_sr
    out_len = int(len(mono) / ratio)
    out = [0.0] * out_len
    last_idx = len(mono) - 1
    for i in range(out_len):
        src = i * ratio
        i0 = int(src)
        frac = src - i0
        i1 = i0 + 1 if i0 < last_idx else last_idx
        out[i] = mono[i0] * (1.0 - frac) + mono[i1] * frac
    return out


def rms_db(chunk: list[float]) -> float:
    if not chunk:
        return -99.0
    s = sum(x * x for x in chunk) / len(chunk)
    return 10.0 * math.log10(max(s, 1e-12))


# ---------------------------------------------------------------------------
# Streaming KV Probe experiment
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """あなたはリアルタイム全二重音声対話AIです。ユーザーの音声が少しずつ届きます。
今の時点で自分がどう振る舞うべきかを、先頭の1文字タグだけで即座に判定してください。

タグの定義:
- [W] まだユーザーが話している途中、または接続表現・言い淀み（「〜んだけど」「〜て」「えーっと」等）の途中で続きを待つべき。
- [B] ユーザーの話は続いているが、今ちょうど自然な相槌（「うん」「なるほど」「へえ」等）を短く挟むと心地よい切れ目。
- [S] ユーザーの発話・質問が文脈的にも語尾的にも完結した。すぐに応答本文を話し始めるべき。
- [I] 無音やノイズのみで発話がない。

[S] を選んだ場合のみ、直後に簡潔で自然な日本語の応答を続けてください。"""


def run_clip_experiment(
    eng: NativeLlamaMtmd,
    wav_path: str,
    step_ms: int = 400,
    overlap_ms: int = 400,
    tail_silence_ms: int = 800,
    mode: str = "overlap",
    compare_oneshot: bool = True,
):
    pcm = load_wav_16k_f32(wav_path, eng.sample_rate)
    speech_dur = len(pcm) / eng.sample_rate
    # Append tail silence so we can observe what happens right after speech ends
    tail_n = int(eng.sample_rate * tail_silence_ms / 1000)
    pcm_full = pcm + [0.0] * tail_n

    # Resolve single-token IDs for W, B, S, I
    tag_ids = {}
    for ch in ("W", "B", "S", "I"):
        toks = eng.tokenize(ch, add_special=False, parse_special=False)
        assert len(toks) == 1, f"Tag {ch} tokenized into {toks}"
        tag_ids[ch] = toks[0]

    # Build prefix and probe suffix tokens
    prefix_text = f"<|turn>system\n{SYSTEM_PROMPT}<turn|>\n<|turn>user\n<|audio>"
    probe_suffix_text = "<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>["
    prefix_tokens = eng.tokenize(prefix_text, add_special=True, parse_special=True)
    probe_tokens = eng.tokenize(probe_suffix_text, add_special=False, parse_special=True)

    # Clear KV and prefill prefix
    eng.llama.llama_memory_clear(eng.mem, True)
    pos = eng.decode_tokens(prefix_tokens, 0, seq_id=0, need_last_logit=False)
    audio_start_pos = pos

    step_samples = int(eng.sample_rate * step_ms / 1000)
    overlap_samples = int(eng.sample_rate * overlap_ms / 1000)
    tokens_per_step = step_ms // 40  # Gemma 4 audio encoder = 25 Hz (40ms/token)

    print(f"\n{'='*96}")
    print(f"CLIP: {os.path.basename(wav_path)} (speech={speech_dur:.2f}s, +tail={tail_silence_ms}ms, mode={mode}, step={step_ms}ms)")
    print(f"{'='*96}")
    print(f"{'t(s)':>5} | {'dB':>5} | {'tok+':>4} | {'P(W)':>6} {'P(B)':>6} {'P(S)':>6} {'P(I)':>6} | {'arg':>3} | {'enc':>5} {'kv':>5} {'prb':>5} {'tot':>5}ms")
    print("-" * 96)

    stream_ptr = None
    if mode == "stream":
        sparams = eng.mtmd.mtmd_audio_stream_params_default()
        sparams.step_ms = step_ms
        stream_ptr = eng.mtmd.mtmd_audio_stream_init(eng.mctx, sparams)
        if not stream_ptr:
            raise RuntimeError("mtmd_audio_stream_init returned NULL")

    latencies = []
    n_steps = len(pcm_full) // step_samples
    for s_idx in range(n_steps):
        end_s = (s_idx + 1) * step_samples
        cur_start_s = s_idx * step_samples
        cur_chunk = pcm_full[cur_start_s:end_s]
        db = rms_db(cur_chunk)
        t_sec = end_s / eng.sample_rate

        t0 = time.perf_counter()
        if mode == "stream":
            arr = (ctypes.c_float * len(cur_chunk))(*cur_chunk)
            eng.mtmd.mtmd_audio_stream_push(stream_ptr, arr, len(cur_chunk))
            n_rows = eng.mtmd.mtmd_audio_stream_step(stream_ptr, LLAMA_TOKEN_NULL)
            if n_rows <= 0:
                continue
            embd_ptr = eng.mtmd.mtmd_audio_stream_get_output_embd(stream_ptr)
            n_new_tok = n_rows
        else:
            win_start = max(0, cur_start_s - overlap_samples)
            win = pcm_full[win_start:end_s]
            embd_buf, n_win_tok = eng.encode_audio_window(win)
            # Extract only the trailing new tokens corresponding to cur_chunk
            if win_start == 0:
                take = n_win_tok
                offset_tok = 0
            else:
                take = min(tokens_per_step, n_win_tok)
                offset_tok = n_win_tok - take
            n_new_tok = take
            embd_ptr = ctypes.cast(
                ctypes.byref(embd_buf, offset_tok * eng.n_embd * ctypes.sizeof(ctypes.c_float)),
                ctypes.POINTER(ctypes.c_float),
            )
        t1 = time.perf_counter()

        # Append new audio embeddings to KV
        pos = eng.decode_embd(embd_ptr, n_new_tok, pos, seq_id=0, need_last_logit=False)
        t2 = time.perf_counter()

        # Probe 1st-token logits
        pos_before_probe = pos
        pos_after_probe = eng.decode_tokens(probe_tokens, pos_before_probe, seq_id=0, need_last_logit=True)
        logits = eng.llama.llama_get_logits_ith(eng.ctx, -1)
        raw_scores = {k: logits[tid] for k, tid in tag_ids.items()}
        m_val = max(raw_scores.values())
        exps = {k: math.exp(v - m_val) for k, v in raw_scores.items()}
        z = sum(exps.values())
        probs = {k: exps[k] / z for k in raw_scores}
        best_tag = max(probs, key=probs.get)
        t3 = time.perf_counter()

        # Rollback probe suffix from KV!
        ok_rm = eng.llama.llama_memory_seq_rm(eng.mem, 0, pos_before_probe, -1)
        if not ok_rm:
            raise RuntimeError("llama_memory_seq_rm failed!")
        pos = pos_before_probe
        t4 = time.perf_counter()

        enc_ms = (t1 - t0) * 1000
        kv_ms = (t2 - t1) * 1000
        prb_ms = (t3 - t2) * 1000
        tot_ms = (t4 - t0) * 1000
        if s_idx > 0:
            latencies.append(tot_ms)

        marker_tail = " (tail)" if t_sec > speech_dur + 0.05 else ""
        print(
            f"{t_sec:5.2f} | {db:5.1f} | {n_new_tok:4d} | "
            f"{probs['W']:6.3f} {probs['B']:6.3f} {probs['S']:6.3f} {probs['I']:6.3f} | "
            f" [{best_tag}] | {enc_ms:5.1f} {kv_ms:5.1f} {prb_ms:5.1f} {tot_ms:5.1f}{marker_tail}"
        )

    if stream_ptr:
        eng.mtmd.mtmd_audio_stream_free(stream_ptr)

    # Generate response from the incrementally accumulated KV!
    pos_gen = eng.decode_tokens(probe_tokens, pos, seq_id=0, need_last_logit=True)
    stream_reply = eng.greedy_generate(pos_gen, tag_ids["S"], max_tokens=48, seq_id=0)
    avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
    print("-" * 96)
    print(f"[STREAMING KV] total_audio_tok={pos - audio_start_pos} | avg_step_ms={avg_lat:.1f} ms")
    print(f"[STREAMING REPLY] [{stream_reply}")

    if compare_oneshot:
        eng.llama.llama_memory_clear(eng.mem, True)
        p0 = eng.decode_tokens(prefix_tokens, 0, seq_id=0, need_last_logit=False)
        embd_full, n_tok_full = eng.encode_audio_window(pcm)
        p1 = eng.decode_embd(embd_full, n_tok_full, p0, seq_id=0, need_last_logit=False)
        p2 = eng.decode_tokens(probe_tokens, p1, seq_id=0, need_last_logit=True)
        oneshot_reply = eng.greedy_generate(p2, tag_ids["S"], max_tokens=48, seq_id=0)
        print(f"[ONE-SHOT  KV] total_audio_tok={n_tok_full}")
        print(f"[ONE-SHOT  REPLY] [{oneshot_reply}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mmproj", default=DEFAULT_MMPROJ)
    ap.add_argument("--step-ms", type=int, default=400)
    ap.add_argument("--overlap-ms", type=int, default=400)
    ap.add_argument("--tail-silence-ms", type=int, default=800)
    ap.add_argument("--mode", choices=["overlap", "stream"], default="overlap")
    ap.add_argument("--clips", nargs="+", default=[
        r"eval_outputs\demo_irodori_v5\user_clips\d2_concierge_q_v2.wav",
        r"eval_outputs\demo_irodori_v5\user_clips\d1_t3a_v2.wav",
        r"eval_outputs\demo_irodori_v5\user_clips\d1_t1_v2.wav",
    ])
    args = ap.parse_args()

    eng = NativeLlamaMtmd(args.model, args.mmproj)
    try:
        # Warmup 1 encode pass
        eng.encode_audio_window([0.0] * int(eng.sample_rate * 0.8))
        for clip in args.clips:
            run_clip_experiment(
                eng,
                clip,
                step_ms=args.step_ms,
                overlap_ms=args.overlap_ms,
                tail_silence_ms=args.tail_silence_ms,
                mode=args.mode,
            )
    finally:
        eng.close()


if __name__ == "__main__":
    main()
