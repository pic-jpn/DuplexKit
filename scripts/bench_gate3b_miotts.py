#!/usr/bin/env python3
"""
Gate 3b Benchmark (Part 2 — 対策C):
MioTTS-0.6B + MioCodec-25Hz-24kHz (Japanese-native zero-shot TTS)
  - Suites: miotts_kanji, miotts_partial_kana (+ 01_backchannel)
  - Attempts StaticCache + HIP Graph decode for MioTTS-0.6B with automatic
    fallback to eager use_cache=True incremental decoding if capture fails.
  - Measures streaming first-chunk TTFA (8 speech tokens @ 25Hz = 320ms),
    ms/speech_token, total wall time, RTF, and peak VRAM.
"""
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

MIOCODEC_SRC = "/home/ayame/tts_eval_sandbox/MioCodec/src"
MIOTTS_ROOT = "/home/ayame/tts_eval_sandbox/MioTTS-Inference"
PY_DEPS = "/home/ayame/tts_eval_sandbox/py_deps"
for p in (MIOCODEC_SRC, MIOTTS_ROOT, PY_DEPS):
    if p not in sys.path:
        sys.path.insert(0, p)

FALLBACK_SP = "/home/ayame/Irodori-TTS/.venv/lib/python3.10/site-packages"
if os.path.isdir(FALLBACK_SP) and FALLBACK_SP not in sys.path:
    sys.path.append(FALLBACK_SP)

from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
from miocodec import MioCodecModel
from miotts_server.text import normalize_text

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from gate3b_corpus import BACKCHANNEL_ITEM, HETERONYM_CORPUS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3b_kanji_reading_bench"
WAV_DIR = OUT_DIR / "wavs" / "miotts"


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
MANIFEST_PATH = Path("/home/ayame/maai_talk_workspace/voices/voices_manifest.json")

MIOTTS_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Aratako--MioTTS-0.6B/snapshots")
MIOCODEC_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Aratako--MioCodec-25Hz-24kHz/snapshots")

_SPEECH_TOK_RE = re.compile(r"^<\|s_(\d+)\|>$")


def _resolve_snapshot(root: Path, marker: str) -> str:
    for d in sorted(root.iterdir()):
        if (d / marker).exists():
            return str(d)
    raise FileNotFoundError(f"No snapshot containing {marker} under {root}")


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _sample_next_token(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 1.0) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits, dim=-1).item())
    logits = logits.float() / temperature
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return int(sorted_idx.gather(-1, picked).item())
    probs = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class MioTTSHIPRunner:
    """StaticCache + HIP Graph single-token decode for MioTTS-0.6B (with eager fallback)."""

    def __init__(self, model, max_seq_len: int = 512):
        self.model = model
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.max_seq_len = max_seq_len
        self.hip_graph_ok = False
        self.graph = None
        self.static_cache = None
        self.input_ids_buf = None
        self.cache_pos_buf = None
        self.logits_buf = None
        self._try_capture()

    def _try_capture(self) -> None:
        try:
            cache = StaticCache(config=self.model.config, max_cache_len=self.max_seq_len)
            self.input_ids_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self.cache_pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
            vocab_size = self.model.config.vocab_size
            self.logits_buf = torch.zeros((1, vocab_size), dtype=self.dtype, device=self.device)

            # Warmup prefill + eager decode steps to trigger lazy StaticCache layer init
            dummy_in = torch.ones((1, 8), dtype=torch.long, device=self.device)
            dummy_pos = torch.arange(8, dtype=torch.long, device=self.device)
            with torch.inference_mode():
                _ = self.model(
                    input_ids=dummy_in,
                    past_key_values=cache,
                    cache_position=dummy_pos,
                    use_cache=True,
                )
                for p in (8, 9, 10):
                    self.input_ids_buf.fill_(1)
                    self.cache_pos_buf.fill_(p)
                    out = self.model(
                        input_ids=self.input_ids_buf,
                        past_key_values=cache,
                        cache_position=self.cache_pos_buf,
                        use_cache=True,
                    )
                    self.logits_buf.copy_(out.logits[:, -1, :])

            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                with torch.inference_mode():
                    self.cache_pos_buf.fill_(11)
                    out = self.model(
                        input_ids=self.input_ids_buf,
                        past_key_values=cache,
                        cache_position=self.cache_pos_buf,
                        use_cache=True,
                    )
                    self.logits_buf.copy_(out.logits[:, -1, :])
                torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    with torch.inference_mode():
                        out = self.model(
                            input_ids=self.input_ids_buf,
                            past_key_values=cache,
                            cache_position=self.cache_pos_buf,
                            use_cache=True,
                        )
                        self.logits_buf.copy_(out.logits[:, -1, :])
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            self.static_cache = cache
            self.graph = g
            self.hip_graph_ok = True
            print("[Gate3b-MioTTS] StaticCache HIP Graph captured cleanly!", flush=True)
        except Exception as exc:
            self.hip_graph_ok = False
            self.graph = None
            self.static_cache = None
            print(f"[Gate3b-MioTTS] HIP Graph unavailable ({type(exc).__name__}: {exc}), using eager use_cache=True", flush=True)

    @torch.inference_mode()
    def generate_and_stream(
        self,
        input_ids: torch.Tensor,
        eos_id: int,
        tok_to_speech: Dict[int, int],
        codec: MioCodecModel,
        global_emb: torch.Tensor,
        chunk_tokens: int = 8,
        context_tokens: int = 16,
        max_new_tokens: int = 250,
    ) -> Tuple[List[int], np.ndarray, Optional[np.ndarray], dict]:
        t0 = time.perf_counter()
        seq_len = int(input_ids.shape[1])

        if self.hip_graph_ok:
            self.static_cache.reset()
            cache_pos = torch.arange(seq_len, dtype=torch.long, device=self.device)
            out = self.model(
                input_ids=input_ids,
                past_key_values=self.static_cache,
                cache_position=cache_pos,
                use_cache=True,
            )
            past_kv = self.static_cache
        else:
            out = self.model(input_ids=input_ids, use_cache=True)
            past_kv = out.past_key_values

        torch.cuda.synchronize()
        t_prefill = time.perf_counter()

        next_tid = _sample_next_token(out.logits[:, -1, :], temperature=0.8, top_p=1.0)
        speech_codes: List[int] = []
        ttfa_chunk8_ms: Optional[float] = None
        first_chunk_audio_ms: Optional[float] = None
        stream_pcm_parts: List[np.ndarray] = []
        prev_stream_len = 0
        sr = int(codec.config.sample_rate)

        pos = seq_len
        for _step in range(max_new_tokens):
            if next_tid == eos_id:
                break
            sc = tok_to_speech.get(next_tid)
            if sc is not None:
                speech_codes.append(sc)

            # Streaming decode check on first 8 tokens, and subsequent chunks of 8 tokens
            if len(speech_codes) > 0 and (len(speech_codes) % chunk_tokens == 0):
                ctx_start = max(0, len(speech_codes) - chunk_tokens - context_tokens)
                win = torch.tensor(speech_codes[ctx_start:], dtype=torch.long, device=self.device)
                wav_win = codec.decode(global_embedding=global_emb, content_token_indices=win)
                wav_np = wav_win.detach().float().cpu().numpy()
                n_ctx = len(speech_codes) - ctx_start - chunk_tokens
                if n_ctx > 0:
                    # 25Hz -> 960 samples/token at 24kHz
                    samples_per_tok = len(wav_np) / max(len(win), 1)
                    part = wav_np[int(round(n_ctx * samples_per_tok)):]
                else:
                    part = wav_np
                torch.cuda.synchronize()
                if ttfa_chunk8_ms is None:
                    ttfa_chunk8_ms = (time.perf_counter() - t0) * 1000.0
                    first_chunk_audio_ms = len(part) / sr * 1000.0
                stream_pcm_parts.append(part)
                prev_stream_len = len(speech_codes)

            if pos >= self.max_seq_len - 1:
                break

            if self.hip_graph_ok:
                self.input_ids_buf.fill_(next_tid)
                self.cache_pos_buf.fill_(pos)
                self.graph.replay()
                next_tid = _sample_next_token(self.logits_buf, temperature=0.8, top_p=1.0)
            else:
                step_in = torch.tensor([[next_tid]], dtype=torch.long, device=self.device)
                out = self.model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_tid = _sample_next_token(out.logits[:, -1, :], temperature=0.8, top_p=1.0)
            pos += 1

        # Finalize streaming tail
        if len(speech_codes) > prev_stream_len:
            ctx_start = max(0, prev_stream_len - context_tokens)
            win = torch.tensor(speech_codes[ctx_start:], dtype=torch.long, device=self.device)
            wav_win = codec.decode(global_embedding=global_emb, content_token_indices=win)
            wav_np = wav_win.detach().float().cpu().numpy()
            n_ctx = prev_stream_len - ctx_start
            if n_ctx > 0:
                samples_per_tok = len(wav_np) / max(len(win), 1)
                part = wav_np[int(round(n_ctx * samples_per_tok)):]
            else:
                part = wav_np
            if ttfa_chunk8_ms is None:
                ttfa_chunk8_ms = (time.perf_counter() - t0) * 1000.0
                first_chunk_audio_ms = len(part) / sr * 1000.0
            stream_pcm_parts.append(part)

        torch.cuda.synchronize()
        t_after_stream = time.perf_counter()

        # Full utterance decode for clean quality reference
        if speech_codes:
            full_t = torch.tensor(speech_codes, dtype=torch.long, device=self.device)
            full_wav = codec.decode(global_embedding=global_emb, content_token_indices=full_t).detach().float().cpu().numpy()
        else:
            full_wav = np.zeros(1, dtype=np.float32)
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        stream_wav = np.concatenate(stream_pcm_parts) if stream_pcm_parts else np.zeros(1, dtype=np.float32)
        stream_wall_ms = (t_after_stream - t0) * 1000.0
        gen_only_ms = (t_after_stream - t_prefill) * 1000.0
        full_decode_ms = (t_end - t_after_stream) * 1000.0
        audio_sec = len(full_wav) / sr

        metrics = {
            "prefill_ms": round((t_prefill - t0) * 1000.0, 2),
            "ttfa_chunk8_ms": round(ttfa_chunk8_ms or stream_wall_ms, 2),
            "first_chunk_audio_ms": round(first_chunk_audio_ms or 0.0, 2),
            "total_wall_ms": round(stream_wall_ms, 2),
            "full_decode_only_ms": round(full_decode_ms, 2),
            "speech_tokens": len(speech_codes),
            "ms_per_speech_token": round(gen_only_ms / max(len(speech_codes), 1), 2),
            "audio_sec": round(audio_sec, 3),
            "rtf": round((stream_wall_ms / 1000.0) / max(audio_sec, 1e-6), 3),
        }
        return speech_codes, full_wav, stream_wav, metrics


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    WAV_DIR.mkdir(parents=True, exist_ok=True)

    miotts_dir = _resolve_snapshot(MIOTTS_SNAP_ROOT, "config.json")
    miocodec_dir = _resolve_snapshot(MIOCODEC_SNAP_ROOT, "model.safetensors")
    print(f"[Gate3b-MioTTS] Loading MioTTS-0.6B from {miotts_dir}", flush=True)
    print(f"[Gate3b-MioTTS] Loading MioCodec-25Hz-24kHz from {miocodec_dir}", flush=True)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(miotts_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        miotts_dir,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to("cuda").eval()
    model.config.use_cache = True

    codec = MioCodecModel.from_pretrained(
        config_path=os.path.join(miocodec_dir, "config.yaml"),
        weights_path=os.path.join(miocodec_dir, "model.safetensors"),
    ).eval().to("cuda")
    sr = int(codec.config.sample_rate)

    tok_to_speech: Dict[int, int] = {}
    for tok_str, tid in tokenizer.get_vocab().items():
        m = _SPEECH_TOK_RE.match(tok_str)
        if m:
            tok_to_speech[int(tid)] = int(m.group(1))
    print(f"[Gate3b-MioTTS] Mapped {len(tok_to_speech)} speech tokens; codec sr={sr}", flush=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    spk = manifest["spk_bright_assistant"]
    ref_wav, ref_sr = sf.read(spk["wav_path"], dtype="float32", always_2d=False)
    if ref_wav.ndim > 1:
        ref_wav = ref_wav.mean(axis=1)
    ref_24k = _resample_linear(ref_wav, ref_sr, sr)
    with torch.inference_mode():
        ref_feat = codec.encode(torch.from_numpy(ref_24k).to("cuda"), return_content=False, return_global=True)
        global_emb = ref_feat.global_embedding.detach()

    runner = MioTTSHIPRunner(model, max_seq_len=512)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    # Warmup utterance
    def build_input_ids(text: str) -> torch.Tensor:
        norm = normalize_text(text)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": norm}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")

    _ = runner.generate_and_stream(
        build_input_ids("テストです。"),
        eos_id=int(tokenizer.eos_token_id),
        tok_to_speech=tok_to_speech,
        codec=codec,
        global_emb=global_emb,
        max_new_tokens=120,
    )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    items = HETERONYM_CORPUS + [BACKCHANNEL_ITEM]
    runs: List[dict] = []

    for suite_name, field in (
        ("miotts_kanji", "kanji"),
        ("miotts_partial_kana", "partial_kana"),
    ):
        for item in items:
            if suite_name == "miotts_partial_kana" and item["id"] == "01_backchannel":
                continue
            in_ids = build_input_ids(item[field])
            codes, full_wav, stream_wav, metrics = runner.generate_and_stream(
                in_ids,
                eos_id=int(tokenizer.eos_token_id),
                tok_to_speech=tok_to_speech,
                codec=codec,
                global_emb=global_emb,
                chunk_tokens=8,
                context_tokens=16,
                max_new_tokens=250,
            )
            wav_path = WAV_DIR / f"{suite_name}_{item['id']}.wav"
            sf.write(str(wav_path), full_wav, sr)

            if suite_name == "miotts_kanji" and item["id"] == "h06a_kousui":
                sf.write(str(WAV_DIR / f"{suite_name}_{item['id']}_stream_chunk8.wav"), stream_wav, sr)

            row = {
                "suite": suite_name,
                "prompt_id": item["id"],
                "speaker": item["speaker"],
                "canonical_kanji": item["kanji"],
                "input_text": item[field],
                "input_variant": field,
                "ttfa_ms": metrics["ttfa_chunk8_ms"],
                "prefill_ms": metrics["prefill_ms"],
                "first_chunk_audio_ms": metrics["first_chunk_audio_ms"],
                "total_wall_ms": metrics["total_wall_ms"],
                "full_decode_only_ms": metrics["full_decode_only_ms"],
                "speech_tokens": metrics["speech_tokens"],
                "ms_per_speech_token": metrics["ms_per_speech_token"],
                "audio_sec": metrics["audio_sec"],
                "rtf": metrics["rtf"],
                "wav_path": _to_repo_rel(wav_path),
            }
            runs.append(row)
            print(
                f"[{suite_name}] {item['id']}: ttfa={row['ttfa_ms']}ms "
                f"tok={row['speech_tokens']} ({row['ms_per_speech_token']}ms/tok) "
                f"rtf={row['rtf']} len={row['audio_sec']}s",
                flush=True,
            )

    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    out_data = {
        "model_id": "Aratako/MioTTS-0.6B + Aratako/MioCodec-25Hz-24kHz",
        "hip_graph_used": runner.hip_graph_ok,
        "load_and_warmup_ms": round(load_ms, 1),
        "idle_vram_mb": round(idle_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "runs": runs,
    }
    out_path = OUT_DIR / "miotts_results.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Gate3b-MioTTS] Done! hip_graph={runner.hip_graph_ok} "
        f"peak_vram={peak_vram_mb:.1f} MB -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
