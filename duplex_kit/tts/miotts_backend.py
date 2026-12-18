"""
Plan 1 (L1) 次世代 日本語ネイティブ ゼロショット超高速声帯:
  - Aratako/MioTTS-0.6B (StaticCache + HIP Graph) + Aratako/MioCodec-25Hz-24kHz
  - 対策C (MioTTS 日本語ネイティブ学習) ＋ 対策A (LLM partial_kana) 前提
  - 8 speech tokens (=320ms @ 25Hz) ごとのインクリメンタル波形ストリーミング送出
  - repetition_penalty + 動的 max_tokens 上限 + 先頭絵文字タグ除去 + Barge-in 即時中断対応
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

from duplex_kit.llm.backends import SpeechStyleDirective
from duplex_kit.models.config import DuplexKitConfig
from duplex_kit.tts.zero_shot_tts import BaseZeroShotTTSBackend, SpeakerProfile


_EMOJI_PREFIX_RE = re.compile(r"^[\s😊😆🫶😥😲🤔👌🙏✨🎵🎶]+")
_STYLE_TAG_RE = re.compile(r"\[style\s*:[^\]]*\]", re.IGNORECASE)
_SPEECH_TOK_RE = re.compile(r"^<\|s_(\d+)\|>$")


def _setup_miotts_env() -> None:
    os.environ.setdefault("TORCH_HOME", "/home/ayame/.cache/torch")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    for p in (
        "/home/ayame/tts_eval_sandbox/MioCodec/src",
        "/home/ayame/tts_eval_sandbox/MioTTS-Inference",
        "/home/ayame/tts_eval_sandbox/py_deps",
    ):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)
    fallback_sp = "/home/ayame/Irodori-TTS/.venv/lib/python3.10/site-packages"
    if os.path.isdir(fallback_sp) and fallback_sp not in sys.path:
        sys.path.append(fallback_sp)


def _resolve_snapshot(root: Path, marker: str) -> str:
    if not root.is_dir():
        raise FileNotFoundError(f"HF snapshot directory missing: {root}")
    for d in sorted(root.iterdir()):
        if (d / marker).exists():
            return str(d)
    raise FileNotFoundError(f"No snapshot containing {marker} under {root}")


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32)
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    try:
        import math
        from scipy.signal import resample_poly

        g = math.gcd(int(src_sr), int(dst_sr))
        up = int(dst_sr) // g
        down = int(src_sr) // g
        return resample_poly(arr, up, down).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(len(arr) * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_p: float = 1.0,
    repetition_penalty: float = 1.05,
    seen_token_ids: Optional[List[int]] = None,
) -> int:
    work = logits.float().clone()
    if repetition_penalty > 1.0 and seen_token_ids:
        uniq = list(dict.fromkeys(seen_token_ids[-48:]))
        if uniq:
            idx_t = torch.tensor(uniq, dtype=torch.long, device=work.device)
            vals = work[..., idx_t]
            vals = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
            work[..., idx_t] = vals

    if temperature <= 0.0:
        return int(torch.argmax(work, dim=-1).item())
    work = work / float(temperature)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(work, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = torch.softmax(sorted_logits, dim=-1)
        picked = torch.multinomial(probs, num_samples=1)
        return int(sorted_idx.gather(-1, picked).item())
    probs = torch.softmax(work, dim=-1)
    return int(torch.multinomial(probs, num_samples=1).item())


class MioTTSZeroShotTTSBackend(BaseZeroShotTTSBackend):
    """
    MioTTS-0.6B + MioCodec-25Hz-24kHz (ROCm StaticCache + HIP Graph) を用いた
    日本語ネイティブ・ゼロショット声帯バックエンド.
    """

    MIOTTS_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Aratako--MioTTS-0.6B/snapshots")
    MIOCODEC_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Aratako--MioCodec-25Hz-24kHz/snapshots")
    VOICES_MANIFEST_PATH = Path("/home/ayame/maai_talk_workspace/voices/voices_manifest.json")
    VOICEDESIGN_REF_DIR = Path("/home/ayame/universal_moshi_workspace/voices/voicedesign_refs")

    def __init__(self, config: DuplexKitConfig, max_seq_len: int = 512):
        super().__init__(sample_rate=config.sample_rate)
        self.config = config
        self.max_seq_len = int(max_seq_len)
        self.chunk_tokens = int(getattr(config, "miotts_chunk_tokens", 8))
        self.lookahead_tokens = max(0, int(getattr(config, "miotts_lookahead_tokens", 3)))
        self.first_lookahead_tokens = min(3, self.lookahead_tokens)
        self.first_chunk_tokens = self.chunk_tokens
        self.stream_chunk_tokens = self.chunk_tokens
        self.overlap_samples = 480
        self.context_tokens = int(getattr(config, "miotts_context_tokens", 16))
        self.temperature = float(getattr(config, "miotts_temperature", 0.8))
        self.top_p = float(getattr(config, "miotts_top_p", 1.0))
        self.repetition_penalty = float(getattr(config, "miotts_repetition_penalty", 1.05))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32

        self._gpu_lock = threading.Lock()
        self._spk_emb_cache: Dict[str, torch.Tensor] = {}

        _setup_miotts_env()
        from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
        from miocodec import MioCodecModel
        from miotts_server.text import normalize_text

        self._normalize_text = normalize_text
        self._StaticCache = StaticCache

        miotts_dir = (
            str(config.miotts_model_dir).strip()
            or _resolve_snapshot(self.MIOTTS_SNAP_ROOT, "config.json")
        )
        miocodec_dir = (
            str(config.miocodec_model_dir).strip()
            or _resolve_snapshot(self.MIOCODEC_SNAP_ROOT, "model.safetensors")
        )

        self.tokenizer = AutoTokenizer.from_pretrained(miotts_dir, local_files_only=True)
        self.eos_id = int(self.tokenizer.eos_token_id)
        self.eos_ids = {self.eos_id}
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                miotts_dir,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .to(self.device)
            .eval()
        )
        self.model.config.use_cache = True
        gen_eos = getattr(self.model.generation_config, "eos_token_id", None)
        if isinstance(gen_eos, (list, tuple, set)):
            self.eos_ids.update(int(x) for x in gen_eos if x is not None)
        elif gen_eos is not None:
            self.eos_ids.add(int(gen_eos))

        self.codec = (
            MioCodecModel.from_pretrained(
                config_path=os.path.join(miocodec_dir, "config.yaml"),
                weights_path=os.path.join(miocodec_dir, "model.safetensors"),
            )
            .eval()
            .to(self.device)
        )
        self.codec_sr = int(self.codec.config.sample_rate)

        self.tok_to_speech: Dict[int, int] = {}
        for tok_str, tid in self.tokenizer.get_vocab().items():
            m = _SPEECH_TOK_RE.match(tok_str)
            if m:
                self.tok_to_speech[int(tid)] = int(m.group(1))

        self.hip_graph_ok = False
        self.graph = None
        self.static_cache = None
        self.input_ids_buf = None
        self.cache_pos_buf = None
        self.logits_buf = None
        self._try_capture_hip_graph()
        self._warm_up()

    def _try_capture_hip_graph(self) -> None:
        if self.device.type != "cuda":
            return
        try:
            cache = self._StaticCache(config=self.model.config, max_cache_len=self.max_seq_len)
            self.input_ids_buf = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self.cache_pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
            vocab_size = self.model.config.vocab_size
            self.logits_buf = torch.zeros((1, vocab_size), dtype=self.dtype, device=self.device)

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
        except Exception:
            self.hip_graph_ok = False
            self.graph = None
            self.static_cache = None

    def _warm_up(self) -> None:
        default_spk = SpeakerProfile(speaker_id=self.config.default_speaker_id)
        try:
            _ = self.synthesize_clause("テストです。", speaker=default_spk, use_cache=False)
        except Exception:
            pass

    @staticmethod
    def sanitize_tts_text(text: str) -> str:
        t = _STYLE_TAG_RE.sub("", str(text or "")).strip()
        t = _EMOJI_PREFIX_RE.sub("", t).strip()
        # 文章中間の装飾絵文字も無害化
        for ch in "😊😆🫶😥😲🤔👌🙏✨🎵🎶":
            t = t.replace(ch, "")
        # 過度な感嘆符によるアニメ調の息漏れを防ぐ
        t = re.sub(r"[！!]+", "。", t)
        t = re.sub(r"[、,]{2,}", "、", t)
        t = re.sub(r"。{2,}", "。", t)
        return t.strip()

    def _load_speaker_wav_24k(self, speaker: SpeakerProfile) -> np.ndarray:
        if speaker.ref_wav_base64:
            raw = base64.b64decode(speaker.ref_wav_base64)
            wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return _resample_linear(wav, int(sr), self.codec_sr)

        if speaker.ref_wav_path:
            p = SpeakerProfile._resolve_cross_os_file(speaker.ref_wav_path, wsl_distro=self.config.wsl_distro)
            if p is None:
                p = Path(speaker.ref_wav_path)
            if p.is_file():
                wav, sr = sf.read(str(p), dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                return _resample_linear(wav, int(sr), self.codec_sr)

        # Fallback: manifest -> voicedesign_refs -> default wav
        if self.VOICES_MANIFEST_PATH.is_file():
            manifest = json.loads(self.VOICES_MANIFEST_PATH.read_text(encoding="utf-8"))
            entry = manifest.get(speaker.speaker_id)
            if entry and entry.get("wav_path") and Path(entry["wav_path"]).is_file():
                wav, sr = sf.read(entry["wav_path"], dtype="float32", always_2d=False)
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                return _resample_linear(wav, int(sr), self.codec_sr)

        vd_path = self.VOICEDESIGN_REF_DIR / f"{speaker.speaker_id}.wav"
        if vd_path.is_file():
            wav, sr = sf.read(str(vd_path), dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            return _resample_linear(wav, int(sr), self.codec_sr)

        # Fallback synthetic tone if reference WAV unavailable
        t = np.linspace(0.0, 2.0, self.codec_sr * 2, endpoint=False, dtype=np.float32)
        return 0.05 * np.sin(2.0 * np.pi * 220.0 * t)

    def _get_global_embedding(self, speaker: SpeakerProfile) -> torch.Tensor:
        key = speaker.cache_key
        cached = self._spk_emb_cache.get(key)
        if cached is not None:
            return cached
        ref_24k = self._load_speaker_wav_24k(speaker)
        with self._gpu_lock, torch.inference_mode():
            feat = self.codec.encode(
                torch.from_numpy(ref_24k).to(self.device),
                return_content=False,
                return_global=True,
            )
            emb = feat.global_embedding.detach()
        self._spk_emb_cache[key] = emb
        return emb

    def _build_input_ids(self, text: str) -> torch.Tensor:
        norm = self._normalize_text(text)
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": norm}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(self.device)

    @staticmethod
    def _post_process_wav(wav_np: np.ndarray, src_sr: int, dst_sr: int) -> torch.Tensor:
        if len(wav_np) == 0:
            return torch.zeros(0, dtype=torch.float32)
        if src_sr != dst_sr:
            wav_np = _resample_linear(wav_np, src_sr, dst_sr)
        return torch.from_numpy(np.ascontiguousarray(wav_np, dtype=np.float32))

    def stream_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
        cancel_fn: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Tuple[torch.Tensor, bool]]:
        del num_steps, background
        clean_text = self.sanitize_tts_text(text)
        if not clean_text:
            return

        speed = float(style.duration_scale if style else 1.0)
        cache_key = (speaker.cache_key, clean_text, round(speed, 2), int(seed_offset))
        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                yield cached, True
                return

        global_emb = self._get_global_embedding(speaker)
        in_ids = self._build_input_ids(clean_text)
        seq_len = int(in_ids.shape[1])
        dynamic_max_tokens = min(
            240,
            max(36, int(round(max(len(clean_text), 2) * 5.2)) + 20),
        )

        all_parts: List[torch.Tensor] = []
        aborted = False

        with self._gpu_lock, torch.inference_mode():
            if self.hip_graph_ok and self.static_cache is not None and seq_len < self.max_seq_len - 16:
                self.static_cache.reset()
                cache_pos = torch.arange(seq_len, dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=in_ids,
                    past_key_values=self.static_cache,
                    cache_position=cache_pos,
                    use_cache=True,
                )
                past_kv = self.static_cache
                use_graph = True
            else:
                out = self.model(input_ids=in_ids, use_cache=True)
                past_kv = out.past_key_values
                use_graph = False

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            seen_ids: List[int] = []
            next_tid = _sample_next_token(
                out.logits[:, -1, :],
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=1.0,
                seen_token_ids=None,
            )

            speech_codes: List[int] = []
            emitted_tokens = 0
            audible_started = False
            frame_samples = max(1, int(round(self.sample_rate / float(getattr(self.config, "frame_rate", 12.5)))))
            prev_overlap_tail: Optional[np.ndarray] = None
            ov_codec = max(1, int(round(self.overlap_samples * self.codec_sr / self.sample_rate)))
            pos = seq_len

            def _decode_and_ola(win_end: int, emit_end: int, is_last: bool) -> torch.Tensor:
                nonlocal prev_overlap_tail, audible_started
                ctx_start = max(0, emitted_tokens - self.context_tokens)
                win = torch.tensor(speech_codes[ctx_start:win_end], dtype=torch.long, device=self.device)
                wav_win = self.codec.decode(global_embedding=global_emb, content_token_indices=win)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                wav_np = wav_win.detach().float().cpu().numpy()
                spt = len(wav_np) / max(len(win), 1)
                s0 = int(round((emitted_tokens - ctx_start) * spt))
                s1 = len(wav_np) if is_last else int(round((emit_end - ctx_start) * spt))
                seg = wav_np[s0:s1].copy()
                if prev_overlap_tail is not None and len(prev_overlap_tail) > 0 and len(seg) > 0:
                    ov = min(len(prev_overlap_tail), len(seg))
                    fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(ov, dtype=np.float32) / ov))
                    seg[:ov] = prev_overlap_tail[:ov] * (1.0 - fade_in) + seg[:ov] * fade_in
                if not is_last:
                    tail_end = min(len(wav_np), s1 + ov_codec)
                    prev_overlap_tail = wav_np[s1:tail_end].copy()
                else:
                    prev_overlap_tail = None

                part_t = self._post_process_wav(seg, self.codec_sr, self.sample_rate)
                if not audible_started and part_t.numel() > 0:
                    nz = torch.nonzero(torch.abs(part_t) >= 0.008, as_tuple=False).view(-1)
                    if nz.numel() == 0:
                        if not is_last:
                            return torch.zeros(0, dtype=torch.float32)
                    else:
                        audible_started = True
                        pad_keep = int(0.015 * self.sample_rate)
                        onset = min(
                            max(0, int(nz[0].item()) - pad_keep),
                            max(0, part_t.numel() - frame_samples),
                        )
                        if onset > 0:
                            part_t = part_t[onset:]
                return part_t

            for _ in range(dynamic_max_tokens):
                if cancel_fn is not None and cancel_fn():
                    aborted = True
                    break
                if next_tid in self.eos_ids:
                    break
                seen_ids.append(next_tid)
                sc = self.tok_to_speech.get(next_tid)
                if sc is not None:
                    speech_codes.append(sc)

                cur_chunk = self.first_chunk_tokens if emitted_tokens == 0 else self.stream_chunk_tokens
                cur_look = self.first_lookahead_tokens if emitted_tokens == 0 else self.lookahead_tokens
                if len(speech_codes) >= emitted_tokens + cur_chunk + cur_look:
                    emit_end = emitted_tokens + cur_chunk
                    win_end = emit_end + cur_look
                    part_t = _decode_and_ola(win_end=win_end, emit_end=emit_end, is_last=False)
                    emitted_tokens = emit_end
                    if part_t.numel() > 0:
                        all_parts.append(part_t)
                        yield part_t, False

                if pos >= self.max_seq_len - 1:
                    break

                if use_graph:
                    self.input_ids_buf.fill_(next_tid)
                    self.cache_pos_buf.fill_(pos)
                    self.graph.replay()
                    logits_cur = self.logits_buf
                else:
                    step_in = torch.tensor([[next_tid]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    logits_cur = out.logits[:, -1, :]

                next_tid = _sample_next_token(
                    logits_cur,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repetition_penalty=(self.repetition_penalty if len(speech_codes) >= 16 else 1.0),
                    seen_token_ids=(seen_ids if len(speech_codes) >= 16 else None),
                )
                pos += 1

            # 末尾の残余トークンを lookahead OLA 結合済みの最終チャンクとして送出
            if not aborted and len(speech_codes) > emitted_tokens:
                part_t = _decode_and_ola(
                    win_end=len(speech_codes),
                    emit_end=len(speech_codes),
                    is_last=True,
                )
                if part_t.numel() > 0:
                    all_parts.append(part_t)
                    yield part_t, True
                else:
                    yield torch.zeros(0, dtype=torch.float32), True
            elif not aborted:
                yield torch.zeros(0, dtype=torch.float32), True

            if use_cache and (not aborted) and speech_codes:
                full_t = torch.tensor(speech_codes, dtype=torch.long, device=self.device)
                full_raw = self.codec.decode(global_embedding=global_emb, content_token_indices=full_t)
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                full_wav = self._post_process_wav(
                    full_raw.detach().float().cpu().numpy(),
                    self.codec_sr,
                    self.sample_rate,
                )
                self._cache_put(cache_key, full_wav)

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        del num_steps, background
        clean_text = self.sanitize_tts_text(text)
        if not clean_text:
            return torch.zeros(0, dtype=torch.float32)

        speed = float(style.duration_scale if style else 1.0)
        cache_key = (speaker.cache_key, clean_text, round(speed, 2), int(seed_offset))
        if use_cache:
            cached = self._cache_get(cache_key)
            if cached is not None:
                return cached

        global_emb = self._get_global_embedding(speaker)
        in_ids = self._build_input_ids(clean_text)
        seq_len = int(in_ids.shape[1])
        dynamic_max_tokens = min(
            240,
            max(36, int(round(max(len(clean_text), 2) * 5.2)) + 20),
        )

        with self._gpu_lock, torch.inference_mode():
            if self.hip_graph_ok and self.static_cache is not None and seq_len < self.max_seq_len - 16:
                self.static_cache.reset()
                cache_pos = torch.arange(seq_len, dtype=torch.long, device=self.device)
                out = self.model(
                    input_ids=in_ids,
                    past_key_values=self.static_cache,
                    cache_position=cache_pos,
                    use_cache=True,
                )
                past_kv = self.static_cache
                use_graph = True
            else:
                out = self.model(input_ids=in_ids, use_cache=True)
                past_kv = out.past_key_values
                use_graph = False

            if self.device.type == "cuda":
                torch.cuda.synchronize()

            seen_ids: List[int] = []
            next_tid = _sample_next_token(
                out.logits[:, -1, :],
                temperature=self.temperature,
                top_p=self.top_p,
                repetition_penalty=1.0,
                seen_token_ids=None,
            )
            speech_codes: List[int] = []
            pos = seq_len

            for _ in range(dynamic_max_tokens):
                if next_tid in self.eos_ids:
                    break
                seen_ids.append(next_tid)
                sc = self.tok_to_speech.get(next_tid)
                if sc is not None:
                    speech_codes.append(sc)
                if pos >= self.max_seq_len - 1:
                    break

                if use_graph:
                    self.input_ids_buf.fill_(next_tid)
                    self.cache_pos_buf.fill_(pos)
                    self.graph.replay()
                    logits_cur = self.logits_buf
                else:
                    step_in = torch.tensor([[next_tid]], dtype=torch.long, device=self.device)
                    out = self.model(input_ids=step_in, past_key_values=past_kv, use_cache=True)
                    past_kv = out.past_key_values
                    logits_cur = out.logits[:, -1, :]

                next_tid = _sample_next_token(
                    logits_cur,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repetition_penalty=(self.repetition_penalty if len(speech_codes) >= 16 else 1.0),
                    seen_token_ids=(seen_ids if len(speech_codes) >= 16 else None),
                )
                pos += 1

            if not speech_codes:
                return torch.zeros(0, dtype=torch.float32)

            full_t = torch.tensor(speech_codes, dtype=torch.long, device=self.device)
            full_raw = self.codec.decode(global_embedding=global_emb, content_token_indices=full_t)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            wav = self._post_process_wav(
                full_raw.detach().float().cpu().numpy(),
                self.codec_sr,
                self.sample_rate,
            )

        if use_cache and wav.numel() > 0:
            self._cache_put(cache_key, wav)
        return wav
