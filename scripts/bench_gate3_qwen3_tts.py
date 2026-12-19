#!/usr/bin/env python3
"""
Gate 3 Benchmark (Part 1 & 3): Qwen3-TTS-12Hz-0.6B-Base (FasterQwen3TTS + HIP Graph)
  - Suite Q1: Standard streaming chunk_size sweep (2, 4, 6) for ICL & xvec_only
  - Suite Q2: Optimized first-chunk decode in ICL mode (ref_codes[-25:] left context)
  - Suite Q3: True Bi-streaming prototype (live LLM token queue -> TalkerGraph 12Hz decode)
              including single-stream Backchannel -> 120ms pause -> Main Turn test
  - --compute-spk-sim: ECAPA-TDNN cosine similarity across all Gate 3 & Irodori WAVs
"""
import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

FASTER_QWEN3_REPO = "/home/ayame/maai_talk_workspace/repos/faster-qwen3-tts"
if FASTER_QWEN3_REPO not in sys.path:
    sys.path.insert(0, FASTER_QWEN3_REPO)

from faster_qwen3_tts import FasterQwen3TTS
from faster_qwen3_tts.sampling import apply_repetition_penalty, sample_logits

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3_bistream_tts_bench"
WAV_DIR = OUT_DIR / "wavs" / "qwen3"
MANIFEST_PATH = Path("/home/ayame/maai_talk_workspace/voices/voices_manifest.json")
MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN3_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Qwen--Qwen3-TTS-12Hz-0.6B-Base/snapshots")


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)


def resolve_qwen3_dir() -> str:
    for d in sorted(QWEN3_SNAP_ROOT.iterdir()):
        if (d / "config.json").exists():
            return str(d)
    raise FileNotFoundError(f"No snapshot with config.json under {QWEN3_SNAP_ROOT}")

PROMPTS = [
    {
        "id": "01_backchannel",
        "speaker": "spk_bright_assistant",
        "text": "うんうん、なるほどね。",
    },
    {
        "id": "02_short_clause",
        "speaker": "spk_bright_assistant",
        "text": "はい、もちろんです！",
    },
    {
        "id": "03_mid_clause",
        "speaker": "spk_bright_assistant",
        "text": "外はもう暗いから、風邪ひかないように気をつけてくださいね。",
    },
    {
        "id": "04_butler_clause",
        "speaker": "spk_polite_butler",
        "text": "承知いたしました、旦那様。ただいま予定を確認いたします。",
    },
    {
        "id": "05_kanji_hard",
        "speaker": "spk_bright_assistant",
        "text": "明日の午後から降水確率が上がり、夕方以降は強風に注意が必要です。",
    },
]

BC_TO_MAIN_SPEC = {
    "id": "06_bc_to_main",
    "speaker": "spk_bright_assistant",
    "bc_text": "うんうん、",
    "pause_ms": 120.0,
    "main_chunks": [
        "たしかに", "それは", "大変", "だったね。",
        "少し", "休んだ", "ほうが", "いいよ。",
    ],
    "token_interval_ms": 40.0,
    "full_text": "うんうん、たしかにそれは大変だったね。少し休んだほうがいいよ。",
}


def load_speakers() -> Dict[str, dict]:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return {
        k: manifest[k]
        for k in ("spk_bright_assistant", "spk_polite_butler")
    }


def _to_numpy_1d(arr) -> np.ndarray:
    if hasattr(arr, "cpu"):
        return arr.flatten().detach().cpu().numpy().astype(np.float32)
    return np.asarray(arr, dtype=np.float32).flatten()


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _decode_sliding(
    speech_tokenizer,
    all_codes: List[torch.Tensor],
    codec_chunk: torch.Tensor,
    samples_per_frame: Optional[float],
    prev_gen_audio_len: int,
    ref_codes_ctx: Optional[torch.Tensor],
    context_frames: int = 25,
    min_calibration_frames: int = 25,
) -> Tuple[np.ndarray, int, Optional[float], int]:
    """Decode latest codec_chunk incrementally using sliding-window left context."""
    all_codes.append(codec_chunk)
    n_new = int(codec_chunk.shape[0])
    all_flat = torch.cat(all_codes, dim=0)
    n_total = int(all_flat.shape[0])

    if samples_per_frame is None:
        if ref_codes_ctx is not None:
            codes_input = torch.cat([ref_codes_ctx.to(all_flat.device), all_flat], dim=0)
        else:
            codes_input = all_flat
        audio_list, sr = speech_tokenizer.decode({"audio_codes": codes_input.unsqueeze(0)})
        audio = _to_numpy_1d(audio_list[0])
        if ref_codes_ctx is not None:
            ref_len = int(ref_codes_ctx.shape[0])
            total_len = int(codes_input.shape[0])
            cut = int(ref_len / max(total_len, 1) * len(audio))
            gen_audio = audio[cut:]
        else:
            gen_audio = audio
        new_audio = gen_audio[prev_gen_audio_len:]
        prev_gen_audio_len = len(gen_audio)
        if n_total >= min_calibration_frames and len(gen_audio) > 0:
            samples_per_frame = len(gen_audio) / n_total
        return new_audio, int(sr), samples_per_frame, prev_gen_audio_len

    ctx_start = max(0, n_total - n_new - context_frames)
    window = all_flat[ctx_start:]
    n_ctx = int(window.shape[0]) - n_new
    audio_list, sr = speech_tokenizer.decode({"audio_codes": window.unsqueeze(0)})
    audio = _to_numpy_1d(audio_list[0])
    if n_ctx > 0:
        ctx_samples = int(round(n_ctx * samples_per_frame))
        new_audio = audio[ctx_samples:]
    else:
        new_audio = audio
    return new_audio, int(sr), samples_per_frame, prev_gen_audio_len


@torch.inference_mode()
def run_standard_streaming(
    tts: FasterQwen3TTS,
    speakers: Dict[str, dict],
    prompt: dict,
    chunk_size: int,
    xvec_only: bool,
    ref_ctx_frames: Optional[int] = None,
    save_wav: bool = False,
    tag: str = "",
) -> dict:
    """Run FasterQwen3TTS streaming with optional ref_codes left-context slicing."""
    spk = speakers[prompt["speaker"]]
    from faster_qwen3_tts.streaming import fast_generate_streaming

    t0 = time.perf_counter()
    m, talker, config, tie, tam, tth, tpe, ref_codes = tts._prepare_generation(
        text=prompt["text"],
        language="Japanese",
        ref_audio=spk["wav_path"],
        ref_text=spk["ref_text"],
        xvec_only=xvec_only,
        non_streaming_mode=False,
        append_silence=True,
    )
    ref_codes_ctx = ref_codes
    if ref_codes is not None and ref_ctx_frames is not None and ref_codes.shape[0] > ref_ctx_frames:
        ref_codes_ctx = ref_codes[-ref_ctx_frames:]

    speech_tokenizer = m.speech_tokenizer
    context_frames = 25
    min_calib = max(context_frames, chunk_size)
    all_codes: List[torch.Tensor] = []
    prev_gen_audio_len = 0
    samples_per_frame: Optional[float] = None

    chunk_times: List[float] = []
    pcm_chunks: List[np.ndarray] = []
    first_chunk_audio_ms: Optional[float] = None
    sr = 24000

    for codec_chunk, _timing in fast_generate_streaming(
        talker=talker,
        talker_input_embeds=tie,
        attention_mask=tam,
        trailing_text_hiddens=tth,
        tts_pad_embed=tpe,
        config=config,
        predictor_graph=tts.predictor_graph,
        talker_graph=tts.talker_graph,
        max_new_tokens=180,
        min_new_tokens=2,
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        do_sample=True,
        repetition_penalty=1.05,
        chunk_size=chunk_size,
    ):
        new_audio, sr, samples_per_frame, prev_gen_audio_len = _decode_sliding(
            speech_tokenizer,
            all_codes,
            codec_chunk,
            samples_per_frame,
            prev_gen_audio_len,
            ref_codes_ctx,
            context_frames=context_frames,
            min_calibration_frames=min_calib,
        )
        now = time.perf_counter()
        chunk_times.append(now)
        if first_chunk_audio_ms is None:
            first_chunk_audio_ms = len(new_audio) / sr * 1000.0
        pcm_chunks.append(new_audio)

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    full_audio = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(1, dtype=np.float32)
    audio_sec = len(full_audio) / sr
    ttfa_ms = (chunk_times[0] - t0) * 1000.0 if chunk_times else total_wall_ms
    inter_gaps = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    max_gap_ms = max(inter_gaps) if inter_gaps else 0.0
    rtf = (total_wall_ms / 1000.0) / max(audio_sec, 1e-6)

    wav_path_str = None
    if save_wav:
        WAV_DIR.mkdir(parents=True, exist_ok=True)
        wav_path = WAV_DIR / f"{tag}_{prompt['id']}.wav"
        sf.write(str(wav_path), full_audio, sr)
        wav_path_str = _to_repo_rel(wav_path)

    return {
        "suite": tag,
        "prompt_id": prompt["id"],
        "speaker": prompt["speaker"],
        "text": prompt["text"],
        "chunk_size": chunk_size,
        "xvec_only": xvec_only,
        "ref_ctx_frames": int(ref_codes_ctx.shape[0]) if ref_codes_ctx is not None else 0,
        "ttfa_ms": round(ttfa_ms, 2),
        "first_chunk_audio_ms": round(first_chunk_audio_ms or 0.0, 2),
        "total_wall_ms": round(total_wall_ms, 2),
        "audio_sec": round(audio_sec, 3),
        "rtf": round(rtf, 3),
        "chunk_count": len(pcm_chunks),
        "max_inter_chunk_gap_ms": round(max_gap_ms, 2),
        "wav_path": wav_path_str,
    }


def _make_simulated_text_chunks(prompt: Optional[dict], is_bc_to_main: bool) -> List[Tuple[str, float]]:
    """Return list of (text_piece, delay_before_ms) simulating streaming LLM tokens."""
    if is_bc_to_main:
        seq: List[Tuple[str, float]] = [(BC_TO_MAIN_SPEC["bc_text"], 0.0)]
        for i, chunk in enumerate(BC_TO_MAIN_SPEC["main_chunks"]):
            delay = BC_TO_MAIN_SPEC["pause_ms"] if i == 0 else BC_TO_MAIN_SPEC["token_interval_ms"]
            seq.append((chunk, delay))
        return seq

    text = prompt["text"]
    step = 3
    pieces = [text[i:i + step] for i in range(0, len(text), step)]
    return [(p, 0.0 if i == 0 else 40.0) for i, p in enumerate(pieces)]


@torch.inference_mode()
def run_bistream_qwen3(
    tts: FasterQwen3TTS,
    speakers: Dict[str, dict],
    prompt_id: str,
    speaker_id: str,
    full_text: str,
    text_schedule: List[Tuple[str, float]],
    chunk_size: int,
    mode: str,  # "xvec" or "icl_padded"
    tag: str,
) -> dict:
    """
    True Bi-streaming prototype on FasterQwen3TTS:
      - Producer thread yields text chunks according to `text_schedule` -> token ID queue.
      - Talker prefill starts immediately when the first token arrives.
      - During 12Hz TalkerGraph decode, each step pops 1 text token embedding from queue,
        or feeds `tts_pad_embed` if LLM stream is paused (keeping EOS suppressed),
        then feeds `tts_eos_embed` once after LLM signals stream completion.
    """
    spk = speakers[speaker_id]
    use_icl = (mode == "icl_padded")
    vcp, ref_ids, _ = tts._resolve_voice_clone_prompt(
        input_ids=[torch.zeros((1, 10), dtype=torch.long)],
        ref_audio=spk["wav_path"],
        ref_text=spk["ref_text"] if use_icl else "",
        xvec_only=not use_icl,
        append_silence=True,
        voice_clone_prompt=None,
    )

    m = tts.model.model
    talker = m.talker
    config = m.config.talker_config
    talker.rope_deltas = None
    device = talker.device
    tokenizer = tts.model.processor.tokenizer
    embed_tokens = talker.get_text_embeddings()
    text_proj = talker.text_projection

    # Prepare static prefix tokens up to first target token
    role_ids = tts.model._tokenize_texts(["<|im_start|>assistant\n"])[0]
    tts_bos_embed, tts_eos_embed, tts_pad_embed = text_proj(
        embed_tokens(
            torch.tensor(
                [[m.config.tts_bos_token_id, m.config.tts_eos_token_id, m.config.tts_pad_token_id]],
                device=device,
                dtype=role_ids.dtype,
            )
        )
    ).chunk(3, dim=1)

    language_id = config.codec_language_id["japanese"]
    codec_prefill_list = [[
        config.codec_think_id,
        config.codec_think_bos_id,
        language_id,
        config.codec_think_eos_id,
    ]]
    codec_embed_0 = talker.get_input_embeddings()(
        torch.tensor(codec_prefill_list, device=device, dtype=role_ids.dtype)
    )
    codec_embed_1 = talker.get_input_embeddings()(
        torch.tensor([[config.codec_pad_id, config.codec_bos_id]], device=device, dtype=role_ids.dtype)
    )
    spk_embed = m.generate_speaker_prompt(vcp)[0]
    codec_input_emb = torch.cat([codec_embed_0, spk_embed.view(1, 1, -1), codec_embed_1], dim=1)

    role_emb = text_proj(embed_tokens(role_ids))
    prefix_emb = torch.cat(
        (tts_pad_embed.expand(-1, codec_input_emb.shape[1] - 2, -1), tts_bos_embed),
        dim=1,
    ) + codec_input_emb[:, :-1]
    base_prefix = torch.cat((role_emb, prefix_emb), dim=1)

    # Producer thread simulating streaming LLM tokens
    token_queue: queue.Queue = queue.Queue()
    stream_done = threading.Event()
    first_tok_ready = threading.Event()

    def producer():
        for piece, delay_ms in text_schedule:
            if delay_ms > 0:
                time.sleep(delay_ms / 1000.0)
            tok_ids = tokenizer.encode(piece, add_special_tokens=False)
            for tid in tok_ids:
                token_queue.put(int(tid))
                first_tok_ready.set()
        first_tok_ready.set()
        stream_done.set()

    t_stream_start = time.perf_counter()
    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()
    first_tok_ready.wait()
    t_first_tok = time.perf_counter()

    ref_codes_ctx = None
    if use_icl:
        ref_id = ref_ids[0][:, 3:-2]
        ref_code = vcp["ref_code"][0].to(device).clone()
        empty_target = torch.zeros((1, 0), dtype=role_ids.dtype, device=device)
        # Re-use upstream generate_icl_prompt logic but without trailing target text
        ref_text_emb = text_proj(embed_tokens(ref_id))
        ref_codec_embeds = []
        for i in range(config.num_code_groups):
            if i == 0:
                ref_codec_embeds.append(talker.get_input_embeddings()(ref_code[:, :1]))
            else:
                ref_codec_embeds.append(talker.code_predictor.get_input_embeddings()[i - 1](ref_code[:, i:i + 1]))
        ref_codec_sum = torch.cat(ref_codec_embeds, dim=1).sum(1).unsqueeze(0)
        ref_codec_full = torch.cat(
            [talker.get_input_embeddings()(torch.tensor([[config.codec_bos_id]], device=device, dtype=role_ids.dtype)), ref_codec_sum],
            dim=1,
        )
        t_len = ref_text_emb.shape[1]
        c_len = ref_codec_full.shape[1]
        if t_len >= c_len:
            icl_part = ref_text_emb[:, :c_len] + ref_codec_full
            extra_ref = ref_text_emb[:, c_len:]
        else:
            pad_n = c_len - t_len
            padded_ref = torch.cat([ref_text_emb] + [tts_pad_embed] * pad_n, dim=1)
            icl_part = padded_ref + ref_codec_full
            extra_ref = None
        talker_input_embeds = torch.cat([base_prefix, icl_part], dim=1)
        ref_codes_ctx = ref_code[-25:] if ref_code.shape[0] > 25 else ref_code
        prefill_trailing = extra_ref if extra_ref is not None else tts_pad_embed
    else:
        first_tid = token_queue.get()
        first_emb = text_proj(embed_tokens(torch.tensor([[first_tid]], device=device, dtype=torch.long)))
        talker_input_embeds = torch.cat([base_prefix, first_emb + codec_input_emb[:, -1:]], dim=1)
        prefill_trailing = tts_pad_embed

    attention_mask = torch.ones((1, talker_input_embeds.shape[1]), dtype=torch.long, device=device)

    eos_id = config.codec_eos_token_id
    vocab_size = config.vocab_size
    suppress_mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
    for i in range(max(0, vocab_size - 1024), vocab_size):
        if i != eos_id:
            suppress_mask[i] = True

    predictor = talker.code_predictor
    talker_codec_embed = talker.get_input_embeddings()
    talker_codec_head = talker.codec_head
    predictor_codec_embeds = predictor.get_input_embeddings()
    num_code_groups = config.num_code_groups

    out = talker.forward(
        inputs_embeds=talker_input_embeds,
        attention_mask=attention_mask,
        use_cache=True,
        output_hidden_states=True,
        return_dict=True,
        trailing_text_hidden=prefill_trailing,
        tts_pad_embed=tts_pad_embed,
        generation_step=None,
        past_hidden=None,
        past_key_values=None,
    )
    talker_past_kv = out.past_key_values
    past_hidden = out.past_hidden

    token = sample_logits(
        out.logits[:, -1, :],
        temperature=0.9,
        top_k=50,
        top_p=1.0,
        do_sample=True,
        suppress_mask=suppress_mask,
        suppress_tokens=[eos_id],
    )
    prefill_len = tts.talker_graph.prefill_kv(talker_past_kv)
    tts.talker_graph.set_generation_state(attention_mask, getattr(talker, "rope_deltas", None))
    torch.cuda.synchronize()

    chunk_buffer: List[torch.Tensor] = []
    all_first_tokens: List[torch.Tensor] = []
    all_codes: List[torch.Tensor] = []
    prev_gen_audio_len = 0
    samples_per_frame: Optional[float] = None
    eos_text_sent = False

    pcm_chunks: List[np.ndarray] = []
    chunk_times: List[float] = []
    first_chunk_audio_ms: Optional[float] = None
    sr = 24000
    context_frames = 25
    min_calib = max(context_frames, chunk_size)

    for step_idx in range(200):
        if token.item() == eos_id:
            break

        last_id_hidden = talker_codec_embed(token.unsqueeze(1))
        pred_input = torch.cat((past_hidden, last_id_hidden), dim=1)
        codebook_token_ids = tts.predictor_graph.run(pred_input)
        all_cb = torch.cat([token.view(1), codebook_token_ids])
        chunk_buffer.append(all_cb.detach())
        all_first_tokens.append(token.detach())

        codec_hiddens = [last_id_hidden]
        for i in range(num_code_groups - 1):
            codec_hiddens.append(predictor_codec_embeds[i](codebook_token_ids[i].unsqueeze(0).unsqueeze(0)))
        inputs_embeds = torch.cat(codec_hiddens, dim=1).sum(1, keepdim=True)

        # Pull next live text token from LLM stream if available
        try:
            next_tid = token_queue.get_nowait()
            text_step_emb = text_proj(embed_tokens(torch.tensor([[next_tid]], device=device, dtype=torch.long)))
        except queue.Empty:
            if stream_done.is_set() and not eos_text_sent:
                text_step_emb = tts_eos_embed
                eos_text_sent = True
            else:
                text_step_emb = tts_pad_embed

        inputs_embeds = inputs_embeds + text_step_emb

        current_pos = prefill_len + step_idx
        if current_pos >= tts.talker_graph.max_seq_len - 1:
            break

        hidden_states = tts.talker_graph.run(inputs_embeds, position=current_pos)
        logits = talker_codec_head(hidden_states[:, -1, :]).unsqueeze(0)
        if all_first_tokens:
            logits = apply_repetition_penalty(logits, torch.stack(all_first_tokens), 1.05)

        # Keep codec EOS suppressed while LLM text stream is still open or eos_text not yet emitted
        still_streaming = (not stream_done.is_set()) or (not token_queue.empty()) or (not eos_text_sent)
        suppress_eos = still_streaming or (len(all_first_tokens) < 2)
        token = sample_logits(
            logits.squeeze(0),
            temperature=0.9,
            top_k=50,
            top_p=1.0,
            do_sample=True,
            suppress_mask=suppress_mask,
            suppress_tokens=[eos_id] if suppress_eos else None,
        )
        past_hidden = hidden_states[:, -1:, :].clone()

        if len(chunk_buffer) >= chunk_size:
            torch.cuda.synchronize()
            codec_chunk = torch.stack(chunk_buffer)
            new_audio, sr, samples_per_frame, prev_gen_audio_len = _decode_sliding(
                m.speech_tokenizer,
                all_codes,
                codec_chunk,
                samples_per_frame,
                prev_gen_audio_len,
                ref_codes_ctx,
                context_frames=context_frames,
                min_calibration_frames=min_calib,
            )
            now = time.perf_counter()
            chunk_times.append(now)
            if first_chunk_audio_ms is None:
                first_chunk_audio_ms = len(new_audio) / sr * 1000.0
            pcm_chunks.append(new_audio)
            chunk_buffer = []

    if chunk_buffer:
        torch.cuda.synchronize()
        codec_chunk = torch.stack(chunk_buffer)
        new_audio, sr, samples_per_frame, prev_gen_audio_len = _decode_sliding(
            m.speech_tokenizer,
            all_codes,
            codec_chunk,
            samples_per_frame,
            prev_gen_audio_len,
            ref_codes_ctx,
            context_frames=context_frames,
            min_calibration_frames=min_calib,
        )
        chunk_times.append(time.perf_counter())
        if first_chunk_audio_ms is None:
            first_chunk_audio_ms = len(new_audio) / sr * 1000.0
        pcm_chunks.append(new_audio)

    prod_thread.join(timeout=2.0)
    total_wall_ms = (time.perf_counter() - t_stream_start) * 1000.0
    full_audio = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(1, dtype=np.float32)
    audio_sec = len(full_audio) / sr

    WAV_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = WAV_DIR / f"{tag}_{prompt_id}.wav"
    sf.write(str(wav_path), full_audio, sr)

    return {
        "suite": tag,
        "prompt_id": prompt_id,
        "speaker": speaker_id,
        "text": full_text,
        "chunk_size": chunk_size,
        "mode": mode,
        "ttfa_from_first_token_ms": round((chunk_times[0] - t_first_tok) * 1000.0, 2) if chunk_times else None,
        "ttfa_from_stream_start_ms": round((chunk_times[0] - t_stream_start) * 1000.0, 2) if chunk_times else None,
        "first_chunk_audio_ms": round(first_chunk_audio_ms or 0.0, 2),
        "total_wall_ms": round(total_wall_ms, 2),
        "audio_sec": round(audio_sec, 3),
        "rtf": round((total_wall_ms / 1000.0) / max(audio_sec, 1e-6), 3),
        "chunk_count": len(pcm_chunks),
        "wav_path": _to_repo_rel(wav_path),
    }


@torch.inference_mode()
def compute_speaker_similarities() -> None:
    """Compute ECAPA-TDNN cosine similarities for all generated Gate 3 & baseline WAVs."""
    print("[Qwen3-Sim] Loading Qwen3-TTS speaker encoder for cosine similarity scoring...")
    tts = FasterQwen3TTS.from_pretrained(
        resolve_qwen3_dir(),
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=512,
        local_files_only=True,
    )
    m = tts.model.model
    speakers = load_speakers()

    ref_embs: Dict[str, torch.Tensor] = {}
    for spk_id, info in speakers.items():
        wav, sr = sf.read(info["wav_path"], dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav_24k = _resample_linear(wav, sr, 24000)
        emb = m.extract_speaker_embedding(wav_24k, 24000).float()
        emb = emb / (emb.norm() + 1e-8)
        ref_embs[spk_id] = emb

    candidates: List[Tuple[str, str, str]] = []  # (key, spk_id, wav_path)

    for res_name in ("qwen3_results.json", "cosyvoice3_results.json"):
        p = OUT_DIR / res_name
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            for row in data.get("runs", []):
                wp = row.get("wav_path")
                if wp and _resolve_repo_path(wp).exists():
                    candidates.append((wp, row["speaker"], str(_resolve_repo_path(wp))))

    irodori_report = REPO_ROOT / "eval_outputs" / "irodori_v4_bench" / "bench_report.json"
    if irodori_report.exists():
        with open(irodori_report, "r", encoding="utf-8") as f:
            irodori_rows = json.load(f)
        for row in irodori_rows:
            if row.get("tag") == "v41_small_mf" and row.get("steps") == 4:
                wp = row.get("wav")
                if wp and _resolve_repo_path(wp).exists():
                    candidates.append((wp, row["speaker"], str(_resolve_repo_path(wp))))

    sim_map: Dict[str, float] = {}
    for key, spk_id, wp in candidates:
        wav, sr = sf.read(wp, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if len(wav) < int(sr * 0.15):
            sim_map[key] = 0.0
            continue
        wav_24k = _resample_linear(wav, sr, 24000)
        emb = m.extract_speaker_embedding(wav_24k, 24000).float()
        emb = emb / (emb.norm() + 1e-8)
        cos = float(torch.dot(emb, ref_embs[spk_id]).item())
        sim_map[key] = round(cos, 4)

    sim_path = OUT_DIR / "spk_sim_results.json"
    with open(sim_path, "w", encoding="utf-8") as f:
        json.dump(sim_map, f, ensure_ascii=False, indent=2)
    print(f"[Qwen3-Sim] Scored {len(sim_map)} WAVs -> {sim_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--compute-spk-sim", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.compute_spk_sim:
        compute_speaker_similarities()
        return

    speakers = load_speakers()
    model_dir = resolve_qwen3_dir()
    print(f"[Gate3-Qwen3] Loading {MODEL_ID} from {model_dir} with FasterQwen3TTS (bf16, sdpa)...", flush=True)
    t_load0 = time.perf_counter()
    tts = FasterQwen3TTS.from_pretrained(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=2048,
        local_files_only=True,
    )
    tts.warmup(prefill_len=120)
    load_ms = (time.perf_counter() - t_load0) * 1000.0
    print(f"[Gate3-Qwen3] Loaded & HIP-graphed in {load_ms:.1f}ms", flush=True)

    if args.smoke:
        p = PROMPTS[1]  # 02_short_clause
        spk = speakers[p["speaker"]]
        for xvec in (False, True):
            mode_tag = "xvec" if xvec else "icl"
            t0 = time.perf_counter()
            chunks = 0
            total_steps = 0
            print(f"[SMOKE] Starting {mode_tag} ({p['id']})...", flush=True)
            for pcm, sr, timing in tts.generate_voice_clone_streaming(
                text=p["text"],
                language="Japanese",
                ref_audio=spk["wav_path"],
                ref_text=spk["ref_text"],
                chunk_size=4,
                xvec_only=xvec,
                non_streaming_mode=False,
                append_silence=True,
                max_new_tokens=150,
            ):
                chunks += 1
                total_steps = int(timing.get("total_steps_so_far", total_steps))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"  [SMOKE {mode_tag}] chunk={chunks} steps={total_steps} "
                    f"pcm_ms={len(pcm)/sr*1000.0:.1f} elapsed={elapsed_ms:.1f}ms",
                    flush=True,
                )
            print(
                f"[SMOKE] Finished {mode_tag}: chunks={chunks} total_steps={total_steps} "
                f"wall={(time.perf_counter()-t0)*1000.0:.1f}ms",
                flush=True,
            )
        return

    # Warmup speakers + caches
    for spk_id, info in speakers.items():
        for xvec in (False, True):
            t_w0 = time.perf_counter()
            w_steps = 0
            print(f"[Warmup] Starting {spk_id} xvec={xvec}...", flush=True)
            for _pcm, _sr, timing in tts.generate_voice_clone_streaming(
                text="テストです。",
                language="Japanese",
                ref_audio=info["wav_path"],
                ref_text=info["ref_text"],
                chunk_size=4,
                xvec_only=xvec,
                non_streaming_mode=False,
                append_silence=True,
                max_new_tokens=150,
            ):
                w_steps = int(timing.get("total_steps_so_far", w_steps))
            print(
                f"[Warmup] Done {spk_id} xvec={xvec}: steps={w_steps} wall={(time.perf_counter()-t_w0)*1000.0:.1f}ms",
                flush=True,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    runs: List[dict] = []

    # Suite Q1: Standard streaming chunk_size sweep [2, 4, 6] x {ICL, xvec}
    for xvec_only in (False, True):
        mode_name = "xvec" if xvec_only else "icl"
        for cs in (2, 4, 6):
            tag = f"q1_{mode_name}_cs{cs}"
            save_wav = cs in (2, 4)
            for p in PROMPTS:
                res = run_standard_streaming(
                    tts, speakers, p, chunk_size=cs, xvec_only=xvec_only,
                    ref_ctx_frames=None, save_wav=save_wav, tag=tag,
                )
                runs.append(res)
                print(
                    f"[{tag}] {p['id']}: ttfa={res['ttfa_ms']}ms "
                    f"1st_audio={res['first_chunk_audio_ms']}ms rtf={res['rtf']} len={res['audio_sec']}s",
                    flush=True,
                )

    # Suite Q2: Optimized first-chunk decode in ICL (ref_codes[-25:])
    for cs in (2, 4):
        tag = f"q2_icl_ctx25_cs{cs}"
        for p in PROMPTS:
            res = run_standard_streaming(
                tts, speakers, p, chunk_size=cs, xvec_only=False,
                ref_ctx_frames=25, save_wav=True, tag=tag,
            )
            runs.append(res)
            print(
                f"[{tag}] {p['id']}: ttfa={res['ttfa_ms']}ms "
                f"1st_audio={res['first_chunk_audio_ms']}ms rtf={res['rtf']}",
                flush=True,
            )

    # Suite Q3: True Bi-streaming prototype (Q3a xvec, Q3b icl_padded)
    q3_targets = [
        ("03_mid_clause", PROMPTS[2], False),
        ("05_kanji_hard", PROMPTS[4], False),
        ("06_bc_to_main", None, True),
    ]
    for mode in ("xvec", "icl_padded"):
        for cs in (2, 4):
            tag = f"q3_{mode}_cs{cs}"
            for pid, p_obj, is_bc in q3_targets:
                sched = _make_simulated_text_chunks(p_obj, is_bc)
                spk_id = BC_TO_MAIN_SPEC["speaker"] if is_bc else p_obj["speaker"]
                ftext = BC_TO_MAIN_SPEC["full_text"] if is_bc else p_obj["text"]
                res = run_bistream_qwen3(
                    tts, speakers, pid, spk_id, ftext, sched,
                    chunk_size=cs, mode=mode, tag=tag,
                )
                runs.append(res)
                print(
                    f"[{tag}] {pid}: ttfa_tok={res['ttfa_from_first_token_ms']}ms "
                    f"ttfa_start={res['ttfa_from_stream_start_ms']}ms rtf={res['rtf']} len={res['audio_sec']}s",
                    flush=True,
                )

    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    free_bytes, total_bytes = torch.cuda.mem_get_info()

    summary = {
        "model_id": MODEL_ID,
        "load_and_warmup_ms": round(load_ms, 1),
        "idle_vram_mb": round(idle_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "device_free_mb": round(free_bytes / (1024 ** 2), 1),
        "device_total_mb": round(total_bytes / (1024 ** 2), 1),
        "runs": runs,
    }
    out_path = OUT_DIR / "qwen3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Gate3-Qwen3] Done! peak_vram={peak_vram_mb:.1f} MB -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
