#!/usr/bin/env python3
"""
Gate 2 Benchmark: Streaming Ear (Incremental ASR + Non-Verbal Audio Events)

Supports isolated execution across existing venvs:
  --part sherpa   : Zipformer Streaming + SenseVoiceSmall INT8 + Moonshine Base JA (gate2_venv)
  --part whisper  : Baseline ROCmGPUWhisperEngine (Irodori-TTS/.venv)
  --part yamnet   : YamnetAudioClassifier (qwen3-asr/.venv)
  --part merge    : Merge partial JSONs into eval_outputs/gate2_streaming_ear_bench/report.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = Path("/home/ayame/universal_moshi_workspace/gate2_models")
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate2_streaming_ear_bench"

_PUNCT_STRIP_RE = re.compile(r"[\s、。，．・！？!?…ー〜,.「」『』（）()]+")


# ---------------------------------------------------------------------------
# Corpus & deterministic synthetic stress audio
# ---------------------------------------------------------------------------

FULL_CORPUS: List[Tuple[str, str]] = [
    ("eval_outputs/review_e2e_v2/01_normal_bright_assistant.wav", "はい、もちろんです！どんなことか、ぜひ聞かせてくださいね。"),
    ("eval_outputs/review_e2e_v2/02_zeroshot_clone_butler.wav", "かしこまりました、どのような気分でいらっしゃいますか、それに合わせて紅茶と音楽をご提案させていただきますね。"),
    ("eval_outputs/review_e2e_v2/03a_paralinguistic_gentle_response.wav", "そうなんですね、お疲れ様です。無理しないでくださいね。"),
    ("eval_outputs/review_e2e_v2/03b_paralinguistic_cheerful_response.wav", "わあ、それは素晴らしいですね！調子がいいと、本当に色々なことがスムーズに進みますよね！"),
    ("eval_outputs/review_e2e_v2/05_async_tool_call_weather.wav", "すぐにお調べしますね。東京の明日は晴れ時々曇りで、最高気温は22度くらいですよ。"),
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_short_clause.wav", "はい、もちろんです！"),
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_mid_clause.wav", "外はもう暗いから、風邪ひかないように気をつけてくださいね。"),
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_butler_clause.wav", "承知いたしました、旦那様。ただいま予定を確認いたします。"),
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_kanji_hard.wav", "明日の午後から降水確率が上がり、夕方以降は強風に注意が必要です。"),
]

SHORT_CLIPS: List[Tuple[str, str]] = [
    ("eval_outputs/tts_candidates/qwen3_tts_fast/cs6_01_backchannel.wav", "backchannel_qwen3"),
    ("eval_outputs/tts_candidates/qwen3_tts_fast/cs6_02_reactive_filler.wav", "reactive_filler_qwen3"),
    ("eval_outputs/tts_candidates/miotts_v2_44k/MioTTS-0.6B_01_backchannel.wav", "backchannel_miotts"),
    ("eval_outputs/tts_candidates/miotts_v2_44k/MioTTS-0.6B_02_reactive_filler.wav", "reactive_filler_miotts"),
]

MID_CONTINUATION_CUTS: List[Tuple[str, float, str]] = [
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_mid_clause.wav", 2.1, "外はもう暗いから"),
    ("eval_outputs/irodori_v4_bench/v41_small_mf_s4_kanji_hard.wav", 3.1, "降水確率が上がり"),
    ("eval_outputs/review_e2e_v2/06a_tired_empathy_mix.wav", 3.2, "最近ずっと残業続きで"),
]

PARTIAL_WINDOWS_SEC = [1.0, 2.0, 3.0, 4.5]


def load_wav_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != 16000:
        n_out = max(1, int(round(len(data) * 16000.0 / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


def make_non_speech_clips() -> List[Tuple[str, np.ndarray]]:
    rng = np.random.default_rng(42)
    n = 16000 * 2
    silence = np.zeros(n, dtype=np.float32)
    # Pink-ish room noise (low-pass filtered white noise) at RMS ~0.015
    white = rng.standard_normal(n).astype(np.float32)
    kernel = np.ones(8, dtype=np.float32) / 8.0
    pink = np.convolve(white, kernel, mode="same").astype(np.float32)
    pink *= 0.015 / max(1e-6, float(np.sqrt(np.mean(pink * pink))))
    # Sharp impulse clicks (simulated keyboard typing / desk knocks)
    clicks = np.zeros(n, dtype=np.float32)
    for pos in (3200, 6400, 9600, 13000, 18000, 24000, 29000):
        t = np.arange(240, dtype=np.float32)
        clicks[pos : pos + 240] = (0.45 * np.exp(-t / 28.0) * np.sin(2.0 * np.pi * 900.0 * t / 16000.0)).astype(np.float32)
    return [
        ("silence_2s", silence),
        ("room_noise_2s", pink),
        ("impulse_clicks_2s", clicks),
    ]


def normalize_ja_for_cer(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", (text or "").strip())


def char_error_rate(ref: str, hyp: str) -> float:
    r = normalize_ja_for_cer(ref)
    h = normalize_ja_for_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rc in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hc in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rc == hc else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return round(float(dp[-1]) / float(len(r)), 4)


def summarize_ms(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0, "min_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(arr.max()), 2),
        "min_ms": round(float(arr.min()), 2),
    }


def _find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No match for {pattern} in {directory}")
    return matches[0]


# ---------------------------------------------------------------------------
# Part 1: sherpa-onnx candidates
# ---------------------------------------------------------------------------

def eval_offline_asr(
    name: str,
    run_fn: Callable[[np.ndarray], Dict[str, Any]],
    vram_mb: float = 0.0,
) -> Dict[str, Any]:
    print(f"\n--- Evaluating {name} ---", flush=True)
    # Warmup
    _ = run_fn(load_wav_16k(REPO_ROOT / FULL_CORPUS[0][0]))

    full_records: List[Dict[str, Any]] = []
    full_latencies: List[float] = []
    cers: List[float] = []
    for rel, ref in FULL_CORPUS:
        wav = load_wav_16k(REPO_ROOT / rel)
        res = run_fn(wav)
        cer = char_error_rate(ref, res["text"])
        full_latencies.append(res["latency_ms"])
        cers.append(cer)
        rec = {
            "file": Path(rel).name,
            "dur_sec": round(len(wav) / 16000.0, 2),
            "ref": ref,
            "hyp": res["text"],
            "cer": cer,
            "latency_ms": round(res["latency_ms"], 2),
        }
        for k in ("emotion", "event", "lang"):
            if k in res and res[k]:
                rec[k] = res[k]
        full_records.append(rec)
        extra = f" | emo={res.get('emotion','')} evt={res.get('event','')}" if (res.get("emotion") or res.get("event")) else ""
        print(f"  [Full] {rec['file']:38s} | {rec['latency_ms']:6.1f}ms | CER={cer:.3f} | '{res['text']}'{extra}", flush=True)

    partial_summary: Dict[str, Any] = {}
    long_wav = load_wav_16k(REPO_ROOT / FULL_CORPUS[1][0])  # ~8s audio
    for win_s in PARTIAL_WINDOWS_SEC:
        sub = long_wav[: min(len(long_wav), int(win_s * 16000))]
        lats = []
        last_txt = ""
        for _ in range(5):
            r = run_fn(sub)
            lats.append(r["latency_ms"])
            last_txt = r["text"]
        s = summarize_ms(lats)
        s["sample_text"] = last_txt
        partial_summary[f"{win_s}s"] = s
        print(f"  [Partial {win_s}s] med={s['median_ms']:6.1f}ms p95={s['p95_ms']:6.1f}ms | '{last_txt}'", flush=True)

    short_records: List[Dict[str, Any]] = []
    for rel, tag in SHORT_CLIPS:
        wav = load_wav_16k(REPO_ROOT / rel)
        res = run_fn(wav)
        rec = {"tag": tag, "file": Path(rel).name, "hyp": res["text"], "latency_ms": round(res["latency_ms"], 2)}
        for k in ("emotion", "event", "lang"):
            if k in res and res[k]:
                rec[k] = res[k]
        short_records.append(rec)

    mid_records: List[Dict[str, Any]] = []
    for rel, sec, expected_tail in MID_CONTINUATION_CUTS:
        wav = load_wav_16k(REPO_ROOT / rel)[: int(sec * 16000)]
        res = run_fn(wav)
        mid_records.append({
            "file": Path(rel).name,
            "cut_sec": sec,
            "expected_prefix": expected_tail,
            "hyp": res["text"],
            "latency_ms": round(res["latency_ms"], 2),
        })
        print(f"  [MidCut {sec:.1f}s] {Path(rel).name:32s} | {res['latency_ms']:5.1f}ms | '{res['text']}' (exp: '{expected_tail}')", flush=True)

    nonspeech_records: List[Dict[str, Any]] = []
    hallucinations = 0
    for tag, wav in make_non_speech_clips():
        res = run_fn(wav)
        has_hallucination = bool(normalize_ja_for_cer(res["text"]))
        if has_hallucination:
            hallucinations += 1
        rec = {
            "tag": tag,
            "hyp": res["text"],
            "hallucination": has_hallucination,
            "latency_ms": round(res["latency_ms"], 2),
        }
        for k in ("emotion", "event", "lang"):
            if k in res and res[k]:
                rec[k] = res[k]
        nonspeech_records.append(rec)
        print(f"  [NonSpeech] {tag:18s} | {res['latency_ms']:5.1f}ms | hyp='{res['text']}' | emo={res.get('emotion','')} evt={res.get('event','')}", flush=True)

    return {
        "engine": name,
        "peak_vram_mb": vram_mb,
        "mean_cer": round(float(np.mean(cers)), 4),
        "full_latency": summarize_ms(full_latencies),
        "partial_latency": partial_summary,
        "hallucination_count": hallucinations,
        "full_records": full_records,
        "short_records": short_records,
        "mid_continuation_records": mid_records,
        "nonspeech_records": nonspeech_records,
    }


def eval_streaming_zipformer(num_threads: int = 4) -> Dict[str, Any]:
    import sherpa_onnx

    zdir = MODELS_DIR / "sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10"
    enc = _find_one(zdir, "encoder*.onnx")
    dec = _find_one(zdir, "decoder*.onnx")
    joi = _find_one(zdir, "joiner*.onnx")
    tok = _find_one(zdir, "tokens.txt")

    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(tok),
        encoder=str(enc),
        decoder=str(dec),
        joiner=str(joi),
        num_threads=num_threads,
        provider="cpu",
        decoding_method="greedy_search",
    )

    def _stream_run(wav: np.ndarray, tail_pad_ms: int = 320) -> Dict[str, Any]:
        stream = recognizer.create_stream()
        chunk_samples = 1280  # 80ms @ 16kHz
        step_times_ms: List[float] = []
        ttfp_ms: Optional[float] = None
        last_partial = ""

        for start in range(0, len(wav), chunk_samples):
            chunk = wav[start : start + chunk_samples]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)))
            t0 = time.perf_counter()
            stream.accept_waveform(16000, chunk)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            txt = recognizer.get_result(stream).strip()
            dt = (time.perf_counter() - t0) * 1000.0
            step_times_ms.append(dt)
            if txt and ttfp_ms is None:
                ttfp_ms = (start + len(chunk)) / 16.0
            last_partial = txt

        partial_at_audio_end = last_partial

        t_flush0 = time.perf_counter()
        if tail_pad_ms > 0:
            stream.accept_waveform(16000, np.zeros(int(16000 * tail_pad_ms / 1000), dtype=np.float32))
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        final_txt = recognizer.get_result(stream).strip()
        flush_compute_ms = (time.perf_counter() - t_flush0) * 1000.0

        return {
            "text": final_txt,
            "partial_at_audio_end": partial_at_audio_end,
            "step_times_ms": step_times_ms,
            "flush_compute_ms": flush_compute_ms,
            "ttfp_audio_ms": ttfp_ms,
        }

    print("\n--- Evaluating sherpa_streaming_zipformer_cpu ---", flush=True)
    _ = _stream_run(load_wav_16k(REPO_ROOT / FULL_CORPUS[0][0]), tail_pad_ms=320)

    all_step_ms: List[float] = []
    flush_0_ms: List[float] = []
    flush_320_ms: List[float] = []
    cers_0: List[float] = []
    cers_320: List[float] = []
    full_records: List[Dict[str, Any]] = []

    for rel, ref in FULL_CORPUS:
        wav = load_wav_16k(REPO_ROOT / rel)
        r0 = _stream_run(wav, tail_pad_ms=0)
        r320 = _stream_run(wav, tail_pad_ms=320)
        all_step_ms.extend(r320["step_times_ms"])
        flush_0_ms.append(r0["flush_compute_ms"])
        flush_320_ms.append(r320["flush_compute_ms"])
        c0 = char_error_rate(ref, r0["text"])
        c320 = char_error_rate(ref, r320["text"])
        cers_0.append(c0)
        cers_320.append(c320)
        rec = {
            "file": Path(rel).name,
            "ref": ref,
            "hyp_pad0": r0["text"],
            "hyp_pad320": r320["text"],
            "cer_pad0": c0,
            "cer_pad320": c320,
            "flush_pad0_ms": round(r0["flush_compute_ms"], 2),
            "flush_pad320_ms": round(r320["flush_compute_ms"], 2),
            "ttfp_audio_ms": r320["ttfp_audio_ms"],
        }
        full_records.append(rec)
        print(
            f"  [Full] {rec['file']:38s} | flush320={rec['flush_pad320_ms']:5.2f}ms | "
            f"CER(0/320)={c0:.3f}/{c320:.3f} | '{r320['text']}'",
            flush=True,
        )

    step_stats = summarize_ms(all_step_ms)
    step_stats["rtf_mean"] = round(step_stats["mean_ms"] / 80.0, 4)

    short_records = []
    for rel, tag in SHORT_CLIPS:
        wav = load_wav_16k(REPO_ROOT / rel)
        r = _stream_run(wav, tail_pad_ms=320)
        short_records.append({"tag": tag, "file": Path(rel).name, "hyp": r["text"], "flush_ms": round(r["flush_compute_ms"], 2)})

    mid_records = []
    for rel, sec, expected_tail in MID_CONTINUATION_CUTS:
        wav = load_wav_16k(REPO_ROOT / rel)[: int(sec * 16000)]
        r0 = _stream_run(wav, tail_pad_ms=0)
        mid_records.append({
            "file": Path(rel).name,
            "cut_sec": sec,
            "expected_prefix": expected_tail,
            "partial_at_audio_end": r0["partial_at_audio_end"],
            "hyp_pad0": r0["text"],
            "flush_ms": round(r0["flush_compute_ms"], 2),
        })
        print(f"  [MidCut {sec:.1f}s] {Path(rel).name:32s} | '{r0['partial_at_audio_end']}' (exp: '{expected_tail}')", flush=True)

    nonspeech_records = []
    hallucinations = 0
    for tag, wav in make_non_speech_clips():
        r = _stream_run(wav, tail_pad_ms=320)
        has_h = bool(normalize_ja_for_cer(r["text"]))
        if has_h:
            hallucinations += 1
        nonspeech_records.append({"tag": tag, "hyp": r["text"], "hallucination": has_h})

    print(
        f"  [Step 80ms] med={step_stats['median_ms']:.2f}ms p95={step_stats['p95_ms']:.2f}ms RTF={step_stats['rtf_mean']:.4f} | "
        f"Flush med={summarize_ms(flush_320_ms)['median_ms']:.2f}ms | Mean CER(0/320)={np.mean(cers_0):.3f}/{np.mean(cers_320):.3f}",
        flush=True,
    )
    return {
        "engine": f"sherpa_streaming_zipformer_cpu_t{num_threads}",
        "peak_vram_mb": 0.0,
        "mean_cer_pad0": round(float(np.mean(cers_0)), 4),
        "mean_cer_pad320": round(float(np.mean(cers_320)), 4),
        "step_80ms_latency": step_stats,
        "flush_pad0_latency": summarize_ms(flush_0_ms),
        "flush_pad320_latency": summarize_ms(flush_320_ms),
        "hallucination_count": hallucinations,
        "full_records": full_records,
        "short_records": short_records,
        "mid_continuation_records": mid_records,
        "nonspeech_records": nonspeech_records,
    }


def run_part_sherpa(num_threads: int = 4) -> Dict[str, Any]:
    import sherpa_onnx

    zip_res = eval_streaming_zipformer(num_threads=num_threads)

    # SenseVoiceSmall INT8
    sv_dir = MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
    sv_model = _find_one(sv_dir, "model*.onnx")
    sv_tok = _find_one(sv_dir, "tokens.txt")
    sv_rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(sv_model),
        tokens=str(sv_tok),
        num_threads=num_threads,
        language="ja",
        use_itn=True,
        provider="cpu",
    )

    def _run_sv(wav: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        s = sv_rec.create_stream()
        s.accept_waveform(16000, wav)
        sv_rec.decode_stream(s)
        ms = (time.perf_counter() - t0) * 1000.0
        r = s.result
        return {
            "text": str(getattr(r, "text", "") or "").strip(),
            "emotion": str(getattr(r, "emotion", "") or ""),
            "event": str(getattr(r, "event", "") or ""),
            "lang": str(getattr(r, "lang", "") or ""),
            "latency_ms": ms,
        }

    sv_res = eval_offline_asr(f"sherpa_sensevoice_int8_cpu_t{num_threads}", _run_sv)

    # Moonshine Base JA Quantized (v2)
    ms_dir = MODELS_DIR / "moonshine-base-ja"
    ms_enc = _find_one(ms_dir, "encoder_model.*")
    ms_dec = _find_one(ms_dir, "decoder_model_merged.*")
    ms_tok = _find_one(ms_dir, "tokens.txt")
    ms_rec = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
        encoder=str(ms_enc),
        decoder=str(ms_dec),
        tokens=str(ms_tok),
        num_threads=num_threads,
        provider="cpu",
    )

    def _run_ms(wav: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        s = ms_rec.create_stream()
        s.accept_waveform(16000, wav)
        ms_rec.decode_stream(s)
        ms = (time.perf_counter() - t0) * 1000.0
        return {"text": str(getattr(s.result, "text", "") or "").strip(), "latency_ms": ms}

    ms_res = eval_offline_asr(f"sherpa_moonshine_base_ja_cpu_t{num_threads}", _run_ms)

    return {
        "sherpa_onnx_version": sherpa_onnx.__version__,
        "num_threads": num_threads,
        "zipformer_streaming": zip_res,
        "sensevoice_int8": sv_res,
        "moonshine_base_ja": ms_res,
    }


# ---------------------------------------------------------------------------
# Part 2: Baseline ROCmGPUWhisperEngine
# ---------------------------------------------------------------------------

def run_part_whisper() -> Dict[str, Any]:
    sys.path.insert(0, str(REPO_ROOT))
    import torch
    from duplex_kit.audio.streaming_ear import WhisperTimestampExtractor

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    asr = WhisperTimestampExtractor(
        model_size="small",
        device="cuda",
        compute_type="bfloat16",
        cpu_threads=8,
        language="ja",
    )
    gpu_eng = asr._get_gpu_whisper()
    assert gpu_eng is not None, "ROCmGPUWhisperEngine failed to initialize"

    def _run_wh(wav: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        txt, avg_lp = gpu_eng.transcribe_with_confidence(wav)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        return {"text": txt, "avg_logprob": round(avg_lp, 3), "latency_ms": ms}

    res = eval_offline_asr("baseline_rocm_whisper_small_bf16", _run_wh)
    res["peak_vram_mb"] = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
    print(f"  [Baseline Peak VRAM] {res['peak_vram_mb']} MB", flush=True)
    return res


# ---------------------------------------------------------------------------
# Part 3: YAMNet Audio Events Classifier
# ---------------------------------------------------------------------------

def run_part_yamnet() -> Dict[str, Any]:
    sys.path.insert(0, "/home/ayame/qwen3-asr")
    from audio_events import get_audio_event_classifier

    clf = get_audio_event_classifier()
    clf.warm_up()

    print("\n--- Evaluating YAMNet (CPU) ---", flush=True)

    def _run_ym(wav: np.ndarray) -> Dict[str, Any]:
        pcm16 = (np.clip(wav, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
        pred = clf.classify_pcm_s16le(pcm16, sample_rate=16000)
        return pred.as_payload()

    speech_records = []
    speech_lats = []
    for rel, _ in FULL_CORPUS[:5]:
        wav = load_wav_16k(REPO_ROOT / rel)
        p = _run_ym(wav)
        speech_lats.append(p["inference_ms"])
        speech_records.append({"file": Path(rel).name, **p})
        print(f"  [YAMNet Speech] {Path(rel).name:38s} | {p['inference_ms']:5.1f}ms | kind={p['kind']} ({p['confidence']:.2f}) top={p['events'][:2]}", flush=True)

    short_records = []
    for rel, tag in SHORT_CLIPS:
        wav = load_wav_16k(REPO_ROOT / rel)
        p = _run_ym(wav)
        short_records.append({"tag": tag, "file": Path(rel).name, **p})

    nonspeech_records = []
    for tag, wav in make_non_speech_clips():
        p = _run_ym(wav)
        nonspeech_records.append({"tag": tag, **p})
        print(f"  [YAMNet NonSp ] {tag:18s} | {p['inference_ms']:5.1f}ms | kind={p['kind']} ({p['confidence']:.2f}) top={p['events'][:3]}", flush=True)

    return {
        "engine": "yamnet_audioset_cpu",
        "speech_latency": summarize_ms(speech_lats),
        "speech_records": speech_records,
        "short_records": short_records,
        "nonspeech_records": nonspeech_records,
    }


def merge_reports() -> None:
    sherpa_p = OUT_DIR / "part_sherpa.json"
    whisper_p = OUT_DIR / "part_whisper.json"
    yamnet_p = OUT_DIR / "part_yamnet.json"

    report = {
        "sherpa": json.loads(sherpa_p.read_text(encoding="utf-8")) if sherpa_p.is_file() else None,
        "whisper_baseline": json.loads(whisper_p.read_text(encoding="utf-8")) if whisper_p.is_file() else None,
        "yamnet": json.loads(yamnet_p.read_text(encoding="utf-8")) if yamnet_p.is_file() else None,
    }
    out_p = OUT_DIR / "report.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ GATE 2 SUMMARY ================", flush=True)
    if report["whisper_baseline"]:
        wb = report["whisper_baseline"]
        print(f"  Baseline ROCm Whisper-small : CER={wb['mean_cer']:.3f} | Full med={wb['full_latency']['median_ms']:.1f}ms | Partial 2s={wb['partial_latency']['2.0s']['median_ms']:.1f}ms | VRAM={wb['peak_vram_mb']}MB | Halluc={wb['hallucination_count']}", flush=True)
    if report["sherpa"]:
        sh = report["sherpa"]
        zp = sh["zipformer_streaming"]
        sv = sh["sensevoice_int8"]
        ms = sh["moonshine_base_ja"]
        print(f"  Zipformer Streaming (CPU)   : CER(0/320)={zp['mean_cer_pad0']:.3f}/{zp['mean_cer_pad320']:.3f} | Step80ms med={zp['step_80ms_latency']['median_ms']:.2f}ms (RTF={zp['step_80ms_latency']['rtf_mean']:.3f}) | Flush={zp['flush_pad320_latency']['median_ms']:.2f}ms | VRAM=0MB | Halluc={zp['hallucination_count']}", flush=True)
        print(f"  SenseVoiceSmall INT8 (CPU)  : CER={sv['mean_cer']:.3f} | Full med={sv['full_latency']['median_ms']:.1f}ms | Partial 2s={sv['partial_latency']['2.0s']['median_ms']:.1f}ms | VRAM=0MB | Halluc={sv['hallucination_count']}", flush=True)
        print(f"  Moonshine Base JA (CPU)     : CER={ms['mean_cer']:.3f} | Full med={ms['full_latency']['median_ms']:.1f}ms | Partial 2s={ms['partial_latency']['2.0s']['median_ms']:.1f}ms | VRAM=0MB | Halluc={ms['hallucination_count']}", flush=True)
    if report["yamnet"]:
        ym = report["yamnet"]
        print(f"  YAMNet Audio Events (CPU)   : Speech med={ym['speech_latency']['median_ms']:.1f}ms | VRAM=0MB", flush=True)
    print(f"Saved merged report to {out_p}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["sherpa", "whisper", "yamnet", "merge"], required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.part == "sherpa":
        res = run_part_sherpa(num_threads=args.threads)
        (OUT_DIR / "part_sherpa.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.part == "whisper":
        res = run_part_whisper()
        (OUT_DIR / "part_whisper.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.part == "yamnet":
        res = run_part_yamnet()
        (OUT_DIR / "part_yamnet.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.part == "merge":
        merge_reports()


if __name__ == "__main__":
    main()
