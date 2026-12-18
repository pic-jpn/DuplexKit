#!/usr/bin/env python3
"""
Gate 1 Benchmark: Acoustic Turn Predictor (MaAI vap_jp / vap_bc_jp + Smart-Turn v3.2 CPU ONNX)

Benchmarks:
  Suite A: MaAI vap_jp / vap_bc_jp streaming speed, RTF, VRAM, and shared-CPC parity
           across CPU and ROCm GPU.
  Suite B: Smart-Turn v3.2 CPU ONNX latency (intra_op_num_threads=1,2,4) and Japanese
           EoT discrimination across complete, incomplete-cut, and backchannel audio
           at trailing silence 0..480ms.
  Suite C: Combined VAP + Smart-Turn v3.2 timeline replay on real full-duplex fixtures.

Usage (inside WSL2):
  export HSA_ENABLE_DXG_DETECTION=1
  export LD_LIBRARY_PATH="/opt/rocm/lib:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
  export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  /home/ayame/maai_talk_workspace/.venv/bin/python \
      "/mnt/d/Google Drive/DuplexKit/scripts/bench_gate1_turn_predictor.py"
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
MAAI_SRC = Path("/home/ayame/maai_talk_workspace/repos/MaAI/src")
if MAAI_SRC.exists() and str(MAAI_SRC) not in sys.path:
    sys.path.insert(0, str(MAAI_SRC))

SMART_TURN_MODEL_PATH = Path("/home/ayame/qwen3-asr/models/smart-turn-v3.2-cpu.onnx")
SMART_TURN_SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
CPC_MODEL_PATH = Path("/home/ayame/.cache/cpc/60k_epoch4-d0f474de.pt")
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate1_turn_predictor_bench"


# ---------------------------------------------------------------------------
# Audio helpers (16kHz mono float32)
# ---------------------------------------------------------------------------

def load_wav_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32")
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != 16000:
        t = torch.from_numpy(data).view(1, 1, -1)
        new_len = max(1, int(round(t.shape[-1] * 16000.0 / float(sr))))
        t = F.interpolate(t, size=new_len, mode="linear", align_corners=False)
        data = t.view(-1).numpy()
    return np.ascontiguousarray(data, dtype=np.float32)


def trim_silence_16k(wav: np.ndarray, thr: float = 0.008, pad_ms: int = 40) -> np.ndarray:
    abs_w = np.abs(wav)
    peak = float(abs_w.max()) if abs_w.size > 0 else 0.0
    if peak < 1e-4:
        return wav
    eff_thr = min(thr, max(0.003, peak * 0.05))
    idx = np.flatnonzero(abs_w >= eff_thr)
    if idx.size == 0:
        return wav
    pad = int(round(16000.0 * pad_ms / 1000.0))
    s = max(0, int(idx[0]) - pad)
    e = min(wav.shape[0], int(idx[-1]) + pad)
    return np.ascontiguousarray(wav[s:e], dtype=np.float32)


def tile_to_length(wav: np.ndarray, target_samples: int) -> np.ndarray:
    if wav.size >= target_samples:
        return np.ascontiguousarray(wav[:target_samples], dtype=np.float32)
    reps = int(np.ceil(target_samples / max(1, wav.size)))
    tiled = np.tile(wav, reps)[:target_samples]
    return np.ascontiguousarray(tiled, dtype=np.float32)


def summarize_ms(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(arr.max()), 3),
        "min_ms": round(float(arr.min()), 3),
    }


# ---------------------------------------------------------------------------
# MaAI helpers (direct model load + shared-CPC streaming)
# ---------------------------------------------------------------------------

def load_maai_pair(device: str, context_len_sec: float = 20.0, frame_rate: float = 10.0):
    from maai.model import _load_vap_model
    from maai.models.config import VapConfig

    conf_vap = VapConfig()
    conf_vap.frame_hz = float(frame_rate)
    conf_vap.context_limit = int(round(float(context_len_sec) * float(frame_rate)))
    conf_vap.encoder_type = "cpc"

    conf_bc = VapConfig()
    conf_bc.frame_hz = float(frame_rate)
    conf_bc.context_limit = int(round(float(context_len_sec) * float(frame_rate)))
    conf_bc.encoder_type = "cpc"

    vap, vap_variant = _load_vap_model(
        conf_vap,
        mode="vap",
        lang="jp",
        mono=False,
        mc=True,
        frame_rate=frame_rate,
        context_len_sec=context_len_sec,
        device=device,
        cpc_model=str(CPC_MODEL_PATH),
        model_type="normal",
        force_download=False,
    )
    bc, bc_variant = _load_vap_model(
        conf_bc,
        mode="bc",
        lang="jp",
        mono=False,
        mc=False,
        frame_rate=frame_rate,
        context_len_sec=context_len_sec,
        device=device,
        cpc_model=str(CPC_MODEL_PATH),
        model_type="normal",
        force_download=False,
    )
    return vap, vap_variant, bc, bc_variant


def trim_kv_cache(cache: Optional[dict], max_frames: int) -> Optional[dict]:
    if cache is None:
        return None
    trimmed: dict = {}
    for key, (k_list, v_list) in cache.items():
        trimmed[key] = (
            [t[..., -max_frames:, :] if isinstance(t, torch.Tensor) and t.dim() >= 3 else t for t in k_list],
            [t[..., -max_frames:, :] if isinstance(t, torch.Tensor) and t.dim() >= 3 else t for t in v_list],
        )
    return trimmed


def reset_vap_states(models: List[Any]) -> None:
    for m in models:
        for name in ("encoder1", "encoder2"):
            enc = getattr(m, name, None)
            if enc is not None and hasattr(enc, "reset_streaming_state"):
                enc.reset_streaming_state()


def make_chunk_windows(
    ch1_16k: np.ndarray,
    ch2_16k: np.ndarray,
    frame_rate: float = 10.0,
    pad_samples: int = 320,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    stride = int(round(16000.0 / frame_rate))
    n_steps = min(len(ch1_16k), len(ch2_16k)) // stride
    prev1 = np.zeros(pad_samples, dtype=np.float32)
    prev2 = np.zeros(pad_samples, dtype=np.float32)
    chunks: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_steps):
        s = i * stride
        e = s + stride
        w1 = np.concatenate([prev1, ch1_16k[s:e]])
        w2 = np.concatenate([prev2, ch2_16k[s:e]])
        prev1 = w1[-pad_samples:].copy()
        prev2 = w2[-pad_samples:].copy()
        chunks.append((w1, w2))
    return chunks


# ---------------------------------------------------------------------------
# Suite A: MaAI Speed, RTF, VRAM, and Shared-CPC Parity
# ---------------------------------------------------------------------------

def run_suite_a(ch1_22s: np.ndarray, ch2_22s: np.ndarray) -> Dict[str, Any]:
    print("\n=== [Suite A] MaAI vap_jp / vap_bc_jp Benchmark (200 steps @ 10Hz, 20 warmup) ===", flush=True)
    frame_rate = 10.0
    context_sec = 20.0
    max_cache_frames = int(round(frame_rate * context_sec)) - 1
    chunks = make_chunk_windows(ch1_22s, ch2_22s, frame_rate=frame_rate)
    assert len(chunks) >= 220, f"Need >=220 chunks, got {len(chunks)}"
    warmup_n = 20
    measure_n = 200
    eval_chunks = chunks[: warmup_n + measure_n]
    budget_ms = 1000.0 / frame_rate

    def _bench_mode(
        mode_name: str,
        device: str,
        use_bc: bool,
        shared_cpc: bool,
        use_bf16: bool = False,
    ) -> Dict[str, Any]:
        if device.startswith("cuda"):
            if not torch.cuda.is_available():
                return {"mode": mode_name, "status": "skipped_no_cuda"}
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        try:
            vap, vap_var, bc, bc_var = load_maai_pair(device=device, context_len_sec=context_sec, frame_rate=frame_rate)
            models = [vap, bc] if use_bc else [vap]
            if use_bf16 and device.startswith("cuda"):
                for m in models:
                    m.to(dtype=torch.bfloat16)
            reset_vap_states(models)

            vap_cache = None
            bc_cache = None
            step_times_ms: List[float] = []
            outputs_trace: List[Tuple[float, float, float, float]] = []

            target_dtype = torch.bfloat16 if (use_bf16 and device.startswith("cuda")) else torch.float32

            with torch.inference_mode():
                for idx, (w1, w2) in enumerate(eval_chunks):
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()

                    x1 = torch.from_numpy(w1).to(device=device, dtype=target_dtype).view(1, 1, -1)
                    x2 = torch.from_numpy(w2).to(device=device, dtype=target_dtype).view(1, 1, -1)

                    if not use_bc:
                        e1, e2 = vap.encode_audio(x1, x2)
                        out_v, vap_cache = vap.forward(e1, e2, cache=vap_cache)
                        vap_cache = trim_kv_cache(vap_cache, max_cache_frames)
                        p_now = float(out_v["p_now"][0])
                        p_fut = float(out_v["p_future"][0])
                        p_bc = 0.0
                        p_bc_det = 0.0
                    elif not shared_cpc:
                        e1, e2 = vap.encode_audio(x1, x2)
                        out_v, vap_cache = vap.forward(e1, e2, cache=vap_cache)
                        vap_cache = trim_kv_cache(vap_cache, max_cache_frames)

                        eb1, eb2 = bc.encode_audio(x1, x2)
                        out_b, bc_cache = bc.forward(eb1, eb2, cache=bc_cache)
                        bc_cache = trim_kv_cache(bc_cache, max_cache_frames)

                        p_now = float(out_v["p_now"][0])
                        p_fut = float(out_v["p_future"][0])
                        p_bc = float(out_b["p_bc"])
                        p_bc_det = float(out_b["p_bc_detect"])
                    else:
                        # Shared CPC backbone features (before model-specific downsample)
                        z1 = vap.encoder1.forward_shared(x1)
                        z2 = vap.encoder2.forward_shared(x2)

                        e1 = vap.encoder1.forward_specific(z1)
                        e2 = vap.encoder2.forward_specific(z2)
                        if hasattr(vap, "decrease_dimension"):
                            e1 = torch.relu(vap.decrease_dimension(e1))
                            e2 = torch.relu(vap.decrease_dimension(e2))
                        out_v, vap_cache = vap.forward(e1, e2, cache=vap_cache)
                        vap_cache = trim_kv_cache(vap_cache, max_cache_frames)

                        # VapGPT_bc expects channel swap (x1_bc = user = z2? Wait: verify against VapGPT_bc.encode_audio!)
                        # In VapGPT_bc.encode_audio(audio1, audio2): x1 = encoder1(audio2), x2 = encoder2(audio1).
                        eb1 = bc.encoder1.forward_specific(z2)
                        eb2 = bc.encoder2.forward_specific(z1)
                        if hasattr(bc, "decrease_dimension"):
                            eb1 = torch.relu(bc.decrease_dimension(eb1))
                            eb2 = torch.relu(bc.decrease_dimension(eb2))
                        out_b, bc_cache = bc.forward(eb1, eb2, cache=bc_cache)
                        bc_cache = trim_kv_cache(bc_cache, max_cache_frames)

                        p_now = float(out_v["p_now"][0])
                        p_fut = float(out_v["p_future"][0])
                        p_bc = float(out_b["p_bc"])
                        p_bc_det = float(out_b["p_bc_detect"])

                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    outputs_trace.append((p_now, p_fut, p_bc, p_bc_det))
                    if idx >= warmup_n:
                        step_times_ms.append(dt_ms)

            stats = summarize_ms(step_times_ms)
            rtf_mean = round(stats["mean_ms"] / budget_ms, 4)
            rtf_p95 = round(stats["p95_ms"] / budget_ms, 4)
            vram_mb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
                if device.startswith("cuda")
                else 0.0
            )
            res = {
                "mode": mode_name,
                "status": "ok",
                "device": device,
                "vap_variant": vap_var,
                "bc_variant": bc_var if use_bc else None,
                "shared_cpc": shared_cpc,
                "bf16": use_bf16,
                "budget_ms": budget_ms,
                **stats,
                "rtf_mean": rtf_mean,
                "rtf_p95": rtf_p95,
                "peak_vram_mb": vram_mb,
                "_trace": outputs_trace,
            }
            del vap, bc
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            return res
        except Exception as exc:
            return {"mode": mode_name, "status": f"error: {type(exc).__name__}: {exc}"}

    modes = [
        ("vap_cpu_10hz", "cpu", False, False, False),
        ("vap_bc_separate_cpu_10hz", "cpu", True, False, False),
        ("vap_bc_shared_cpc_cpu_10hz", "cpu", True, True, False),
        ("vap_gpu_10hz", "cuda", False, False, False),
        ("vap_bc_shared_cpc_gpu_10hz", "cuda", True, True, False),
        ("vap_bc_shared_cpc_gpu_bf16_10hz", "cuda", True, True, True),
    ]

    results: List[Dict[str, Any]] = []
    traces: Dict[str, List[Tuple[float, float, float, float]]] = {}
    for name, dev, use_bc, shared, bf16 in modes:
        r = _bench_mode(name, dev, use_bc, shared, bf16)
        if "_trace" in r:
            traces[name] = r.pop("_trace")
        results.append(r)
        if r["status"] == "ok":
            print(
                f"  {name:32s} | med={r['median_ms']:6.2f}ms p95={r['p95_ms']:6.2f}ms "
                f"| RTF={r['rtf_mean']:.3f} (p95 {r['rtf_p95']:.3f}) | VRAM={r['peak_vram_mb']:6.1f} MB",
                flush=True,
            )
        else:
            print(f"  {name:32s} | {r['status']}", flush=True)

    # Numerical parity checks
    parity: Dict[str, Any] = {}

    def _calc_diff(ref_key: str, tgt_key: str) -> Optional[Dict[str, float]]:
        if ref_key not in traces or tgt_key not in traces:
            return None
        a = np.asarray(traces[ref_key], dtype=np.float64)
        b = np.asarray(traces[tgt_key], dtype=np.float64)
        diff = np.abs(a - b)
        return {
            "max_abs_p_now": round(float(diff[:, 0].max()), 7),
            "max_abs_p_future": round(float(diff[:, 1].max()), 7),
            "max_abs_p_bc": round(float(diff[:, 2].max()), 7),
            "max_abs_p_bc_detect": round(float(diff[:, 3].max()), 7),
        }

    for key in ("vap_bc_shared_cpc_cpu_10hz", "vap_bc_shared_cpc_gpu_10hz", "vap_bc_shared_cpc_gpu_bf16_10hz"):
        d = _calc_diff("vap_bc_separate_cpu_10hz", key)
        if d is not None:
            parity[f"sep_cpu_vs_{key}"] = d
            print(f"  [Parity] sep_cpu vs {key}: {d}", flush=True)

    return {"modes": results, "parity": parity}


# ---------------------------------------------------------------------------
# Suite B: Smart-Turn v3.2 CPU ONNX Latency & Japanese EoT Accuracy
# ---------------------------------------------------------------------------

class LocalSmartTurnBench:
    SAMPLE_RATE = 16000
    WINDOW_SECONDS = 8
    WINDOW_SAMPLES = 16000 * 8

    def __init__(self, model_path: Path, intra_op_threads: int = 1):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        if not model_path.is_file():
            raise FileNotFoundError(f"Smart Turn model missing: {model_path}")
        actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        self.sha256_ok = (actual_sha == SMART_TURN_SHA256)

        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = int(intra_op_threads)
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.fe = WhisperFeatureExtractor(chunk_length=self.WINDOW_SECONDS)

    def predict(self, wav_16k: np.ndarray) -> Tuple[float, float]:
        t0 = time.perf_counter()
        audio = wav_16k
        if len(audio) > self.WINDOW_SAMPLES:
            audio = audio[-self.WINDOW_SAMPLES:]
        elif len(audio) < self.WINDOW_SAMPLES:
            audio = np.pad(audio, (self.WINDOW_SAMPLES - len(audio), 0))
        inputs = self.fe(
            audio,
            sampling_rate=self.SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=self.WINDOW_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        feats = np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)
        t_ort = time.perf_counter()
        outputs = self.session.run(None, {"input_features": feats})
        prob = max(0.0, min(1.0, float(outputs[0][0].item())))
        total_ms = (time.perf_counter() - t0) * 1000.0
        self.last_fe_ms = (t_ort - t0) * 1000.0
        self.last_ort_ms = (time.perf_counter() - t_ort) * 1000.0
        return prob, total_ms


def run_suite_b() -> Dict[str, Any]:
    print("\n=== [Suite B] Smart-Turn v3.2 CPU ONNX Latency & Japanese EoT Accuracy ===", flush=True)

    # 1. Thread sweep latency benchmark
    dummy_wav = np.zeros(16000 * 3, dtype=np.float32)
    thread_bench: Dict[str, Any] = {}
    sha_ok = False
    for nt in (1, 2, 4, 8):
        det = LocalSmartTurnBench(SMART_TURN_MODEL_PATH, intra_op_threads=nt)
        sha_ok = det.sha256_ok
        for _ in range(5):
            det.predict(dummy_wav)
        lat_ms = []
        fe_ms = []
        ort_ms = []
        for _ in range(30):
            _, ms = det.predict(dummy_wav)
            lat_ms.append(ms)
            fe_ms.append(det.last_fe_ms)
            ort_ms.append(det.last_ort_ms)
        st_sum = summarize_ms(lat_ms)
        st_sum["fe_median_ms"] = round(float(np.median(fe_ms)), 3)
        st_sum["ort_median_ms"] = round(float(np.median(ort_ms)), 3)
        thread_bench[f"threads_{nt}"] = st_sum
        print(
            f"  [Latency threads={nt}] med={st_sum['median_ms']:.2f}ms (fe={st_sum['fe_median_ms']:.2f}ms ort={st_sum['ort_median_ms']:.2f}ms) "
            f"p95={st_sum['p95_ms']:.2f}ms (sha256_ok={sha_ok})",
            flush=True,
        )

    # Pick fastest thread count for corpus eval
    best_nt = min((1, 2, 4, 8), key=lambda k: thread_bench[f"threads_{k}"]["median_ms"])
    det = LocalSmartTurnBench(SMART_TURN_MODEL_PATH, intra_op_threads=best_nt)
    det.predict(dummy_wav)

    complete_files = [
        REPO_ROOT / "eval_outputs/review_e2e_v2/01_normal_bright_assistant.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/02_zeroshot_clone_butler.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/03a_paralinguistic_gentle_response.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/03b_paralinguistic_cheerful_response.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/05_async_tool_call_weather.wav",
        REPO_ROOT / "eval_outputs/irodori_v4_bench/v41_small_mf_s4_short_clause.wav",
        REPO_ROOT / "eval_outputs/irodori_v4_bench/v41_small_mf_s4_mid_clause.wav",
        REPO_ROOT / "eval_outputs/irodori_v4_bench/v41_small_mf_s4_butler_clause.wav",
        REPO_ROOT / "eval_outputs/irodori_v4_bench/v41_small_mf_s4_kanji_hard.wav",
    ]
    backchannel_files = [
        REPO_ROOT / "eval_outputs/tts_candidates/qwen3_tts_fast/cs6_01_backchannel.wav",
        REPO_ROOT / "eval_outputs/tts_candidates/qwen3_tts_fast/cs6_02_reactive_filler.wav",
        REPO_ROOT / "eval_outputs/tts_candidates/miotts_v2_44k/MioTTS-0.6B_01_backchannel.wav",
        REPO_ROOT / "eval_outputs/tts_candidates/miotts_v2_44k/MioTTS-0.6B_02_reactive_filler.wav",
    ]

    silence_grid_ms = [0, 80, 160, 240, 320, 480]
    bc_silence_grid_ms = [80, 160, 240]

    complete_records: List[Dict[str, Any]] = []
    incomplete_records: List[Dict[str, Any]] = []
    backchannel_records: List[Dict[str, Any]] = []

    for p in complete_files:
        if not p.is_file():
            continue
        wav = trim_silence_16k(load_wav_16k(p), pad_ms=0)
        probs_by_sil: Dict[str, float] = {}
        for sil_ms in silence_grid_ms:
            sil_n = int(round(16000.0 * sil_ms / 1000.0))
            inp = np.concatenate([wav, np.zeros(sil_n, dtype=np.float32)]) if sil_n > 0 else wav
            prob, _ = det.predict(inp)
            probs_by_sil[str(sil_ms)] = round(prob, 4)
        complete_records.append({"file": p.name, "dur_sec": round(len(wav) / 16000.0, 3), "probs": probs_by_sil})

        # Multi-clause / mid-utterance cuts at 35%, 50%, 65%
        if len(wav) >= int(1.6 * 16000):
            for ratio in (0.35, 0.50, 0.65):
                cut_wav = wav[: int(len(wav) * ratio)]
                cut_probs: Dict[str, float] = {}
                for sil_ms in silence_grid_ms:
                    sil_n = int(round(16000.0 * sil_ms / 1000.0))
                    inp = np.concatenate([cut_wav, np.zeros(sil_n, dtype=np.float32)]) if sil_n > 0 else cut_wav
                    prob, _ = det.predict(inp)
                    cut_probs[str(sil_ms)] = round(prob, 4)
                incomplete_records.append(
                    {"file": f"{p.name}@{int(ratio*100)}%", "dur_sec": round(len(cut_wav) / 16000.0, 3), "probs": cut_probs}
                )

    for p in backchannel_files:
        if not p.is_file():
            continue
        wav = trim_silence_16k(load_wav_16k(p), pad_ms=0)
        bc_probs: Dict[str, float] = {}
        for sil_ms in bc_silence_grid_ms:
            sil_n = int(round(16000.0 * sil_ms / 1000.0))
            inp = np.concatenate([wav, np.zeros(sil_n, dtype=np.float32)]) if sil_n > 0 else wav
            prob, _ = det.predict(inp)
            bc_probs[str(sil_ms)] = round(prob, 4)
        backchannel_records.append({"file": p.name, "dur_sec": round(len(wav) / 16000.0, 3), "probs": bc_probs})

    def _agg_curve(recs: List[Dict[str, Any]], grid: List[int]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for sil in grid:
            vals = [r["probs"][str(sil)] for r in recs]
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            out[f"sil_{sil}ms"] = {
                "n": len(vals),
                "mean": round(float(arr.mean()), 4),
                "min": round(float(arr.min()), 4),
                "max": round(float(arr.max()), 4),
                "rate_ge_0.50": round(float((arr >= 0.50).mean()), 4),
                "rate_ge_0.65": round(float((arr >= 0.65).mean()), 4),
                "rate_ge_0.75": round(float((arr >= 0.75).mean()), 4),
            }
        return out

    complete_summary = _agg_curve(complete_records, silence_grid_ms)
    incomplete_summary = _agg_curve(incomplete_records, silence_grid_ms)
    bc_summary = _agg_curve(backchannel_records, bc_silence_grid_ms)

    print("  [Complete Utterances EoT Curve]", flush=True)
    for k, v in complete_summary.items():
        print(f"    {k:10s}: mean={v['mean']:.3f} (min={v['min']:.3f}) | thr>=0.50: {v['rate_ge_0.50']*100:5.1f}% | >=0.65: {v['rate_ge_0.65']*100:5.1f}% | >=0.75: {v['rate_ge_0.75']*100:5.1f}%", flush=True)
    print("  [Incomplete Mid-Cuts False-EoT Curve]", flush=True)
    for k, v in incomplete_summary.items():
        print(f"    {k:10s}: mean={v['mean']:.3f} (max={v['max']:.3f}) | fp>=0.50: {v['rate_ge_0.50']*100:5.1f}% | >=0.65: {v['rate_ge_0.65']*100:5.1f}% | >=0.75: {v['rate_ge_0.75']*100:5.1f}%", flush=True)
    print("  [Backchannel / Reactive Clips]", flush=True)
    for k, v in bc_summary.items():
        print(f"    {k:10s}: mean={v['mean']:.3f} | >=0.50: {v['rate_ge_0.50']*100:5.1f}%", flush=True)

    return {
        "sha256_ok": sha_ok,
        "best_threads": best_nt,
        "thread_latency": thread_bench,
        "complete_summary": complete_summary,
        "incomplete_summary": incomplete_summary,
        "backchannel_summary": bc_summary,
        "complete_records": complete_records,
        "incomplete_records": incomplete_records,
        "backchannel_records": backchannel_records,
    }


# ---------------------------------------------------------------------------
# Suite C: Combined VAP + Smart-Turn v3.2 Timeline Replay
# ---------------------------------------------------------------------------

def run_suite_c(best_threads: int) -> Dict[str, Any]:
    print("\n=== [Suite C] Combined VAP + Smart-Turn v3.2 Timeline Replay ===", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vap, _, bc, _ = load_maai_pair(device=device, context_len_sec=20.0, frame_rate=10.0)
    det = LocalSmartTurnBench(SMART_TURN_MODEL_PATH, intra_op_threads=best_threads)
    det.predict(np.zeros(16000, dtype=np.float32))

    frame_rate = 10.0
    max_cache_frames = int(round(frame_rate * 20.0)) - 1
    stride = 1600  # 100ms @ 16kHz

    def _replay_pair(ch1_16k: np.ndarray, ch2_16k: Optional[np.ndarray] = None) -> List[Dict[str, float]]:
        if ch2_16k is None:
            ch2_16k = np.zeros_like(ch1_16k)
        reset_vap_states([vap, bc])
        vap_cache = None
        bc_cache = None
        chunks = make_chunk_windows(ch1_16k, ch2_16k, frame_rate=frame_rate)
        rows: List[Dict[str, float]] = []
        with torch.inference_mode():
            for idx, (w1, w2) in enumerate(chunks):
                x1 = torch.from_numpy(w1).to(device=device, dtype=torch.float32).view(1, 1, -1)
                x2 = torch.from_numpy(w2).to(device=device, dtype=torch.float32).view(1, 1, -1)
                z1 = vap.encoder1.forward_shared(x1)
                z2 = vap.encoder2.forward_shared(x2)

                e1 = vap.encoder1.forward_specific(z1)
                e2 = vap.encoder2.forward_specific(z2)
                out_v, vap_cache = vap.forward(e1, e2, cache=vap_cache)
                vap_cache = trim_kv_cache(vap_cache, max_cache_frames)

                eb1 = bc.encoder1.forward_specific(z2)
                eb2 = bc.encoder2.forward_specific(z1)
                out_b, bc_cache = bc.forward(eb1, eb2, cache=bc_cache)
                bc_cache = trim_kv_cache(bc_cache, max_cache_frames)

                # Note: vad=[vad1, vad2] where ch1=user, ch2=system.
                vad_list = out_v["vad"]
                rows.append({
                    "t_sec": round((idx + 1) * 0.1, 2),
                    "vad_ch1": round(float(vad_list[0]), 4),
                    "vad_ch2": round(float(vad_list[1]), 4),
                    "p_now_0": round(float(out_v["p_now"][0]), 4),
                    "p_now_1": round(float(out_v["p_now"][1]), 4),
                    "p_future_0": round(float(out_v["p_future"][0]), 4),
                    "p_future_1": round(float(out_v["p_future"][1]), 4),
                    "p_bc": round(float(out_b["p_bc"]), 4),
                    "p_bc_detect": round(float(out_b["p_bc_detect"]), 4),
                })
        return rows

    # 1. Complete utterances with 800ms trailing silence -> EoT detection latency
    single_turn_files = [
        REPO_ROOT / "eval_outputs/review_e2e_v2/01_normal_bright_assistant.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/02_zeroshot_clone_butler.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/03a_paralinguistic_gentle_response.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/03b_paralinguistic_cheerful_response.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/05_async_tool_call_weather.wav",
    ]
    complete_eot_results: List[Dict[str, Any]] = []
    for p in single_turn_files:
        if not p.is_file():
            continue
        speech = trim_silence_16k(load_wav_16k(p), pad_ms=0)
        speech_end_sec = len(speech) / 16000.0
        # Pad 800ms silence
        full = np.concatenate([speech, np.zeros(int(0.8 * 16000), dtype=np.float32)])
        rows = _replay_pair(full)

        # Find first post-speech step where VAP p_future_1 (system next) >= 0.55 or SmartTurn@160ms/240ms >= 0.50
        post_rows = [r for r in rows if r["t_sec"] >= speech_end_sec]
        vap_shift_ms = None
        for r in post_rows:
            if r["p_future_1"] >= 0.55 or r["p_now_1"] >= 0.55:
                vap_shift_ms = round((r["t_sec"] - speech_end_sec) * 1000.0, 1)
                break

        st_160, _ = det.predict(np.concatenate([speech, np.zeros(int(0.16 * 16000), dtype=np.float32)]))
        st_240, _ = det.predict(np.concatenate([speech, np.zeros(int(0.24 * 16000), dtype=np.float32)]))
        # Fusion rule: EoT at 160ms if (st>=0.50 and vap_p_fut>=0.40) or st>=0.65; else check 240ms
        fused_ms = None
        row_at_160 = next((r for r in post_rows if (r["t_sec"] - speech_end_sec) >= 0.16), post_rows[-1] if post_rows else None)
        row_at_240 = next((r for r in post_rows if (r["t_sec"] - speech_end_sec) >= 0.24), post_rows[-1] if post_rows else None)
        if row_at_160 and ((st_160 >= 0.50 and row_at_160["p_future_1"] >= 0.40) or st_160 >= 0.65):
            fused_ms = 160.0
        elif row_at_240 and ((st_240 >= 0.50 and row_at_240["p_future_1"] >= 0.40) or st_240 >= 0.65):
            fused_ms = 240.0
        elif vap_shift_ms is not None:
            fused_ms = vap_shift_ms

        rec = {
            "file": p.name,
            "speech_sec": round(speech_end_sec, 3),
            "vap_shift_ms": vap_shift_ms,
            "st_160ms": round(st_160, 4),
            "st_240ms": round(st_240, 4),
            "vap_fut_at_200ms": row_at_160["p_future_1"] if row_at_160 else None,
            "fused_eot_ms": fused_ms,
        }
        complete_eot_results.append(rec)
        print(f"  [Complete EoT] {p.name:40s} | vap_shift={vap_shift_ms}ms | st160={st_160:.3f} st240={st_240:.3f} | fused={fused_ms}ms", flush=True)

    # 2. Simulated mid-sentence continuation pauses (cut at ~45%, insert 320ms and 560ms pause, resume)
    pause_hold_results: List[Dict[str, Any]] = []
    for p in single_turn_files[:3]:
        if not p.is_file():
            continue
        speech = trim_silence_16k(load_wav_16k(p), pad_ms=0)
        split_idx = int(len(speech) * 0.45)
        part1 = speech[:split_idx]
        part2 = speech[split_idx:]
        for pause_ms in (320, 560):
            pause_n = int(round(16000.0 * pause_ms / 1000.0))
            sim = np.concatenate([part1, np.zeros(pause_n, dtype=np.float32), part2, np.zeros(int(0.6 * 16000), dtype=np.float32)])
            rows = _replay_pair(sim)
            p1_end = len(part1) / 16000.0
            p2_start = (len(part1) + pause_n) / 16000.0
            pause_rows = [r for r in rows if p1_end <= r["t_sec"] <= p2_start]
            max_vap_fut = max((r["p_future_1"] for r in pause_rows), default=0.0)
            st_at_pause, _ = det.predict(np.concatenate([part1, np.zeros(min(pause_n, int(0.24 * 16000)), dtype=np.float32)]))
            false_eot = ((st_at_pause >= 0.50 and max_vap_fut >= 0.40) or st_at_pause >= 0.65)
            rec = {
                "file": p.name,
                "pause_ms": pause_ms,
                "max_vap_fut_in_pause": round(max_vap_fut, 4),
                "st_in_pause": round(st_at_pause, 4),
                "false_eot": bool(false_eot),
            }
            pause_hold_results.append(rec)
            print(f"  [Mid-Pause Hold] {p.name:36s} pause={pause_ms}ms | max_vap_fut={max_vap_fut:.3f} st={st_at_pause:.3f} | false_eot={false_eot}", flush=True)

    # 3. Long-story full-duplex mix files -> p_bc peaks & turn transitions
    mix_files = [
        REPO_ROOT / "eval_outputs/review_e2e_v2/06a_tired_empathy_mix.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/06b_cheerful_excitement_mix.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/06c_butler_persona_mix.wav",
        REPO_ROOT / "eval_outputs/review_e2e_v2/04b_full_duplex_barge_in_timeline_mix.wav",
    ]
    story_results: List[Dict[str, Any]] = []
    for p in mix_files:
        if not p.is_file():
            continue
        wav = load_wav_16k(p)
        rows = _replay_pair(wav)
        # Extract top local peaks of p_bc (separated by >= 1.5s)
        sorted_by_bc = sorted(rows, key=lambda r: r["p_bc"], reverse=True)
        bc_peaks: List[Dict[str, float]] = []
        for r in sorted_by_bc:
            if r["p_bc"] < 0.15:
                break
            if all(abs(r["t_sec"] - pk["t_sec"]) >= 1.5 for pk in bc_peaks):
                bc_peaks.append({"t_sec": r["t_sec"], "p_bc": r["p_bc"], "p_bc_detect": r["p_bc_detect"]})
            if len(bc_peaks) >= 5:
                break
        bc_peaks.sort(key=lambda x: x["t_sec"])
        max_bc = max((r["p_bc"] for r in rows), default=0.0)
        max_bc_det = max((r["p_bc_detect"] for r in rows), default=0.0)
        max_pfut_sys = max((r["p_future_1"] for r in rows), default=0.0)
        rec = {
            "file": p.name,
            "dur_sec": round(len(wav) / 16000.0, 2),
            "max_p_bc": round(max_bc, 4),
            "max_p_bc_detect": round(max_bc_det, 4),
            "max_p_future_1": round(max_pfut_sys, 4),
            "top_bc_peaks": bc_peaks,
        }
        story_results.append(rec)
        print(f"  [Story BC/Shift] {p.name:40s} | max_p_bc={max_bc:.3f} peaks={[(pk['t_sec'], pk['p_bc']) for pk in bc_peaks]}", flush=True)

    return {
        "complete_eot_results": complete_eot_results,
        "pause_hold_results": pause_hold_results,
        "story_results": story_results,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_mix = REPO_ROOT / "eval_outputs/review_e2e_v2/06a_tired_empathy_mix.wav"
    wav16 = load_wav_16k(src_mix)
    ch1_22s = tile_to_length(wav16, 16000 * 23)
    ch2_22s = np.zeros_like(ch1_22s)

    suite_a = run_suite_a(ch1_22s, ch2_22s)
    suite_b = run_suite_b()
    suite_c = run_suite_c(best_threads=suite_b["best_threads"])

    report = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "suite_a": suite_a,
        "suite_b": suite_b,
        "suite_c": suite_c,
    }
    out_path = OUT_DIR / "report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== Gate 1 Benchmark Complete. Report saved to {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
