"""
Offline Calibration Helper for Streaming KV Model Profiles.

Feeds labeled evaluation WAV clips (complete turns, mid-turn pauses, backchannel overlaps,
and interrupt overlaps) to a running `streaming_kv_server.py` (or in-process `StreamingKVBrain`),
observes the model's raw P(W)/P(B)/P(S), delta_bw, and p_int distributions, and emits a
calibrated JSON profile usable via `--profile-json`.

Example:
    python scripts/calibrate_kv_profile.py \
        --server http://127.0.0.1:8080 \
        --complete-wav eval_outputs/demo_irodori_v5/user_clips/d2_concierge_q_v2.wav \
        --overlap-bc-wav eval_outputs/gate3b_kanji_reading_bench/wavs/miotts/miotts_kanji_01_backchannel.wav \
        --overlap-int-wav eval_outputs/demo_nextgen_l1/user_clips/d1_t4b_v2.wav \
        --out eval_outputs/calibrated_profile.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List
import wave

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from duplex_kit.runtime.streaming_kv_duplex import StreamingKVBrainClient


def load_wav_16k_f32(path: Path, target_sr: int = 16000) -> List[float]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    n = len(raw) // 2
    samples = [s / 32768.0 for s in struct.unpack(f"<{n}h", raw)]
    if ch > 1:
        samples = [sum(samples[i : i + ch]) / ch for i in range(0, len(samples), ch)]
    if sr != target_sr and len(samples) > 1:
        n_out = max(1, int(round(len(samples) * target_sr / sr)))
        scale = (len(samples) - 1) / max(1, n_out - 1)
        out = []
        for i in range(n_out):
            pos = i * scale
            lo = int(pos)
            hi = min(len(samples) - 1, lo + 1)
            frac = pos - lo
            out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
        samples = out
    return samples


def chunk_f32_b64(samples: List[float], chunk_size: int) -> List[str]:
    out = []
    for i in range(0, len(samples), chunk_size):
        seg = samples[i : i + chunk_size]
        raw = struct.pack(f"<{len(seg)}f", *seg)
        out.append(base64.b64encode(raw).decode("ascii"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate Streaming KV profile thresholds for a new model")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--complete-wav", action="append", default=[], help="WAV clip of complete user utterance")
    ap.add_argument("--overlap-bc-wav", action="append", default=[], help="WAV clip of user backchannel during AI speech")
    ap.add_argument("--overlap-int-wav", action="append", default=[], help="WAV clip of user interruption/topic-change")
    ap.add_argument("--out", required=True, help="Output calibrated profile JSON path")
    args = ap.parse_args()

    client = StreamingKVBrainClient(base_url=args.server)
    info = client.get_profile()
    sr = int(info.get("sample_rate", 16000))
    step_ms = int(info.get("step_ms", 400))
    chunk_samples = max(1, int(sr * step_ms / 1000))
    cal = dict(info.get("calibration", {}))

    end_ps_vals: List[float] = []
    mid_ps_vals: List[float] = []
    delta_bw_vals: List[float] = []
    bc_pint_vals: List[float] = []
    int_pint_vals: List[float] = []

    for wav_p in args.complete_wav:
        client.reset(persona_prompt="あなたは明るく親しみやすい日本語の音声対話AIです。")
        samples = load_wav_16k_f32(Path(wav_p), target_sr=sr)
        chunks = chunk_f32_b64(samples, chunk_samples)
        probs = []
        for b64 in chunks:
            res = client.turn_push_probe(b64)
            if res.get("probed"):
                probs.append(res)
        if probs:
            end_ps_vals.append(float(probs[-1]["p_s"]))
            for r in probs[:-1]:
                mid_ps_vals.append(float(r["p_s"]))
                delta_bw_vals.append(float(r["delta_bw"]))
        client.turn_cancel()

    for wav_p in args.overlap_bc_wav:
        client.overlap_begin(
            ai_spoken="日本の四季の魅力ですが、まず春は桜が美しく、",
            ai_remaining="夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
        )
        for b64 in chunk_f32_b64(load_wav_16k_f32(Path(wav_p), target_sr=sr), chunk_samples):
            res = client.overlap_push_probe(b64)
            if res.get("probed"):
                bc_pint_vals.append(float(res["p_int"]))
        client.overlap_end()

    for wav_p in args.overlap_int_wav:
        client.overlap_begin(
            ai_spoken="日本の四季の魅力ですが、まず春は桜が美しく、",
            ai_remaining="夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
        )
        for b64 in chunk_f32_b64(load_wav_16k_f32(Path(wav_p), target_sr=sr), chunk_samples):
            res = client.overlap_push_probe(b64)
            if res.get("probed"):
                int_pint_vals.append(float(res["p_int"]))
        client.overlap_end()

    if end_ps_vals:
        min_end = min(end_ps_vals)
        max_mid = max(mid_ps_vals) if mid_ps_vals else 0.3
        cal["speak_prob_threshold"] = round(max(0.45, min(0.90, 0.5 * (min_end + max_mid) + 0.10)), 3)
        cal["speak_prob_paused_threshold"] = round(max(0.30, cal["speak_prob_threshold"] - 0.22), 3)

    if delta_bw_vals:
        avg_dbw = sum(delta_bw_vals) / len(delta_bw_vals)
        cal["bc_delta_abs_min"] = round(avg_dbw - 1.2, 3)

    if bc_pint_vals and int_pint_vals:
        max_bc = max(bc_pint_vals)
        min_int = min(int_pint_vals)
        cal["overlap_int_threshold"] = round(max(0.10, min(0.65, 0.5 * (max_bc + min_int))), 3)

    out_payload: Dict[str, Any] = {
        "name": f"{info.get('profile', 'custom')}_calibrated",
        "calibration": cal,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Calibrate] saved calibrated profile to {out_path}")
    print(json.dumps(out_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
