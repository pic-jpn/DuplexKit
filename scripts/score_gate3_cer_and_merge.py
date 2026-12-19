#!/usr/bin/env python3
"""
Gate 3 Benchmark (Part 4): SenseVoiceSmall INT8 CER Scoring + Final Report Merge

Runs inside /home/ayame/universal_moshi_workspace/gate2_venv (CPU, 0 MB VRAM).
Merges:
  - qwen3_results.json
  - cosyvoice3_results.json
  - spk_sim_results.json
  - baseline Irodori-TTS-v4.1-Small-MF (eval_outputs/irodori_v4_bench/bench_report.json)
  - FireRedTTS-2 explicit RX 9060 XT VRAM exclusion record
into eval_outputs/gate3_bistream_tts_bench/report.json
"""
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import sherpa_onnx
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3_bistream_tts_bench"


def _resolve_repo_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (REPO_ROOT / p)
SV_DIR = Path("/home/ayame/universal_moshi_workspace/gate2_models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")
IRODORI_REPORT = REPO_ROOT / "eval_outputs" / "irodori_v4_bench" / "bench_report.json"

_PUNCT_STRIP_RE = re.compile(r"[\s、。，．・！？!?…ー〜,.「」『』（）()]+")

IRODORI_PROMPT_MAP = {
    "short_clause": "02_short_clause",
    "mid_clause": "03_mid_clause",
    "butler_clause": "04_butler_clause",
    "kanji_hard": "05_kanji_hard",
}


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


def normalize_ja(text: str) -> str:
    norm = unicodedata.normalize("NFKC", (text or "").strip())
    return _PUNCT_STRIP_RE.sub("", norm)


def char_error_rate(ref: str, hyp: str) -> float:
    r = normalize_ja(ref)
    h = normalize_ja(hyp)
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


def _find_one(directory: Path, pattern: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No match for {pattern} in {directory}")
    return matches[0]


def _stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": len(vals),
        "mean": round(float(arr.mean()), 3),
        "median": round(float(np.median(arr)), 3),
        "min": round(float(arr.min()), 3),
        "max": round(float(arr.max()), 3),
    }


def main() -> None:
    sv_model = _find_one(SV_DIR, "model*.onnx")
    sv_tok = _find_one(SV_DIR, "tokens.txt")
    sv_rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(sv_model),
        tokens=str(sv_tok),
        num_threads=4,
        language="ja",
        use_itn=True,
        provider="cpu",
    )

    def transcribe(wav_path: str) -> str:
        wav = load_wav_16k(_resolve_repo_path(wav_path))
        if len(wav) < 1600:
            return ""
        s = sv_rec.create_stream()
        s.accept_waveform(16000, wav)
        sv_rec.decode_stream(s)
        return str(getattr(s.result, "text", "") or "").strip()

    qwen_data = json.loads((OUT_DIR / "qwen3_results.json").read_text(encoding="utf-8"))
    cosy_data = json.loads((OUT_DIR / "cosyvoice3_results.json").read_text(encoding="utf-8"))
    spk_sim = json.loads((OUT_DIR / "spk_sim_results.json").read_text(encoding="utf-8"))

    # Load Irodori baseline rows (steps=4)
    irodori_rows = []
    if IRODORI_REPORT.exists():
        raw_ir = json.loads(IRODORI_REPORT.read_text(encoding="utf-8"))
        for row in raw_ir:
            if row.get("tag") == "v41_small_mf" and row.get("steps") == 4:
                wp = row.get("wav", "")
                hyp = transcribe(wp) if (wp and _resolve_repo_path(wp).exists()) else ""
                cer = char_error_rate(row["text"], hyp) if hyp or row["text"] else None
                irodori_rows.append({
                    "suite": "baseline_irodori_v41_small_mf_s4",
                    "prompt_id": IRODORI_PROMPT_MAP.get(row["prompt_id"], row["prompt_id"]),
                    "speaker": row["speaker"],
                    "text": row["text"],
                    "asr_hyp": hyp,
                    "cer": cer,
                    "speaker_cos_sim": spk_sim.get(wp),
                    "ttfa_ms": row["wall_ms"],
                    "total_wall_ms": row["wall_ms"],
                    "audio_sec": row["audio_sec"],
                    "rtf": row["rtf"],
                    "wav_path": wp,
                })

    # Score Qwen3-TTS & CosyVoice3 rows
    for dataset_name, data in (("qwen3", qwen_data), ("cosyvoice3", cosy_data)):
        for row in data.get("runs", []):
            wp = row.get("wav_path")
            if wp and _resolve_repo_path(wp).exists():
                hyp = transcribe(wp)
                row["asr_hyp"] = hyp
                row["cer"] = char_error_rate(row["text"], hyp)
                row["speaker_cos_sim"] = spk_sim.get(wp)
            else:
                row["asr_hyp"] = None
                row["cer"] = None
                row["speaker_cos_sim"] = None

    # Build per-suite summaries
    def summarize_suite(rows: List[dict], group_key: str, peak_vram_mb: Any) -> Dict[str, Any]:
        groups: Dict[str, List[dict]] = {}
        for r in rows:
            k = r.get(group_key, "default")
            if "script_type" in r:
                k = f"{k}_{r['script_type']}"
            groups.setdefault(k, []).append(r)

        out: Dict[str, Any] = {}
        for k, grp in groups.items():
            ttfa_vals = []
            for x in grp:
                val = x.get("ttfa_ms")
                if val is None:
                    val = x.get("ttfa_from_first_token_ms")
                if val is not None:
                    ttfa_vals.append(float(val))
            rtf_vals = [float(x["rtf"]) for x in grp if x.get("rtf") is not None]
            cer_vals = [float(x["cer"]) for x in grp if x.get("cer") is not None]
            sim_vals = [float(x["speaker_cos_sim"]) for x in grp if x.get("speaker_cos_sim") is not None]
            bc_rows = [x for x in grp if x.get("prompt_id") == "06_bc_to_main"]
            out[k] = {
                "num_runs": len(grp),
                "ttfa_ms": _stats(ttfa_vals),
                "rtf": _stats(rtf_vals),
                "cer": _stats(cer_vals),
                "speaker_cos_sim": _stats(sim_vals),
                "peak_vram_mb": peak_vram_mb,
                "bc_to_main": bc_rows[0] if bc_rows else None,
            }
        return out

    qwen_summary = summarize_suite(qwen_data["runs"], "suite", qwen_data.get("peak_vram_mb"))
    cosy_summary = summarize_suite(cosy_data["runs"], "suite", cosy_data.get("peak_vram_mb"))
    irodori_summary = summarize_suite(irodori_rows, "suite", None)

    final_report = {
        "gate": "Gate 3 — Bi-Streaming Zero-Shot TTS Benchmark",
        "targets": {
            "ttfa_ms": "<= 180",
            "rtf": "< 0.5",
            "peak_vram_mb": "<= 4500",
        },
        "excluded_candidates": [
            {
                "model_id": "FireRedTeam/FireRedTTS2",
                "reason": "Requires ~9,000 MB VRAM in bf16 (~14,000 MB fp32); on 16GB RX 9060 XT shared with Windows Vulkan LLM (~4,500-5,500 MB) this exceeds the <= 4,500 MB Gate 3 VRAM budget.",
            }
        ],
        "suite_summaries": {
            "baseline_irodori": irodori_summary,
            "qwen3_tts_0.6b": qwen_summary,
            "cosyvoice3_0.5b": cosy_summary,
        },
        "models": {
            "qwen3_tts_0.6b": qwen_data,
            "cosyvoice3_0.5b": cosy_data,
            "baseline_irodori_v41_small_mf_s4": {
                "runs": irodori_rows,
            },
        },
    }

    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate3-Merge] Saved final report -> {report_path}\n")

    print("=== Gate 3 Suite Comparison Summary ===")
    print(f"{'Suite':34s} | {'TTFA med':>9s} | {'RTF med':>8s} | {'CER mean':>9s} | {'SpkSim':>7s} | {'VRAM MB':>8s}")
    print("-" * 88)
    for cat_name in ("baseline_irodori", "qwen3_tts_0.6b", "cosyvoice3_0.5b"):
        for suite_name, s in final_report["suite_summaries"][cat_name].items():
            ttfa = s["ttfa_ms"]["median"]
            rtf = s["rtf"]["median"]
            cer = s["cer"]["mean"]
            sim = s["speaker_cos_sim"]["mean"]
            vram = s["peak_vram_mb"]
            print(
                f"{suite_name:34s} | "
                f"{(f'{ttfa:.1f}ms' if ttfa is not None else 'n/a'):>9s} | "
                f"{(f'{rtf:.3f}' if rtf is not None else 'n/a'):>8s} | "
                f"{(f'{cer:.3f}' if cer is not None else 'n/a'):>9s} | "
                f"{(f'{sim:.3f}' if sim is not None else 'n/a'):>7s} | "
                f"{(f'{vram:.0f}' if vram is not None else 'n/a'):>8s}"
            )


if __name__ == "__main__":
    main()
