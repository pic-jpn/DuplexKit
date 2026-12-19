#!/usr/bin/env python3
"""
Gate 3b Benchmark (Parts 3 & 4):
  --part spk_and_whisper     : ECAPA-TDNN speaker cosine similarity + faster-whisper-small
                               kana-biased ASR transcription (maai_talk_workspace/.venv)
  --part sensevoice_and_merge: SenseVoiceSmall INT8 ASR + CER + heteronym check +
                               merged report.json (gate2_venv)
"""
import argparse
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
from gate3b_corpus import BACKCHANNEL_ITEM, HETERONYM_CORPUS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3b_kanji_reading_bench"


def _resolve_repo_path(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else (REPO_ROOT / p))
MANIFEST_PATH = Path("/home/ayame/maai_talk_workspace/voices/voices_manifest.json")
WHISPER_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--Systran--faster-whisper-small/snapshots")
SV_DIR = Path("/home/ayame/universal_moshi_workspace/gate2_models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17")

_PUNCT_STRIP_RE = re.compile(r"[\s、。，．・！？!?…ー〜,.「」『』（）()]+")
WHISPER_KANA_PROMPT = (
    "すべてひらがなでかきおこしてください。"
    "からい、つらい、にんき、ひとけ、ついたち、いちにち、うおいちば、しじょう、なまもの、せいぶつがく、こうすいかくりつ、ふんいき。"
)


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio.astype(np.float32)
    n_out = max(1, int(round(len(audio) * dst_sr / src_sr)))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _load_wav(path: str, target_sr: int) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return np.ascontiguousarray(_resample_linear(wav, sr, target_sr), dtype=np.float32)


def _normalize_ja(text: str) -> str:
    return _PUNCT_STRIP_RE.sub("", unicodedata.normalize("NFKC", (text or "").strip()))


def _katakana_to_hiragana(text: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _char_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_ja(ref)
    h = _normalize_ja(hyp)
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


def run_spk_and_whisper() -> None:
    import torch
    from faster_whisper import WhisperModel

    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import bench_gate3_qwen3_tts as g3q
    from faster_qwen3_tts import FasterQwen3TTS

    qwen_data = json.loads((OUT_DIR / "qwen3b_results.json").read_text(encoding="utf-8"))
    mio_data = json.loads((OUT_DIR / "miotts_results.json").read_text(encoding="utf-8"))
    all_rows = qwen_data["runs"] + mio_data["runs"]

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ref_wav_path = manifest["spk_bright_assistant"]["wav_path"]

    print("[Gate3b-Score] Loading Qwen3-TTS ECAPA-TDNN for speaker similarity...", flush=True)
    tts = FasterQwen3TTS.from_pretrained(
        g3q.resolve_qwen3_dir(),
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=512,
        local_files_only=True,
    )
    m = tts.model.model
    ref_emb = m.extract_speaker_embedding(_load_wav(ref_wav_path, 24000), 24000).float()
    ref_emb = ref_emb / (ref_emb.norm() + 1e-8)

    sim_map: Dict[str, float] = {}
    with torch.inference_mode():
        for row in all_rows:
            wp = row["wav_path"]
            w24 = _load_wav(_resolve_repo_path(wp), 24000)
            if len(w24) < 3600:
                sim_map[wp] = 0.0
                continue
            emb = m.extract_speaker_embedding(w24, 24000).float()
            emb = emb / (emb.norm() + 1e-8)
            sim_map[wp] = round(float(torch.dot(emb, ref_emb).item()), 4)

    del tts, m
    torch.cuda.empty_cache()

    whisper_dir = next(d for d in sorted(WHISPER_SNAP_ROOT.iterdir()) if (d / "model.bin").exists())
    print(f"[Gate3b-Score] Loading faster-whisper-small (CPU int8) from {whisper_dir}...", flush=True)
    wm = WhisperModel(str(whisper_dir), device="cpu", compute_type="int8")

    whisper_map: Dict[str, str] = {}
    for row in all_rows:
        wp = row["wav_path"]
        w16 = _load_wav(_resolve_repo_path(wp), 16000)
        segs, _info = wm.transcribe(
            w16,
            language="ja",
            beam_size=5,
            initial_prompt=WHISPER_KANA_PROMPT,
            condition_on_previous_text=False,
        )
        whisper_map[wp] = "".join(s.text for s in segs).strip()

    (OUT_DIR / "spk_sim_results.json").write_text(json.dumps(sim_map, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "whisper_results.json").write_text(json.dumps(whisper_map, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate3b-Score] Saved speaker sim + whisper results ({len(all_rows)} WAVs)", flush=True)


def _check_heteronym(item: dict, sv_hyp: str, wh_hyp: str) -> str:
    """Classify reading outcome conservatively using dual ASR outputs."""
    sv_hira = _katakana_to_hiragana(_normalize_ja(sv_hyp))
    wh_hira = _katakana_to_hiragana(_normalize_ja(wh_hyp))
    exp = item["expected_reading"]
    wrong = item.get("wrong_reading")
    combined = f"{sv_hira} {wh_hira}"

    if wrong and wrong in combined and exp not in combined:
        return "misread_wrong_heteronym"
    if exp in combined:
        return "pass_expected_reading"
    # Check canonical kanji stem (first 2 chars of the target word) if ASR used kanji
    cer_sv = _char_error_rate(item["kanji"], sv_hyp)
    if cer_sv <= 0.12:
        return "pass_kanji_match"
    return "suspect_misread"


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


def run_sensevoice_and_merge() -> None:
    import sherpa_onnx

    sv_model = next(SV_DIR.glob("model*.onnx"))
    sv_tok = next(SV_DIR.glob("tokens.txt"))
    sv_rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(sv_model),
        tokens=str(sv_tok),
        num_threads=4,
        language="ja",
        use_itn=True,
        provider="cpu",
    )

    qwen_data = json.loads((OUT_DIR / "qwen3b_results.json").read_text(encoding="utf-8"))
    mio_data = json.loads((OUT_DIR / "miotts_results.json").read_text(encoding="utf-8"))
    sim_map = json.loads((OUT_DIR / "spk_sim_results.json").read_text(encoding="utf-8"))
    whisper_map = json.loads((OUT_DIR / "whisper_results.json").read_text(encoding="utf-8"))

    item_by_id = {x["id"]: x for x in HETERONYM_CORPUS + [BACKCHANNEL_ITEM]}

    def transcribe_sv(wp: str) -> str:
        w16 = _load_wav(_resolve_repo_path(wp), 16000)
        if len(w16) < 1600:
            return ""
        s = sv_rec.create_stream()
        s.accept_waveform(16000, w16)
        sv_rec.decode_stream(s)
        return str(getattr(s.result, "text", "") or "").strip()

    for dataset in (qwen_data, mio_data):
        for row in dataset["runs"]:
            wp = row["wav_path"]
            sv_hyp = transcribe_sv(wp)
            wh_hyp = whisper_map.get(wp, "")
            item = item_by_id[row["prompt_id"]]
            row["sensevoice_hyp"] = sv_hyp
            row["whisper_kana_hyp"] = wh_hyp
            row["sensevoice_cer"] = _char_error_rate(item["kanji"], sv_hyp)
            row["speaker_cos_sim"] = sim_map.get(wp)
            row["heteronym_check"] = _check_heteronym(item, sv_hyp, wh_hyp)

    suite_summaries: Dict[str, Any] = {}
    for model_tag, dataset in (("qwen3_0.6b", qwen_data), ("miotts_0.6b", mio_data)):
        groups: Dict[str, List[dict]] = {}
        for r in dataset["runs"]:
            groups.setdefault(r["suite"], []).append(r)
        for sname, grp in groups.items():
            # Heteronym accuracy across the 12 main sentences (excluding backchannel)
            het_rows = [x for x in grp if x["prompt_id"].startswith("h")]
            passed = sum(
                1 for x in het_rows
                if x["heteronym_check"] in ("pass_expected_reading", "pass_kanji_match")
            )
            ttfa_vals = [
                float(x["ttfa_ms"] if x.get("ttfa_ms") is not None else x["ttfa_from_first_token_ms"])
                for x in grp
            ]
            suite_summaries[sname] = {
                "model": model_tag,
                "num_runs": len(grp),
                "heteronym_pass": f"{passed}/{len(het_rows)}",
                "heteronym_pass_rate": round(passed / max(len(het_rows), 1), 3),
                "ttfa_ms": _stats(ttfa_vals),
                "rtf": _stats([float(x["rtf"]) for x in grp]),
                "sensevoice_cer": _stats([float(x["sensevoice_cer"]) for x in het_rows]),
                "speaker_cos_sim": _stats([float(x["speaker_cos_sim"]) for x in grp if x.get("speaker_cos_sim") is not None]),
                "peak_vram_mb": dataset["peak_vram_mb"],
            }

    report = {
        "gate": "Gate 3b — Japanese Heteronym & Kanji Reading Comparison (対策A vs 対策C)",
        "suite_summaries": suite_summaries,
        "models": {
            "qwen3_0.6b": qwen_data,
            "miotts_0.6b": mio_data,
        },
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate3b-Merge] Saved report -> {report_path}\n", flush=True)

    print("=== Gate 3b Suite Summary ===")
    print(f"{'Suite':30s} | {'HetPass':>7s} | {'CER mean':>8s} | {'TTFA med':>9s} | {'RTF med':>8s} | {'SpkSim':>7s} | {'VRAM MB':>8s}")
    print("-" * 93)
    for sname, s in suite_summaries.items():
        print(
            f"{sname:30s} | "
            f"{s['heteronym_pass']:>7s} | "
            f"{s['sensevoice_cer']['mean']:>8.3f} | "
            f"{s['ttfa_ms']['median']:>7.1f}ms | "
            f"{s['rtf']['median']:>8.3f} | "
            f"{s['speaker_cos_sim']['mean']:>7.3f} | "
            f"{s['peak_vram_mb']:>8.0f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", required=True, choices=("spk_and_whisper", "sensevoice_and_merge"))
    args = parser.parse_args()
    if args.part == "spk_and_whisper":
        run_spk_and_whisper()
    else:
        run_sensevoice_and_merge()


if __name__ == "__main__":
    main()
