#!/usr/bin/env python3
"""
Gate 3b Benchmark (Part 1 — 対策A):
Qwen3-TTS-12Hz-0.6B-Base on 12-sentence Japanese heteronym & hard-kanji corpus:
  1. qwen3_kanji_icl          : q2_icl_ctx25 (cs=4) with raw kanji
  2. qwen3_partial_kana_icl   : q2_icl_ctx25 (cs=4) with partial_kana (LLM reading assist)
  3. qwen3_full_kana_icl      : q2_icl_ctx25 (cs=4) with full_kana
  4. qwen3_partial_kana_bistream : q3_xvec Bi-streaming (cs=4, 3-char @ 40ms) with partial_kana
"""
import json
import sys
import time
from pathlib import Path
from typing import List

import torch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import bench_gate3_qwen3_tts as g3q
from faster_qwen3_tts import FasterQwen3TTS
from gate3b_corpus import HETERONYM_CORPUS

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3b_kanji_reading_bench"
g3q.WAV_DIR = OUT_DIR / "wavs" / "qwen3"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    speakers = g3q.load_speakers()
    model_dir = g3q.resolve_qwen3_dir()
    print(f"[Gate3b-Qwen3] Loading from {model_dir}...", flush=True)

    t0 = time.perf_counter()
    tts = FasterQwen3TTS.from_pretrained(
        model_dir,
        device="cuda",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        max_seq_len=2048,
        local_files_only=True,
    )
    tts.warmup(prefill_len=120)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[Gate3b-Qwen3] Loaded & HIP-graphed in {load_ms:.1f}ms", flush=True)

    # Warmup 1 ICL + 1 xvec
    spk = speakers["spk_bright_assistant"]
    for xvec in (False, True):
        for _ in tts.generate_voice_clone_streaming(
            text="テストです。",
            language="Japanese",
            ref_audio=spk["wav_path"],
            ref_text=spk["ref_text"],
            chunk_size=4,
            xvec_only=xvec,
            non_streaming_mode=False,
            append_silence=True,
            max_new_tokens=180,
        ):
            pass

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    runs: List[dict] = []

    # Suites 1-3: ICL (q2_icl_ctx25, cs=4) across kanji / partial_kana / full_kana
    for suite_name, field in (
        ("qwen3_kanji_icl", "kanji"),
        ("qwen3_partial_kana_icl", "partial_kana"),
        ("qwen3_full_kana_icl", "full_kana"),
    ):
        for item in HETERONYM_CORPUS:
            prompt = {
                "id": item["id"],
                "speaker": item["speaker"],
                "text": item[field],
            }
            res = g3q.run_standard_streaming(
                tts, speakers, prompt, chunk_size=4, xvec_only=False,
                ref_ctx_frames=25, save_wav=True, tag=suite_name,
            )
            res["canonical_kanji"] = item["kanji"]
            res["input_text"] = item[field]
            res["input_variant"] = field
            runs.append(res)
            print(
                f"[{suite_name}] {item['id']}: ttfa={res['ttfa_ms']}ms rtf={res['rtf']} len={res['audio_sec']}s",
                flush=True,
            )

    # Suite 4: Bi-streaming (q3_xvec, cs=4, 3-char @ 40ms) with partial_kana
    suite_bs = "qwen3_partial_kana_bistream"
    for item in HETERONYM_CORPUS:
        p_obj = {"id": item["id"], "speaker": item["speaker"], "text": item["partial_kana"]}
        sched = g3q._make_simulated_text_chunks(p_obj, is_bc_to_main=False)
        res = g3q.run_bistream_qwen3(
            tts, speakers, item["id"], item["speaker"], item["partial_kana"],
            sched, chunk_size=4, mode="xvec", tag=suite_bs,
        )
        res["canonical_kanji"] = item["kanji"]
        res["input_text"] = item["partial_kana"]
        res["input_variant"] = "partial_kana"
        runs.append(res)
        print(
            f"[{suite_bs}] {item['id']}: ttfa_tok={res['ttfa_from_first_token_ms']}ms "
            f"rtf={res['rtf']} len={res['audio_sec']}s",
            flush=True,
        )

    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    out_data = {
        "model_id": g3q.MODEL_ID,
        "load_and_warmup_ms": round(load_ms, 1),
        "idle_vram_mb": round(idle_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "runs": runs,
    }
    out_path = OUT_DIR / "qwen3b_results.json"
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate3b-Qwen3] Done! peak_vram={peak_vram_mb:.1f} MB -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
