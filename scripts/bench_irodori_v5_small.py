#!/usr/bin/env python3
"""
Benchmark Aratako/Irodori-TTS-v5-Small on ROCm (AMD Radeon RX 9060 XT):
  - Sweeps RF steps (40, 20, 12, 8) and CFG modes (independent vs alternating + sway).
  - Tests tagged vs plain delivery, backchannel, raw kanji reading (辛い/降水/生物), and zero-shot butler clone.
  - Records wall latency, stage timings, RTF, peak VRAM, waveform jumps (j25, j10), and saves WAVs.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("IRODORI_ATTENTION_BACKEND", "sdpa")
os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")

sys.path.insert(0, "/home/ayame/Irodori-TTS-v5")

import numpy as np
import soundfile as sf
import torch

from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    download_hf_checkpoint,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "irodori_v5_small_bench"


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
BRIGHT_REF = "/home/ayame/maai_talk_workspace/voices/spk_bright_assistant.wav"
CALM_REF = "/home/ayame/maai_talk_workspace/voices/spk_calm_operator.wav"


def wav_stats(arr: np.ndarray, sr: int) -> dict:
    x = np.asarray(arr, dtype=np.float32).reshape(-1)
    d = np.abs(np.diff(x)) if len(x) > 1 else np.array([0.0], dtype=np.float32)
    nz = np.where(np.abs(x) >= 0.008)[0]
    lead_ms = (int(nz[0]) / sr * 1000.0) if len(nz) else -1.0
    return {
        "dur_sec": round(len(x) / sr, 3),
        "max_abs": round(float(np.abs(x).max()) if len(x) else 0.0, 4),
        "rms": round(float(np.sqrt(np.mean(x**2))) if len(x) else 0.0, 5),
        "lead_sil_ms": round(lead_ms, 1),
        "j25": int((d > 0.25).sum()),
        "j10": int((d > 0.10).sum()),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ckpt = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
    key = RuntimeKey(
        checkpoint=ckpt,
        model_device="cuda",
        model_precision="bf16",
        codec_device="cuda",
        codec_precision="fp32",
    )
    rt = InferenceRuntime.from_key(key)
    rt.watermarker.model = None
    load_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Warmup both speakers (caches encoded DACVAE reference latents inside ReferenceWavCache)
    _ = rt.synthesize(
        SamplingRequest(
            text="[warm, friendly]こんにちは。",
            ref_wav=BRIGHT_REF,
            num_steps=12,
            cfg_guidance_mode="alternating",
            t_schedule_mode="sway",
            seed=42,
        )
    )
    _ = rt.synthesize(
        SamplingRequest(
            text="[calm, polite]はい、承知いたしました。",
            ref_wav=CALM_REF,
            num_steps=12,
            cfg_guidance_mode="alternating",
            t_schedule_mode="sway",
            seed=42,
        )
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
    print(f"[v5-Small] Loaded in {load_ms}ms | idle_vram={idle_vram_mb}MB | sr={rt.codec.sample_rate}", flush=True)

    configs = [
        ("s40_indep", 40, "independent", "linear", -1.0),
        ("s20_indep", 20, "independent", "linear", -1.0),
        ("s20_alt", 20, "alternating", "linear", -1.0),
        ("s12_alt_sway", 12, "alternating", "sway", -1.0),
        ("s08_alt_sway", 8, "alternating", "sway", -1.0),
    ]

    sweep_cases = [
        ("short_reply_tagged", "[warm, friendly, conversational]そうなんですね、散歩、気持ちよさそうですね。", BRIGHT_REF),
        ("kanji_karai", "[warm, friendly, conversational]このカレーはとても辛いですね。いくつかおすすめのお店がありますよ。", BRIGHT_REF),
        ("butler", "[calm, polite, measured]本日はどのようなお茶のお時間を過ごされますか。それによって、おすすめのお菓子が変わってまいります。", CALM_REF),
    ]

    extra_cases = [
        ("short_reply_plain", "そうなんですね、散歩、気持ちよさそうですね。", BRIGHT_REF, "s20_alt", 20, "alternating", "linear"),
        ("backchannel", "[warm, gentle]なるほど。", BRIGHT_REF, "s12_alt_sway", 12, "alternating", "sway"),
        ("kanji_kousui", "[calm, clear]明日の午後から降水確率が上がります。", BRIGHT_REF, "s20_alt", 20, "alternating", "linear"),
        ("kanji_nama", "[calm, gentle]真夏のお刺身は生物なので気をつけてくださいね。", BRIGHT_REF, "s20_alt", 20, "alternating", "linear"),
    ]

    runs = []
    for case_id, text, ref in sweep_cases:
        for cfg_name, steps, g_mode, t_mode, sway in configs:
            torch.cuda.synchronize()
            ts = time.perf_counter()
            res = rt.synthesize(
                SamplingRequest(
                    text=text,
                    ref_wav=ref,
                    num_steps=steps,
                    cfg_guidance_mode=g_mode,
                    t_schedule_mode=t_mode,
                    sway_coeff=sway,
                    seed=123,
                )
            )
            torch.cuda.synchronize()
            wall_ms = round((time.perf_counter() - ts) * 1000.0, 1)
            wav_np = res.audio.squeeze().detach().float().cpu().numpy()
            wav_path = OUT_DIR / f"{case_id}__{cfg_name}.wav"
            sf.write(str(wav_path), wav_np, res.sample_rate)
            st = wav_stats(wav_np, res.sample_rate)
            rtf = round((wall_ms / 1000.0) / max(st["dur_sec"], 1e-6), 3)
            stages = {k: round(v * 1000.0, 1) for k, v in res.stage_timings}
            rec = {
                "case": case_id,
                "config": cfg_name,
                "steps": steps,
                "cfg_mode": g_mode,
                "t_mode": t_mode,
                "text": text,
                "wall_ms": wall_ms,
                "rtf": rtf,
                "stage_timings_ms": stages,
                "wav": _to_repo_rel(wav_path),
                **st,
            }
            runs.append(rec)
            print(
                f"  {case_id:18s} | {cfg_name:12s} | wall={wall_ms:6.1f}ms dur={st['dur_sec']:5.2f}s rtf={rtf:.3f} lead={st['lead_sil_ms']:5.1f}ms j25={st['j25']:2d} j10={st['j10']:3d}",
                flush=True,
            )

    for case_id, text, ref, cfg_name, steps, g_mode, t_mode in extra_cases:
        torch.cuda.synchronize()
        ts = time.perf_counter()
        res = rt.synthesize(
            SamplingRequest(
                text=text,
                ref_wav=ref,
                num_steps=steps,
                cfg_guidance_mode=g_mode,
                t_schedule_mode=t_mode,
                sway_coeff=-1.0,
                seed=123,
            )
        )
        torch.cuda.synchronize()
        wall_ms = round((time.perf_counter() - ts) * 1000.0, 1)
        wav_np = res.audio.squeeze().detach().float().cpu().numpy()
        wav_path = OUT_DIR / f"{case_id}__{cfg_name}.wav"
        sf.write(str(wav_path), wav_np, res.sample_rate)
        st = wav_stats(wav_np, res.sample_rate)
        rtf = round((wall_ms / 1000.0) / max(st["dur_sec"], 1e-6), 3)
        stages = {k: round(v * 1000.0, 1) for k, v in res.stage_timings}
        rec = {
            "case": case_id,
            "config": cfg_name,
            "steps": steps,
            "cfg_mode": g_mode,
            "t_mode": t_mode,
            "text": text,
            "wall_ms": wall_ms,
            "rtf": rtf,
            "stage_timings_ms": stages,
            "wav": _to_repo_rel(wav_path),
            **st,
        }
        runs.append(rec)
        print(
            f"  {case_id:18s} | {cfg_name:12s} | wall={wall_ms:6.1f}ms dur={st['dur_sec']:5.2f}s rtf={rtf:.3f} lead={st['lead_sil_ms']:5.1f}ms j25={st['j25']:2d} j10={st['j10']:3d}",
            flush=True,
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    report = {
        "model": "Aratako/Irodori-TTS-v5-Small",
        "device": torch.cuda.get_device_name(0),
        "load_ms": load_ms,
        "idle_vram_mb": idle_vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "runs": runs,
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[v5-Small] DONE peak_vram={peak_vram_mb}MB -> {report_path}", flush=True)


if __name__ == "__main__":
    main()
