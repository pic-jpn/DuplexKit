#!/usr/bin/env python3
"""
Benchmark dena-ai/Irodori-TTS-v5-Small-PDD-2step & PDD-4step on ROCm (AMD Radeon RX 9060 XT).
Compares against existing Aratako/Irodori-TTS-v5-Small cases plus a short first-clause case
and a voice-design case, saving WAVs and JSON reports under eval_outputs/irodori_v5_pdd_bench/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("IRODORI_ATTENTION_BACKEND", "sdpa")
os.environ.setdefault("IRODORI_SDPA_CUDNN", "0")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")
os.environ.setdefault("MIOPEN_LOG_LEVEL", "3")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

sys.path.insert(0, "/home/ayame/Irodori-TTS-v5")

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "irodori_v5_pdd_bench"


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
BRIGHT_REF = "/home/ayame/maai_talk_workspace/voices/spk_bright_assistant.wav"
CALM_REF = "/home/ayame/maai_talk_workspace/voices/spk_calm_operator.wav"

VARIANTS = {
    "2step": ("dena-ai/Irodori-TTS-v5-Small-PDD-2step", 2),
    "4step": ("dena-ai/Irodori-TTS-v5-Small-PDD-4step", 4),
}


def wav_stats(arr, sr: int) -> dict:
    import numpy as np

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


def run_single_variant(
    variant: str,
    ref_wav_override: str | None = None,
    out_dir: Path = OUT_DIR,
    prefix: str = "",
) -> dict:
    import irodori_tts.checkpoint
    import irodori_tts.generation
    import soundfile as sf
    import torch
    from irodori_tts.inference_runtime import (
        InferenceRuntime,
        RuntimeKey,
        SamplingRequest,
        download_hf_checkpoint,
    )

    repo_id, steps = VARIANTS[variant]
    out_dir.mkdir(parents=True, exist_ok=True)

    class PDDModel(irodori_tts.checkpoint.TextToLatentRFDiT):
        """Holds one velocity head per sampling step in the output layer."""

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

    def pdd_schedule(num_steps: int) -> torch.Tensor:
        grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
        grid[0], grid[-1] = 1.0, 0.0
        return grid.float()[:: 128 // num_steps]

    @torch.inference_mode()
    def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x = initial_noise.float()
        context = model.project_context(conditions) if use_context_kv_cache else None
        times = pdd_schedule(steps).to(x.device)
        for i in range(steps):
            t = times[i].expand(x.shape[0]).to(model.dtype)
            out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
            velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
            x = x + (times[i + 1] - times[i]) * velocity
        return x.to(model.dtype)

    irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
    irodori_tts.generation.sample_euler_rf_cfg = sample_pdd

    print(f"[PDD-{variant}] Loading {repo_id} ...", flush=True)
    t0 = time.perf_counter()
    ckpt = download_hf_checkpoint(repo_id)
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

    # Warmup (populates ReferenceWavCache and ROCm kernels)
    if ref_wav_override:
        _ = rt.synthesize(SamplingRequest(text="[warm, friendly]こんにちは。", ref_wav=ref_wav_override, seed=42))
    else:
        _ = rt.synthesize(SamplingRequest(text="[warm, friendly]こんにちは。", ref_wav=BRIGHT_REF, seed=42))
        _ = rt.synthesize(SamplingRequest(text="[calm, polite]はい、承知いたしました。", ref_wav=CALM_REF, seed=42))
        _ = rt.synthesize(
            SamplingRequest(text="こんにちは。", voice_caption="落ち着いた低めの声の男性", seed=42)
        )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
    print(
        f"[PDD-{variant}] Loaded in {load_ms}ms | idle_vram={idle_vram_mb}MB | sr={rt.codec.sample_rate}",
        flush=True,
    )

    ref_bright = ref_wav_override or BRIGHT_REF
    ref_calm = ref_wav_override or CALM_REF
    cases = [
        ("first_clause_short", "[warm, friendly, conversational]そうなんですね、", ref_bright, None),
        ("short_reply_tagged", "[warm, friendly, conversational]そうなんですね、散歩、気持ちよさそうですね。", ref_bright, None),
        ("short_reply_plain", "そうなんですね、散歩、気持ちよさそうですね。", ref_bright, None),
        ("backchannel", "[warm, gentle]なるほど。", ref_bright, None),
        ("kanji_karai", "[warm, friendly, conversational]このカレーはとても辛いですね。いくつかおすすめのお店がありますよ。", ref_bright, None),
        ("kanji_kousui", "[calm, clear]明日の午後から降水確率が上がります。", ref_bright, None),
        ("kanji_nama", "[calm, gentle]真夏のお刺身は生物なので気をつけてくださいね。", ref_bright, None),
        ("butler", "[calm, polite, measured]本日はどのようなお茶のお時間を過ごされますか。それによって、おすすめのお菓子が変わってまいります。", ref_calm, None),
    ]
    if not ref_wav_override:
        cases.append(("voice_design_male", "こんにちは。今日もよろしくお願いします。", None, "落ち着いた低めの声の男性"))

    runs = []
    for case_id, text, ref_wav, voice_caption in cases:
        req = SamplingRequest(
            text=text,
            ref_wav=ref_wav,
            voice_caption=voice_caption,
            seed=123,
        )
        torch.cuda.synchronize()
        ts = time.perf_counter()
        res = rt.synthesize(req)
        torch.cuda.synchronize()
        wall_ms = round((time.perf_counter() - ts) * 1000.0, 1)

        wav_np = res.audio.squeeze().detach().float().cpu().numpy()
        stem = f"{prefix}pdd_{variant}__{case_id}.wav"
        wav_path = out_dir / stem
        sf.write(str(wav_path), wav_np, res.sample_rate)
        st = wav_stats(wav_np, res.sample_rate)
        rtf = round((wall_ms / 1000.0) / max(st["dur_sec"], 1e-6), 3)
        stages = {k: round(v * 1000.0, 1) for k, v in res.stage_timings}
        rec = {
            "variant": variant,
            "case": case_id,
            "steps": steps,
            "text": text,
            "voice_caption": voice_caption,
            "wall_ms": wall_ms,
            "rtf": rtf,
            "stage_timings_ms": stages,
            "wav": _to_repo_rel(wav_path),
            **st,
        }
        runs.append(rec)
        print(
            f"  [PDD-{variant}] {case_id:18s} | wall={wall_ms:6.1f}ms "
            f"(dur_pred={stages.get('predict_duration', 0):5.1f} rf={stages.get('sample_rf', 0):5.1f} dec={stages.get('decode_latent', 0):5.1f}) "
            f"| dur={st['dur_sec']:5.2f}s rtf={rtf:.3f} lead={st['lead_sil_ms']:5.1f}ms j25={st['j25']:2d} j10={st['j10']:3d}",
            flush=True,
        )

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    report = {
        "model": repo_id,
        "variant": variant,
        "steps": steps,
        "device": torch.cuda.get_device_name(0),
        "sample_rate": rt.codec.sample_rate,
        "load_ms": load_ms,
        "idle_vram_mb": idle_vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "runs": runs,
    }
    report_path = out_dir / f"{prefix}report_pdd_{variant}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PDD-{variant}] DONE peak_vram={peak_vram_mb}MB -> {report_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["2step", "4step", "both"], default="both")
    parser.add_argument("--ref-wav", default=None, help="Override reference WAV for all clone cases")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--prefix", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.variant == "both":
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {}
        for v in ("2step", "4step"):
            cmd = [sys.executable, __file__, "--variant", v, "--out-dir", str(out_dir), "--prefix", args.prefix]
            if args.ref_wav:
                cmd += ["--ref-wav", args.ref_wav]
            subprocess.run(cmd, check=True)
            summary[v] = json.loads((out_dir / f"{args.prefix}report_pdd_{v}.json").read_text(encoding="utf-8"))
        summary_path = out_dir / f"{args.prefix}report_summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[ALL DONE] Summary saved to {summary_path}", flush=True)
    else:
        run_single_variant(args.variant, ref_wav_override=args.ref_wav, out_dir=out_dir, prefix=args.prefix)


if __name__ == "__main__":
    main()
