"""VAD-segmented ReazonSpeech k2 transcriber for Full-Duplex-Bench-JA.

``reazonspeech-k2-asr`` v3.0.0 can drop earlier utterances when fed a 25-second
clip containing multi-second silence gaps all at once. This script splits the
model's audio channel (ch1) into voiced islands using a simple RMS VAD with
padding, transcribes each island independently with ReazonSpeech k2, rebases
character timestamps to the clip timeline, and writes standard fdbja jchat JSON.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from fdbja.asr._subword import (
    DEFAULT_BRIDGE_SECONDS,
    DEFAULT_CHAR_SECONDS,
    subwords_to_chars,
)
from fdbja.asr.base import validate_jchat
from fdbja.config import Config


def find_voiced_segments(
    audio: np.ndarray,
    sr: int,
    rms_thr: float = 0.004,
    frame_ms: float = 20.0,
    min_sil_s: float = 0.45,
    pad_s: float = 0.25,
    min_seg_s: float = 0.15,
) -> list[tuple[float, float]]:
    frame = max(1, int(sr * frame_ms / 1000.0))
    n = len(audio) // frame
    if n == 0:
        return []
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    voiced = rms >= rms_thr
    raw: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate(voiced):
        if v and start is None:
            start = i * frame / sr
        elif not v and start is not None:
            raw.append((start, i * frame / sr))
            start = None
    if start is not None:
        raw.append((start, n * frame / sr))

    # Merge segments separated by < min_sil_s
    merged: list[list[float]] = []
    for s, e in raw:
        if merged and s - merged[-1][1] < min_sil_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    dur = len(audio) / sr
    out: list[tuple[float, float]] = []
    for s, e in merged:
        if e - s < min_seg_s:
            continue
        ps = max(0.0, s - pad_s)
        pe = min(dur, e + pad_s)
        if out and ps < out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], pe))
        else:
            out.append((ps, pe))
    return out


def transcribe_segmented(
    model,
    rs_mod,
    pad_seconds: float,
    audio: np.ndarray,
    sr: int,
    speaker: str = "B",
) -> list[dict]:
    segs = find_voiced_segments(audio, sr)
    all_items: list[dict] = []
    for s, e in segs:
        chunk = audio[int(s * sr) : int(e * sr)]
        if len(chunk) < int(0.1 * sr):
            continue
        ret = rs_mod.transcribe(
            model,
            rs_mod.audio_from_numpy(chunk.astype(np.float32), sr),
            rs_mod.TranscribeConfig(verbose=False),
        )
        if not ret.subwords:
            continue
        items = subwords_to_chars(
            ((sw.token, sw.seconds - pad_seconds) for sw in ret.subwords),
            speaker=speaker,
            char_seconds=DEFAULT_CHAR_SECONDS,
            bridge_seconds=DEFAULT_BRIDGE_SECONDS,
            audio_duration=len(chunk) / sr,
        )
        for it in items:
            all_items.append(
                {
                    "speaker": it["speaker"],
                    "word": it["word"],
                    "start": round(s + it["start"], 3),
                    "end": round(s + it["end"], 3),
                }
            )
    all_items.sort(key=lambda x: (x["start"], x["end"]))
    return validate_jchat(all_items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--model", nargs="+", default=None)
    args = parser.parse_args()

    cfg = Config.load(args.config)
    eval_dir = cfg.eval_dir
    layout = cfg.layout()
    wanted = set(args.model) if args.model else None
    models = [m["name"] for m in cfg.models if wanted is None or m["name"] in wanted]

    import importlib

    rs = importlib.import_module("reazonspeech.k2.asr")
    pad_s = float(getattr(importlib.import_module("reazonspeech.k2.asr.transcribe"), "PAD_SECONDS", 0.0))
    model = rs.load_model(device="cpu")

    for task in cfg.tasks:
        gt_dir = os.path.dirname(os.path.join(eval_dir, layout["gt_json"].format(task=task, clip="_")))
        clips = sorted(os.path.splitext(f)[0] for f in os.listdir(gt_dir) if f.endswith(".json"))
        for mname in models:
            count = 0
            for clip in clips:
                wav_path = os.path.join(eval_dir, layout["model_wav"].format(task=task, model=mname, clip=clip))
                asr_path = os.path.join(eval_dir, layout["model_asr"].format(task=task, model=mname, clip=clip))
                if not os.path.exists(wav_path):
                    continue
                a, sr = sf.read(wav_path, dtype="float32")
                ch1 = a[:, 1] if a.ndim == 2 else a
                items = transcribe_segmented(model, rs, pad_s, ch1, sr, speaker="B")
                Path(asr_path).parent.mkdir(parents=True, exist_ok=True)
                with open(asr_path, "w", encoding="utf-8") as f:
                    json.dump(items, f, ensure_ascii=False)
                count += 1
            print(f"[{task}/{mname}] segmented-transcribed {count} clips")


if __name__ == "__main__":
    main()
