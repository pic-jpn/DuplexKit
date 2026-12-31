"""Run with python -m benchmarks.tts_latency --out-dir eval_outputs/tts_idle."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from duplex_kit.audio.tts_timing import profile_clause
from duplex_kit.config import load_config
from duplex_kit.tts.zero_shot_tts import SpeakerProfile, SpeechCppZeroShotTTSBackend, create_tts_backend


TEXTS = (
    "はい。",
    "東京です。",
    "京都がおすすめです。",
    "東京から京都までは新幹線で約二時間です。",
    "朝早く京都駅を出発して、清水寺を見学してから、祇園の街を散歩するのがおすすめです。",
    "朝早く京都駅を出発して、清水寺を見学してから、祇園の街を散歩するのがおすすめです。午後には嵐山の竹林を歩いて、渡月橋の近くでゆっくりとお茶を楽しむのも良いですね。",
)


def summary(rows):
    return {
        key: dict(zip(("p50", "p95"), np.percentile([row[key] for row in rows], [50, 95]).round(3).tolist()))
        for key in rows[0] if key.endswith("_ms") and all(row.get(key) is not None for row in rows)
    }


def summarize_live(path):
    """Join ready and sent by trace ID. Cancelled clauses may only have ready."""
    events = {}
    for line in path.read_text(encoding="utf8").splitlines():
        for fragment in line.split("[TTS-Timing] ")[1:]:
            row, _ = json.JSONDecoder().raw_decode(fragment)
            events.setdefault(row["id"], {})[row["event"]] = row
    ready = [pair["ready"] for pair in events.values() if "ready" in pair]
    sent = [pair["sent"] for pair in events.values() if "sent" in pair]
    first = [r for r in sent if r.get("first_clause") or r["source"] == "prefetch"]
    groups = {"ready": ready, "uncached": [r for r in ready if "headers_ms" in r], "sent": sent, "first": first}
    return {
        "groups": {k: dict(count=len(v), metrics=summary(v) if v else {}) for k, v in groups.items()},
        "first": first,
        "ready_without_sent": [key for key, pair in events.items() if "sent" not in pair],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--config")
    parser.add_argument("--live-log", type=Path, help="Summarize a DUPLEX_TTS_TIMING=1 server log only")
    args = parser.parse_args()
    if args.live_log:
        result = summarize_live(args.live_log)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "live_timing.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        return
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    cfg = load_config(args.config)
    backend = create_tts_backend(cfg)
    if not isinstance(backend, SpeechCppZeroShotTTSBackend) or backend.use_pcm_streaming:
        parser.error("Requires speech.cpp WAV synthesis")
    speaker = SpeakerProfile.from_reference(
        speaker_id=cfg.default_speaker_id, ref_wav_path=cfg.tts.resolved_ref_wav(), sample_rate=cfg.sample_rate
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    rng = random.Random(42)
    with (args.out_dir / "samples.jsonl").open("w", encoding="utf8") as log:
        def run(text, cached, iteration):
            with profile_clause("bench") as trace:
                wav = backend.synthesize_clause(text, speaker, use_cache=cached)
            if not wav.numel() or not torch.isfinite(wav).all() or not wav.abs().max():
                raise ValueError("Invalid TTS audio")
            row = dict(trace.data, iteration=iteration)
            if cached and iteration >= 0 and row["cache"] != "hit":
                raise RuntimeError("Unexpected cache eviction")
            if not cached:
                row["http_ms"] = sum(row[k + "_ms"] for k in ("send", "headers", "first_body", "body"))
                row["post_ms"] = sum(row[k + "_ms"] for k in ("decode", "resample", "tail", "normalize", "output"))
            log.write(json.dumps(row) + "\n")
            log.flush()
            if iteration >= 0:
                rows.append(row)

        for text in TEXTS:
            run(text, True, -1)
        for i in range(args.repeats):
            order = [(text, cache) for text in TEXTS for cache in (True, False)]
            rng.shuffle(order)
            for text, cache in order:
                run(text, cache, i)

    report = {"model": cfg.tts.model, "voice": cfg.tts.voice, "repeats": args.repeats, "groups": []}
    for text in TEXTS:
        for cache in ("off", "hit"):
            group = [r for r in rows if r["chars"] == len(text) and r["cache"] == cache]
            metrics = summary(group)
            report["groups"].append(dict(text=text, chars=len(text), cache=cache, metrics=metrics))
            print(len(text), cache, metrics["tts_ms"])
    (args.out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
