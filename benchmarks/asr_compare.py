"""Compare two local speech.cpp ASR servers on the same Japanese suite waveforms."""
import argparse
import json
from pathlib import Path
import random
import time
import unicodedata
from urllib.request import urlopen

import numpy as np
import torch

from benchmarks.suite.cases import ALL_CASES, build_step_audio
from benchmarks.suite.runner import reaction_variants
from duplex_kit.audio.audio_utils import resample_24k_to_16k_antialias
from duplex_kit.audio.speech_cpp_asr import SpeechCppASR
from duplex_kit.runtime.text_cues import is_explicit_stop


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower()
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def samples():
    seen = set()
    for case in ALL_CASES:
        for step in case.steps:
            for topic, variant in reaction_variants(step).items():
                ref = "".join(s.text for s in variant.segments)
                if ref in seen:
                    continue
                seen.add(ref)
                data = build_step_audio(variant, Path("eval_outputs/test_suite_voices"))
                pcm = resample_24k_to_16k_antialias(torch.from_numpy(data.pcm_i16.copy()).float() / 32768)
                yield case.case_id + "/" + step.label + topic, ref, pcm.numpy()


def summarize(rows):
    groups = {}
    for model in ("nemotron", "cohere"):
        full = [r for r in rows if r["model"] == model and r["kind"] == "full"]
        groups[model] = {}
        for name, group in {
            "full": full,
            "short": [r for r in full if r["sec"] < 3],
            "medium": [r for r in full if 3 <= r["sec"] < 10],
            "within_window": [r for r in full if r["sec"] <= 24],
            "prefix": [r for r in rows if r["model"] == model and r["kind"] == "2s"],
        }.items():
            if not group:
                continue
            p50, p95 = np.percentile([r["ms"] for r in group], [50, 95])
            metrics = dict(clips=len({r["case"] for r in group}), requests=len(group),
                           p50_ms=round(float(p50), 2), p95_ms=round(float(p95), 2))
            if name != "prefix":
                metrics["cer_pct"] = round(100 * sum(r["errors"] for r in group) /
                                           sum(r["chars"] for r in group), 3)
                metrics["exact"] = sum(r["errors"] == 0 and r["iteration"] == 0 for r in group)
            groups[model][name] = metrics
    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--nano-port", type=int, default=7861)
    parser.add_argument("--runtime", action="store_true", help="Use the production trimming and ASR window")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    clients = {}
    for model, port in [("nemotron", 7860), ("cohere", args.nano_port)]:
        base = f"http://127.0.0.1:{port}/v1"
        with urlopen(base + "/models", timeout=5) as response:
            meta = json.load(response)
        (args.out_dir / (model + ".json")).write_text(json.dumps(meta, indent=2), encoding="utf8")
        assert any(model in m["id"].lower() for m in meta["data"])
        clients[model] = SpeechCppASR(endpoint_url=base + "/audio/transcriptions", language="ja")
    data = list(samples())
    rng = random.Random(42)
    for client in clients.values():
        client._post_wav(client._encode_wav_bytes(data[0][2], 16000))
    rows = []
    with (args.out_dir / "samples.jsonl").open("w", encoding="utf8") as f:
        for iteration in range(args.repeats):
            jobs = [(k, ref, pcm, "full") for k, ref, pcm in data if not args.runtime or len(pcm) <= 24 * 16000]
            jobs += [(k, None, pcm[:32000], "2s") for k, ref, pcm in data if len(pcm) > 48000]
            rng.shuffle(jobs)
            for key, ref, pcm, kind in jobs:
                wav = SpeechCppASR._encode_wav_bytes(pcm, 16000)
                for model in rng.sample(list(clients), 2):
                    start = time.perf_counter()
                    if args.runtime:
                        text = clients[model].transcribe_pcm_f32(pcm.tobytes(), 16000)
                    else:
                        text = clients[model]._post_wav(wav)
                    ms = (time.perf_counter() - start) * 1000
                    row = dict(model=model, case=key, kind=kind, iteration=iteration, sec=len(pcm)/16000,
                               ms=round(ms, 3), ref=ref, text=text, stop=is_explicit_stop(text))
                    if ref:
                        row.update(chars=len(normalize(ref)), errors=distance(normalize(ref), normalize(text)))
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
    for client in clients.values():
        client.close()
    (args.out_dir / "summary.json").write_text(json.dumps(summarize(rows), indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
