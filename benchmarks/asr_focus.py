"""Paired ASR tests for short dialogue, explicit stops and accumulating audio."""
import argparse
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

import numpy as np
import torch

from benchmarks.asr_compare import distance, normalize
from benchmarks.suite.cases import TurnStep, UtteranceSegment, build_step_audio
from duplex_kit.audio.audio_utils import resample_24k_to_16k_antialias
from duplex_kit.audio.speech_cpp_asr import SpeechCppASR


PHRASES = {
    "bc": ["うん。", "うんうん。", "はい。", "へえ。", "そうそう。", "なるほど。", "そうですね。",
           "あ、そうなんだ。", "うんうん、なるほどね。", "おお、それいいね！"],
    "stop": ["ストップ！", "ちょっと待って！", "待ってください。", "止めて。", "やめてください。",
             "もういいです。", "そこまで。", "ストップ、そこまでで大丈夫だよ。", "一旦止めて。", "ちょっと待ってね。"],
    "other": ["待ってるよ。", "止めてと言われた。", "ストップってどういう意味？", "そこまでの道を教えて。",
              "もう少し詳しく。", "一言でまとめて。", "もっと短く話して。", "そのまま続けて。", "それいいね。", "大丈夫、続けて。"],
    "long": ["あ、ちょっと待って！別の質問なんだけど、東京から京都まで新幹線で何時間くらい？",
             "ノートパソコンを買いたいんだけど、軽くて電池が長持ちして、予算は15万円くらいでおすすめある？",
             "えーっと、明日の外出なんだけど、雨の日に便利な持ち物って何がありますか？",
             "今度友達と渋谷で夕食を食べようと思ってて、予算は1人5000円くらいなんだ。",
             "あ、日光がいいね！そこを詳しく教えて。", "ストップという言葉が出てきても、説明は最後まで続けてください。"],
}
STOP_REFERENCES = frozenset(normalize(text) for text in PHRASES["stop"])

def revision(prev, cur):
    for i, (a, b) in enumerate(zip(prev, cur)):
        if a != b:
            return len(prev) - i
    return max(0, len(prev) - len(cur))


def summarize(rows):
    results = {}
    for model in sorted({r["model"] for r in rows}):
        items = [r for r in rows if r["model"] == model]
        metrics = {}
        for kind in PHRASES:
            group = [r for r in items if r["kind"] == kind and r["final"]]
            if not group:
                continue
            metrics[kind] = dict(
                clips=len(group), exact=sum(r["errors"] == 0 for r in group),
                cer=round(sum(r["errors"] for r in group) / sum(r["chars"] for r in group), 4),
                empty=sum(r["empty"] for r in group), stops=sum(r["stop"] for r in group),
                missed_despite_supported_text=sum(r["ref_stop"] and not r["stop"] for r in group),
                p50_ms=round(float(np.median([r["ms"] for r in group])), 2),
                p95_ms=round(float(np.percentile([r["ms"] for r in group], 95)), 2),
            )
        partial = [r for r in items if r["kind"] == "long" and not r["final"]]
        updates = [r for r in items if r["kind"] == "long" and r["had_previous"]]
        if partial:
            metrics["incremental"] = dict(
                snapshots=len(partial), empty=sum(r["empty"] for r in partial),
                matching_prefix=sum(r["prefix_match"] for r in partial),
                revised=sum(r["changed"] > 0 for r in updates), updates=len(updates),
                p50_ms=round(float(np.median([r["ms"] for r in partial])), 2),
                p95_ms=round(float(np.percentile([r["ms"] for r in partial], 95)), 2),
            )
        for kind in ("stop", "other"):
            metrics[kind + "_early_stop"] = len({
                r["key"] for r in items if r["kind"] == kind and not r["final"] and r["stop"]
            })
        results[model] = metrics
    return results


def inputs(root):
    for kind, phrases in PHRASES.items():
        for index, ref in enumerate(phrases):
            for seed in (42, 73):
                step = TurnStep(trigger="after_idle", delay_sec=0,
                                segments=(UtteranceSegment(ref, seed=seed),))
                data = build_step_audio(step, root / "voices")
                pcm = resample_24k_to_16k_antialias(torch.from_numpy(data.pcm_i16.copy()).float() / 32768)
                yield dict(kind=kind, ref=ref, key=f"{kind}-{index}-{seed}", seed=seed), pcm.numpy()


def run(root, port):
    clients = {}
    for model, number in (("nemotron", 7860), ("cohere", port)):
        base = f"http://127.0.0.1:{number}/v1"
        with urlopen(base + "/models", timeout=5) as response:
            models = json.load(response)["data"]
        if not any(model in m["id"].lower() for m in models):
            raise ValueError(models)
        clients[model] = SpeechCppASR(endpoint_url=base + "/audio/transcriptions", language="ja")
    jobs = list(inputs(root))
    rng = random.Random(43)
    rng.shuffle(jobs)
    for client in clients.values():
        client.transcribe_pcm_f32(jobs[-1][1].tobytes(), 16000)
    with (root / "focus.jsonl").open("w", encoding="utf8") as log:
        for meta, pcm in jobs:
            prev = dict.fromkeys(clients, "")
            # Increasing prefixes from the same utterance, not a persistent ASR stream.
            ends = list(range(7680, len(pcm) - 3200, 7680)) if meta["kind"] != "bc" else []
            for end in ends + [len(pcm)]:
                audio = pcm[:end].tobytes()
                for model in rng.sample(list(clients), 2):
                    t0 = time.perf_counter()
                    text = clients[model].transcribe_pcm_f32(audio, 16000)
                    ms = (time.perf_counter() - t0) * 1000
                    hyp, ref = normalize(text), normalize(meta["ref"])
                    final = end == len(pcm)
                    row = dict(meta, model=model, text=text, final=final, ms=round(ms, 3),
                               sec=round(end / 16000, 3), stop=hyp in STOP_REFERENCES,
                               ref_stop=meta["kind"] == "stop", changed=revision(prev[model], hyp),
                               had_previous=bool(prev[model]), chars=len(ref), empty=not hyp,
                               errors=distance(ref, hyp) if final else None,
                               prefix_match=bool(hyp) and ref.startswith(hyp))
                    prev[model] = hyp
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
    for client in clients.values():
        client.close()
    rows = [json.loads(line) for line in (root / "focus.jsonl").read_text(encoding="utf8").splitlines()]
    (root / "summary.json").write_text(json.dumps(summarize(rows), indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--nano-port", type=int, default=7861)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run(args.out_dir, args.nano_port)
