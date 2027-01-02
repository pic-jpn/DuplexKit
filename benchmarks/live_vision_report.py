"""Join Windows GPU counter samples to measured Realtime turns, excluding warm-ups."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def summarize(events, samples):
    turns, gpu, groups = [], [], []
    for run in events:
        if run["warmup"]:
            continue
        tag = {"model": run["model"], "monitor": int(run["monitor"]), "question": run["question"] + 1}
        # Counter values reflect (previous sample, current sample]. Avoid intervals
        # crossing a reset, a model load, or the end of the previous response.
        within = []
        for prev, sample in zip(samples, samples[1:]):
            if run["start"] <= prev["time"] < sample["time"] <= run["end"]:
                if sample["appMiB"] <= sample["speechMiB"]:
                    raise ValueError("No inference process memory in GPU sample")
                if not 0 <= sample["peak"] <= 100:
                    print("Excluded invalid GPU sample", tag, sample["time"], sample["peak"])
                    continue
                within.append({**tag, "offset_ms": int(sample["time"] - run["start"]),
                               "interval_ms": int(sample["time"] - prev["time"]),
                               "peak_engine_pct": round(sample["peak"], 2),
                               "dedicated_MiB": round(sample["appMiB"], 2),
                               "speech_MiB": round(sample["speechMiB"], 2),
                               "adapter_MiB": round(sample["totalMiB"], 2)})
        if not within:
            raise ValueError(f"No matching counters: {tag}")
        gpu.extend(within)
        latency = run["ttfa_ms"]
        status = "timeout" if latency is None else "early" if latency < 0 else "ok"
        valid = [v for v in run["vision"] if v[2] and not v[3]]
        turns.append({
            **tag, "status":status, "ttfa_ms":latency, "duration_ms":run["end"]-run["start"],
            "gpu_samples":len(within), "gpu_avg_pct":round(mean(s["peak_engine_pct"] for s in within), 2),
            "gpu_peak_pct":max(s["peak_engine_pct"] for s in within),
            "dedicated_peak_MiB":max(s["dedicated_MiB"] for s in within),
            "adapter_peak_MiB":max(s["adapter_MiB"] for s in within),
            "image_sent":run["sent"], "vision_started":run["vision_started"],
            "vision_unreturned":run["vision_started"] - len(run["vision"]),
            "vision_returned":len(run["vision"]),
            "vision_nonempty_uninterrupted":len(valid),
            "vision_interrupted":sum(v[3] for v in run["vision"]),
            "vision_overlap":sum(v[0] < run["voice_end_ms"] and v[0]+v[1] > 1280 for v in run["vision"]),
            "observation_events":run["preemptions"], "agent_errors":len(run["errors"]),
            "max_output_gap_ms":run["output_gap_ms"], "max_send_gap_ms":run["send_gap_ms"],
            "asr":run["asr"], "reply":run["reply"]})
    for model in sorted({r["model"] for r in turns}):
        valid_pairs = {}
        for monitor in (0,1):
            def match(row):
                return row["model"] == model and row["monitor"] == monitor
            rows = list(filter(match,turns))
            g = list(filter(match,gpu))
            lat = {r["question"]: r["ttfa_ms"] for r in rows if r["status"] == "ok"}
            valid_pairs[monitor] = lat
            values = list(lat.values())
            started = sum(r["vision_started"] for r in rows)
            completed = sum(r["vision_nonempty_uninterrupted"] for r in rows)
            print(model,monitor,"ttfa",lat)
            groups.append({
                "model":model, "monitor":monitor, "turns":len(rows), "valid":len(lat),
                "early":sum(r["status"]=="early" for r in rows),
                "timeout":sum(r["status"]=="timeout" for r in rows),
                "median_ms":median(values) if values else None, "min_ms":min(values,default=None),
                "max_ms":max(values,default=None),
                "samples":len(g), "gpu_mean":round(mean(s["peak_engine_pct"] for s in g),1),
                "gpu_peak":max(s["peak_engine_pct"] for s in g),
                "vram_mean":round(mean(s["dedicated_MiB"] for s in g)/1024,2),
                "vram_peak":round(max(s["dedicated_MiB"] for s in g)/1024,2),
                "vision_started":started, "vision_completed":completed,
                "vision_completion_pct":round(100*completed/started,1) if started else None,
                "system_peak":round(max(s["adapter_MiB"] for s in g)/1024,2),
                "turns_with_vision":sum(bool(r["vision_nonempty_uninterrupted"]) for r in rows),
                "overlap_turns":sum(bool(r["vision_overlap"]) for r in rows),
                "errors":sum(r["agent_errors"] for r in rows),
                "gap":max(r["max_output_gap_ms"] for r in rows)})
        before, after = valid_pairs.values()
        pairs = [after[k]-before[k] for k in sorted(before.keys() & after.keys())]
        print(model,"paired difference",pairs,median(pairs) if pairs else None)
    return turns, gpu, groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("counters", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    events = [json.loads(line) for line in args.events.read_text(encoding="utf8").splitlines()]
    with args.counters.open(encoding="utf-8-sig") as f:
        samples = [{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    turns, gpu, stats = summarize(events, samples)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out/"turns.csv",turns)
    write_csv(args.out/"gpu.csv",gpu)
    write_csv(args.out/"summary.csv",stats)
    for item in stats:
        print(item)
