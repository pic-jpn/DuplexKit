"""Join a single server run's DUPLEX_TTS_TIMING=1 events by turn and speculative epoch."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def events_from_log(path):
    decoder = json.JSONDecoder()
    for line in path.read_text(encoding="utf8").splitlines():
        for match in re.finditer(r"\[(Turn|TTS)-Timing\] ", line):
            row, _ = decoder.raw_decode(line[match.end():])
            if match[1] == "Turn" or (row["event"] == "sent" and "turn" in row):
                yield row


def delta(start, end):
    if start and end:
        return round((end["ns"] - start["ns"]) / 1e6, 2)
    return None


def analyze(events):
    groups = defaultdict(list)
    for item in sorted(events, key=lambda e: e["ns"]):
        groups[item["turn"]].append(item)
    turns, attempts = [], []
    for turn, rows in groups.items():
        def first(*names, spec=None):
            return next((r for r in rows if r["event"] in names and
                         (spec is None or r.get("spec") == spec)), None)

        commit = first("commit")
        sent = first("sent")
        voiced = {"ns": commit["voiced_ns"]} if commit and commit["voiced_ns"] else None
        used = commit["spec"] if commit else None
        for launch in (r for r in rows if r["event"] == "attempt"):
            spec = launch["spec"]
            ready = first("ready", spec=spec)
            candidate = first("candidate", spec=spec)
            invalid = first("invalidate", spec=spec)
            end = first("attempt_end", spec=spec)
            if spec == used:
                status = "used"
            elif invalid:
                status = invalid["reason"]
            elif commit and (not end or end["ns"] > commit["ns"]):
                status = "in_flight_at_commit"
            elif ready:
                status = "unused"
            else:
                status = "no_result"
            attempts.append(dict(turn=turn, spec=spec, status=status, ready=bool(ready),
                                 source=launch.get("source"), probe_age_frames=launch.get("probe_age_frames"),
                                 start_ms=delta(voiced, launch), generation_ms=delta(launch, candidate),
                                 preparation_ms=delta(candidate, ready), duration_ms=delta(launch, end),
                                 ready_wait_ms=delta(ready, commit) if spec == used else None,
                                 invalidated_ms=delta(launch, invalid)))
        if not commit:
            continue
        decision = next((r for r in reversed(rows) if r.get("action") == "SPEAK"
                         and r["ns"] <= commit["ns"]), None)
        silence = next((r for r in reversed(rows) if r["event"] == "silence"
                        and r["voiced_ns"] == commit["voiced_ns"]), None)
        probe = None
        if decision:
            probe = next((r for r in rows if r["event"] == "probe"
                          and r["frame"] == decision.get("frame")), None)
        clause = first("candidate", spec=used) if used is not None else first("bridge", "clause")
        token = first("token") if clause and clause["event"] == "clause" else None
        tail = [r for r in rows if voiced and voiced["ns"] < r["ns"] <= commit["ns"]]
        decisions = [r for r in tail if r["event"] == "decision"]
        silent_frames = {r["frame"] for r in tail if r["event"] == "probe" and r["silence"]}
        silent_decisions = [r for r in decisions if r["frame"] in silent_frames]
        launch = first("attempt", spec=used) if used is not None else None
        turns.append(dict(turn=turn, commit_ns=commit["ns"], spec=used,
                          probe_requests=sum(r["event"] == "probe" for r in tail),
                          decisions=len(decisions),
                          silent_decisions=len(silent_decisions),
                          first_silent_decision_ms=delta(voiced, silent_decisions[0]) if silent_decisions else None,
                          first_decision_ms=delta(voiced, decisions[0]) if decisions else None,
                          prefetch_start_ms=delta(voiced, launch),
                          reason=decision["reason"] if decision else "safety",
                          path=decision["event"] if decision else "safety",
                          silence_frames=commit["silence"], in_flight=commit["in_flight"],
                          first_silence_ms=delta(voiced, silence), silence_commit_ms=delta(silence, commit),
                          probe_ms=delta(probe, decision), decision_commit_ms=delta(decision, commit),
                          commit_ms=delta(voiced, commit), worker_ms=delta(commit, first("worker")),
                          first_output_ms=delta(commit, token), output_clause_ms=delta(token, clause),
                          commit_clause_ms=delta(commit, clause), clause_ms=delta(voiced, clause),
                          candidate_wait_ms=delta(clause, commit) if used is not None else None,
                          ready_wait_ms=delta(first("ready", spec=used), commit) if used is not None else None,
                          tts_ms=sent["tts_ms"] if sent else None, send_ms=delta(voiced, sent),
                          commit_send_ms=delta(commit, sent),
                          chars=clause["chars"] if clause else None,
                          waits=dict(Counter(r["reason"] for r in tail if r.get("action") == "WAIT"))))
    turns.sort(key=lambda t: t["commit_ns"])
    used_count = sum(a["status"] == "used" for a in attempts)
    return dict(turns=turns, attempts=attempts,
                summary=dict(commits=len(turns), sent=sum(t["send_ms"] is not None for t in turns),
                             attempted_turns=len({a["turn"] for a in attempts}),
                             attempts=len(attempts), ready=sum(a["ready"] for a in attempts),
                             frame_attempts=sum(a["source"] == "frame" for a in attempts),
                             frame_used=sum(a["source"] == "frame" and a["status"] == "used" for a in attempts),
                             used=used_count,
                             success_rate=used_count / len(attempts) if attempts else None,
                             coverage=used_count / len(turns) if turns else None,
                             outcomes=dict(Counter(a["status"] for a in attempts))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(events_from_log(args.out_dir / "api.log"))
    (args.out_dir / "turns.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["summary"])


if __name__ == "__main__":
    main()
