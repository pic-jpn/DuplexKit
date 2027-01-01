"""Automated metrics calculation, Pass/Fail scoring, and Markdown/JSON reporting."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .cases import CaseSpec, alternative_topic

# Only landmarks that distinguish the three destinations in the selection task.
_DESTINATION_CUES = {
    "箱根": ("強羅", "宮ノ下", "芦ノ湖", "大涌谷", "彫刻の森美術館", "仙石原"),
    "鎌倉": ("鶴岡八幡宮", "小町通り", "長谷寺", "由比ヶ浜", "高徳院", "北鎌倉"),
    "日光": ("東照宮", "華厳の滝", "中禅寺湖", "戦場ヶ原", "二荒山神社"),
}


@dataclass
class StepTimeline:
    step_index: int
    label: str
    trigger: str
    start_sec: float
    end_sec: float
    last_voiced_sec: Optional[float] = None
    heard: str = ""
    topic: str = ""
    user_text: str = ""
    pause_intervals_abs: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class AIResponseRecord:
    start_sec: float  # first voiced main-response frame received
    done_sec: float
    transcript: str
    was_interrupted: bool = False


@dataclass
class CaseRunRecord:
    case_id: str
    category: str
    title: str
    eagerness: str
    duration_sec: float
    steps: List[StepTimeline] = field(default_factory=list)
    asr_finals: List[Tuple[float, str]] = field(default_factory=list)
    user_overlaps: List[Tuple[float, str]] = field(default_factory=list)
    ai_responses: List[AIResponseRecord] = field(default_factory=list)
    ai_backchannels: List[Tuple[float, str]] = field(default_factory=list)
    barge_ins: List[float] = field(default_factory=list)
    trigger_errors: List[str] = field(default_factory=list)
    latency_events: List[Dict[str, Any]] = field(default_factory=list)
    spoken_parts: List[Tuple[float, str]] = field(default_factory=list)
    mix_wav: str = ""
    stereo_wav: str = ""


@dataclass
class CaseScore:
    case_id: str
    category: str
    title: str
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    failures: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


def _normalize_ja_num(text: str) -> str:
    return (
        (text or "")
        .replace("一九二八", "1928")
        .replace("１９２８", "1928")
        .replace("二時間", "2時間")
        .replace("２時間", "2時間")
        .replace("五百", "500")
        .replace("５００", "500")
        .replace("５０００", "5000")
    )


def score_case(spec: CaseSpec, rec: CaseRunRecord) -> CaseScore:
    checks: Dict[str, bool] = {}
    failures: List[str] = []
    metrics: Dict[str, Any] = {}

    checks["scenario_completed"] = not rec.trigger_errors and len(rec.steps) == len(spec.steps)
    if not checks["scenario_completed"]:
        failures.extend(rec.trigger_errors or ["Incomplete test scenario"])

    timings = []
    for i, step in enumerate(rec.steps):
        end = step.last_voiced_sec if step.last_voiced_sec is not None else step.end_sec
        limit = rec.steps[i + 1].start_sec if i + 1 < len(rec.steps) else float("inf")
        response = next((r for r in rec.ai_responses if end <= r.start_sec < limit), None)
        delay = None
        if response:
            kind = "reply"
            delay = round((response.start_sec - end) * 1000, 1)
        elif step.trigger == "during_ai_speech" and spec.expect_barge_in != "yield" and any(
            r.start_sec <= step.start_sec and r.done_sec >= end for r in rec.ai_responses
        ):
            kind = "continuation"
        elif any(step.start_sec <= r.start_sec < end <= r.done_sec for r in rec.ai_responses):
            kind = "early"
        else:
            kind = "missing"
        timings.append(dict(label=step.label, trigger=step.trigger, kind=kind, ttfa_ms=delay))
    metrics["turn_timings"] = timings
    final = timings[-1] if timings and checks["scenario_completed"] else None
    ttfa_ms = final["ttfa_ms"] if final else None
    missed_turn = any(t["kind"] == "missing" for t in timings)
    metrics["ttfa_kind"] = final["kind"] if final else "invalid"
    metrics["ttfa_ms"] = ttfa_ms
    metrics["missed_turn"] = missed_turn
    checks["no_missed_turn"] = not missed_turn
    if missed_turn:
        failures.append("No AI response received for one or more user turns")

    if spec.max_ttfa_ms is not None and ttfa_ms is not None:
        ok_ttfa = ttfa_ms <= spec.max_ttfa_ms
        checks["ttfa_within_budget"] = ok_ttfa
        if not ok_ttfa:
            failures.append(f"TTFA {ttfa_ms:.0f}ms > {spec.max_ttfa_ms:.0f}ms")

    # 2. Premature Cut-in (AI main response started strictly inside a user after_idle turn before end - 0.25s)
    premature_cut_ins = 0
    for st in rec.steps:
        if st.trigger != "after_idle":
            continue
        for r in rec.ai_responses:
            end = st.last_voiced_sec if st.last_voiced_sec is not None else st.end_sec
            if st.start_sec <= r.start_sec < end:
                premature_cut_ins += 1
    metrics["premature_cut_ins"] = premature_cut_ins
    if spec.max_premature_cut_ins is not None:
        ok_cut = premature_cut_ins <= spec.max_premature_cut_ins
        checks["no_premature_cut_in"] = ok_cut
        if not ok_cut:
            failures.append(f"Premature cut-ins={premature_cut_ins} (max {spec.max_premature_cut_ins})")

    # 3. Overlap / Barge-in handling & transition gap diagnostics (Category B & D2)
    overlap_steps = [st for st in rec.steps if st.trigger == "during_ai_speech"]
    if overlap_steps and len(rec.ai_responses) >= 2:
        metrics["steer_transition_gap_ms"] = round(
            max(0.0, (rec.ai_responses[1].start_sec - rec.ai_responses[0].done_sec) * 1000.0),
            1,
        )
        first_tr = (rec.ai_responses[0].transcript or "").strip()
        metrics["first_segment_ended_at_punct"] = bool(
            first_tr and first_tr[-1] in ("。", "！", "？", "!", "?", "、", "，", "…")
        )
    if spec.expect_barge_in is not None and overlap_steps:
        ov_st = overlap_steps[0]
        ov_barge_ins = [t for t in rec.barge_ins if (ov_st.start_sec - 0.1) <= t <= (ov_st.end_sec + 2.5)]
        metrics["overlap_barge_in_count"] = len(ov_barge_ins)
        if ov_barge_ins:
            metrics["yield_stop_latency_ms"] = round(max(0.0, (ov_barge_ins[0] - ov_st.start_sec) * 1000.0), 1)
        else:
            metrics["yield_stop_latency_ms"] = None

        if spec.expect_barge_in == "none":
            ok_ov = len(ov_barge_ins) == 0 and any(r.done_sec >= ov_st.end_sec for r in rec.ai_responses)
            checks["overlap_continue_no_barge_in"] = ok_ov
            if not ok_ov:
                failures.append(f"Expected CONTINUE (0 barge-ins), got barge_ins={ov_barge_ins}")
        elif spec.expect_barge_in == "yield":
            ok_ov = len(ov_barge_ins) >= 1
            checks["overlap_yield_triggered"] = ok_ov
            if not ok_ov:
                failures.append("Expected YIELD barge-in, but none triggered")
        elif spec.expect_barge_in == "steer_or_yield":
            # Either barge-in (YIELD) or a new/adapted response finishing after overlap
            ok_ov = len(ov_barge_ins) >= 1 or any(r.done_sec >= ov_st.end_sec + 0.5 for r in rec.ai_responses)
            checks["overlap_steer_or_yield"] = ok_ov
            if not ok_ov:
                failures.append("Expected STEER or YIELD adaptation after overlap")
        elif spec.expect_barge_in == "continue_or_steer":
            # Positive agreement should NOT cause a dead stop; AI should keep speaking or steer smoothly
            ai_active_after = any(r.done_sec >= ov_st.end_sec for r in rec.ai_responses)
            checks["overlap_agreement_smooth"] = ai_active_after
            if not ai_active_after:
                failures.append("AI stopped awkwardly after user agreement reaction")

    for step in overlap_steps:
        if step.topic:
            after = "".join(t for at, t in rec.spoken_parts if at > step.end_sec)
            evidence = {}
            for place in spec.steps[step.step_index].topics:
                matches = [cue for cue in (place, *_DESTINATION_CUES.get(place, ())) if cue in after]
                if matches:
                    evidence[place] = matches
            metrics["selection_evidence"] = evidence
            scenario = spec.steps[step.step_index]
            expected = {step.topic}
            if scenario.preference == "switch":
                expected = {alternative_topic(scenario, step.topic)}
            elif scenario.preference == "reject":
                expected = set(scenario.topics) - {step.topic}
            metrics["expected_topics"] = sorted(expected)
            checks["selected_topic"] = len(evidence) == 1 and set(evidence) <= expected
            if not checks["selected_topic"]:
                failures.append(f"Expected one of {sorted(expected)} after reaction, heard {after!r}")

    # 4. Backchannel metrics (Count, Diversity, Pause Alignment)
    bc_texts = [t for _, t in rec.ai_backchannels]
    bc_count = len(bc_texts)
    consec_dup = any(bc_texts[i] == bc_texts[i - 1] for i in range(1, len(bc_texts)))
    metrics["bc_count"] = bc_count
    metrics["bc_consecutive_dup"] = consec_dup
    metrics["bc_texts"] = bc_texts

    if spec.bc_min is not None:
        ok_bc_min = bc_count >= spec.bc_min
        checks["bc_min"] = ok_bc_min
        if not ok_bc_min:
            failures.append(f"Backchannel count {bc_count} < min {spec.bc_min}")
    if spec.bc_max is not None:
        ok_bc_max = bc_count <= spec.bc_max
        checks["bc_max"] = ok_bc_max
        if not ok_bc_max:
            failures.append(f"Backchannel count {bc_count} > max {spec.bc_max}")
    if bc_count >= 2:
        checks["bc_diversity"] = not consec_dup
        if consec_dup:
            failures.append(f"Consecutive duplicate backchannels: {bc_texts}")

    # Check if backchannels aligned with intentional pauses (within [p_start - 0.1, p_end + 0.65])
    if rec.ai_backchannels and rec.steps:
        all_pauses = [p for st in rec.steps for p in st.pause_intervals_abs]
        if all_pauses:
            aligned = 0
            for bc_t, _ in rec.ai_backchannels:
                if any((ps - 0.10) <= bc_t <= (pe + 0.65) for ps, pe in all_pauses):
                    aligned += 1
            metrics["bc_pause_aligned_ratio"] = round(aligned / len(rec.ai_backchannels), 2)

    # 5. Content, Fact Recall & Backchannel-Opener Echo Check (checked against the final AI response)
    raw_final_ai = rec.ai_responses[-1].transcript if rec.ai_responses else ""
    final_ai_text = _normalize_ja_num(raw_final_ai)
    metrics["final_ai_transcript"] = raw_final_ai
    if bc_texts and raw_final_ai:
        last_bc_clean = bc_texts[-1].strip(" ！!。、,…")
        metrics["bc_echoed_in_opener"] = bool(
            len(last_bc_clean) >= 3 and raw_final_ai.lstrip().startswith(last_bc_clean)
        )

    if overlap_steps and spec.steps[overlap_steps[0].step_index].reject_if_heard and rec.spoken_parts:
        final_ai_text = _normalize_ja_num("".join(
            t for at, t in rec.spoken_parts if at > overlap_steps[0].start_sec
        ))

    if spec.expected_keywords:
        hits = [kw for kw in spec.expected_keywords if _normalize_ja_num(kw) in final_ai_text]
        metrics["keyword_hits"] = hits
        metrics["keyword_hit_count"] = len(hits)
        need = max(1, spec.min_keyword_hits)
        ok_kw = len(hits) >= need
        checks["expected_keywords"] = ok_kw
        if not ok_kw:
            failures.append(f"Expected >= {need} of {list(spec.expected_keywords)}, got {hits} in {final_ai_text!r}")

    if spec.forbidden_keywords:
        bad_hits = [kw for kw in spec.forbidden_keywords if _normalize_ja_num(kw) in final_ai_text]
        metrics["forbidden_hits"] = bad_hits
        ok_forb = len(bad_hits) == 0
        checks["no_forbidden_keywords"] = ok_forb
        if not ok_forb:
            failures.append(f"Forbidden keywords appeared in final reply: {bad_hits}")

    if spec.check_unspoken_spoiler and overlap_steps:
        step = overlap_steps[0]
        pattern = spec.steps[step.step_index].wait_for_ai_transcript_regex
        # Include the audio actually emitted during the user's stop command.
        cutoff = next((t for t in rec.barge_ins if t >= step.start_sec), step.end_sec)
        spoken = "".join(t for at, t in rec.spoken_parts if at <= cutoff)
        named = set(re.findall(pattern, spoken))
        recalled = set(re.findall(pattern, final_ai_text))
        metrics["spoken_sites"] = sorted(named)
        metrics["recalled_sites"] = sorted(recalled)
        checks["spoken_only_recall"] = bool(named) and recalled == named
        if not checks["spoken_only_recall"]:
            failures.append(f"Spoken sites {sorted(named)}, recalled {sorted(recalled)}")

    passed = all(checks.values()) if checks else True
    return CaseScore(
        case_id=spec.case_id,
        category=spec.category,
        title=spec.title,
        passed=passed,
        checks=checks,
        failures=failures,
        metrics=metrics,
    )


def write_suite_reports(
    out_dir: Path,
    eagerness: str,
    records: List[CaseRunRecord],
    scores: List[CaseScore],
) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"

    total = len(scores)
    n_pass = sum(1 for s in scores if s.passed)
    samples = [
        t["ttfa_ms"] for score in scores if score.checks.get("scenario_completed")
        for t in score.metrics["turn_timings"]
        if t["trigger"] == "after_idle" and t["kind"] == "reply"
    ]
    stats = {f"p{q}": round(float(np.percentile(samples, q)), 1) if samples else None
             for q in (50, 90, 95)}
    payload = {
        "eagerness": eagerness,
        "summary": {
            "normal_ttfa_ms": {"count": len(samples), **stats},
            "total": total,
            "passed": n_pass,
            "failed": total - n_pass,
            "pass_rate": round(n_pass / max(1, total), 3),
        },
        "scores": [asdict(s) for s in scores],
        "records": [asdict(r) for r in records],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines: List[str] = [
        f"# DuplexKit Evaluation Suite Report (`eagerness={eagerness}`)",
        "",
        f"**Overall: {n_pass} / {total} PASS ({n_pass / max(1, total) * 100:.1f}%)**",
        "",
        f"Normal TTFA (ms, n={len(samples)}) — P50 {stats['p50']} / P90 {stats['p90']} / P95 {stats['p95']}",
        "",
        "| ID | Cat | Title | Result | TTFA (ms) | Cut-in | BC | Barge-in | Notes |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for s in scores:
        m = s.metrics
        res_str = "PASS" if s.passed else "FAIL"
        ttfa_s = f"{m['ttfa_ms']:.0f}" if m.get("ttfa_ms") is not None else m.get("ttfa_kind", "-")
        cut_s = str(m.get("premature_cut_ins", "-"))
        bc_s = str(m.get("bc_count", 0))
        bi_s = str(m.get("overlap_barge_in_count", "-"))
        note = "; ".join(s.failures) if s.failures else "OK"
        lines.append(f"| {s.case_id} | {s.category} | {s.title} | **{res_str}** | {ttfa_s} | {cut_s} | {bc_s} | {bi_s} | {note} |")

    lines.append("")
    lines.append("## Transcripts & Audio Files")
    rec_map = {r.case_id: r for r in records}
    for s in scores:
        r = rec_map.get(s.case_id)
        if r is None:
            continue
        lines.append(f"\n### {s.case_id}: {s.title} ({'PASS' if s.passed else 'FAIL'})")
        lines.append(f"- Mix WAV: `{r.mix_wav}` | Stereo WAV: `{r.stereo_wav}`")
        if r.ai_backchannels:
            bcs = ", ".join(f"@{t:.2f}s「{txt}」" for t, txt in r.ai_backchannels)
            lines.append(f"- AI Backchannels: {bcs}")
        if r.barge_ins:
            lines.append(f"- Barge-ins: {r.barge_ins}")
        timeline_lines: List[Tuple[float, int, str]] = []
        for t, txt in r.asr_finals:
            timeline_lines.append((t, 0, f"- `[{t:5.2f}s]` **USER**: {txt}"))
        for t, txt in r.user_overlaps:
            timeline_lines.append((t, 1, f"- `[{t:5.2f}s]` **USER (overlap)**: {txt}"))
        for t, txt in r.ai_backchannels:
            timeline_lines.append((t, 2, f"- `[{t:5.2f}s]` **AI (BC)**: {txt}"))
        for resp in r.ai_responses:
            timeline_lines.append(
                (resp.start_sec, 3, f"- `[{resp.start_sec:5.2f}s..{resp.done_sec:5.2f}s]` **AI**: {resp.transcript}")
            )
        timeline_lines.sort(key=lambda x: (x[0], x[1]))
        for _, _, tline in timeline_lines:
            lines.append(tline)

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
