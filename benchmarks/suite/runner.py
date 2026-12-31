"""Event-driven full-duplex WebSocket evaluation runner for DuplexKit.

Usage:
    python -m benchmarks.suite --eagerness medium
    python -m benchmarks.suite --category B --eagerness high
    python -m benchmarks.suite --case A1 B4 C1 D1
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import asyncio
import base64
import json
from pathlib import Path
import re
import time
from typing import List, Optional, Tuple

import numpy as np

from .cases import (
    ALL_CASES,
    CASES_BY_ID,
    DEFAULT_TTS_URL,
    WIRE_SR,
    CaseSpec,
    TurnStep,
    build_step_audio,
    write_wav_pcm16,
)
from .scorer import (
    AIResponseRecord,
    CaseRunRecord,
    CaseScore,
    StepTimeline,
    score_case,
    write_suite_reports,
)

CHUNK_MS = 80
CHUNK_SAMPLES = int(WIRE_SR * CHUNK_MS / 1000)  # 1,920 samples


def reaction_variants(step: TurnStep) -> dict[str, TurnStep]:
    if not step.topics:
        return {"": step}
    return {
        topic: replace(step, segments=tuple(
            replace(seg, text=seg.text.format(topic=topic)) for seg in step.segments
        ))
        for topic in step.topics
    }


def match_reaction(step: TurnStep, spoken: str) -> Optional[str]:
    if step.topics:
        match = re.search("|".join(map(re.escape, step.topics)), spoken)
        return match.group() if match else None
    return "" if re.search(step.wait_for_ai_transcript_regex, spoken) else None


def voiced(pcm: np.ndarray) -> bool:
    # Same normalized RMS threshold as the default input VAD.
    return bool(pcm.size and np.mean(pcm.astype(np.float32) ** 2) >= (32768 * 0.007) ** 2)


def is_yield_fade(start: float, transcript: str, frame_count: int, barge_ins: List[float]) -> bool:
    # YIELD closes the original response before sending its single fade-out frame.
    # Keep it in the recording, but do not count it as an answer to the interruption.
    return bool(barge_ins and not transcript and frame_count == 1
                and 0 <= round(start, 3) - barge_ins[-1] <= CHUNK_MS / 1000)


async def run_case(
    spec: CaseSpec,
    ws_url: str,
    tts_url: str,
    voice_cache_dir: Path,
    out_dir: Path,
    eagerness: str,
    force_regen: bool = False,
) -> Tuple[CaseRunRecord, CaseScore]:
    import aiohttp

    # 1. Pre-synthesize all male-voice steps before opening WS so real-time pacing is exact
    synth_steps = [
        {key: (variant, build_step_audio(variant, cache_dir=voice_cache_dir,
                                         tts_url=tts_url, force_regen=force_regen))
         for key, variant in reaction_variants(step).items()}
        for step in spec.steps
    ]
    trigger_errors = []
    latency_events = []
    spoken_parts = []

    asr_finals: List[Tuple[float, str]] = []
    user_overlaps: List[Tuple[float, str]] = []
    ai_responses: List[AIResponseRecord] = []
    ai_backchannels: List[Tuple[float, str]] = []
    barge_ins: List[float] = []
    ai_chunks: List[Tuple[float, np.ndarray]] = []
    user_chunks: List[Tuple[float, np.ndarray]] = []
    step_timelines: List[StepTimeline] = []

    # Live state shared between send_loop and recv_loop
    state = {
        "ai_turn_audio_start": None,  # float | None: first main-response audio delta of current AI turn
        "ai_last_audio_ts": 0.0,
        "ai_done_count": 0,
        "main_frames": 0,
        "in_main_response": False,
        "active_ai_start_ts": None,
        "active_transcript_parts": [],
        "done": False,
    }

    async with (
        aiohttp.ClientSession() as client,
        client.ws_connect(ws_url, max_msg_size=16 * 1024 * 1024) as ws,
    ):
        try:
            await asyncio.wait_for(ws.receive_str(), timeout=10.0)
        except asyncio.TimeoutError:
            pass

        await ws.send_str(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "voice": "spk_bright_assistant",
                        "turn_detection": {"type": "semantic_vad", "eagerness": eagerness},
                        "duplex": {"server_aec": False},
                    },
                }
            )
        )
        t_setup = time.monotonic() + 20.0
        while time.monotonic() < t_setup:
            raw = await asyncio.wait_for(ws.receive_str(), timeout=max(0.1, t_setup - time.monotonic()))
            if json.loads(raw).get("type") == "session.updated":
                break

        t0 = time.monotonic()
        silence_chunk = np.zeros(CHUNK_SAMPLES, dtype=np.int16)
        silence_b64 = base64.b64encode(silence_chunk.tobytes()).decode("ascii")
        frame_counter = 0

        async def _send_frame(pcm_i16: Optional[np.ndarray]) -> float:
            nonlocal frame_counter
            target_t = frame_counter * (CHUNK_MS / 1000.0)
            dt = target_t - (time.monotonic() - t0)
            if dt > 0:
                await asyncio.sleep(dt)
            now_rel = time.monotonic() - t0
            frame_counter += 1
            if pcm_i16 is None:
                b64 = silence_b64
            else:
                if pcm_i16.size < CHUNK_SAMPLES:
                    pcm_i16 = np.pad(pcm_i16, (0, CHUNK_SAMPLES - pcm_i16.size))
                user_chunks.append((now_rel, pcm_i16))
                b64 = base64.b64encode(pcm_i16.tobytes()).decode("ascii")
            await ws.send_str(json.dumps({"type": "input_audio_buffer.append", "audio": b64}))
            return now_rel

        async def _send_silence_for(sec: float) -> None:
            n = max(1, int(round(sec * 1000.0 / CHUNK_MS)))
            for _ in range(n):
                await _send_frame(None)

        async def recv_loop() -> None:
            while not state["done"]:
                try:
                    raw = await asyncio.wait_for(ws.receive_str(), timeout=0.25)
                except asyncio.TimeoutError:
                    continue
                msg = json.loads(raw)
                mtype = msg.get("type", "")
                now_rel = time.monotonic() - t0
                at = round(now_rel, 3)

                if mtype == "duplex.telemetry" and msg.get("turn_latency"):
                    latency_events.append({"received_sec": at, **msg["turn_latency"]})
                elif mtype == "response.created":
                    state["main_frames"] = 0
                    state["ai_turn_audio_start"] = None
                    state["in_main_response"] = True
                    state["active_ai_start_ts"] = None
                    state["active_transcript_parts"] = []
                elif mtype in ("response.audio.delta", "response.output_audio.delta"):
                    delta = msg.get("delta", "")
                    if delta:
                        pcm = np.frombuffer(base64.b64decode(delta), dtype=np.int16)
                        ai_chunks.append((now_rel, pcm))
                        state["ai_last_audio_ts"] = now_rel
                        if state["in_main_response"] and not msg.get("is_backchannel"):
                            state["main_frames"] += 1
                        if state["in_main_response"] and not msg.get("is_backchannel") and voiced(pcm):
                            if state["ai_turn_audio_start"] is None:
                                state["ai_turn_audio_start"] = now_rel
                            if state["active_ai_start_ts"] is None:
                                state["active_ai_start_ts"] = now_rel
                elif mtype == "input_audio_buffer.speech_started":
                    barge_ins.append(at)
                elif mtype == "conversation.item.input_audio_transcription.completed":
                    txt = (msg.get("transcript") or "").strip()
                    if txt:
                        asr_finals.append((at, txt))
                elif mtype == "response.audio_transcript.delta":
                    delta_txt = msg.get("delta") or ""
                    if delta_txt and state["in_main_response"]:
                        spoken_parts.append((at, delta_txt))
                        state["active_transcript_parts"].append(delta_txt)
                elif mtype == "response.audio_transcript.done":
                    txt = (msg.get("transcript") or "").strip() or "".join(state["active_transcript_parts"]).strip()
                    start_t = state["active_ai_start_ts"]
                    if start_t is not None and not is_yield_fade(start_t, txt, state["main_frames"], barge_ins):
                        ai_responses.append(
                            AIResponseRecord(
                                start_sec=round(float(start_t), 3),
                                done_sec=at,
                                transcript=txt,
                            )
                        )
                        state["ai_done_count"] += 1
                    state["in_main_response"] = False
                    state["active_ai_start_ts"] = None
                    state["active_transcript_parts"] = []
                elif mtype == "duplex.backchannel" and msg.get("role") == "assistant":
                    txt = (msg.get("text") or "").strip()
                    if txt:
                        ai_backchannels.append((at, txt))
                elif mtype == "duplex.backchannel" and msg.get("role") == "user":
                    txt = (msg.get("text") or "").strip()
                    if txt:
                        user_overlaps.append((at, txt))

        async def send_loop() -> None:
            try:
                for idx, (step, variants) in enumerate(zip(spec.steps, synth_steps)):
                    key = ""
                    heard = ""
                    prev_done = state["ai_done_count"]
                    if step.trigger == "after_idle":
                        if idx == 0:
                            await _send_silence_for(step.delay_sec)
                        else:
                            # Wait for previous AI turn to finish (transcript.done + audio quiet)
                            wait_until = time.monotonic() + spec.steps[idx - 1].response_timeout_sec
                            while time.monotonic() < wait_until:
                                await _send_frame(None)
                                now_rel = time.monotonic() - t0
                                quiet_s = now_rel - state["ai_last_audio_ts"]
                                if state["ai_done_count"] > prev_done - 1 and state["ai_done_count"] >= 1 and quiet_s >= 0.75:
                                    break
                            await _send_silence_for(step.delay_sec)
                    elif step.trigger == "during_ai_speech":
                        key = None
                        matched_ts = None
                        deadline = time.monotonic() + step.max_wait_ai_sec + 12
                        while time.monotonic() < deadline:
                            await _send_frame(None)
                            now_rel = time.monotonic() - t0
                            start = state["ai_turn_audio_start"]
                            if start is None:
                                continue
                            if not state["in_main_response"] or now_rel - start > step.max_wait_ai_sec:
                                break
                            heard = "".join(state["active_transcript_parts"])
                            if step.reject_if_heard and re.search(step.reject_if_heard, heard):
                                break
                            candidate = match_reaction(step, heard)
                            if candidate is None:
                                continue
                            if matched_ts is None:
                                matched_ts = now_rel
                            if now_rel - matched_ts >= step.delay_sec:
                                if step.topics and any(t != candidate and t in heard for t in step.topics):
                                    break
                                key = candidate
                                break
                        if key is None:
                            trigger_errors.append(f"{step.label}: overlap trigger not reached, heard={heard!r}")
                            return

                    step, synth = variants[key]
                    barge_ins_before = len(barge_ins)
                    # Stream the male-voice user PCM at 80ms cadence
                    last_voiced = None
                    n_chunks = (synth.pcm_i16.size + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES
                    for k in range(n_chunks):
                        ch = synth.pcm_i16[k * CHUNK_SAMPLES : (k + 1) * CHUNK_SAMPLES]
                        sent = await _send_frame(ch)
                        if k == 0:
                            step_start = sent
                        if voiced(ch):
                            last_voiced = sent
                    step_end = sent
                    if last_voiced is None:
                        trigger_errors.append(f"{step.label}: no voiced user audio")
                        return

                    abs_pauses = [
                        (round(step_start + ps, 3), round(step_start + pe, 3))
                        for ps, pe in synth.pause_intervals
                    ]
                    step_timelines.append(
                        StepTimeline(
                            step_index=idx,
                            label=step.label or f"step_{idx+1}",
                            trigger=step.trigger,
                            start_sec=round(step_start, 3),
                            end_sec=round(step_end, 3),
                            pause_intervals_abs=abs_pauses,
                            last_voiced_sec=round(last_voiced, 3),
                            heard=heard,
                            topic=key,
                            user_text="".join(seg.text for seg in step.segments),
                        )
                    )

                    # If next step is NOT during_ai_speech, wait for AI response to complete
                    next_is_overlap = (idx + 1 < len(spec.steps)) and (spec.steps[idx + 1].trigger == "during_ai_speech")
                    if not next_is_overlap:
                        done_before = state["ai_done_count"]
                        hard_deadline = time.monotonic() + max(28.0, step.response_timeout_sec)
                        idle_deadline = time.monotonic() + step.response_timeout_sec
                        seen_response = False
                        while time.monotonic() < hard_deadline:
                            await _send_frame(None)
                            now_rel = time.monotonic() - t0
                            if step.trigger == "during_ai_speech" and len(barge_ins) > barge_ins_before:
                                # When a barge-in (YIELD) happened during this overlap step, ignore the
                                # interrupted AI turn finishing and wait for the NEW post-barge-in reply!
                                if any(r.start_sec >= barge_ins[-1] for r in ai_responses):
                                    seen_response = True
                            elif state["ai_done_count"] > done_before:
                                seen_response = True
                            if seen_response and (now_rel - state["ai_last_audio_ts"]) >= 1.2:
                                break
                            # If AI is still actively streaming audio, keep waiting up to hard_deadline
                            ai_actively_streaming = (
                                state["ai_last_audio_ts"] > step_end
                                and (now_rel - state["ai_last_audio_ts"]) < 1.8
                            )
                            if not ai_actively_streaming and time.monotonic() >= idle_deadline:
                                break
                            # Also finish cleanly if CONTINUE finished an already-started turn (only when NO barge-in occurred!)
                            if (
                                step.trigger == "during_ai_speech"
                                and len(barge_ins) == 0
                                and state["ai_done_count"] >= 1
                                and (now_rel - step_end) >= 2.5
                                and (now_rel - state["ai_last_audio_ts"]) >= 1.2
                            ):
                                break
                await _send_silence_for(0.5)
                # Flush any in-progress transcript that was still streaming at session end
                if state["active_ai_start_ts"] is not None:
                    rem_txt = "".join(state["active_transcript_parts"]).strip()
                    ai_responses.append(AIResponseRecord(
                        start_sec=round(state["active_ai_start_ts"], 3),
                        done_sec=round(time.monotonic() - t0, 3),
                        transcript=rem_txt,
                    ))
                    state["active_transcript_parts"] = []
            finally:
                state["done"] = True

        await asyncio.gather(send_loop(), recv_loop())
        total_dur = round(time.monotonic() - t0, 2)

    # Render stereo (L=male user, R=female AI) + mix WAV
    total_samples = int(round((total_dur + 0.5) * WIRE_SR))

    def _place_chunks(chunks: List[Tuple[float, np.ndarray]], snap_sec: float = 0.05) -> np.ndarray:
        nonlocal total_samples
        placed: List[Tuple[int, np.ndarray]] = []
        cursor = 0
        snap_n = int(round(snap_sec * WIRE_SR))
        for ts, pcm in chunks:
            target = int(round(ts * WIRE_SR))
            if cursor > 0 and 0 <= (target - cursor) <= snap_n:
                start = cursor
            else:
                start = max(target, cursor)
            placed.append((start, pcm))
            cursor = start + pcm.size
            if cursor > total_samples:
                total_samples = cursor
        buf = np.zeros(total_samples, dtype=np.float32)
        for start, pcm in placed:
            end = min(total_samples, start + pcm.size)
            buf[start:end] = pcm[: end - start].astype(np.float32) / 32768.0
        return buf

    u_f32 = _place_chunks(user_chunks, snap_sec=0.05)
    ai_f32 = _place_chunks(ai_chunks, snap_sec=0.05)
    if u_f32.size < ai_f32.size:
        u_f32 = np.pad(u_f32, (0, ai_f32.size - u_f32.size))
    elif ai_f32.size < u_f32.size:
        ai_f32 = np.pad(ai_f32, (0, u_f32.size - ai_f32.size))

    out_dir.mkdir(parents=True, exist_ok=True)
    stereo_path = out_dir / f"{spec.case_id}_{spec.category}_stereo.wav"
    mix_path = out_dir / f"{spec.case_id}_{spec.category}_mix.wav"
    write_wav_pcm16(stereo_path, np.stack([u_f32, ai_f32], axis=1), WIRE_SR)
    write_wav_pcm16(mix_path, np.clip(u_f32 * 0.85 + ai_f32 * 0.90, -0.98, 0.98), WIRE_SR)

    rec = CaseRunRecord(
        case_id=spec.case_id,
        category=spec.category,
        title=spec.title,
        eagerness=eagerness,
        duration_sec=total_dur,
        steps=step_timelines,
        trigger_errors=trigger_errors,
        latency_events=latency_events,
        spoken_parts=spoken_parts,
        asr_finals=asr_finals,
        user_overlaps=user_overlaps,
        ai_responses=ai_responses,
        ai_backchannels=ai_backchannels,
        barge_ins=barge_ins,
        mix_wav=str(mix_path),
        stereo_wav=str(stereo_path),
    )
    sc = score_case(spec, rec)

    ttfa = sc.metrics["ttfa_ms"]
    display_ttfa = f"{ttfa}ms" if ttfa is not None else sc.metrics["ttfa_kind"]
    status_tag = "PASS" if sc.passed else "FAIL"
    print(f"\n=== [{status_tag}] {spec.case_id} ({spec.category}): {spec.title} ({total_dur:.1f}s) ===", flush=True)
    print(
        f"  TTFA={display_ttfa} | cut_in={sc.metrics.get('premature_cut_ins')} | "
        f"bc={sc.metrics.get('bc_count')} {sc.metrics.get('bc_texts')} | barge_ins={barge_ins}",
        flush=True,
    )
    if sc.failures:
        print(f"  FAILURES: {sc.failures}", flush=True)
    timeline_log: List[Tuple[float, int, str]] = []
    for t, txt in asr_finals:
        timeline_log.append((t, 0, f"  [t={t:5.2f}s] USER(M)    : {txt}"))
    for t, txt in user_overlaps:
        timeline_log.append((t, 1, f"  [t={t:5.2f}s] USER(ovl)  : {txt}"))
    for r in ai_responses:
        timeline_log.append((r.start_sec, 2, f"  [t={r.start_sec:5.2f}s..{r.done_sec:5.2f}s] AI(F)      : {r.transcript}"))
    timeline_log.sort(key=lambda x: (x[0], x[1]))
    for _, _, l_str in timeline_log:
        print(l_str, flush=True)
    return rec, sc


def select_cases(categories: Optional[List[str]], case_ids: Optional[List[str]]) -> List[CaseSpec]:
    if case_ids:
        out: List[CaseSpec] = []
        for cid in case_ids:
            key = cid.strip().upper()
            if key not in CASES_BY_ID:
                raise SystemExit(f"Unknown case_id: {cid!r}. Available: {sorted(CASES_BY_ID.keys())}")
            out.append(CASES_BY_ID[key])
        return out
    if categories:
        cats = {c.strip().upper() for c in categories}
        return [c for c in ALL_CASES if c.category in cats]
    return list(ALL_CASES)


async def main_async(args: argparse.Namespace) -> None:
    selected = select_cases(args.category, args.case)
    if args.overlap_wait_sec is not None:
        selected = [
            replace(spec, steps=tuple(
                replace(step, max_wait_ai_sec=args.overlap_wait_sec)
                if step.trigger == "during_ai_speech" and step.wait_for_ai_transcript_regex else step
                for step in spec.steps
            )) for spec in selected
        ]
    out_dir = Path(args.out_dir or f"eval_outputs/suite_{args.eagerness}")
    voice_cache_dir = Path(args.voice_cache_dir)

    records: List[CaseRunRecord] = []
    scores: List[CaseScore] = []
    for spec in selected:
        rec, sc = await run_case(
            spec=spec,
            ws_url=args.ws_url,
            tts_url=args.tts_url,
            voice_cache_dir=voice_cache_dir,
            out_dir=out_dir,
            eagerness=args.eagerness,
            force_regen=args.regen_voices,
        )
        records.append(rec)
        scores.append(sc)

    json_path, md_path = write_suite_reports(out_dir, args.eagerness, records, scores)
    n_pass = sum(1 for s in scores if s.passed)
    print(f"\n[DONE] {n_pass}/{len(scores)} PASS | JSON: {json_path} | Markdown: {md_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexKit Structured Full-Duplex Evaluation Suite")
    parser.add_argument("--eagerness", default="medium", choices=["low", "medium", "high", "auto"])
    parser.add_argument("--category", nargs="+", choices=["A", "B", "C", "D"], help="Run specific categories")
    parser.add_argument("--case", nargs="+", help="Run specific case IDs (e.g. A1 B4 C1 D1)")
    parser.add_argument("--ws-url", default="ws://127.0.0.1:8000/v1/realtime")
    parser.add_argument("--tts-url", default=DEFAULT_TTS_URL)
    parser.add_argument("--voice-cache-dir", default="eval_outputs/test_suite_voices")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--regen-voices", action="store_true", help="Force re-synthesis of cached male user WAVs")
    parser.add_argument("--overlap-wait-sec", type=float,
                        help="Time allowed for a spoken topic to trigger the user reaction")
    args = parser.parse_args()
    if args.overlap_wait_sec is not None and args.overlap_wait_sec <= 0:
        parser.error("--overlap-wait-sec must be positive")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
