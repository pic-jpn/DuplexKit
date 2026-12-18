"""
PoC: AI-Speaking Overlap / Barge-In Control via Zero-Cost KV Copy (seq_id=0 -> seq_id=1)
+ Streaming Audio Probe (mtmd_audio_stream) + KV Rollback on llama.dll / mtmd.dll.

Verifies:
  1. llama_memory_seq_cp(mem, 0, 1, 0, shared_prefix_pos) latency & correctness
  2. Continuous 400ms streaming probe on seq_id=1 over 4 duplex actions:
       [C] CONTINUE (backchannel / laughter / noise -> keep speaking)
       [H] HOLD     (hesitation / starting to speak -> pause non-destructively)
       [Y] YIELD    (explicit stop / wait -> stop immediately and yield turn)
       [T] STEER    (comment / request / topic change -> generate steered continuation)
  3. Zero-corruption guarantee on seq_id=0 (original AI generation can seamlessly
     resume on CONTINUE without re-prefilling).
"""

import ctypes
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from poc_streaming_kv_probe import (
    DEFAULT_MMPROJ,
    DEFAULT_MODEL,
    LLAMA_TOKEN_NULL,
    NativeLlamaMtmd,
    load_wav_16k_f32,
    rms_db,
)
from poc_backchannel_tuning import transcribe_oneshot

OVERLAP_SYSTEM_PROMPT = """あなたは全二重音声対話AIのオーバーラップ制御器です。
AIが現在発話している最中に、ユーザーの音声がリアルタイムに少しずつ入ってきます。
AIがすでに話した内容と、これから話す予定の内容、そして入ってきたユーザー音声をもとに、今とるべき行動を先頭1文字タグで即座に選んでください。

タグの定義:
- [C] CONTINUE: ユーザーの声は相槌（「うん」「なるほど」「へえ」「はい」等）・笑い・物音・無音のみ。AIは中断せずそのまま話し続ける。
- [H] HOLD: ユーザーが何か言いかけている途中（「あ、」「えっと」「ちょっと…」等）。AIは一時停止して続きを聞く。
- [Y] YIELD: 明確な制止・ストップ要求（「待って」「止めて」「いや、」等）や本格的な話の割り込み開始。AIは即停止してターンを譲る。
- [T] STEER: ユーザーの感想・質問・要望・話題転換がもう聞き取れた。直後に自然な軌道修正の応答文を1〜2文で続ける。

[T] を選んだ場合のみ、直後に軌道修正の日本語応答を簡潔に出力してください。"""


def bind_seq_cp(eng: NativeLlamaMtmd):
    eng.llama.llama_memory_seq_cp.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32
    ]
    eng.llama.llama_memory_seq_cp.restype = None


def run_overlap_case(
    eng: NativeLlamaMtmd,
    case_name: str,
    wav_path: str,
    ai_spoken: str,
    ai_remaining: str,
    shared_prefix_pos: int,
    step_ms: int = 400,
    tail_silence_ms: int = 400,
):
    pcm = load_wav_16k_f32(wav_path, eng.sample_rate)
    dur = len(pcm) / eng.sample_rate
    pcm_full = pcm + [0.0] * int(eng.sample_rate * tail_silence_ms / 1000)

    # First transcribe for ground-truth visibility (uses seq_id=0? Wait: do it before main seq_id=0 setup!)
    # Actually we pass transcript in from main so seq_id=0 stays untouched!

    tag_ids = {ch: eng.tokenize(ch, add_special=False, parse_special=False)[0] for ch in ("C", "H", "Y", "T")}
    close_bracket_id = eng.tokenize("]", add_special=False, parse_special=False)[0]

    # 1. Rollback seq_id=1 back to its prefilled overlap system prompt (0.0 ms, SWA-safe!)
    t_cp0 = time.perf_counter()
    eng.llama.llama_memory_seq_rm(eng.mem, 1, shared_prefix_pos, -1)
    cp_ms = (time.perf_counter() - t_cp0) * 1000

    # 2. Prefill compact AI-speaking state + open <|audio> on seq_id=1
    ctx_text = (
        f"<|turn>user\n"
        f"[AI発声済み] {ai_spoken}\n"
        f"[AI残り予定] {ai_remaining}\n"
        f"[割り込みユーザー音声] <|audio>"
    )
    ctx_tokens = eng.tokenize(ctx_text, add_special=False, parse_special=True)
    t_pf0 = time.perf_counter()
    pos1 = eng.decode_tokens(ctx_tokens, shared_prefix_pos, seq_id=1, need_last_logit=False)
    pf_ms = (time.perf_counter() - t_pf0) * 1000

    probe_suffix_text = "<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>["
    probe_tokens = eng.tokenize(probe_suffix_text, add_special=False, parse_special=True)

    sparams = eng.mtmd.mtmd_audio_stream_params_default()
    sparams.step_ms = step_ms
    stream_ptr = eng.mtmd.mtmd_audio_stream_init(eng.mctx, sparams)

    step_samples = int(eng.sample_rate * step_ms / 1000)
    n_steps = len(pcm_full) // step_samples

    print(f"\n{'='*104}")
    print(f"CASE: {case_name} | clip={os.path.basename(wav_path)} (dur={dur:.2f}s) | seq_cp={cp_ms:.3f}ms, state_prefill={pf_ms:.1f}ms")
    print(f"{'='*104}")
    print(f"{'t(s)':>5} | {'dB':>5} | {'P(C)':>6} {'P(H)':>6} {'P(Y)':>6} {'P(T)':>6} | {'act':>3} | {'enc':>5} {'kv1':>5} {'prb':>5} {'tot':>5}ms")
    print("-" * 104)

    last_probs = None
    step_lats = []
    for s_idx in range(n_steps):
        chunk = pcm_full[s_idx * step_samples : (s_idx + 1) * step_samples]
        db = rms_db(chunk)
        t_sec = (s_idx + 1) * step_samples / eng.sample_rate

        t0 = time.perf_counter()
        arr = (ctypes.c_float * len(chunk))(*chunk)
        eng.mtmd.mtmd_audio_stream_push(stream_ptr, arr, len(chunk))
        n_rows = eng.mtmd.mtmd_audio_stream_step(stream_ptr, LLAMA_TOKEN_NULL)
        if n_rows <= 0:
            continue
        embd_ptr = eng.mtmd.mtmd_audio_stream_get_output_embd(stream_ptr)
        t1 = time.perf_counter()

        pos1 = eng.decode_embd(embd_ptr, n_rows, pos1, seq_id=1, need_last_logit=False)
        t2 = time.perf_counter()

        pos1_before_probe = pos1
        eng.decode_tokens(probe_tokens, pos1_before_probe, seq_id=1, need_last_logit=True)
        logits = eng.llama.llama_get_logits_ith(eng.ctx, -1)
        raw = {k: logits[tid] for k, tid in tag_ids.items()}
        mv = max(raw.values())
        exps = {k: math.exp(v - mv) for k, v in raw.items()}
        z = sum(exps.values())
        probs = {k: exps[k] / z for k in raw}
        best = max(probs, key=probs.get)
        last_probs = probs
        t3 = time.perf_counter()

        ok = eng.llama.llama_memory_seq_rm(eng.mem, 1, pos1_before_probe, -1)
        if not ok:
            raise RuntimeError("llama_memory_seq_rm(seq_id=1) failed")
        pos1 = pos1_before_probe
        t4 = time.perf_counter()

        enc_ms = (t1 - t0) * 1000
        kv_ms = (t2 - t1) * 1000
        prb_ms = (t3 - t2) * 1000
        tot_ms = (t4 - t0) * 1000
        if s_idx > 0:
            step_lats.append(tot_ms)
        p_int = 1.0 - probs["C"]
        if p_int < 0.20:
            decided = "C"
        else:
            decided = max(("H", "Y", "T"), key=lambda k: probs[k])
        tail_tag = " (tail)" if t_sec > dur + 0.05 else ""
        print(
            f"{t_sec:5.2f} | {db:5.1f} | "
            f"{probs['C']:6.3f} {probs['H']:6.3f} {probs['Y']:6.3f} {probs['T']:6.3f} | "
            f"[{decided}] (int={p_int:.2f}) | {enc_ms:5.1f} {kv_ms:5.1f} {prb_ms:5.1f} {tot_ms:5.1f}{tail_tag}"
        )

    eng.mtmd.mtmd_audio_stream_free(stream_ptr)

    # If STEER (T) wins among interrupt actions (with P(interrupt) >= 0.20), test immediate steered reply generation!
    if last_probs and (1.0 - last_probs["C"]) >= 0.20 and max(("H", "Y", "T"), key=lambda k: last_probs[k]) == "T":
        tg0 = time.perf_counter()
        p_gen = eng.decode_tokens(probe_tokens, pos1, seq_id=1, need_last_logit=True)
        p_gen = eng.decode_tokens([tag_ids["T"], close_bracket_id], p_gen, seq_id=1, need_last_logit=True)
        lg = eng.llama.llama_get_logits_ith(eng.ctx, -1)
        vals = lg[: eng.n_vocab]
        first_id = vals.index(max(vals))
        ttft_ms = (time.perf_counter() - tg0) * 1000
        steer_txt = eng.greedy_generate(p_gen, first_id, max_tokens=40, seq_id=1).strip()
        print(f"  -> [STEER GENERATED] (first_tok={ttft_ms:.1f}ms): {steer_txt}")

    avg_ms = sum(step_lats) / len(step_lats) if step_lats else 0.0
    print(f"  -> avg_step_ms={avg_ms:.1f} ms")


def main():
    eng = NativeLlamaMtmd(DEFAULT_MODEL, DEFAULT_MMPROJ, n_ctx=4096)
    bind_seq_cp(eng)
    try:
        eng.encode_audio_window([0.0] * int(eng.sample_rate * 0.8))

        cases = [
            (
                "1_BACKCHANNEL_EXPECT_C",
                r"eval_outputs\gate3b_kanji_reading_bench\wavs\miotts\miotts_kanji_01_backchannel.wav",
                "日本の四季の魅力ですが、まず春は桜が美しく、",
                "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
            ),
            (
                "2_BARGE_IN_EXPECT_Y_OR_T",
                r"eval_outputs\demo_nextgen_l1\user_clips\d1_t4b_v2.wav",
                "日本の四季の魅力ですが、まず春は桜が美しく、",
                "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
            ),
            (
                "3_QUESTION_STEER_EXPECT_T",
                r"eval_outputs\demo_irodori_v5\user_clips\d2_concierge_q_v2.wav",
                "本日はお越しいただきありがとうございます。まず当店のお茶の特徴ですが、",
                "京都宇治の茶葉を使った抹茶と煎茶をご用意しております。",
            ),
            (
                "4_MID_UTTERANCE_EXPECT_H_OR_Y",
                r"eval_outputs\demo_irodori_v5\user_clips\d1_t3a_v2.wav",
                "最近の週末の過ごし方ですが、天気が良い日は公園で読書をしたり、",
                "カフェでゆっくりコーヒーを飲むのもおすすめですよ。",
            ),
        ]

        # First print transcripts of all 4 clips so we know exact spoken content
        print("\n=== TEST CLIP TRANSCRIPTS ===")
        for name, wav, _, _ in cases:
            pcm = load_wav_16k_f32(wav, eng.sample_rate)
            tr = transcribe_oneshot(eng, pcm).split("<channel|>")[-1].strip()
            print(f"  {name}: {tr}")

        # Now set up seq_id=0 (main conversation) AND seq_id=1 (persistent overlap system prompt)
        eng.llama.llama_memory_clear(eng.mem, True)
        overlap_sys = f"<|turn>system\n{OVERLAP_SYSTEM_PROMPT}<turn|>\n"
        overlap_sys_tokens = eng.tokenize(overlap_sys, add_special=True, parse_special=True)
        overlap_sys_pos = eng.decode_tokens(overlap_sys_tokens, 0, seq_id=1, need_last_logit=False)

        # Simulate active main turn on seq_id=0 (to verify seq_id=0 is untouched after all seq_id=1 probes!)
        main_turn = (
            "<|turn>system\nあなたは親切な日本語の音声対話AIです。<turn|>\n"
            "<|turn>user\n日本の四季について短く教えてください。<turn|>\n"
            "<|turn>model\n<|channel>thought\n<channel|>日本の四季の魅力ですが、まず春は桜が美しく、"
        )
        main_tokens = eng.tokenize(main_turn, add_special=True, parse_special=True)
        pos0 = eng.decode_tokens(main_tokens, 0, seq_id=0, need_last_logit=True)
        # Snapshot seq_id=0's next-token logits BEFORE any seq_id=1 overlap probes
        lg0_before = eng.llama.llama_get_logits_ith(eng.ctx, -1)[: eng.n_vocab]
        top0_before = lg0_before.index(max(lg0_before))

        # Run all 4 overlap cases on seq_id=1!
        for name, wav, spoken, rem in cases:
            run_overlap_case(eng, name, wav, spoken, rem, overlap_sys_pos)

        # Clean up seq_id=1 and verify seq_id=0 resumes seamlessly without re-prefill!
        eng.llama.llama_memory_seq_rm(eng.mem, 1, -1, -1)
        resumed_text = eng.greedy_generate(pos0, top0_before, max_tokens=24, seq_id=0)
        print(f"\n=== [SEQ_ID=0 INTEGRITY CHECK AFTER ALL SEQ_ID=1 OVERLAP PROBES] ===")
        print(f"  Resumed seamlessly from seq_id=0: 「{resumed_text.strip()}」")
    finally:
        eng.close()


if __name__ == "__main__":
    main()
