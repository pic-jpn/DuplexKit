"""
Experiment: Backchannel P(B) & logit(B)-logit(W) tuning on a 21.68s continuous
Japanese monologue (continuous_zero_silence_monologue.wav) plus regression check
on turn-completion / incomplete-turn clips.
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

MONOLOGUE_WAV = r"eval_outputs\approach_a_duplex\continuous_zero_silence_monologue.wav"
REGRESSION_WAVS = [
    r"eval_outputs\demo_irodori_v5\user_clips\d2_concierge_q_v2.wav",
    r"eval_outputs\demo_irodori_v5\user_clips\d1_t3a_v2.wav",
]

PROMPT_V1_BASELINE = """あなたはリアルタイム全二重音声対話AIです。ユーザーの音声が少しずつ届きます。
今の時点で自分がどう振る舞うべきかを、先頭の1文字タグだけで即座に判定してください。

タグの定義:
- [W] まだユーザーが話している途中、または接続表現・言い淀み（「〜んだけど」「〜て」「えーっと」等）の途中で続きを待つべき。
- [B] ユーザーの話は続いているが、今ちょうど自然な相槌（「うん」「なるほど」「へえ」等）を短く挟むと心地よい切れ目。
- [S] ユーザーの発話・質問が文脈的にも語尾的にも完結した。すぐに応答本文を話し始めるべき。
- [I] 無音やノイズのみで発話がない。

[S] を選んだ場合のみ、直後に簡潔で自然な日本語の応答を続けてください。"""

PROMPT_V2_LISTENER = """あなたは聞き上手な日本語の全二重音声対話AIです。ユーザーの話がリアルタイムに少しずつ届きます。
今の瞬間のあなたの振る舞いを、先頭の1文字タグで即座に選んでください。

タグの定義:
- [W] 単語の途中や言いかけで、今は黙って聞き続けるべき。
- [B] ユーザーの話はまだ続くが、文節・状況説明・感情のひと区切り（「〜てさ」「〜だったんです」「〜なんですけど」等の直後）なので、「うん」「なるほど」「へえ」「わかります」「大変でしたね」等のごく短い相槌（2〜6文字）を1つだけ挟むべきタイミング。長い話では3〜4秒に1回くらいのペースで積極的に相槌を打つ。
- [S] ユーザーの発話や質問が完全に終わり、こちらにターンが渡された。応答本文を話し始めるべき。
- [I] 無音や雑音のみ。

出力ルール:
- [B] を選んだら直後に2〜6文字の自然な相槌だけを出す（例: [B]なるほど、[B]うんうん、[B]へえ！）。
- [S] を選んだら直後に簡潔で自然な日本語の応答を続ける。"""


PROMPT_V3_BALANCED = """あなたは聞き上手な日本語の全二重音声対話AIです。ユーザーの音声がリアルタイムに少しずつ届きます。
今の瞬間のあなたの行動を、先頭の1文字タグで即座に選んでください。

タグの定義:
- [W] 単語の途中や言いかけで、今は黙って聞き続けるべき。
- [B] まだ話の途中だが、「〜てさ」「〜んだけど」「〜それで」等の接続の切れ目で一息ついた瞬間。話の腰を折らない極短の相槌1語だけ（「うん」「へえ」「なるほど」「いいね」等）を挟む。
- [S] 質問（「〜ですか？」等）や感想の結論（「〜だったんだよね。」「〜なんです。」等）まで言い終わり、こちらが返事をする番になった。すぐに応答本文を話し始める。
- [I] 無音や雑音のみ。

出力ルール:
- [B] の直後は相槌1語だけ出力して即終了する（例: [B]うん / [B]へえ！ / [B]なるほど）。説明やタグの追加は禁止。
- [S] の直後は簡潔で自然な日本語の応答を続ける。"""


def transcribe_oneshot(eng: NativeLlamaMtmd, pcm: list[float]) -> str:
    prefix = "<|turn>system\n音声をそのまま日本語で正確に書き起こしてください。余計な説明は不要です。<turn|>\n<|turn>user\n<|audio>"
    suffix = "<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    ptoks = eng.tokenize(prefix, add_special=True, parse_special=True)
    stoks = eng.tokenize(suffix, add_special=False, parse_special=True)
    eng.llama.llama_memory_clear(eng.mem, True)
    pos = eng.decode_tokens(ptoks, 0, seq_id=0, need_last_logit=False)
    embd, n_tok = eng.encode_audio_window(pcm)
    pos = eng.decode_embd(embd, n_tok, pos, seq_id=0, need_last_logit=False)
    pos = eng.decode_tokens(stoks, pos, seq_id=0, need_last_logit=True)
    logits = eng.llama.llama_get_logits_ith(eng.ctx, -1)
    vals = logits[: eng.n_vocab]
    first_id = vals.index(max(vals))
    return eng.greedy_generate(pos, first_id, max_tokens=200, seq_id=0).strip()


def run_probe_timeline(
    eng: NativeLlamaMtmd,
    wav_path: str,
    system_prompt: str,
    label: str,
    step_ms: int = 400,
    tail_silence_ms: int = 400,
    bc_delta_thresh: float = -3.0,
    bc_cooldown_sec: float = 2.4,
    gen_backchannel: bool = True,
):
    pcm = load_wav_16k_f32(wav_path, eng.sample_rate)
    speech_dur = len(pcm) / eng.sample_rate
    pcm_full = pcm + [0.0] * int(eng.sample_rate * tail_silence_ms / 1000)

    tag_ids = {ch: eng.tokenize(ch, add_special=False, parse_special=False)[0] for ch in ("W", "B", "S", "I")}
    close_bracket_id = eng.tokenize("]", add_special=False, parse_special=False)[0]

    prefix_text = f"<|turn>system\n{system_prompt}<turn|>\n<|turn>user\n<|audio>"
    probe_suffix_text = "<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>["
    prefix_tokens = eng.tokenize(prefix_text, add_special=True, parse_special=True)
    probe_tokens = eng.tokenize(probe_suffix_text, add_special=False, parse_special=True)

    eng.llama.llama_memory_clear(eng.mem, True)
    pos = eng.decode_tokens(prefix_tokens, 0, seq_id=0, need_last_logit=False)

    sparams = eng.mtmd.mtmd_audio_stream_params_default()
    sparams.step_ms = step_ms
    stream_ptr = eng.mtmd.mtmd_audio_stream_init(eng.mctx, sparams)

    step_samples = int(eng.sample_rate * step_ms / 1000)
    n_steps = len(pcm_full) // step_samples

    print(f"\n{'='*108}")
    print(f"[{label}] {os.path.basename(wav_path)} (dur={speech_dur:.2f}s, bc_delta_thresh={bc_delta_thresh:+.1f})")
    print(f"{'='*108}")
    print(
        f"{'t(s)':>5} | {'dB':>5} | {'P(W)':>6} {'P(B)':>6} {'P(S)':>6} | "
        f"{'lB-lW':>6} {'lS-lW':>6} | {'arg':>3} | {'BC_EVENT / TEXT'}"
    )
    print("-" * 108)

    last_bc_t = -99.0
    bc_events = []
    deltas_bw = []

    for s_idx in range(n_steps):
        cur_start = s_idx * step_samples
        cur_end = (s_idx + 1) * step_samples
        chunk = pcm_full[cur_start:cur_end]
        db = rms_db(chunk)
        t_sec = cur_end / eng.sample_rate

        arr = (ctypes.c_float * len(chunk))(*chunk)
        eng.mtmd.mtmd_audio_stream_push(stream_ptr, arr, len(chunk))
        n_rows = eng.mtmd.mtmd_audio_stream_step(stream_ptr, LLAMA_TOKEN_NULL)
        if n_rows <= 0:
            continue
        embd_ptr = eng.mtmd.mtmd_audio_stream_get_output_embd(stream_ptr)
        pos = eng.decode_embd(embd_ptr, n_rows, pos, seq_id=0, need_last_logit=False)

        pos_before_probe = pos
        pos_after_probe = eng.decode_tokens(probe_tokens, pos_before_probe, seq_id=0, need_last_logit=True)
        logits = eng.llama.llama_get_logits_ith(eng.ctx, -1)
        raw = {k: logits[tid] for k, tid in tag_ids.items()}
        m_val = max(raw.values())
        exps = {k: math.exp(v - m_val) for k, v in raw.items()}
        z = sum(exps.values())
        probs = {k: exps[k] / z for k in raw}
        best = max(probs, key=probs.get)
        delta_bw = raw["B"] - raw["W"]
        delta_sw = raw["S"] - raw["W"]
        deltas_bw.append(delta_bw)

        bc_note = ""
        # Check backchannel trigger: user still talking (P(S) < 0.5), past initial 1.6s, cooldown respected
        if (
            gen_backchannel
            and t_sec >= 1.6
            and t_sec <= speech_dur
            and probs["S"] < 0.5
            and (delta_bw >= bc_delta_thresh or probs["B"] >= 0.25)
            and (t_sec - last_bc_t >= bc_cooldown_sec)
        ):
            # Generate short backchannel right from this KV state, then rollback everything!
            p_b = eng.decode_tokens([tag_ids["B"], close_bracket_id], pos_after_probe, seq_id=0, need_last_logit=True)
            lg2 = eng.llama.llama_get_logits_ith(eng.ctx, -1)
            vals2 = lg2[: eng.n_vocab]
            first_bc = vals2.index(max(vals2))
            bc_txt = eng.greedy_generate(p_b, first_bc, max_tokens=6, seq_id=0).strip()
            # Keep only first short phrase (stop at newline, bracket, or punctuation)
            for sep in ("\n", "[", "<", "。"):
                if sep in bc_txt:
                    bc_txt = bc_txt.split(sep, 1)[0]
            bc_txt = bc_txt.strip(" 、,")
            last_bc_t = t_sec
            bc_events.append((t_sec, delta_bw, probs["B"], bc_txt))
            bc_note = f"★ BC -> 「{bc_txt}」"

        # Rollback probe (+ any generated BC tokens)
        eng.llama.llama_memory_seq_rm(eng.mem, 0, pos_before_probe, -1)
        pos = pos_before_probe

        tail_tag = " (tail)" if t_sec > speech_dur + 0.05 else ""
        print(
            f"{t_sec:5.2f} | {db:5.1f} | {probs['W']:6.3f} {probs['B']:6.3f} {probs['S']:6.3f} | "
            f"{delta_bw:+6.2f} {delta_sw:+6.2f} | [{best}] | {bc_note}{tail_tag}"
        )

    eng.mtmd.mtmd_audio_stream_free(stream_ptr)
    if deltas_bw:
        print("-" * 108)
        print(
            f"Summary [{label}]: lB-lW min={min(deltas_bw):+.2f} median={sorted(deltas_bw)[len(deltas_bw)//2]:+.2f} "
            f"max={max(deltas_bw):+.2f} | BC triggered={len(bc_events)}"
        )


def main():
    eng = NativeLlamaMtmd(DEFAULT_MODEL, DEFAULT_MMPROJ, n_ctx=4096)
    try:
        eng.encode_audio_window([0.0] * int(eng.sample_rate * 0.8))
        pcm_mono = load_wav_16k_f32(MONOLOGUE_WAV, eng.sample_rate)
        transcript = transcribe_oneshot(eng, pcm_mono)
        print(f"\n[MONOLOGUE TRANSCRIPT]\n{transcript}\n")

        # V3 balanced prompt on 21.68s monologue (with BC text generation!)
        run_probe_timeline(
            eng, MONOLOGUE_WAV, PROMPT_V3_BALANCED, "V3_BALANCED",
            bc_delta_thresh=-2.5, bc_cooldown_sec=2.8, gen_backchannel=True
        )
        # Regression check on V3_BALANCED with short clips
        for wav in REGRESSION_WAVS:
            run_probe_timeline(
                eng, wav, PROMPT_V3_BALANCED, "V3_REGRESSION",
                tail_silence_ms=800, bc_delta_thresh=-2.5, gen_backchannel=True
            )
    finally:
        eng.close()


if __name__ == "__main__":
    main()
