"""
Route-A (Gemma 4 E4B 音声ネイティブ統合 ＋ インフライト・ステアリング) 純Pythonベンチマーク.
Windows Python / WSL2 Python どちらでも即実行可能 (標準ライブラリのみ).
"""

from __future__ import annotations

import base64
import http.client
import io
import json
from pathlib import Path
import re
import socket
import struct
import time
import wave

ROOT_DIR = Path(__file__).resolve().parents[1]
_ACTION_RE = re.compile(r"^\s*\[?(CONTINUE|HOLD|YIELD|STEER)\]?[:：\s]*", re.IGNORECASE)


def wav_to_b64_16k(path: Path) -> tuple[str, float]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw}")
    n = len(raw) // 2
    samples = struct.unpack(f"<{n}h", raw)
    if ch > 1:
        samples = tuple(sum(samples[i : i + ch]) // ch for i in range(0, len(samples), ch))
    if sr != 16000:
        n_out = max(1, int(round(len(samples) * 16000 / sr)))
        last = len(samples) - 1
        out = []
        for i in range(n_out):
            pos = i * last / max(1, n_out - 1)
            j = int(pos)
            frac = pos - j
            v = samples[j] * (1.0 - frac) + samples[min(j + 1, last)] * frac
            out.append(int(max(-32768, min(32767, round(v)))))
        samples = tuple(out)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return base64.b64encode(buf.getvalue()).decode("ascii"), len(samples) / 16000.0


def stream_chat(
    messages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 100,
) -> tuple[str, float, float, float]:
    payload = json.dumps(
        {
            "model": "gemma4-e4b",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        ensure_ascii=False,
    ).encode("utf-8")

    t0 = time.perf_counter()
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=30)
    conn.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json"})
    if conn.sock is not None:
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    resp = conn.getresponse()
    if resp.status >= 400:
        err = resp.read().decode("utf-8", errors="ignore")
        conn.close()
        raise RuntimeError(f"HTTP {resp.status}: {err[:400]}")

    ttft_ms = 0.0
    first_clause_ms = 0.0
    text = ""
    while True:
        line = resp.readline()
        if not line:
            break
        s = line.decode("utf-8", errors="ignore").strip()
        if not s.startswith("data:"):
            continue
        d = s[5:].strip()
        if d == "[DONE]":
            break
        chunk = json.loads(d)
        c = chunk["choices"][0].get("delta", {}).get("content")
        if c:
            if ttft_ms == 0.0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            text += c
            if first_clause_ms == 0.0 and any(p in text for p in ("、", "。", "！", "？")):
                first_clause_ms = (time.perf_counter() - t0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    return text.strip(), round(ttft_ms, 1), round(first_clause_ms, 1), round(total_ms, 1)


def main() -> None:
    clips = {
        "d1_t1": ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t1_v2.wav",
        "bc": ROOT_DIR / "eval_outputs/tts_candidates/miotts_v2_44k/MioTTS-0.6B_01_backchannel.wav",
        "d1_t4b": ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t4b_v2.wav",
        "d2_q": ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d2_concierge_q_v2.wav",
        "d1_t3b": ROOT_DIR / "eval_outputs/demo_nextgen_l1/user_clips/d1_t3b_v2.wav",
    }

    # Warmup
    stream_chat([{"role": "user", "content": "こんにちは"}], max_tokens=4)

    print("=== [1] Direct Audio Turn (ASRゼロ・生音声直接応答) ===")
    b64, dur = wav_to_b64_16k(clips["d1_t1"])
    # 1回目 (audio encoder 初回パイプライン) + 2回目 (ウォーム後)
    for run_i in (1, 2):
        txt, ttft, fc, tot = stream_chat(
            [
                {
                    "role": "system",
                    "content": "あなたは明るく親しみやすい日本語の全二重音声対話AI『アイ』です。記号・絵文字を使わず自然な話し言葉1〜2文で簡潔に応答してください。",
                },
                {
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}],
                },
            ],
            temperature=0.3,
            max_tokens=100,
        )
        print(f"  run={run_i} | d1_t1 ({dur:.2f}s) | TTFT={ttft}ms | 1st_clause={fc}ms | total={tot}ms")
        print(f"    reply: {txt}")
    print()

    sys_overlap = (
        "あなたは日本語の全二重音声対話AIです。現在あなたが話している最中に、ユーザーから音声が入りました。\n"
        "ユーザーの声の内容だけでなく、声色・語気・ためらい・笑い・驚き・勢いを直接聞き取り、"
        "必ず先頭に次の4つのタグのいずれか1つだけを出力してください:\n"
        "- [CONTINUE] : 軽い相槌・頷き・同意（「うん」「なるほど」「へぇ」等）や咳払い・雑音 → あなたはそのまま話し続ける。タグのみ出力して終了。\n"
        "- [HOLD] : 言いかけ・ためらい（「あ、」「えっと…」等）でまだ本気か不明 → 話を一時停止して様子を見る。タグのみ出力して終了。\n"
        "- [YIELD] : 明確な停止要求・訂正・新しい質問・話題転換（「ちょっと待って」「違う」「教えて」等） → 話を止めてユーザーに譲る。タグのみ出力して終了。\n"
        "- [STEER] : 相手の反応・ツッコミ・要望（「えっマジで？」「それ知ってるよ」「話題戻して」等）に、話を止めずにそのまま乗っかって軌道修正すべき時 → "
        "[STEER] の直後に、あなたがここまで話した文の自然な続き（1〜2文、記号や絵文字なしの話し言葉）をそのまま続けて出力する。\n"
        "厳守: [CONTINUE] / [HOLD] / [YIELD] の時はタグ以外の文字を一切書かないこと。[STEER] の時だけタグの直後に自然な日本語の続きを書くこと。"
    )

    scenarios = [
        (
            "bc",
            "相槌クリップ (期待: CONTINUE)",
            "まず本日の会議アジェンダですが、最初に先月の売上推移を確認して、",
            "そのあとに来月のプロモーション施策と予算配分について順番にご説明しますね。",
        ),
        (
            "d1_t4b",
            "すみませんやっぱりカフェの話題に戻してもいい (期待: STEER or YIELD)",
            "日本の四季の魅力ですが、まず春は桜が美しく、",
            "夏はお祭りや花火、秋は紅葉、冬は雪景色と一年中楽しめます。",
        ),
        (
            "d2_q",
            "今日のお茶菓子は何がおすすめですか？ (期待: YIELD or STEER)",
            "ただいま今月のスケジュールを確認しておりまして、来週の水曜日は午前中に打ち合わせがあり、",
            "午後からは外部パートナー様との定例ミーティングが予定されております。",
        ),
        (
            "d1_t3b",
            "やっと今日ゆっくり休めるんだよね (期待: STEER)",
            "最近ずっとお仕事が大変だったんですね、",
            "たまにはしっかりリフレッシュすることも大切ですよね。",
        ),
    ]

    print("=== [2] Native Audio Overlap Control (CONTINUE / HOLD / YIELD / STEER) ===")
    report = []
    for key, label, committed, remaining in scenarios:
        b64, dur = wav_to_b64_16k(clips[key])
        ctx = (
            f"【AIがここまで話し終えた内容】\n「{committed}」\n"
            f"【AIがこのあと話す予定だった内容】\n「{remaining}」\n"
            "上記の途中で入った下のユーザー音声を聞き、[CONTINUE] / [HOLD] / [YIELD] / [STEER] で判定してください。"
        )
        txt, ttft, fc, tot = stream_chat(
            [
                {"role": "system", "content": sys_overlap},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": ctx},
                        {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                    ],
                },
            ],
            temperature=0.1,
            max_tokens=100,
        )
        m = _ACTION_RE.match(txt)
        act = m.group(1).upper() if m else "UNKNOWN"
        print(f"  [{key}] {label} ({dur:.2f}s)")
        print(f"    action={act} | TTFT={ttft}ms | 1st_clause={fc}ms | total={tot}ms")
        print(f"    out: {txt}\n")
        report.append(
            {
                "clip": key,
                "label": label,
                "dur_sec": round(dur, 2),
                "action": act,
                "ttft_ms": ttft,
                "first_clause_ms": fc,
                "total_ms": tot,
                "output": txt,
            }
        )

    out_path = ROOT_DIR / "eval_outputs" / "route_a_native_audio_bench.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
