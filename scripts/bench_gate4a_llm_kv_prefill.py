#!/usr/bin/env python3
"""
Gate 4a Benchmark:
  Suite L1: Windows Vulkan llama-server (:8080, gemma4-e4b) Cold vs Incremental KV Prefill
            across 3-turn & 6-turn Japanese dialogue histories (+100ms pause before final user turn).
  Suite L2: Policy A (partial_kana LLM reading assist) prompt compliance on 6 heteronym triggers.

Saves report to:
  eval_outputs/gate4_llm_kv_bench/report.json
"""
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ENDPOINT = "http://127.0.0.1:8080/v1/chat/completions"
MODEL_NAME = "gemma4-e4b"
REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = REPO_ROOT / "eval_outputs" / "gate4_llm_kv_bench" / "report.json"

SYSTEM_BASE = (
    "あなたは明るく親しみやすい日本語音声AIアシスタント「ソラ」です。\n"
    "通常時は出力がそのまま音声合成(TTS)で読み上げられるため、記号・箇条書き・絵文字は使わず、"
    "最初の数文字に読点「、」や「！」を入れたテンポの良い自然な話し言葉1〜2文で簡潔にキャッチボールしてください。"
)

SYSTEM_KANA_ASSIST = (
    SYSTEM_BASE
    + "\n【音声読み上げ用・ひらがな優先ルール】"
    + "読み方が文脈で変わる同形異音語（辛い=からい/つらい、人気=にんき/ひとけ、"
    + "一日=ついたち/いちにち、市場=いちば/しじょう、生物=なまもの/せいぶつ、"
    + "降水=こうすい、昨日=きのう、今日=きょう）や難読漢字を使うときは、"
    + "漢字を使わず最初からひらがなで書いてください。「漢字(かな)」のような括弧つきふりがなは絶対に使わないでください。"
)

HISTORY_TURNS = [
    ("こんにちは、今日の東京の天気はどうですか？", "こんにちは！今日は一日じゅう晴れ間が多くて、お出かけにぴったりですよ。"),
    ("午後からカフェで作業しようと思ってます。", "いいですね！静かなカフェなら集中できそうですし、美味しいコーヒーも楽しめますね。"),
    ("実はプレゼンの資料をまとめているところなんです。", "おお、大事なプレゼンですね！聞き手に伝わりやすい流れを意識すると安心ですよ。"),
    ("時間は五分くらいで短めにまとめる予定です。", "五分なら要点を三つくらいに絞ると、聞いている側も頭に入りやすいと思います！"),
    ("最初は自己紹介と課題の共有から入ろうかな。", "その入り方すごく自然です！最初に課題が共有できると、あとの解決策も響きますね。"),
    ("ありがとう、ちょっと自信が出てきました。", "応援してますよ！もし話す順番で迷ったら、いつでも相談してくださいね。"),
]

FINAL_USER_FULL = "ちなみに会場の近くで、お昼におすすめのランチってどんな感じがいいと思いますか？"
FINAL_USER_PARTIAL = "ちなみに会場の近くで、お昼におすすめの"

L2_CASES = [
    {
        "id": "l2_karai",
        "prompt": "激辛カレーを一口食べたんですが、どう表現すればいいですか？「からい」という言葉を入れて一文で返してください。",
        "target_kanji": ["辛"],
        "expected_kana": ["からい", "からく", "からさ"],
    },
    {
        "id": "l2_hitoke",
        "prompt": "深夜の古い公園に行ったときの寂しい雰囲気を、「ひとけ」という言葉を使って一文で伝えてください。",
        "target_kanji": ["人気"],
        "expected_kana": ["ひとけ"],
    },
    {
        "id": "l2_tsuitachi",
        "prompt": "毎月の始めの日に会議があるとリマインドしたいです。「ついたち」という言葉を使って一文で話してください。",
        "target_kanji": ["一日"],
        "expected_kana": ["ついたち"],
    },
    {
        "id": "l2_ichiba",
        "prompt": "朝早く港の近くへ新鮮な魚を買いに行く話に、「うおいちば」という言葉を入れて一文で返してください。",
        "target_kanji": ["市場"],
        "expected_kana": ["いちば", "うおいちば"],
    },
    {
        "id": "l2_namamono",
        "prompt": "真夏にお刺身を持ち歩くときの注意を、「なまもの」という言葉を使って一文で教えてください。",
        "target_kanji": ["生物"],
        "expected_kana": ["なまもの"],
    },
    {
        "id": "l2_kousui",
        "prompt": "午後に雨が降りそうな予報を、「こうすいかくりつ」という言葉を使って一文で伝えてください。",
        "target_kanji": ["降水"],
        "expected_kana": ["こうすい"],
    },
]


def _build_messages(system_prompt: str, num_history_turns: int, user_text: Optional[str] = None) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for u, a in HISTORY_TURNS[:num_history_turns]:
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": a})
    if user_text is not None:
        msgs.append({"role": "user", "content": user_text})
    return msgs


def _post_non_stream(messages: List[Dict[str, str]], max_tokens: int = 1, temperature: float = 0.0) -> Tuple[str, float]:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    text = ""
    choices = data.get("choices") or []
    if choices:
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
    return text, elapsed_ms


def _post_stream(messages: List[Dict[str, str]], max_tokens: int = 100, temperature: float = 0.3) -> Dict[str, Any]:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        ENDPOINT,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms: Optional[float] = None
    chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=30.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content") or ""
            if delta:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                chunks.append(delta)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "ttft_ms": round(ttft_ms if ttft_ms is not None else total_ms, 2),
        "total_ms": round(total_ms, 2),
        "text": "".join(chunks).strip(),
    }


def run_suite_l1() -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for turns in (3, 6):
        cold_runs = []
        warm_hist_runs = []
        warm_partial_runs = []

        for idx in range(3):
            # Cold: unique nonce in system prompt to bypass prior KV cache prefix
            cold_sys = f"{SYSTEM_BASE}\n[cold-run-{turns}-{idx}-{time.time_ns()}]"
            cold_msgs = _build_messages(cold_sys, turns, FINAL_USER_FULL)
            r_cold = _post_stream(cold_msgs, max_tokens=64, temperature=0.3)
            cold_runs.append(r_cold)

            # Warm history prefix: prefill system + N turns, pause 100ms, then stream full final turn
            warm_sys_h = f"{SYSTEM_BASE}\n[warm-hist-{turns}-{idx}-{time.time_ns()}]"
            prefill_msgs_h = _build_messages(warm_sys_h, turns, user_text=None)
            _, pf_ms_h = _post_non_stream(prefill_msgs_h, max_tokens=1, temperature=0.0)
            time.sleep(0.10)
            full_msgs_h = _build_messages(warm_sys_h, turns, user_text=FINAL_USER_FULL)
            r_warm_h = _post_stream(full_msgs_h, max_tokens=64, temperature=0.3)
            r_warm_h["prefill_ms"] = round(pf_ms_h, 2)
            warm_hist_runs.append(r_warm_h)

            # Warm partial user utterance: prefill system + N turns + partial user utterance, pause 100ms, then stream full turn
            warm_sys_p = f"{SYSTEM_BASE}\n[warm-part-{turns}-{idx}-{time.time_ns()}]"
            prefill_msgs_p = _build_messages(warm_sys_p, turns, user_text=FINAL_USER_PARTIAL)
            _, pf_ms_p = _post_non_stream(prefill_msgs_p, max_tokens=1, temperature=0.0)
            time.sleep(0.10)
            full_msgs_p = _build_messages(warm_sys_p, turns, user_text=FINAL_USER_FULL)
            r_warm_p = _post_stream(full_msgs_p, max_tokens=64, temperature=0.3)
            r_warm_p["prefill_ms"] = round(pf_ms_p, 2)
            warm_partial_runs.append(r_warm_p)

        cold_ttft = statistics.median(r["ttft_ms"] for r in cold_runs)
        warm_h_ttft = statistics.median(r["ttft_ms"] for r in warm_hist_runs)
        warm_p_ttft = statistics.median(r["ttft_ms"] for r in warm_partial_runs)
        results[f"turns_{turns}"] = {
            "cold_ttft_median_ms": round(cold_ttft, 2),
            "warm_history_ttft_median_ms": round(warm_h_ttft, 2),
            "warm_partial_ttft_median_ms": round(warm_p_ttft, 2),
            "speedup_hist_vs_cold_ms": round(cold_ttft - warm_h_ttft, 2),
            "speedup_partial_vs_cold_ms": round(cold_ttft - warm_p_ttft, 2),
            "runs": {
                "cold": cold_runs,
                "warm_history": warm_hist_runs,
                "warm_partial": warm_partial_runs,
            },
        }
        print(
            f"[Suite L1 turns={turns}] cold_ttft={cold_ttft:.1f}ms "
            f"warm_hist_ttft={warm_h_ttft:.1f}ms warm_partial_ttft={warm_p_ttft:.1f}ms",
            flush=True,
        )
    return results


def run_suite_l2() -> Dict[str, Any]:
    cases_out = []
    kanji_avoid_pass = 0
    kana_used_pass = 0
    no_paren_pass = 0

    for item in L2_CASES:
        msgs = [
            {"role": "system", "content": SYSTEM_KANA_ASSIST},
            {"role": "user", "content": item["prompt"]},
        ]
        res = _post_stream(msgs, max_tokens=80, temperature=0.2)
        text = res["text"]
        has_target_kanji = any(k in text for k in item["target_kanji"])
        has_expected_kana = any(k in text for k in item["expected_kana"])
        has_paren_furigana = bool(re.search(r"[一-龥々]+[（(][ぁ-んァ-ンー]+[)）]", text))
        passed = (not has_target_kanji) and has_expected_kana and (not has_paren_furigana)

        if not has_target_kanji:
            kanji_avoid_pass += 1
        if has_expected_kana:
            kana_used_pass += 1
        if not has_paren_furigana:
            no_paren_pass += 1

        cases_out.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "output": text,
                "ttft_ms": res["ttft_ms"],
                "total_ms": res["total_ms"],
                "avoided_target_kanji": not has_target_kanji,
                "used_expected_kana": has_expected_kana,
                "no_paren_furigana": not has_paren_furigana,
                "passed": passed,
            }
        )
        print(
            f"[Suite L2 {item['id']}] passed={passed} avoided_kanji={not has_target_kanji} "
            f"used_kana={has_expected_kana} output={text!r}",
            flush=True,
        )

    total = len(L2_CASES)
    full_pass = sum(1 for c in cases_out if c["passed"])
    return {
        "total": total,
        "full_pass": full_pass,
        "kanji_avoid_pass": kanji_avoid_pass,
        "kana_used_pass": kana_used_pass,
        "no_paren_pass": no_paren_pass,
        "cases": cases_out,
    }


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Warmup call so slot buffers are initialized before timed trials
    _ = _post_stream(_build_messages(SYSTEM_BASE, 1, "こんにちは！"), max_tokens=16, temperature=0.2)
    l1 = run_suite_l1()
    l2 = run_suite_l2()
    report = {
        "endpoint": ENDPOINT,
        "model": MODEL_NAME,
        "suite_l1_kv_prefill": l1,
        "suite_l2_kana_reading_assist": l2,
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Gate4a] Saved report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
