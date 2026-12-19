#!/usr/bin/env python3
"""
Gate 3 Benchmark (Part 2): Fun-CosyVoice3-0.5B-2512
  - Suite C1: Upstream Stock Streaming (token_hop_len=25, stock 100ms poll, fp16=False)
  - Suite C2: Low-Latency Tuned Native Bi-Streaming (live Generator text -> audio chunks,
              5ms poll, token_hop_len sweep [10, 6], Kanji vs Katakana + 06_bc_to_main)
  - Also checks fp16=True stability/speed on ROCm if supported.
"""
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

COSY_ROOT = "/home/ayame/tts_eval_sandbox/CosyVoice"
MATCHA_ROOT = "/home/ayame/tts_eval_sandbox/CosyVoice/third_party/Matcha-TTS"
COSY_DEPS = "/home/ayame/tts_eval_sandbox/cosy_deps"
for p in (COSY_ROOT, MATCHA_ROOT, COSY_DEPS):
    if p not in sys.path:
        sys.path.insert(0, p)

_FALLBACK_SP = "/home/ayame/Irodori-TTS/.venv/lib/python3.10/site-packages"
if os.path.isdir(_FALLBACK_SP) and _FALLBACK_SP not in sys.path:
    sys.path.append(_FALLBACK_SP)

import importlib.util as _ilu
import logging as _logging


def _ensure_stub(mod_name: str, attrs: Optional[dict] = None) -> None:
    if mod_name in sys.modules:
        return
    try:
        if _ilu.find_spec(mod_name) is not None:
            return
    except (ImportError, ValueError):
        pass
    m = types.ModuleType(mod_name)
    if attrs:
        for k, v in attrs.items():
            setattr(m, k, v)
    sys.modules[mod_name] = m


# Offline / training-only shims (unused at CosyVoice3 inference time)
_ensure_stub("modelscope", {"snapshot_download": lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline"))})
_ensure_stub("pyworld")
_ensure_stub("pyarrow", {"__path__": []})
_ensure_stub("pyarrow.parquet")

# Load real matcha.utils.audio from disk while bypassing training-only matcha/utils/__init__.py
import matcha as _matcha_pkg
_mu = types.ModuleType("matcha.utils")
_mu.__path__ = [os.path.join(MATCHA_ROOT, "matcha", "utils")]
_mp = types.ModuleType("matcha.utils.pylogger")
_mp.get_pylogger = lambda name=__name__: _logging.getLogger(name)
_mu.pylogger = _mp
sys.modules["matcha.utils"] = _mu
sys.modules["matcha.utils.pylogger"] = _mp
_matcha_pkg.utils = _mu

_audio_spec = _ilu.spec_from_file_location(
    "matcha.utils.audio",
    os.path.join(MATCHA_ROOT, "matcha", "utils", "audio.py"),
)
_ma = _ilu.module_from_spec(_audio_spec)
sys.modules["matcha.utils.audio"] = _ma
_audio_spec.loader.exec_module(_ma)
_mu.audio = _ma

import cosyvoice.cli.model as cosy_model_mod
from cosyvoice.cli.cosyvoice import AutoModel

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "eval_outputs" / "gate3_bistream_tts_bench"
WAV_DIR = OUT_DIR / "wavs" / "cosyvoice3"


def _to_repo_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)
MANIFEST_PATH = Path("/home/ayame/maai_talk_workspace/voices/voices_manifest.json")
COSY_SNAP_ROOT = Path("/home/ayame/.cache/huggingface/hub/models--FunAudioLLM--Fun-CosyVoice3-0.5B-2512/snapshots")

PROMPTS = [
    {
        "id": "01_backchannel",
        "speaker": "spk_bright_assistant",
        "kanji": "うんうん、なるほどね。",
        "kana": "ウンウン、ナルホドネ。",
    },
    {
        "id": "02_short_clause",
        "speaker": "spk_bright_assistant",
        "kanji": "はい、もちろんです！",
        "kana": "ハイ、モチロンデス！",
    },
    {
        "id": "03_mid_clause",
        "speaker": "spk_bright_assistant",
        "kanji": "外はもう暗いから、風邪ひかないように気をつけてくださいね。",
        "kana": "ソト ワ モウ クライ カラ、カゼ ヒカナイ ヨウニ キヲ ツケテ クダサイネ。",
    },
    {
        "id": "04_butler_clause",
        "speaker": "spk_polite_butler",
        "kanji": "承知いたしました、旦那様。ただいま予定を確認いたします。",
        "kana": "ショウチ イタシマシタ、ダンナサマ。タダイマ ヨテイ ヲ カクニン イタシマス。",
    },
    {
        "id": "05_kanji_hard",
        "speaker": "spk_bright_assistant",
        "kanji": "明日の午後から降水確率が上がり、夕方以降は強風に注意が必要です。",
        "kana": "アシタ ノ ゴゴ カラ コウスイ カクリツ ガ アガリ、ユウガタ イコウ ワ キョウフウ ニ チュウイ ガ ヒツヨウ デス。",
    },
]

BC_TO_MAIN_SPEC = {
    "id": "06_bc_to_main",
    "speaker": "spk_bright_assistant",
    "kanji_full": "うんうん、たしかにそれは大変だったね。少し休んだほうがいいよ。",
    "kana_full": "ウンウン、タシカニ ソレ ワ タイヘン ダッタネ。スコシ ヤスンダ ホウガ イイヨ。",
    "kanji_schedule": [
        ("うんうん、", 0.0),
        ("たしかに", 120.0),
        ("それは", 40.0),
        ("大変", 40.0),
        ("だったね。", 40.0),
        ("少し", 40.0),
        ("休んだ", 40.0),
        ("ほうが", 40.0),
        ("いいよ。", 40.0),
    ],
    "kana_schedule": [
        ("ウンウン、", 0.0),
        ("タシカニ ", 120.0),
        ("ソレ ワ ", 40.0),
        ("タイヘン ", 40.0),
        ("ダッタネ。", 40.0),
        ("スコシ ", 40.0),
        ("ヤスンダ ", 40.0),
        ("ホウガ ", 40.0),
        ("イイヨ。", 40.0),
    ],
}


def resolve_cosy_dir() -> str:
    for d in sorted(COSY_SNAP_ROOT.iterdir()):
        if (d / "cosyvoice3.yaml").exists():
            return str(d)
    raise FileNotFoundError(f"No snapshot with cosyvoice3.yaml under {COSY_SNAP_ROOT}")


def load_speakers() -> Dict[str, dict]:
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    return {k: manifest[k] for k in ("spk_bright_assistant", "spk_polite_butler")}


def make_text_generator(schedule: List[Tuple[str, float]]) -> Generator[str, None, None]:
    for piece, delay_ms in schedule:
        if delay_ms > 0:
            time.sleep(delay_ms / 1000.0)
        yield piece


def chunk_schedule(text: str, step: int = 4, delay_ms: float = 40.0) -> List[Tuple[str, float]]:
    pieces = [text[i:i + step] for i in range(0, len(text), step)]
    return [(p, 0.0 if i == 0 else delay_ms) for i, p in enumerate(pieces)]


class PatchedModelTime:
    """Temporarily replace time.sleep inside cosyvoice.cli.model for fast polling."""

    def __init__(self, poll_sleep_s: float):
        self.poll_sleep_s = poll_sleep_s
        self._orig_time = cosy_model_mod.time

    def __enter__(self):
        orig_time = self._orig_time

        class _FastTimeProxy:
            def __getattr__(self, item):
                return getattr(orig_time, item)

            def sleep(self_inner, secs: float):
                if abs(secs - 0.1) < 1e-6:
                    return orig_time.sleep(self.poll_sleep_s)
                return orig_time.sleep(secs)

        cosy_model_mod.time = _FastTimeProxy()
        return self

    def __exit__(self, exc_type, exc, tb):
        cosy_model_mod.time = self._orig_time


def run_one(
    cv,
    suite: str,
    prompt_id: str,
    speaker_id: str,
    ground_truth_text: str,
    tts_input,
    script_type: str,
    token_hop_len: int,
    poll_sleep_s: float,
    save_wav: bool = True,
) -> dict:
    # Reset mutable hop len state on CosyVoice2/3Model before every run
    cv.model.token_hop_len = token_hop_len
    cv.model.token_max_hop_len = 4 * token_hop_len

    spk_token_len = int(cv.frontend.spk2info[speaker_id]["flow_prompt_speech_token"].shape[1])
    prompt_pad = int(np.ceil(spk_token_len / token_hop_len) * token_hop_len - spk_token_len)

    pcm_chunks: List[np.ndarray] = []
    chunk_times: List[float] = []
    first_chunk_audio_ms: Optional[float] = None
    sr = int(cv.sample_rate)

    t0 = time.perf_counter()
    with PatchedModelTime(poll_sleep_s):
        for out in cv.inference_zero_shot(
            tts_text=tts_input,
            prompt_text="",
            prompt_wav="",
            zero_shot_spk_id=speaker_id,
            stream=True,
            text_frontend=False,
        ):
            arr = out["tts_speech"].flatten().cpu().numpy().astype(np.float32)
            now = time.perf_counter()
            chunk_times.append(now)
            if first_chunk_audio_ms is None:
                first_chunk_audio_ms = len(arr) / sr * 1000.0
            pcm_chunks.append(arr)

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    full_audio = np.concatenate(pcm_chunks) if pcm_chunks else np.zeros(1, dtype=np.float32)
    audio_sec = len(full_audio) / sr
    ttfa_ms = (chunk_times[0] - t0) * 1000.0 if chunk_times else total_wall_ms
    inter_gaps = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    max_gap_ms = max(inter_gaps) if inter_gaps else 0.0
    rtf = (total_wall_ms / 1000.0) / max(audio_sec, 1e-6)

    wav_path_str = None
    if save_wav:
        WAV_DIR.mkdir(parents=True, exist_ok=True)
        wav_path = WAV_DIR / f"{suite}_{script_type}_{prompt_id}.wav"
        sf.write(str(wav_path), full_audio, sr)
        wav_path_str = _to_repo_rel(wav_path)

    return {
        "suite": suite,
        "prompt_id": prompt_id,
        "speaker": speaker_id,
        "text": ground_truth_text,
        "script_type": script_type,
        "token_hop_len": token_hop_len,
        "effective_first_hop_with_pad": token_hop_len + prompt_pad,
        "poll_sleep_ms": round(poll_sleep_s * 1000.0, 1),
        "ttfa_ms": round(ttfa_ms, 2),
        "first_chunk_audio_ms": round(first_chunk_audio_ms or 0.0, 2),
        "total_wall_ms": round(total_wall_ms, 2),
        "audio_sec": round(audio_sec, 3),
        "rtf": round(rtf, 3),
        "chunk_count": len(pcm_chunks),
        "max_inter_chunk_gap_ms": round(max_gap_ms, 2),
        "wav_path": wav_path_str,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_cosy_dir()
    speakers = load_speakers()

    # Check fp16 stability first, fallback to fp16=False if needed
    selected_fp16 = False
    fp16_note = "not_tested"
    print(f"[Gate3-Cosy3] Checking fp16 stability from {model_dir}...", flush=True)
    try:
        t_chk = time.perf_counter()
        cv_test = AutoModel(model_dir=model_dir, fp16=True)
        spk0 = speakers["spk_bright_assistant"]
        cv_test.add_zero_shot_spk(
            "You are a helpful assistant.<|endofprompt|>" + spk0["ref_text"],
            spk0["wav_path"],
            "spk_bright_assistant",
        )
        chunks = list(
            cv_test.inference_zero_shot(
                "テストデス。", "", "", zero_shot_spk_id="spk_bright_assistant", stream=True, text_frontend=False
            )
        )
        cat = np.concatenate([c["tts_speech"].flatten().cpu().numpy() for c in chunks])
        if np.isnan(cat).any() or np.abs(cat).max() < 1e-4:
            raise RuntimeError("NaN or silent output in fp16=True")
        selected_fp16 = True
        fp16_note = f"fp16_ok ({(time.perf_counter() - t_chk)*1000:.0f}ms)"
        cv = cv_test
    except Exception as exc:
        fp16_note = f"fp16_failed_fallback_fp32: {type(exc).__name__}: {exc}"
        print(f"[Gate3-Cosy3] {fp16_note}", flush=True)
        try:
            del cv_test
        except Exception:
            pass
        torch.cuda.empty_cache()
        cv = None

    t_load0 = time.perf_counter()
    if cv is None:
        cv = AutoModel(model_dir=model_dir, fp16=False)
        selected_fp16 = False
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    for spk_id, info in speakers.items():
        cv.add_zero_shot_spk(
            "You are a helpful assistant.<|endofprompt|>" + info["ref_text"],
            info["wav_path"],
            spk_id,
        )

    # Warmup both speakers
    for spk_id in speakers:
        cv.model.token_hop_len = 25
        cv.model.token_max_hop_len = 100
        for _ in cv.inference_zero_shot(
            "ウォームアップデス。", "", "", zero_shot_spk_id=spk_id, stream=True, text_frontend=False
        ):
            pass

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    idle_vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)

    runs: List[dict] = []

    # Suite C1: Stock upstream streaming (hop=25, sleep=0.1s) on prompts 02, 03, 05
    c1_prompts = [PROMPTS[1], PROMPTS[2], PROMPTS[4]]
    for script_type in ("kanji", "kana"):
        for p in c1_prompts:
            res = run_one(
                cv,
                suite="c1_stock_hop25",
                prompt_id=p["id"],
                speaker_id=p["speaker"],
                ground_truth_text=p["kanji"],
                tts_input=p[script_type],
                script_type=script_type,
                token_hop_len=25,
                poll_sleep_s=0.1,
                save_wav=True,
            )
            runs.append(res)
            print(
                f"[c1_stock_{script_type}] {p['id']}: ttfa={res['ttfa_ms']}ms "
                f"1st_audio={res['first_chunk_audio_ms']}ms rtf={res['rtf']}",
                flush=True,
            )

    # Suite C2: Tuned Bi-streaming (generator input, poll=5ms, hop in [10, 6])
    for hop in (10, 6):
        suite = f"c2_bistream_hop{hop}"
        for script_type in ("kanji", "kana"):
            for p in PROMPTS:
                sched = chunk_schedule(p[script_type], step=4, delay_ms=40.0)
                res = run_one(
                    cv,
                    suite=suite,
                    prompt_id=p["id"],
                    speaker_id=p["speaker"],
                    ground_truth_text=p["kanji"],
                    tts_input=make_text_generator(sched),
                    script_type=script_type,
                    token_hop_len=hop,
                    poll_sleep_s=0.005,
                    save_wav=True,
                )
                runs.append(res)
                print(
                    f"[{suite}_{script_type}] {p['id']}: ttfa={res['ttfa_ms']}ms "
                    f"1st_audio={res['first_chunk_audio_ms']}ms rtf={res['rtf']}",
                    flush=True,
                )

            # 06_bc_to_main continuous generator test
            sched_key = f"{script_type}_schedule"
            res_bc = run_one(
                cv,
                suite=suite,
                prompt_id=BC_TO_MAIN_SPEC["id"],
                speaker_id=BC_TO_MAIN_SPEC["speaker"],
                ground_truth_text=BC_TO_MAIN_SPEC["kanji_full"],
                tts_input=make_text_generator(BC_TO_MAIN_SPEC[sched_key]),
                script_type=script_type,
                token_hop_len=hop,
                poll_sleep_s=0.005,
                save_wav=True,
            )
            runs.append(res_bc)
            print(
                f"[{suite}_{script_type}] 06_bc_to_main: ttfa={res_bc['ttfa_ms']}ms "
                f"1st_audio={res_bc['first_chunk_audio_ms']}ms rtf={res_bc['rtf']}",
                flush=True,
            )

    torch.cuda.synchronize()
    peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    free_bytes, total_bytes = torch.cuda.mem_get_info()

    summary = {
        "model_id": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        "snapshot_dir": model_dir,
        "fp16_active": selected_fp16,
        "fp16_note": fp16_note,
        "load_ms": round(load_ms, 1),
        "idle_vram_mb": round(idle_vram_mb, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "device_free_mb": round(free_bytes / (1024 ** 2), 1),
        "device_total_mb": round(total_bytes / (1024 ** 2), 1),
        "runs": runs,
    }
    out_path = OUT_DIR / "cosyvoice3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[Gate3-Cosy3] Done! fp16={selected_fp16} peak_vram={peak_vram_mb:.1f} MB -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
