"""
Route-A: 音声ネイティブ全二重 (Audio-Native Perception + In-Flight Steering) エンジン.

従来の「VAD → ASR(文字化) → 正規表現/二択判定 → 破棄して再生成」という継ぎ接ぎを排し、
Gemma 4 E4B (llama-server + --mmproj) へ生のユーザー音声 (`input_audio`) を直接入力し、
1回のストリーミング推論で以下を統合実行する:
  - `[CONTINUE]` : 相槌・軽い頷き・環境音 → AIはそのまま話し続ける (2〜3トークンで終了)
  - `[HOLD]`     : 言いかけ・ためらい → 声帯バッファを破棄せず一時停止して様子を見る
  - `[YIELD]`    : 本気の割り込み・訂正・停止要求 → 発話を止めてユーザーへターンを譲る
  - `[STEER]`    : 話しながら軌道修正 → 同じ推論ストリームのまま直後に続く修正済み応答文節を流し、
                   現在再生中の1文節を言い切った直後にシームレスに繋ぐ
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass, field
import http.client
import io
import json
import math
from pathlib import Path
from queue import Empty, Queue
import re
import socket
import struct
from threading import Event, Lock, Thread, current_thread
import time
from typing import Any, Callable, Deque, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union
import urllib.parse
import wave

import torch
import torch.nn.functional as F

from ..llm.backends import ClauseStreamParser, LLMStreamEvent, SpeechStyleDirective, strip_thinking_blocks
from ..models.config import DuplexKitConfig
from ..tts.zero_shot_tts import (
    BaseZeroShotTTSBackend,
    SpeakerProfile,
    StreamingVocalCordBuffer,
    create_tts_backend,
)
from .tool_executor import AsyncToolExecutor, CompletedToolResult


DuplexAction = Literal["CONTINUE", "HOLD", "YIELD", "STEER"]

_ACTION_TAG_RE = re.compile(r"^\s*\[?(CONTINUE|HOLD|YIELD|STOP|STEER)\]?[:：\s]*", re.IGNORECASE)
_IGNORE_TAG_RE = re.compile(r"^\s*\[?IGNORE\]?[\s。.]*$", re.IGNORECASE)
_WAIT_TAG_RE = re.compile(r"^\s*\[?WAIT\]?[\s。.]*$", re.IGNORECASE)
_NUDGE_TAG_RE = re.compile(r"^\s*\[?NUDGE\]?[:：\s]*", re.IGNORECASE)
_RESPOND_PREFIX_RE = re.compile(r"^\s*\[?RESPOND\]?[:：\s]*", re.IGNORECASE)
_SHORT_STYLE_RE = re.compile(r"^\s*\[(C|G|E|N)\]\s*", re.IGNORECASE)
_SHORT_STYLE_MAP = {
    "C": "cheerful",
    "G": "gentle",
    "E": "empathetic",
    "N": "natural",
}
_SILENT_TAG_RE = re.compile(r"^\s*\[?SILENT\]?[\s。.]*$", re.IGNORECASE)


def _resample_24k_to_16k_antialias(wav: torch.Tensor) -> torch.Tensor:
    """24kHz -> 16kHz (ratio 2/3) のアンチエイリアシング付きポリフェーズ簡易リサンプリング."""
    if wav.numel() < 16:
        return wav
    # 7.2kHz 付近の簡易ローパスフィルタ (窓付き sinc, taps=31) をかけてから線形補間することで折り返し雑音を抑制
    taps = 31
    half = taps // 2
    n = torch.arange(-half, half + 1, dtype=torch.float32)
    cutoff = 0.31  # 7.44kHz / 24kHz (< Nyquist 8kHz)
    sinc = torch.where(n == 0, torch.ones_like(n) * (2.0 * cutoff), torch.sin(2.0 * torch.pi * cutoff * n) / (torch.pi * n))
    win = torch.hann_window(taps, periodic=False, dtype=torch.float32)
    kernel = (sinc * win)
    kernel = (kernel / kernel.sum().clamp(min=1e-8)).view(1, 1, -1)
    padded = F.pad(wav.view(1, 1, -1), (half, half), mode="reflect")
    filtered = F.conv1d(padded, kernel).view(-1)
    n_out = max(1, int(round(float(filtered.numel()) * 16000.0 / 24000.0)))
    return F.interpolate(filtered.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)


def compute_relative_level_db(
    pcm: torch.Tensor,
    reference_rms: Optional[float],
) -> Optional[float]:
    """主話者の基準 RMS に対する入力発話の相対音量 (dB) を算出する."""
    if reference_rms is None or reference_rms <= 1e-5:
        return None
    wav = pcm.detach().cpu().float().view(-1)
    if wav.numel() == 0:
        return None
    wav = wav - wav.mean()
    # 無音区間を除いたアクティブ区間（上位エネルギー部）の RMS で比較する
    abs_w = wav.abs()
    peak = float(abs_w.max().item())
    if peak <= 1e-6:
        return -60.0
    active = wav[abs_w >= max(0.004, peak * 0.15)]
    target = active if active.numel() >= 64 else wav
    rms = float(torch.sqrt(torch.mean(target * target) + 1e-12).item())
    if rms <= 1e-6:
        return -60.0
    return round(20.0 * math.log10(rms / float(reference_rms)), 1)


def encode_pcm_to_wav_base64(
    pcm: torch.Tensor,
    sample_rate: int = 24000,
    target_sr: int = 16000,
    max_gain: float = 2.0,
    reference_rms: Optional[float] = None,
    preserve_relative_level: bool = True,
) -> str:
    """
    float32 PCM 波形を DC除去・相対音量保持正規化・アンチエイリアス付きリサンプリングして
    16kHz 16-bit mono WAV Base64 へ変換する.
    過度なピーク正規化を避けることで、遠方の第三者発話や環境会話が主話者と同音量へ持ち上がるのを防ぐ.
    """
    wav = pcm.detach().cpu().float().view(-1)
    if wav.numel() == 0:
        wav = torch.zeros(int(target_sr * 0.1), dtype=torch.float32)
    else:
        # 1. DC オフセット除去 & 前後の無音余白トリム (オーディオエンコーダの無駄トークン削減で TTFT 短縮)
        wav = wav - wav.mean()
        abs_w = wav.abs()
        peak = float(abs_w.max().item())
        if peak > 0.012:
            nz = torch.nonzero(abs_w >= max(0.006, peak * 0.04), as_tuple=False).view(-1)
            if nz.numel() > 0:
                pad = int(0.08 * sample_rate)
                s_idx = max(0, int(nz[0].item()) - pad)
                e_idx = min(wav.numel(), int(nz[-1].item()) + pad)
                if e_idx - s_idx >= int(0.16 * sample_rate):
                    wav = wav[s_idx:e_idx]
        # 2. 相対音量レベルを壊さない穏やかなピーク正規化
        #    - 過大入力 (peak > 0.72) はクリップ防止で減衰
        #    - 増幅上限を既定 2.0 倍に抑え、さらに主話者基準 RMS より著しく小さい遠方音声は 1.25 倍以下に抑制
        rms = float(torch.sqrt(torch.mean(wav * wav) + 1e-12).item())
        peak = float(wav.abs().max().item())
        if rms >= 0.008 and peak > 1e-4:
            effective_max_gain = max(1.0, float(max_gain))
            if preserve_relative_level and reference_rms is not None and reference_rms > 1e-4:
                if rms < float(reference_rms) * 0.45:
                    effective_max_gain = min(effective_max_gain, 1.25)
            gain = min(effective_max_gain, 0.72 / peak)
            if gain > 1.05 or gain < 0.95:
                wav = wav * gain
        # 3. リサンプリング
        if sample_rate == 24000 and target_sr == 16000:
            wav = _resample_24k_to_16k_antialias(wav)
        elif sample_rate != target_sr:
            n_out = max(1, int(round(float(wav.numel()) * float(target_sr) / float(sample_rate))))
            wav = F.interpolate(wav.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)

    wav = torch.clamp(wav, -1.0, 1.0)
    pcm16 = (wav * 32767.0).to(torch.int16).numpy().tobytes()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def load_wav_to_base64_16k(wav_path: str) -> Tuple[str, float]:
    """ローカル WAV ファイルを読み込み 16kHz mono WAV の Base64 と尺(秒)を返す."""
    with wave.open(wav_path, "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Unsupported sample width: {sw} (expected 16-bit PCM)")
    n_samples = len(raw) // 2
    ints = struct.unpack(f"<{n_samples}h", raw)
    t = torch.tensor(ints, dtype=torch.float32) / 32768.0
    if n_ch > 1:
        t = t.view(-1, n_ch).mean(dim=1)
    dur_sec = float(t.numel()) / float(max(1, sr))
    return encode_pcm_to_wav_base64(t, sample_rate=sr, target_sr=16000), dur_sec


@dataclass
class NativeDuplexControlResult:
    """音声ネイティブ制御＋インフライト・ステアリングの1ステップ結果."""

    action: DuplexAction
    steered_text: str = ""
    raw_output: str = ""
    action_latency_ms: float = 0.0
    first_clause_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    clauses: List[str] = field(default_factory=list)


class NativeAudioDuplexBrain:
    """
    Route-A: Gemma 4 E4B (llama-server + --mmproj) に対して生音声 (`input_audio`) を直接送り、
    1回のストリーミング推論で {CONTINUE / HOLD / YIELD / STEER(+修正後テキスト)} を返す
    Single-Brain 音声ネイティブ全二重クライアント.
    """

    OVERLAP_RULES = (
        "AI発話中にユーザー音声が入りました。全二重の自然な掛け合いとして、声色・笑い・語気・距離感を直接聴き、先頭に次のタグ1つだけを出力:\n"
        "- [CONTINUE] : 「うん」「へー」「なるほど」等の相槌・頷き・笑い・物音、またはテレビや周囲の第三者の声 → タグのみ（AIは止めずに話し続ける）。\n"
        "- [STEER] : ★優先★ 感想・ツッコミ・要望・質問・話題変更・深掘り（「もっと詳しく」「例えば？」等） → タグ直後にここまで話した内容から自然に繋がる話し言葉を続けて出力（簡単な掛け合いは1〜2文、質問や詳しい説明を求められたら3〜6文程度でしっかり話してよい）。\n"
        "- [HOLD] : 「あ、」「えっと…」等の言いかけ → タグのみ。\n"
        "- [YIELD] : 「ちょっと待って」「ストップ」「やめて」等の明確な制止や、ユーザーが本格的に別の話を始めたとき → タグのみ。"
    )

    LISTENING_BC_RULES = (
        "ユーザーが話している途中に重ねる自然な傾聴相槌（2〜8文字、記号なし。例: うんうん / へー / なるほど / そうなんですね / わかります）を1つ出力。"
        "質問の直前や雑音・不自然なタイミングなら `[SILENT]` のみ出力。"
    )

    MEMORY_TRANSCRIBE_RULES = (
        "音声をそのまま簡潔な日本語テキスト1文に書き起こしてください。返答や解説、括弧、前置きは一切書かず、"
        "話された内容だけを出力してください。聞き取れない・無音・雑音だけなら空文字を返してください。"
    )

    DIRECT_TURN_RULES = (
        "生音声から言葉と感情・声色を汲み取り、先頭にトーンタグ1つ([C]=明るい [G]=優しい [E]=共感・労い [N]=自然)を付け、"
        "続けて絵文字なしの自然な話し言葉で応答してください（自然な位置に読点「、」を入れてください）。"
        "長さの目安: 挨拶や軽い雑談は1〜2文でテンポよく、説明・解説・ストーリー・詳しい話を求められたときや「続けて」「それで？」「もっと詳しく」と促されたときは、出し惜しみせず4〜8文程度で分かりやすくしっかり話してください。"
        "文脈上トーンを変える箇所では文頭に `[C]/[G]/[E]/[N]` を、余韻や話題転換の明確な間を入れたい文末には `[p:s]`(短い間) / `[p:m]`(標準の間) / `[p:l]`(深い間) を1つだけ付けて構いません。"
        "人の日本語発話ではなく物音・雑音・無音、またはテレビや周囲の第三者の声（自分宛ではない遠くの会話・独り言）だけなら `[IGNORE]` のみ出力。"
    )

    DIRECT_TURN_WITH_WAIT_RULES = (
        "生音声の言葉・文脈・語尾のイントネーションを聴き、ユーザーの発話が完結したか文脈で判定し、必ず次の先頭タグから始めてください。\n"
        "- [WAIT] : 話の途中の息継ぎや接続表現で止まっている（「〜んだけど」「〜から」「〜ので」「〜て」「〜で」「〜について」「昨日さ、」などユーザー自身の話がまだ続く文脈）。タグのみ出力。※ただし「続けて」「それで？」「もっと詳しく」「うん、それで？」「続きを教えて」のようにAIに続きを促す短い発話は絶対に `[WAIT]` にせず、下のトーンタグで直前の話題の続きをしっかり話してください。\n"
        "- [NUDGE] : 「えーっと…」「あのー…」「うーん…」のように言い淀んだり言葉に詰まっている。タグ直後に続きを優しく促す極短の相槌（2〜8文字、例: うんうん / はい、どうぞ / ええ、それで？）のみ出力。\n"
        "- [IGNORE] : 人の発話ではない物音・雑音・無音、またはテレビや周囲の第三者の声（明らかに自分宛ではない遠くの会話・独り言）のみ。タグのみ出力。\n"
        "- [C] / [G] / [E] / [N] : 質問・依頼・報告の言い切り・挨拶・続きの促しなど、AIの応答を待っているとき。"
        "先頭にトーンタグ1つ([C]=明るい [G]=優しい [E]=共感・労い [N]=自然)を付け、続けて絵文字なしの自然な話し言葉で応答してください（自然な位置に読点「、」を入れてください）。"
        "長さの目安: 挨拶や軽い雑談は1〜2文でテンポよく、説明・解説・ストーリー・詳しい話を求められたときや「続けて」「それで？」「もっと詳しく」と促されたときは、省略せず4〜8文程度で分かりやすくしっかり話してください。"
        "文脈に合わせて途中で `[C]/[G]/[E]/[N]` でトーンを切り替えたり、文末に `[p:s]` / `[p:m]` / `[p:l]` を添えて構いません。"
    )

    SELECTIVE_THINKING_RULES = (
        "【簡潔思考モード】必要な場合のみ `<think>...</think>` の中に1〜2行の短い確認メモを書いてから、"
        "`</think>` の直後に必ず先頭タグ（`[WAIT]` / `[NUDGE]` / `[IGNORE]` / `[C|G|E|N]`）または `<tool_call>` を出力してください。"
    )

    def __init__(
        self,
        api_base_url: str = "http://127.0.0.1:8080/v1",
        model_name: str = "gemma4-e4b",
        timeout_sec: float = 20.0,
    ):
        self.api_base_url = api_base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_sec = float(timeout_sec)
        self._parsed = urllib.parse.urlparse(self.api_base_url)
        # Slot 0 (本編) / Slot 1 (オーバーラップ判定) / Slot 2 (非同期メモリ書き起こし) で独立した Keep-Alive 接続を保持
        self._slot_locks: Dict[int, Lock] = {0: Lock(), 1: Lock(), 2: Lock()}
        self._slot_conns: Dict[int, Optional[http.client.HTTPConnection]] = {0: None, 1: None, 2: None}

    def _stream_chat_completions(self, req_obj: Dict[str, Any]) -> Iterator[str]:
        """スロット別 Keep-Alive + TCP_NODELAY ストリーミング接続 (Slot 0 と Slot 1 の並列実行に対応)."""
        slot_id = int(req_obj.get("id_slot", 0))
        if slot_id not in self._slot_locks:
            slot_id = 0
        payload = json.dumps(req_obj, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Connection": "keep-alive",
        }
        host = self._parsed.hostname or "127.0.0.1"
        port = self._parsed.port or 8080
        req_path = f"{self._parsed.path.rstrip('/')}/chat/completions"

        lock = self._slot_locks[slot_id]
        with lock:
            resp = None
            for _ in range(2):
                conn = self._slot_conns[slot_id]
                try:
                    if conn is None:
                        conn = http.client.HTTPConnection(host, port, timeout=self.timeout_sec)
                        self._slot_conns[slot_id] = conn
                    conn.request("POST", req_path, body=payload, headers=headers)
                    if conn.sock is not None:
                        try:
                            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    resp = conn.getresponse()
                    if resp.status >= 400:
                        err_body = resp.read().decode("utf-8", errors="ignore")
                        raise RuntimeError(f"llama-server HTTP {resp.status}: {err_body[:300]}")
                    break
                except (http.client.HTTPException, OSError, TimeoutError):
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:
                            pass
                    self._slot_conns[slot_id] = None
            if resp is None:
                raise RuntimeError("Failed to connect to llama-server")

            saw_done = False
            early_stop = False
            try:
                while True:
                    raw_line = resp.readline()
                    if not raw_line:
                        break
                    line = raw_line.decode("utf-8", errors="ignore").strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        saw_done = True
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content")
                        if content:
                            yield str(content)
                    except Exception:
                        continue
            except GeneratorExit:
                early_stop = True
                raise
            finally:
                if saw_done and not early_stop:
                    try:
                        resp.read()
                    except Exception:
                        self._close_slot_conn(slot_id)
                else:
                    try:
                        resp.close()
                    except Exception:
                        pass
                    self._close_slot_conn(slot_id)

    def _close_slot_conn(self, slot_id: int) -> None:
        conn = self._slot_conns.get(slot_id)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._slot_conns[slot_id] = None

    @staticmethod
    def _build_clean_history_messages(
        recent_history: Optional[List[Dict[str, Any]]],
        max_messages: int = 10,
    ) -> List[Dict[str, str]]:
        """
        Gemma 4 のチャットテンプレート制約（user/assistant 交互）を守りつつ、
        直近のテキスト会話履歴をクリーンに構築する.
        """
        if not recent_history:
            return []
        cleaned: List[Dict[str, str]] = []
        for m in recent_history[-max_messages:]:
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            raw_content = m.get("content")
            if isinstance(raw_content, str):
                text = raw_content.strip()
            else:
                text = "（ユーザー発話）"
            # 過去アシスタント発話に含まれる <think>...</think> ブロックは履歴投入時に自動削除して KV 圧迫を防ぐ
            if role == "assistant":
                text = strip_thinking_blocks(text)
            if not text:
                continue
            if cleaned and cleaned[-1]["role"] == role:
                cleaned[-1]["content"] = f"{cleaned[-1]['content']}\n{text}"
            else:
                cleaned.append({"role": role, "content": text})
        # 先頭が assistant だとテンプレート違反になるため先頭 assistant を落とす
        while cleaned and cleaned[0]["role"] != "user":
            cleaned.pop(0)
        # 末尾が user のままだと次に積む今回の user 音声と連続するため、末尾の未完了 user は落とす
        while cleaned and cleaned[-1]["role"] == "user":
            cleaned.pop()
        return cleaned

    def transcribe_user_audio_for_memory(
        self,
        user_audio_b64: str,
        max_new_tokens: int = 96,
    ) -> str:
        """
        マルチターン記憶補完用: Slot 1 を使い、確定済みユーザー音声を非同期で簡潔な日本語テキストへ書き起こす.
        本編 Slot 0 や TTFA には一切影響しない.
        """
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.MEMORY_TRANSCRIBE_RULES},
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": user_audio_b64, "format": "wav"}},
                ],
            },
        ]
        req_obj = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(max_new_tokens),
            "stream": True,
            "cache_prompt": True,
            "id_slot": 2,  # Slot 2 を非同期メモリ書き起こし専用に分離し、Slot 1 (オーバーラップ判定) の KV キャッシュ汚染をゼロにする
            "chat_template_kwargs": {"enable_thinking": False},
        }
        token_gen = self._stream_chat_completions(req_obj)
        try:
            out = "".join(token_gen).strip()
        finally:
            token_gen.close()
        out = re.sub(r"\s+", " ", out).strip()
        out = out.strip("「」『』\"'")
        if len(out) > 120:
            out = out[:120] + "…"
        return out

    def evaluate_overlap_stream(
        self,
        persona_prompt: str,
        committed_ai_text: str,
        remaining_ai_text: str,
        user_audio_b64: str,
        recent_history: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.12,
        max_new_tokens: int = 360,
        audio_level_hint: Optional[str] = None,
        second_clause_min_comma_len: int = 18,
    ) -> Tuple[NativeDuplexControlResult, Iterator[LLMStreamEvent]]:
        """
        AI発話中に入力された生ユーザー音声を Gemma 4 E4B に直接聴かせ、
        先頭タグで {CONTINUE / HOLD / YIELD / STEER} を即座に確定する.
        STEER の場合は同じストリームの続きをそのまま文節イベントとして生成する.
        """
        t0 = time.perf_counter()
        sys_prompt = f"{persona_prompt.strip()}\n\n{self.OVERLAP_RULES}"
        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(self._build_clean_history_messages(recent_history, max_messages=2))

        hint_line = f"\n{audio_level_hint.strip()}" if audio_level_hint else ""
        ctx_text = (
            f"【AIがここまで話し終えた内容】\n「{committed_ai_text or '（話し始め）'}」\n"
            f"【AIがこのあと話す予定だった内容】\n「{remaining_ai_text or '（なし）'}」{hint_line}\n"
            "上記の途中で入った下のユーザー音声を聞き、[CONTINUE] / [HOLD] / [YIELD] / [STEER] で判定してください。"
        )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": ctx_text},
                    {"type": "input_audio", "input_audio": {"data": user_audio_b64, "format": "wav"}},
                ],
            }
        )

        req_obj = {
            "model": self.model_name,
            "messages": messages,
            "temperature": max(0.01, float(temperature)),
            "max_tokens": int(max_new_tokens),
            "stream": True,
            "cache_prompt": True,
            "id_slot": 1,  # Slot 1 をオーバーラップ判定専用に固定してシステムプロンプト KV を常時ヒットさせる
            "chat_template_kwargs": {"enable_thinking": False},
        }

        token_gen = self._stream_chat_completions(req_obj)
        prefix_buf = ""
        action: DuplexAction = "CONTINUE"
        remainder = ""
        action_ms = 0.0

        for piece in token_gen:
            prefix_buf += piece
            # `[STEER]` の閉じ括弧 `]` まで確実に待ってからマッチさせる (トークン分割で `]` が残るのを防止)
            if prefix_buf.lstrip().startswith("[") and "]" not in prefix_buf and len(prefix_buf) < 16:
                continue
            m = _ACTION_TAG_RE.match(prefix_buf)
            if m:
                raw_act = m.group(1).upper()
                if raw_act == "STOP":
                    raw_act = "YIELD"
                if raw_act in ("CONTINUE", "HOLD", "YIELD", "STEER"):
                    action = raw_act  # type: ignore[assignment]
                remainder = prefix_buf[m.end() :].lstrip("] \t\r\n")
                action_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                break
            if len(prefix_buf) >= 20:
                action_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                remainder = prefix_buf
                break

        result = NativeDuplexControlResult(
            action=action,
            raw_output=prefix_buf,
            action_latency_ms=action_ms,
        )

        if action != "STEER":
            token_gen.close()
            result.total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return result, iter(())

        def _steer_clause_iter() -> Iterator[LLMStreamEvent]:
            parser = ClauseStreamParser(
                default_style=SpeechStyleDirective(),
                first_clause_min_comma_len=3,
                second_clause_min_comma_len=int(second_clause_min_comma_len),
                comma_pause_after_sec=0.13,
            )
            full_steered = remainder
            try:
                if remainder:
                    for ev in parser.feed(remainder):
                        if ev.kind == "clause" and ev.text:
                            if result.first_clause_latency_ms == 0.0:
                                result.first_clause_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            result.clauses.append(ev.text)
                        yield ev
                for piece in token_gen:
                    full_steered += piece
                    result.raw_output += piece
                    for ev in parser.feed(piece):
                        if ev.kind == "clause" and ev.text:
                            if result.first_clause_latency_ms == 0.0:
                                result.first_clause_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                            result.clauses.append(ev.text)
                        yield ev
                for ev in parser.finalize():
                    if ev.kind == "clause" and ev.text:
                        if result.first_clause_latency_ms == 0.0:
                            result.first_clause_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                        result.clauses.append(ev.text)
                    yield ev
            finally:
                token_gen.close()
                result.steered_text = full_steered.strip()
                result.total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        return result, _steer_clause_iter()

    def generate_listening_backchannel(
        self,
        persona_prompt: str,
        user_audio_b64: str,
        recent_backchannels: Optional[List[str]] = None,
    ) -> Tuple[Optional[str], float]:
        """ユーザー発話中の生音声を直接聴き、自然な傾聴相槌 (または None=[SILENT]) を超低遅延で返す."""
        t0 = time.perf_counter()
        sys_prompt = f"{persona_prompt.strip()}\n\n{self.LISTENING_BC_RULES}"
        avoid_str = " / ".join(recent_backchannels[-3:]) if recent_backchannels else "なし"
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"直前に使った相槌（重複禁止）: {avoid_str}\n下のユーザー途中発話に重ねる短い相槌、または [SILENT] を出力してください。"},
                    {"type": "input_audio", "input_audio": {"data": user_audio_b64, "format": "wav"}},
                ],
            },
        ]
        req_obj = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.35,
            "max_tokens": 12,
            "stream": True,
            "cache_prompt": True,
            "id_slot": 1,  # Slot 1 を傾聴相槌/オーバーラップ共有にして Slot 0 本編KVキャッシュ汚染を防止
            "chat_template_kwargs": {"enable_thinking": False},
        }
        out = "".join(self._stream_chat_completions(req_obj)).strip()
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not out or _SILENT_TAG_RE.match(out) or "SILENT" in out.upper() or "IGNORE" in out.upper():
            return None, dt_ms
        # 記号・括弧を除去して短尺チェック
        clean = re.sub(r"[\[\]()（）「」『』\s]+", "", out).strip()
        if not clean or len(clean) > 12:
            return None, dt_ms
        return clean, dt_ms

    def respond_direct_audio_stream(
        self,
        persona_prompt: str,
        user_audio_b64: str,
        recent_history: Optional[List[Dict[str, Any]]] = None,
        temperature: float = 0.4,
        max_new_tokens: int = 640,
        allow_wait: bool = False,
        first_clause_min_comma_len: int = 3,
        second_clause_min_comma_len: int = 18,
        audio_level_hint: Optional[str] = None,
        enable_thinking: bool = False,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        thinking_budget_tokens: Optional[int] = None,
    ) -> Tuple[Dict[str, float], Iterator[LLMStreamEvent]]:
        """
        ASR を一切挟まず、生ユーザー音声から直接応答文節をストリーミング生成する.
        allow_wait=True のときは、1回の推論先頭で `[WAIT]` (言い淀み/途中) / `[IGNORE]` (物音・第三者発話) / 応答生成 を同時判定する.
        enable_thinking=True のときは選択的 `<think>...</think>` 推論を許可し、思考部分を除去して先頭タグ・応答・ツール呼び出しのみを抽出する.
        """
        t0 = time.perf_counter()
        metrics: Dict[str, float] = {
            "ttft_ms": 0.0,
            "first_clause_ms": 0.0,
            "total_ms": 0.0,
            "decision": 0.0,  # 0=respond, 1=wait, 2=ignore
            "thinking_enabled": 1.0 if enable_thinking else 0.0,
            "thinking_chars": 0.0,
        }
        rules = self.DIRECT_TURN_WITH_WAIT_RULES if allow_wait else self.DIRECT_TURN_RULES
        sys_parts = [persona_prompt.strip(), rules]
        if tools:
            tools_json = json.dumps(list(tools), ensure_ascii=False)
            sys_parts.append(
                f"利用可能ツール: {tools_json}\n"
                "ユーザーの発話がツール実行を必要とする場合のみ、先頭タグなしで `<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>` を出力してください。"
            )
        if enable_thinking:
            sys_parts.append(self.SELECTIVE_THINKING_RULES)
        sys_prompt = "\n\n".join(sys_parts)
        messages: List[Dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        # 非同期メモリ補完された過去ターン (user テキスト / assistant テキスト) をそのまま履歴に積む。
        # 過去ターンに音声や <think> を含めないため再エンコードはゼロで、prefix KV キャッシュも高確率でヒットする。
        clean_hist = self._build_clean_history_messages(recent_history, max_messages=10)
        messages.extend(clean_hist)
        user_content: List[Dict[str, Any]] = []
        if audio_level_hint:
            user_content.append({"type": "text", "text": audio_level_hint.strip()})
        user_content.append(
            {"type": "input_audio", "input_audio": {"data": user_audio_b64, "format": "wav"}}
        )
        messages.append({"role": "user", "content": user_content})
        eff_max_tokens = int(max_new_tokens)
        if enable_thinking and thinking_budget_tokens and int(thinking_budget_tokens) > 0:
            eff_max_tokens += int(thinking_budget_tokens)
        req_obj = {
            "model": self.model_name,
            "messages": messages,
            "temperature": max(0.01, float(temperature)),
            "max_tokens": eff_max_tokens,
            "stream": True,
            "cache_prompt": True,
            "id_slot": 0,  # Slot 0 を本編ターン専用に固定してシステムプロンプト＋履歴 KV を常時ヒットさせる
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)},
        }
        token_gen = self._stream_chat_completions(req_obj)

        # 先頭タグ ([WAIT] / [NUDGE] / [IGNORE] / [C|G|E|N] / <tool_call>) を同期的に先読み確定してからイテレータを返す。
        # 選択的 <think>...</think> が先頭に来た場合は思考ブロックを消費して後続の制御タグを読み取る。
        prefix_buf = ""
        in_leading_think = False
        think_buf = ""
        for piece in token_gen:
            if metrics["ttft_ms"] == 0.0:
                metrics["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            prefix_buf += piece
            if in_leading_think:
                end_th = prefix_buf.find("</think>")
                if end_th == -1:
                    if len(prefix_buf) > 16:
                        think_buf += prefix_buf[:-10]
                        prefix_buf = prefix_buf[-10:]
                    continue
                think_buf += prefix_buf[:end_th]
                metrics["thinking_chars"] = float(len(think_buf.strip()))
                prefix_buf = prefix_buf[end_th + len("</think>") :]
                in_leading_think = False
                if not prefix_buf.strip():
                    continue
            stripped = prefix_buf.lstrip()
            if not stripped:
                continue
            if stripped.startswith("<"):
                if stripped.startswith("<think>"):
                    in_leading_think = True
                    prefix_buf = stripped[len("<think>") :]
                    # 同一チャンク内に </think> まで含まれているケースも処理
                    end_th = prefix_buf.find("</think>")
                    if end_th != -1:
                        think_buf += prefix_buf[:end_th]
                        metrics["thinking_chars"] = float(len(think_buf.strip()))
                        prefix_buf = prefix_buf[end_th + len("</think>") :]
                        in_leading_think = False
                        stripped = prefix_buf.lstrip()
                        if not stripped:
                            continue
                    else:
                        continue
                elif len(stripped) < len("<think>") and "<think>".startswith(stripped):
                    continue
            if stripped.startswith("[") and len(stripped) < 10 and "]" not in stripped:
                continue
            break

        if in_leading_think:
            metrics["thinking_chars"] = float(len((think_buf + prefix_buf).strip()))
            prefix_buf = ""

        stripped_head = prefix_buf.strip()
        if allow_wait and (_WAIT_TAG_RE.match(stripped_head) or stripped_head.upper().startswith("[WAIT]")):
            metrics["wait_user"] = 1.0
            metrics["decision"] = 1.0
            token_gen.close()
            metrics["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return metrics, iter(())
        if allow_wait and (_NUDGE_TAG_RE.match(stripped_head) or stripped_head.upper().startswith("[NUDGE]")):
            nudge_rest = _NUDGE_TAG_RE.sub("", stripped_head, count=1)
            try:
                for piece in token_gen:
                    nudge_rest += piece
                    if len(nudge_rest) >= 16 or "\n" in nudge_rest:
                        break
            finally:
                token_gen.close()
            nudge_line = nudge_rest.splitlines()[0] if nudge_rest else ""
            nudge_clean = re.sub(r"[\[\]()（）「」『』\s]+", "", nudge_line).strip()
            if nudge_clean and len(nudge_clean) <= 12:
                metrics["nudge_user"] = 1.0
                metrics["nudge_text"] = nudge_clean  # type: ignore[assignment]
                metrics["decision"] = 3.0
            else:
                metrics["wait_user"] = 1.0
                metrics["decision"] = 1.0
            metrics["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return metrics, iter(())
        if _IGNORE_TAG_RE.match(stripped_head) or stripped_head.upper().startswith("[IGNORE]"):
            metrics["ignored_noise"] = 1.0
            metrics["decision"] = 2.0
            token_gen.close()
            metrics["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            return metrics, iter(())

        # 1文字スタイルタグ [C]/[G]/[E]/[N] を SpeechStyleDirective へ変換して本文から除去
        chosen_style = SpeechStyleDirective()
        initial_piece = _RESPOND_PREFIX_RE.sub("", prefix_buf)
        m_st = _SHORT_STYLE_RE.match(initial_piece)
        if m_st:
            st_name = _SHORT_STYLE_MAP.get(m_st.group(1).upper(), "natural")
            chosen_style = SpeechStyleDirective.from_name(st_name)
            initial_piece = initial_piece[m_st.end() :]

        def _iter() -> Iterator[LLMStreamEvent]:
            parser = ClauseStreamParser(
                default_style=chosen_style,
                first_clause_min_comma_len=int(first_clause_min_comma_len),
                second_clause_min_comma_len=int(second_clause_min_comma_len),
                comma_pause_after_sec=0.13,
            )
            try:
                if initial_piece:
                    for ev in parser.feed(initial_piece):
                        if ev.kind == "clause" and ev.text and metrics["first_clause_ms"] == 0.0:
                            metrics["first_clause_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        yield ev
                for piece in token_gen:
                    for ev in parser.feed(piece):
                        if ev.kind == "clause" and ev.text and metrics["first_clause_ms"] == 0.0:
                            metrics["first_clause_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                        yield ev
                for ev in parser.finalize():
                    if ev.kind == "clause" and ev.text and metrics["first_clause_ms"] == 0.0:
                        metrics["first_clause_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    yield ev
            finally:
                token_gen.close()
                metrics["total_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)

        return metrics, _iter()


class _SimpleAudioVAD:
    """
    Route-A 用の 80ms 音響有声 VAD (ASR・正規表現なし).
    単なる音量(RMS)だけでなく、100〜3800Hz 音声帯域エネルギー比と自己相関ピッチ周期性(有声判定)により
    キーボード打鍵音・クリック音・机の振動・風切り音などの非人声ノイズを 0.2ms で除外する.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        vad_rms_threshold: float = 0.010,
        barge_in_rms_threshold: float = 0.018,
    ):
        self.sample_rate = sample_rate
        self.base_vad_rms = max(0.010, float(vad_rms_threshold))
        self.base_barge_in_rms = max(0.013, float(barge_in_rms_threshold))
        self.noise_floor_rms = 0.003
        self.primary_speaker_rms = 0.045
        self.primary_speaker_voiced_frames = 0
        self._n_fft = 2048
        freqs = torch.fft.rfftfreq(self._n_fft, d=1.0 / float(sample_rate))
        self._voice_band_mask = (freqs >= 100.0) & (freqs <= 3800.0)
        self._min_lag = int(float(sample_rate) / 420.0)
        self._max_lag = int(float(sample_rate) / 80.0)
        self.preroll: Deque[torch.Tensor] = deque(maxlen=3)  # 240ms preroll
        self.buffer: List[torch.Tensor] = []
        self.active_speech_frames: int = 0
        self.voiced_speech_frames: int = 0
        self.consecutive_silence_frames: int = 0
        self.in_speech: bool = False

    def reset_buffer(self) -> None:
        self.buffer.clear()
        self.active_speech_frames = 0
        self.voiced_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.in_speech = False

    def _analyze_frame(self, f: torch.Tensor) -> Tuple[float, bool, float]:
        """(rms, is_voiced, voice_band_ratio) を約 0.2ms で算出する."""
        x = f - f.mean()
        rms = float(torch.sqrt(torch.mean(x * x) + 1e-12).item())
        if rms < 0.004:
            return rms, False, 0.0
        spec = torch.fft.rfft(x, n=self._n_fft)
        power = spec.real * spec.real + spec.imag * spec.imag
        total_p = float(power.sum().item()) + 1e-12
        voice_ratio = float(power[self._voice_band_mask].sum().item()) / total_p
        if voice_ratio < 0.45:
            return rms, False, voice_ratio
        # 自己相関による声帯周期性チェック (打鍵音・衝撃音・白色ノイズを除外)
        ac = torch.fft.irfft(power, n=self._n_fft)
        ac0 = float(ac[0].item()) + 1e-12
        search = ac[self._min_lag : self._max_lag + 1] / ac0
        peak_val = float(search.max().item()) if search.numel() > 0 else 0.0
        is_voiced = (peak_val >= 0.28) and (voice_ratio >= 0.50)
        return rms, is_voiced, voice_ratio

    def step(self, frame_1d: torch.Tensor, ai_speaking: bool) -> Tuple[bool, float]:
        f = frame_1d.detach().cpu().float().view(-1)
        rms, is_voiced, voice_ratio = self._analyze_frame(f)
        if ai_speaking:
            thr = max(self.base_barge_in_rms, self.noise_floor_rms * 2.8)
            is_speech = (rms >= thr) and (is_voiced or (voice_ratio >= 0.55 and rms >= thr * 1.6))
        else:
            thr = max(self.base_vad_rms, self.noise_floor_rms * 2.6)
            is_speech = (rms >= thr) and (
                is_voiced
                or (self.voiced_speech_frames > 0 and voice_ratio >= 0.50 and rms >= thr * 1.15)
            )

        if not is_speech and rms < 0.025:
            self.noise_floor_rms = float(min(0.015, max(0.0018, 0.95 * self.noise_floor_rms + 0.05 * rms)))
        elif (not ai_speaking) and is_speech and is_voiced and rms >= max(0.015, self.noise_floor_rms * 3.5):
            # 主話者の通常発話レベルを緩やかな EMA で学習し、遠方の第三者発話との相対音量比較に用いる
            if self.primary_speaker_voiced_frames == 0:
                self.primary_speaker_rms = float(min(0.35, max(0.018, rms)))
            else:
                self.primary_speaker_rms = float(
                    min(0.35, max(0.018, 0.92 * self.primary_speaker_rms + 0.08 * rms))
                )
            self.primary_speaker_voiced_frames += 1

        if is_speech:
            if not self.in_speech:
                self.in_speech = True
                for pre in self.preroll:
                    self.buffer.append(pre)
            self.buffer.append(f)
            self.active_speech_frames += 1
            if is_voiced:
                self.voiced_speech_frames += 1
            self.consecutive_silence_frames = 0
            if len(self.buffer) > 250:
                self.buffer = self.buffer[-250:]
        else:
            self.preroll.append(f)
            if self.in_speech:
                self.buffer.append(f)
                self.consecutive_silence_frames += 1

        return is_speech, rms

    def snapshot_audio(self) -> Optional[torch.Tensor]:
        if not self.buffer:
            return None
        return torch.cat(self.buffer, dim=0)


@dataclass
class _SpeculativeNativeDraft:
    """
    無音初期 (既定 160ms) 時点で裏起動するゼロ副作用の投機的ターン先行ドラフト.
    EoT確定 (320ms無音) 前に LLM + TTS 第1文節まで先行合成してステージングし、
    発話再開時は無音破棄、EoT確定時は即座に声帯バッファへコミットすることで
    Post-EoT TTFA を圧縮する.
    """

    check_epoch: int
    t_spec_start: float
    dur_s: float
    user_b64: str = ""
    lock: Lock = field(default_factory=Lock)
    aborted: bool = False
    commit_requested: bool = False
    committed: bool = False
    committed_epoch: int = -1
    assistant_msg_idx: int = -1
    t_commit: float = 0.0
    decision: str = "pending"  # pending / respond / wait / nudge / ignore
    nudge_text: str = ""
    nudge_wav: Optional[torch.Tensor] = None
    nudge_ready: bool = False
    ttft_ms: float = 0.0
    llm_first_clause_ms: float = 0.0
    tts_first_clause_ms: float = 0.0
    first_audio_ready_t: float = 0.0
    latency_logged: bool = False
    staged_clauses: List[Tuple[torch.Tensor, str, float, bool]] = field(default_factory=list)
    collected_text: str = ""
    worker_thread: Optional[Thread] = None

    def abort(self) -> None:
        with self.lock:
            self.aborted = True
            self.staged_clauses.clear()


@dataclass
class _TurnStateGuard:
    """
    ATD `TurnStateMachine` / `TwoChunkAggregator` の知見を取り入れた投機的ドラフト状態機械ガード.
    - `voice_since_commit`: 直前のコミット/無視後に実有声が観測される前の孤立 EoT (orphan eager/commit) を遮断
    - `voice_rearmed` + `eager_cooldown_frames`: 1度投機ドラフトまたは `[WAIT]` になった後、
      新たな有声フレームが観測されるまで重複投機発火 (duplicate eager) を防止
    - `state`: `idle` / `in_turn` / `eager_pending` の遷移を明示管理し、`resumed` 遷移を正確に検出
    """

    eager_cooldown_frames: int = 2
    state: Literal["idle", "in_turn", "eager_pending"] = "idle"
    voice_since_commit: bool = False
    voice_rearmed: bool = True
    last_eager_frame: int = -100
    last_eager_voiced_frames: int = 0
    resumed_count: int = 0
    orphan_dropped_count: int = 0
    duplicate_masked_count: int = 0

    def on_voice_frame(self, voiced_speech_frames: int) -> bool:
        """ユーザー有声フレーム観測時に呼び出す. `eager_pending` から再開 (`resumed`) した場合 True を返す."""
        was_eager = self.state == "eager_pending"
        self.state = "in_turn"
        if voiced_speech_frames > 0:
            self.voice_since_commit = True
            if voiced_speech_frames > self.last_eager_voiced_frames:
                self.voice_rearmed = True
        if was_eager:
            self.resumed_count += 1
        return was_eager

    def can_launch_eager(
        self,
        frame_idx: int,
        voiced_speech_frames: int,
    ) -> Tuple[bool, Optional[str]]:
        """投機的ドラフトを起動してよいか判定し、拒否時は理由コードを返す."""
        if not self.voice_since_commit or voiced_speech_frames <= 0:
            self.orphan_dropped_count += 1
            return False, "orphan_eager_dropped"
        if self.state == "eager_pending":
            self.duplicate_masked_count += 1
            return False, "duplicate_eager_masked"
        if not self.voice_rearmed:
            self.duplicate_masked_count += 1
            return False, "awaiting_voice_rearm"
        if (frame_idx - self.last_eager_frame) < self.eager_cooldown_frames:
            self.duplicate_masked_count += 1
            return False, "eager_cooldown_active"
        return True, None

    def on_eager_launched(self, frame_idx: int, voiced_speech_frames: int) -> None:
        self.state = "eager_pending"
        self.last_eager_frame = int(frame_idx)
        self.last_eager_voiced_frames = int(voiced_speech_frames)
        self.voice_rearmed = False

    def on_wait(self) -> None:
        """`[WAIT]` 判定後: 新たな有声フレームが来るまで再投機をマスクする."""
        self.state = "in_turn"
        self.voice_rearmed = False

    def on_commit_or_ignore(self) -> None:
        """ターン確定または `[IGNORE]` 破棄時: 次ターンに備えて状態をクリーンに初期化."""
        self.state = "idle"
        self.voice_since_commit = False
        self.voice_rearmed = True
        self.last_eager_voiced_frames = 0


@dataclass
class _SessionMaintenancePolicy:
    """
    ATD `SessionResetPolicy` の知見を取り入れた長時間対話向け静穏境界コンパクションポリシー.
    - ソフト上限超過時: AI・ユーザー双方が静穏な境界 (`quiet_reset_frames` 連続無音) で履歴を安全に圧縮
    - ハード上限超過時: 非発話時に即時圧縮し、KV キャッシュ・メモリ肥大を防止
    """

    soft_history_messages: int = 24
    hard_history_messages: int = 40
    keep_recent_messages: int = 12
    quiet_reset_frames: int = 6
    quiet_frames: int = 0
    compaction_count: int = 0

    def step(
        self,
        messages: List[Dict[str, Any]],
        ai_turn_active: bool,
        in_speech: bool,
    ) -> Optional[str]:
        if ai_turn_active or in_speech:
            self.quiet_frames = 0
            return None
        self.quiet_frames += 1
        n_msg = len(messages)
        reason: Optional[str] = None
        if n_msg >= self.hard_history_messages:
            reason = "hard"
        elif n_msg > self.soft_history_messages and self.quiet_frames >= self.quiet_reset_frames:
            reason = "quiet"
        if reason is None:
            return None

        keep = max(4, int(self.keep_recent_messages))
        trimmed = messages[-keep:]
        # 先頭が assistant にならないよう user 起点に揃える
        while trimmed and trimmed[0].get("role") != "user":
            trimmed.pop(0)
        messages[:] = trimmed
        self.quiet_frames = 0
        self.compaction_count += 1
        return reason


@dataclass
class NativeAudioSessionContext:
    """Route-A 音声ネイティブ全二重セッション状態."""

    persona_prompt: str
    speaker_profile: SpeakerProfile
    vocal_buffer: StreamingVocalCordBuffer
    vad: _SimpleAudioVAD
    tools: List[Dict[str, Any]] = field(default_factory=list)
    turn_guard: _TurnStateGuard = field(default_factory=_TurnStateGuard)
    maintenance_policy: _SessionMaintenancePolicy = field(default_factory=_SessionMaintenancePolicy)
    messages: List[Dict[str, Any]] = field(default_factory=list)
    frame_index: int = 0
    generation_epoch: int = 0
    active_gen_thread: Optional[Thread] = None
    overlap_thread: Optional[Thread] = None
    bc_thread: Optional[Thread] = None
    turn_check_thread: Optional[Thread] = None
    memory_thread: Optional[Thread] = None
    spec_draft: Optional[_SpeculativeNativeDraft] = None
    turn_check_epoch: int = 0
    last_turn_check_speech_frames: int = 0
    waiting_for_continuation: bool = False
    nudge_fired_for_utterance: bool = False
    last_overlap_check_frames: int = 0
    overlap_continue_active: bool = False
    prev_ai_turn_active: bool = False
    steer_cooldown_until_frame: int = 0
    last_bc_frame: int = -100
    last_bc_checked_speech_frames: int = 0
    recent_backchannels: List[str] = field(default_factory=list)
    hold_started_frame: int = -1
    state_lock: Lock = field(default_factory=Lock)
    pending_events: "Queue[Dict[str, Any]]" = field(default_factory=Queue)
    tool_result_queue: "Queue[CompletedToolResult]" = field(default_factory=Queue)
    turn_latency_logs: List[Dict[str, float]] = field(default_factory=list)
    overlap_events: List[Dict[str, Any]] = field(default_factory=list)
    current_planned_assistant_text: str = ""
    closed: bool = False

    def close(self) -> None:
        with self.state_lock:
            self.closed = True
            self.generation_epoch += 1
            if self.spec_draft is not None:
                self.spec_draft.abort()
                self.spec_draft = None
        self.vocal_buffer.reset()
        self.vad.reset_buffer()


@dataclass
class NativeFrameStepResult:
    """`FrameStepResult` と完全互換の 80ms ステップ出力."""

    frame_index: int
    ai_pcm_frame: torch.Tensor
    text_piece: str
    is_muted: bool
    is_backchannel_frame: bool = False
    barge_in_triggered: bool = False
    backchannel_triggered: bool = False
    backchannel_text: Optional[str] = None
    user_backchannel_text: Optional[str] = None
    recognized_user_text: Optional[str] = None
    user_paralinguistics: Optional[Any] = None
    ai_style_directive: Optional[SpeechStyleDirective] = None
    dispatched_tool_call: Optional[str] = None


class NativeAudioDuplexEngine:
    """
    Route-A 音声ネイティブ全二重エンジン (`RealtimeFullDuplexEngine` 互換インターフェース).
    - 耳＋判定＋脳: Gemma 4 E4B (`llama-server --mmproj`) が生音声を直接聴いて応答＆インフライト制御
    - 声帯: `StreamingVocalCordBuffer` (非破壊 `HOLD` ＋ 文節末 `STEER` 差し替え対応) + Zero-Shot TTS
    - 80ms リアルタイムループは完全ノンブロッキング
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        tts_backend: Optional[BaseZeroShotTTSBackend] = None,
        tool_executor: Optional[AsyncToolExecutor] = None,
    ):
        self.config = config
        self.tts_backend = tts_backend or create_tts_backend(config)
        self.tool_executor = tool_executor or AsyncToolExecutor()
        self.is_mock = config.llm_backend == "mock"
        self.brain = NativeAudioDuplexBrain(
            api_base_url=config.llm_api_base_url,
            model_name="gemma4-e4b",
        )
        self.frame_duration_sec = config.frame_duration_sec
        self.samples_per_frame = config.samples_per_frame
        self.spec_start_silence_frames = int(getattr(config, "native_audio_spec_start_silence_frames", 2))  # 160ms無音でゼロ副作用の投機的先行開始 (促音等での誤発火を抑えつつ160ms先行)
        self.eot_silence_frames = int(getattr(config, "native_audio_eot_silence_frames", 4))  # 320ms無音でEoT確定＆先行ドラフト即時コミット
        self.nudge_release_silence_frames = int(getattr(config, "native_audio_nudge_silence_frames", 6))  # 言い淀み時の控えめ促し相槌を放出する無音閾値 (480ms)
        self.provisional_duck_gain = float(getattr(config, "native_audio_provisional_duck_gain", 0.74))  # 割り込み検知時の非破壊仮ダッキング (-2.6dB)
        self.wait_timeout_silence_frames = int(getattr(config, "native_audio_wait_timeout_frames", 22))  # [WAIT]後も1.76秒無音が続けば確定
        self.min_voiced_frames_for_turn = int(getattr(config, "native_audio_min_voiced_frames", 2))
        self.min_speech_frames_for_turn = int(getattr(config, "native_audio_min_speech_frames", 3))  # 240ms (「それで？」「続けて」等の短い促しを確実に捕捉)
        self.overlap_min_speech_frames = int(getattr(config, "native_audio_overlap_min_frames", 4))  # 320ms
        self.overlap_recheck_step_frames = int(getattr(config, "native_audio_overlap_recheck_frames", 6))  # +480ms
        self.enable_listening_backchannel = bool(getattr(config, "native_audio_enable_listening_bc", True))
        self.listening_bc_min_speech_frames = int(getattr(config, "native_audio_listening_bc_min_speech_frames", 18))  # 1.44s
        self.bc_cooldown_frames = int(getattr(config, "native_audio_listening_bc_cooldown_frames", 32))  # 2.56s
        self.steer_max_tokens = int(getattr(config, "native_audio_steer_max_tokens", 360))
        self.clause_batch_chars = int(getattr(config, "native_audio_clause_batch_chars", 26))
        self.second_clause_min_comma_len = int(getattr(config, "second_clause_min_comma_len", 18))
        self.hold_auto_resume_silence_frames = int(getattr(config, "native_audio_hold_resume_silence_frames", 8))  # 640ms
        self.max_audio_history_turns = 0  # 過去ターンの生音声再エンコードを防ぎ TTFT を常に最小化
        self.max_normalize_gain = float(getattr(config, "native_audio_max_normalize_gain", 2.0))
        self.preserve_relative_level = bool(getattr(config, "native_audio_preserve_relative_level", True))
        self.distant_voice_db_threshold = float(getattr(config, "native_audio_distant_voice_db_threshold", -9.0))
        self.eager_cooldown_frames = int(getattr(config, "native_audio_eager_cooldown_frames", 2))
        self.session_soft_history_messages = int(getattr(config, "native_audio_session_soft_history_messages", 24))
        self.session_hard_history_messages = int(getattr(config, "native_audio_session_hard_history_messages", 40))
        self.session_keep_recent_messages = int(getattr(config, "native_audio_session_keep_recent_messages", 12))
        self.session_quiet_reset_frames = int(getattr(config, "native_audio_session_quiet_reset_frames", 6))
        self.selective_thinking_mode = str(getattr(config, "native_audio_selective_thinking_mode", "auto")).lower()
        self.complex_turn_thinking_min_sec = float(getattr(config, "native_audio_complex_turn_thinking_min_sec", 0.0))
        self.thinking_budget_tokens = int(getattr(config, "native_audio_thinking_budget_tokens", 96))

    def _encode_user_audio_for_brain(
        self,
        session: NativeAudioSessionContext,
        user_wav_24k: torch.Tensor,
    ) -> Tuple[str, Optional[str]]:
        """
        相対音量レベルを保持して WAV Base64 化し、主話者より著しく小さい遠方/第三者音声であれば
        プロンプト用の軽量音量ヒントも併せて返す.
        """
        ref_rms = (
            session.vad.primary_speaker_rms
            if (self.preserve_relative_level and session.vad.primary_speaker_voiced_frames >= 3)
            else None
        )
        b64 = encode_pcm_to_wav_base64(
            user_wav_24k,
            sample_rate=self.config.sample_rate,
            target_sr=16000,
            max_gain=self.max_normalize_gain,
            reference_rms=ref_rms,
            preserve_relative_level=self.preserve_relative_level,
        )
        hint: Optional[str] = None
        if ref_rms is not None:
            rel_db = compute_relative_level_db(user_wav_24k, ref_rms)
            if rel_db is not None and rel_db <= self.distant_voice_db_threshold:
                hint = f"（音量メモ: 主話者より約{abs(rel_db):.0f}dB小さく、遠くの第三者発話や周囲会話の可能性あり）"
        return b64, hint

    def _should_enable_thinking(
        self,
        session: NativeAudioSessionContext,
        dur_s: float,
    ) -> bool:
        """ツール登録ターンまたは設定された長発話のみ選択的 `<think>` を有効化する."""
        mode = self.selective_thinking_mode
        if mode == "off":
            return False
        if mode == "on":
            return True
        if session.tools:
            return True
        if self.complex_turn_thinking_min_sec > 0.0 and dur_s >= self.complex_turn_thinking_min_sec:
            return True
        return False

    def _dispatch_tool_event(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        ev: LLMStreamEvent,
    ) -> None:
        """LLM ストリームから抽出された `<tool_call>` を非同期実行器へ投入し UI 通知イベントを積む."""
        if not ev.tool_name:
            return
        tool_args = ev.tool_arguments if isinstance(ev.tool_arguments, dict) else {}
        if self.tool_executor is not None and ev.tool_name in self.tool_executor.tools:
            try:
                self.tool_executor.dispatch(
                    tool_name=ev.tool_name,
                    arguments=tool_args,
                    result_queue=session.tool_result_queue,
                    epoch=epoch,
                )
            except Exception as exc:
                session.pending_events.put({"type": "error", "message": f"Tool dispatch failed: {exc}"})
        session.pending_events.put(
            {
                "type": "tool_call",
                "name": ev.tool_name,
                "arguments": tool_args,
            }
        )

    def start_session(
        self,
        persona_prompt: str = "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。自然なテンポで分かりやすく丁寧に応答します。",
        speaker_id: Optional[str] = None,
        ref_wav_path: Optional[Union[str, Path]] = None,
        ref_audio_waveform: Optional[torch.Tensor] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        prewarm_phrases: Optional[bool] = None,
    ) -> NativeAudioSessionContext:
        spk_profile = SpeakerProfile.from_reference(
            speaker_id=speaker_id or self.config.default_speaker_id,
            ref_wav_path=ref_wav_path,
            ref_waveform=ref_audio_waveform,
            sample_rate=self.config.sample_rate,
        )
        if hasattr(self.tts_backend, "_get_global_embedding"):
            try:
                self.tts_backend._get_global_embedding(spk_profile)
            except Exception:
                pass
        vocal_buf = StreamingVocalCordBuffer(config=self.config)
        vad = _SimpleAudioVAD(
            sample_rate=self.config.sample_rate,
            vad_rms_threshold=self.config.vad_rms_threshold,
            barge_in_rms_threshold=self.config.barge_in_rms_threshold,
        )
        return NativeAudioSessionContext(
            persona_prompt=persona_prompt,
            speaker_profile=spk_profile,
            vocal_buffer=vocal_buf,
            vad=vad,
            tools=[dict(t) for t in tools] if tools else [],
            turn_guard=_TurnStateGuard(eager_cooldown_frames=self.eager_cooldown_frames),
            maintenance_policy=_SessionMaintenancePolicy(
                soft_history_messages=self.session_soft_history_messages,
                hard_history_messages=self.session_hard_history_messages,
                keep_recent_messages=self.session_keep_recent_messages,
                quiet_reset_frames=self.session_quiet_reset_frames,
            ),
        )

    def _prune_old_audio_in_history(self, messages: List[Dict[str, Any]]) -> None:
        """直近 N ターンのみ生音声を保持し、古いターンの音声はテキストプレースホルダへ圧縮してコンテキスト肥大と再エンコードを防ぐ."""
        audio_indices = [
            i
            for i, m in enumerate(messages)
            if m.get("role") == "user" and isinstance(m.get("content"), list)
        ]
        if self.max_audio_history_turns <= 0:
            for idx in audio_indices:
                messages[idx] = {"role": "user", "content": "（ユーザー発話）"}
            return
        if len(audio_indices) <= self.max_audio_history_turns:
            return
        for idx in audio_indices[: -self.max_audio_history_turns]:
            messages[idx] = {"role": "user", "content": "（以前のユーザー発話）"}

    @staticmethod
    def _compute_natural_pause_sec(text: str, style: SpeechStyleDirective, is_last_sub: bool = True) -> float:
        """文脈ディレクターの明示ポーズ `[p:s/m/l]` を最優先し、未指定時は句読点と文脈トーンからゆとりのある自然な間を算出する."""
        s = (text or "").strip()
        if not s:
            return 0.20
        if not is_last_sub:
            return 0.22
        if getattr(style, "explicit_pause", False):
            return round(max(0.18, min(0.85, float(style.pause_after_sec))), 3)
        jitter = ((sum(ord(c) for c in s) % 8) - 3) * 0.012
        last_ch = s[-1]
        if last_ch in ("、", "，"):
            base = 0.16 + min(0.05, len(s) * 0.002)
            return round(max(0.14, min(0.24, base + jitter * 0.5)), 3)
        if last_ch in ("！", "!"):
            base = 0.34 + min(0.06, len(s) * 0.0018)
            return round(max(0.28, min(0.44, base + jitter)), 3)
        if last_ch in ("？", "?"):
            base = 0.38 + min(0.06, len(s) * 0.0018)
            return round(max(0.32, min(0.48, base + jitter)), 3)
        style_bias = 0.04 if style.style in ("gentle", "empathetic") else (-0.03 if style.style == "cheerful" else 0.0)
        base = 0.35 + min(0.09, len(s) * 0.002) + style_bias
        return round(max(0.30, min(0.48, base + jitter)), 3)

    @staticmethod
    def _coalesce_post_first_clauses(
        ev_iter: Iterator[LLMStreamEvent],
        max_batch_chars: int = 48,
        split_on_sentence_end: bool = False,
    ) -> Iterator[LLMStreamEvent]:
        """
        第1文節は TTFA 最優先で即座に流し、第2文節以降は同じトーンが続く限り
        1回の TTS 合成へまとめることで文間の息継ぎ・抑揚・感情の一貫性を最大化する.
        トーン切替や `[p:l]` 明示ポーズが来たらそこで自然に区切る.
        `split_on_sentence_end=True` (speech.cpp Irodori v5 用) の場合は文末記号 (。！？)
        をまたいで複数文を結合せず、1文単位で毎回クリーンな参照話者から直接生成させる.
        """
        sentence_end_chars = ("。", "！", "？", "!", "?")
        first_emitted = False
        buf_text = ""
        buf_style: Optional[SpeechStyleDirective] = None

        def _ends_sentence(txt: str) -> bool:
            s = txt.rstrip()
            return bool(s) and s[-1] in sentence_end_chars

        def _flush_buf() -> Optional[LLMStreamEvent]:
            nonlocal buf_text, buf_style
            if buf_text and buf_style is not None:
                ev_out = LLMStreamEvent(kind="clause", text=buf_text, style=buf_style)
                buf_text = ""
                buf_style = None
                return ev_out
            return None

        for ev in ev_iter:
            if ev.kind != "clause" or not ev.text:
                flushed = _flush_buf()
                if flushed is not None:
                    yield flushed
                yield ev
                continue

            if not first_emitted:
                first_emitted = True
                yield ev
                continue

            if buf_style is None:
                buf_text = ev.text
                buf_style = ev.style
                if (
                    getattr(ev.style, "explicit_pause", False)
                    or len(buf_text) >= max_batch_chars
                    or (split_on_sentence_end and _ends_sentence(buf_text))
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed
                continue

            same_tone = ev.style.style == buf_style.style
            if same_tone and (len(buf_text) + len(ev.text) <= max_batch_chars):
                buf_text += ev.text
                buf_style = ev.style
                if getattr(ev.style, "explicit_pause", False) or (
                    split_on_sentence_end and _ends_sentence(buf_text)
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed
            else:
                flushed = _flush_buf()
                if flushed is not None:
                    yield flushed
                buf_text = ev.text
                buf_style = ev.style
                if (
                    getattr(ev.style, "explicit_pause", False)
                    or len(buf_text) >= max_batch_chars
                    or (split_on_sentence_end and _ends_sentence(buf_text))
                ):
                    flushed = _flush_buf()
                    if flushed is not None:
                        yield flushed

        flushed = _flush_buf()
        if flushed is not None:
            yield flushed

    @staticmethod
    def _split_long_clause_for_tts(text: str, max_chars: int = 65) -> List[str]:
        """句読点のない長い文節を MeanFlow TTS が崩れにくい長さ (<=max_chars) に自然な助詞境界で分割する."""
        s = (text or "").strip()
        if len(s) <= max_chars:
            return [s] if s else []
        out: List[str] = []
        while len(s) > max_chars:
            cut = -1
            # 12〜max_chars の間で読点または自然な切れ目(助詞・接続の直後)を探す
            for idx in range(min(max_chars, len(s) - 4), 10, -1):
                if s[idx - 1] in ("、", "，", "。", "！", "？"):
                    cut = idx
                    break
            if cut == -1:
                for idx in range(min(max_chars, len(s) - 4), 12, -1):
                    if s[idx - 1] in ("て", "で", "が", "は", "を", "に", "と", "も", "ね", "よ"):
                        cut = idx
                        break
            if cut == -1:
                cut = max_chars
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
        return [c for c in out if c]

    def _launch_async_memory_transcription(
        self,
        session: NativeAudioSessionContext,
        user_msg_idx: int,
        user_b64: str,
        wait_for_thread: Optional[Thread] = None,
    ) -> None:
        """
        TTFA および本編 LLM+TTS 合成と一切 GPU 競合しないよう、本編生成スレッドの完了後（AI音声再生中のアイドル時間）に
        裏スレッド (Slot 1) で確定ユーザー音声を簡潔テキスト化し、session.messages[user_msg_idx] へ非同期補完する.
        """
        if self.is_mock or not user_b64 or user_msg_idx < 0:
            return

        def _mem_worker() -> None:
            try:
                # 本編の LLM 生成＋TTS 合成が完全に終わってから起動し、TTFA・TTS との GPU 競合をゼロにする
                if wait_for_thread is not None and wait_for_thread is not current_thread() and wait_for_thread.is_alive():
                    wait_for_thread.join(timeout=8.0)
                # 直後に割り込みオーバーラップ判定が走っている場合はそちらを優先して譲る
                ov = session.overlap_thread
                if ov is not None and ov is not current_thread() and ov.is_alive():
                    ov.join(timeout=0.5)
                with session.state_lock:
                    if session.closed:
                        return
                transcript = self.brain.transcribe_user_audio_for_memory(user_audio_b64=user_b64)
                if not transcript:
                    return
                with session.state_lock:
                    if (
                        not session.closed
                        and 0 <= user_msg_idx < len(session.messages)
                        and session.messages[user_msg_idx].get("role") == "user"
                    ):
                        session.messages[user_msg_idx]["content"] = transcript
            except Exception:
                pass

        th = Thread(target=_mem_worker, daemon=True, name="route_a_memory_asr")
        session.memory_thread = th
        th.start()

    def _synthesize_and_enqueue_clauses(
        self,
        session: NativeAudioSessionContext,
        epoch: int,
        clause_iter: Iterator[LLMStreamEvent],
        t_start: float,
        initial_prefix: str = "",
        mode: str = "direct_turn",
        assistant_msg_idx: int = -1,
    ) -> None:
        first_clause_ms = 0.0
        tts_first_ms = 0.0
        collected_text = initial_prefix
        clause_idx = 0
        try:
            clause_stream = (
                self._coalesce_post_first_clauses(
                    clause_iter,
                    max_batch_chars=self.clause_batch_chars,
                    split_on_sentence_end=(self.config.tts_backend == "speech_cpp"),
                )
                if self.config.tts_backend != "local_miotts"
                else clause_iter
            )
            for ev in clause_stream:
                with session.state_lock:
                    if session.closed or session.generation_epoch != epoch:
                        return
                if ev.kind == "tool_call":
                    self._dispatch_tool_event(session, epoch, ev)
                    continue
                if ev.kind != "clause" or not ev.text:
                    continue
                if first_clause_ms == 0.0:
                    first_clause_ms = (time.perf_counter() - t_start) * 1000.0
                sub_clauses = self._split_long_clause_for_tts(ev.text, max_chars=max(36, self.clause_batch_chars + 12))
                for sub_idx, sub_text in enumerate(sub_clauses):
                    with session.state_lock:
                        if session.closed or session.generation_epoch != epoch:
                            return
                    t_tts0 = time.perf_counter()
                    # 全文で同一ステップ数を統一して声質・質感の段差を解消
                    n_steps = max(1, int(self.config.irodori_steps))
                    is_last_sub = sub_idx == len(sub_clauses) - 1
                    pause_s = self._compute_natural_pause_sec(sub_text, ev.style, is_last_sub=is_last_sub)

                    def _is_cancelled() -> bool:
                        with session.state_lock:
                            return session.closed or session.generation_epoch != epoch

                    emitted_first_part = False
                    for part_idx, (part_wav, is_last_part) in enumerate(
                        self.tts_backend.stream_clause(
                            text=sub_text,
                            speaker=session.speaker_profile,
                            style=ev.style,
                            num_steps=n_steps,
                            use_cache=False,
                            cancel_fn=_is_cancelled,
                        )
                    ):
                        if _is_cancelled():
                            return
                        if tts_first_ms == 0.0 and part_wav.numel() > 0:
                            tts_first_ms = (time.perf_counter() - t_tts0) * 1000.0
                        with session.state_lock:
                            if session.closed or session.generation_epoch != epoch:
                                return
                            session.vocal_buffer.enqueue_clause_waveform(
                                waveform_24k=part_wav,
                                text=(sub_text if not emitted_first_part else ""),
                                pause_after_sec=(pause_s if is_last_part else 0.0),
                                seam_already_crossfaded=((not is_last_part) or (part_idx > 0)),
                            )
                            if not emitted_first_part:
                                emitted_first_part = True
                                collected_text += sub_text
                                session.current_planned_assistant_text = collected_text
                        if clause_idx == 0 and sub_idx == 0 and tts_first_ms > 0.0 and emitted_first_part:
                            if not any(
                                log.get("_logged_epoch") == epoch for log in session.turn_latency_logs[-2:]
                            ):
                                total_ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                                session.turn_latency_logs.append(
                                    {
                                        "mode": mode,
                                        "_logged_epoch": epoch,
                                        "llm_first_clause_ms": round(first_clause_ms, 1),
                                        "tts_first_clause_ms": round(tts_first_ms, 1),
                                        "total_ttfa_ms": round(total_ttfa_ms, 1),
                                    }
                                )
                clause_idx += 1

            with session.state_lock:
                clean_collected = strip_thinking_blocks(collected_text)
                if not session.closed and session.generation_epoch == epoch and clean_collected:
                    if 0 <= assistant_msg_idx < len(session.messages) and session.messages[assistant_msg_idx].get("role") == "assistant":
                        session.messages[assistant_msg_idx]["content"] = clean_collected
                    elif session.messages and session.messages[-1].get("role") == "assistant":
                        session.messages[-1]["content"] = clean_collected
                    else:
                        session.messages.append({"role": "assistant", "content": clean_collected})
        except Exception as exc:
            session.pending_events.put({"type": "error", "message": str(exc)})
        finally:
            if hasattr(clause_iter, "close"):
                try:
                    clause_iter.close()
                except Exception:
                    pass

    def _launch_direct_audio_turn(
        self,
        session: NativeAudioSessionContext,
        user_wav_24k: torch.Tensor,
        block_on_generation: bool = False,
        allow_wait: bool = True,
    ) -> None:
        """
        文脈＋語尾イントネーションに基づくターン確定＆生音声ダイレクト応答.
        allow_wait=True のときは 1 回の推論先頭で [WAIT] / [IGNORE] / 応答生成 を同時判定し、
        [WAIT] なら発話バッファを一切壊さずそのまま続きを待つ.
        """
        t0 = time.perf_counter()
        with session.state_lock:
            check_epoch = session.turn_check_epoch
            history_snap = [dict(m) for m in session.messages[-12:]]
            persona = session.persona_prompt

        if self.is_mock:
            with session.state_lock:
                session.generation_epoch += 1
                epoch = session.generation_epoch
                session.vocal_buffer.start_new_assistant_turn()
                session.current_planned_assistant_text = ""

            def _mock_worker() -> None:
                ev_iter = iter(
                    [
                        LLMStreamEvent(kind="clause", text="なるほど、音声を受け取りました。", style=SpeechStyleDirective()),
                        LLMStreamEvent(kind="done", style=SpeechStyleDirective()),
                    ]
                )
                with session.state_lock:
                    session.messages.append({"role": "user", "content": "（ユーザー音声）"})
                    session.messages.append({"role": "assistant", "content": ""})
                self._synthesize_and_enqueue_clauses(session, epoch, ev_iter, t0, mode="mock_direct")

            th = Thread(target=_mock_worker, daemon=True, name="route_a_mock_turn")
            session.active_gen_thread = th
            th.start()
            if block_on_generation:
                th.join(timeout=15.0)
            return

        dur_s = user_wav_24k.numel() / float(self.config.sample_rate)
        user_b64, audio_level_hint = self._encode_user_audio_for_brain(session, user_wav_24k)
        use_thinking = self._should_enable_thinking(session, dur_s)
        tools_snap = list(session.tools) if session.tools else None

        def _worker() -> None:
            ev_iter: Optional[Iterator[LLMStreamEvent]] = None
            try:
                first_comma_min = 6
                metrics, ev_iter = self.brain.respond_direct_audio_stream(
                    persona_prompt=persona,
                    user_audio_b64=user_b64,
                    recent_history=history_snap,
                    temperature=self.config.llm_temperature,
                    max_new_tokens=self.config.max_new_tokens,
                    allow_wait=allow_wait,
                    first_clause_min_comma_len=first_comma_min,
                    second_clause_min_comma_len=self.second_clause_min_comma_len,
                    audio_level_hint=audio_level_hint,
                    enable_thinking=use_thinking,
                    tools=tools_snap,
                    thinking_budget_tokens=self.thinking_budget_tokens,
                )
                # 推論中にユーザーが話し再開していたらゼロ副作用で破棄
                with session.state_lock:
                    if session.closed or (allow_wait and session.turn_check_epoch != check_epoch):
                        return

                if metrics.get("wait_user"):
                    session.pending_events.put({"type": "turn_wait", "latency_ms": metrics.get("ttft_ms", 0.0)})
                    return

                if metrics.get("ignored_noise"):
                    session.pending_events.put({"type": "turn_ignore"})
                    return

                # 発話完了と確定したのでここで初めてターンをコミットし、同じストリームのまま TTS へ流す
                with session.state_lock:
                    if session.closed or (allow_wait and session.turn_check_epoch != check_epoch):
                        return
                    session.generation_epoch += 1
                    epoch = session.generation_epoch
                    session.vocal_buffer.start_new_assistant_turn()
                    session.current_planned_assistant_text = ""
                    session.messages.append({"role": "user", "content": "（ユーザー発話）"})
                    user_msg_idx = len(session.messages) - 1
                    session.messages.append({"role": "assistant", "content": ""})
                    assistant_msg_idx = len(session.messages) - 1
                    session.active_gen_thread = current_thread()

                self._launch_async_memory_transcription(
                    session,
                    user_msg_idx,
                    user_b64,
                    wait_for_thread=current_thread(),
                )
                session.pending_events.put({"type": "turn_commit", "dur_s": round(dur_s, 1)})
                self._synthesize_and_enqueue_clauses(
                    session,
                    epoch,
                    ev_iter,
                    t0,
                    mode="direct_audio",
                    assistant_msg_idx=assistant_msg_idx,
                )
                ev_iter = None
            except Exception as exc:
                session.pending_events.put({"type": "error", "message": str(exc)})
            finally:
                if ev_iter is not None and hasattr(ev_iter, "close"):
                    try:
                        ev_iter.close()
                    except Exception:
                        pass

        th = Thread(target=_worker, daemon=True, name="route_a_direct_turn")
        session.turn_check_thread = th
        if not allow_wait:
            session.active_gen_thread = th
        th.start()
        if block_on_generation:
            th.join(timeout=20.0)

    def _launch_speculative_draft(
        self,
        session: NativeAudioSessionContext,
        user_wav_24k: torch.Tensor,
    ) -> None:
        """
        80ms 無音時点でゼロ副作用の投機的ドラフトを裏起動する.
        発話再開時は即座に無音破棄し、320ms 無音 (EoT) 確定時は即座にコミットして Post-EoT TTFA <= 300ms を実現する.
        """
        t0 = time.perf_counter()
        dur_s = user_wav_24k.numel() / float(self.config.sample_rate)
        if self.is_mock:
            user_b64, audio_level_hint = "", None
        else:
            user_b64, audio_level_hint = self._encode_user_audio_for_brain(session, user_wav_24k)
        use_thinking = self._should_enable_thinking(session, dur_s)
        tools_snap = list(session.tools) if session.tools else None
        with session.state_lock:
            if session.spec_draft is not None:
                session.spec_draft.abort()
            check_epoch = session.turn_check_epoch
            history_snap = [dict(m) for m in session.messages[-12:]]
            persona = session.persona_prompt
            draft = _SpeculativeNativeDraft(
                check_epoch=check_epoch,
                t_spec_start=t0,
                dur_s=dur_s,
                user_b64=user_b64,
            )
            session.spec_draft = draft

        if self.is_mock:
            draft.decision = "respond"
            wav = self.tts_backend.synthesize_clause("なるほど、音声を受け取りました。", session.speaker_profile)
            draft.staged_clauses.append((wav, "なるほど、音声を受け取りました。", 0.08, False))
            draft.collected_text = "なるほど、音声を受け取りました。"
            return

        def _spec_worker() -> None:
            ev_iter: Optional[Iterator[LLMStreamEvent]] = None
            try:
                first_comma_min = 6
                metrics, ev_iter = self.brain.respond_direct_audio_stream(
                    persona_prompt=persona,
                    user_audio_b64=user_b64,
                    recent_history=history_snap,
                    temperature=self.config.llm_temperature,
                    max_new_tokens=self.config.max_new_tokens,
                    allow_wait=True,
                    first_clause_min_comma_len=first_comma_min,
                    second_clause_min_comma_len=self.second_clause_min_comma_len,
                    audio_level_hint=audio_level_hint,
                    enable_thinking=use_thinking,
                    tools=tools_snap,
                    thinking_budget_tokens=self.thinking_budget_tokens,
                )
                user_msg_idx_for_mem = -1
                with draft.lock:
                    if draft.aborted or session.closed or session.turn_check_epoch != check_epoch:
                        draft.aborted = True
                        return
                    draft.ttft_ms = float(metrics.get("ttft_ms", 0.0))
                    if metrics.get("wait_user"):
                        draft.decision = "wait"
                        session.pending_events.put({"type": "turn_wait", "latency_ms": draft.ttft_ms})
                        return
                    if metrics.get("nudge_user"):
                        nudge_txt = str(metrics.get("nudge_text") or "").strip()
                        if session.nudge_fired_for_utterance or not nudge_txt:
                            draft.decision = "wait"
                            session.pending_events.put({"type": "turn_wait", "latency_ms": draft.ttft_ms})
                            return
                        draft.decision = "nudge"
                        draft.nudge_text = nudge_txt
                        nudge_to_synth = nudge_txt
                    else:
                        nudge_to_synth = ""
                    if not nudge_to_synth and metrics.get("ignored_noise"):
                        draft.decision = "ignore"
                        session.pending_events.put({"type": "turn_ignore"})
                        return
                    if not nudge_to_synth:
                        draft.decision = "respond"
                        if draft.commit_requested and not draft.committed:
                            with session.state_lock:
                                session.generation_epoch += 1
                                draft.committed = True
                                draft.committed_epoch = session.generation_epoch
                                session.vocal_buffer.start_new_assistant_turn()
                                session.messages.append({"role": "user", "content": "（ユーザー発話）"})
                                user_msg_idx_for_mem = len(session.messages) - 1
                                session.messages.append({"role": "assistant", "content": ""})
                                draft.assistant_msg_idx = len(session.messages) - 1
                                session.current_planned_assistant_text = ""
                                session.active_gen_thread = current_thread()
                            session.pending_events.put({"type": "turn_commit", "dur_s": round(draft.dur_s, 1)})

                if nudge_to_synth:
                    nudge_wav = self.tts_backend.synthesize_clause(
                        text=nudge_to_synth,
                        speaker=session.speaker_profile,
                        style=SpeechStyleDirective(style="natural", duration_scale=1.0, gain=0.48),
                        num_steps=max(1, int(self.config.first_clause_irodori_steps)),
                        use_cache=False,
                        background=True,
                    )
                    with draft.lock:
                        if draft.aborted or session.closed or session.turn_check_epoch != check_epoch:
                            return
                        draft.nudge_wav = nudge_wav
                        draft.nudge_ready = True
                    return

                if user_msg_idx_for_mem >= 0:
                    self._launch_async_memory_transcription(
                        session,
                        user_msg_idx_for_mem,
                        user_b64,
                        wait_for_thread=current_thread(),
                    )

                clause_idx = 0
                clause_stream = (
                    self._coalesce_post_first_clauses(
                        ev_iter,
                        max_batch_chars=self.clause_batch_chars,
                        split_on_sentence_end=(self.config.tts_backend == "speech_cpp"),
                    )
                    if self.config.tts_backend != "local_miotts"
                    else ev_iter
                )
                for ev in clause_stream:
                    with draft.lock:
                        if draft.aborted or session.closed:
                            return
                        if draft.committed and session.generation_epoch != draft.committed_epoch:
                            return
                    if ev.kind == "tool_call":
                        if draft.committed:
                            self._dispatch_tool_event(session, draft.committed_epoch, ev)
                        continue
                    if ev.kind != "clause" or not ev.text:
                        continue
                    sub_clauses = self._split_long_clause_for_tts(ev.text, max_chars=max(36, self.clause_batch_chars + 12))
                    for sub_i, sub_txt in enumerate(sub_clauses):
                        with draft.lock:
                            if draft.aborted or session.closed:
                                return
                            if draft.committed and session.generation_epoch != draft.committed_epoch:
                                return
                        if draft.llm_first_clause_ms == 0.0:
                            draft.llm_first_clause_ms = (time.perf_counter() - t0) * 1000.0
                        # 全文で同一ステップ数を統一して声質・質感の段差を解消
                        n_steps = max(1, int(self.config.irodori_steps))
                        t_tts0 = time.perf_counter()
                        is_last_sub = sub_i == len(sub_clauses) - 1
                        pause_sec = self._compute_natural_pause_sec(sub_txt, ev.style, is_last_sub=is_last_sub)

                        def _spec_cancelled() -> bool:
                            with draft.lock:
                                if draft.aborted or session.closed:
                                    return True
                                if draft.committed and session.generation_epoch != draft.committed_epoch:
                                    return True
                                return False

                        emitted_text = False
                        for part_idx, (part_wav, is_last_part) in enumerate(
                            self.tts_backend.stream_clause(
                                text=sub_txt,
                                speaker=session.speaker_profile,
                                style=ev.style,
                                num_steps=n_steps,
                                use_cache=False,
                                cancel_fn=_spec_cancelled,
                            )
                        ):
                            if _spec_cancelled():
                                return
                            now_t = time.perf_counter()
                            dt_tts = (now_t - t_tts0) * 1000.0
                            part_txt = sub_txt if not emitted_text else ""
                            part_pause = pause_sec if is_last_part else 0.0
                            seam_xf = (not is_last_part) or (part_idx > 0)

                            with draft.lock:
                                if draft.aborted or session.closed:
                                    return
                                if draft.tts_first_clause_ms == 0.0 and part_wav.numel() > 0:
                                    draft.tts_first_clause_ms = dt_tts
                                    draft.first_audio_ready_t = now_t
                                if not emitted_text:
                                    emitted_text = True
                                    draft.collected_text += sub_txt
                                if draft.committed:
                                    with session.state_lock:
                                        if session.closed or session.generation_epoch != draft.committed_epoch:
                                            return
                                        session.vocal_buffer.enqueue_clause_waveform(
                                            waveform_24k=part_wav,
                                            text=part_txt,
                                            pause_after_sec=part_pause,
                                            seam_already_crossfaded=seam_xf,
                                        )
                                        session.current_planned_assistant_text = draft.collected_text
                                        if (
                                            0 <= draft.assistant_msg_idx < len(session.messages)
                                            and session.messages[draft.assistant_msg_idx].get("role") == "assistant"
                                        ):
                                            session.messages[draft.assistant_msg_idx]["content"] = draft.collected_text
                                        elif session.messages and session.messages[-1].get("role") == "assistant":
                                            session.messages[-1]["content"] = draft.collected_text
                                    if not draft.latency_logged and draft.tts_first_clause_ms > 0.0:
                                        draft.latency_logged = True
                                        post_eot_ms = max(0.0, (now_t - draft.t_commit) * 1000.0)
                                        raw_ttfa_ms = (now_t - draft.t_spec_start) * 1000.0
                                        session.turn_latency_logs.append(
                                            {
                                                "mode": "speculative_direct_audio",
                                                "llm_ttft_ms": round(draft.ttft_ms, 1),
                                                "llm_first_clause_ms": round(draft.llm_first_clause_ms, 1),
                                                "tts_first_clause_ms": round(draft.tts_first_clause_ms, 1),
                                                "raw_ttfa_ms": round(raw_ttfa_ms, 1),
                                                "total_ttfa_ms": round(post_eot_ms, 1),
                                            }
                                        )
                                else:
                                    draft.staged_clauses.append((part_wav, part_txt, part_pause, seam_xf))
                    clause_idx += 1
            except Exception as exc:
                session.pending_events.put({"type": "error", "message": str(exc)})
            finally:
                if ev_iter is not None and hasattr(ev_iter, "close"):
                    try:
                        ev_iter.close()
                    except Exception:
                        pass

        th = Thread(target=_spec_worker, daemon=True, name="route_a_spec_draft")
        draft.worker_thread = th
        th.start()

    def _commit_speculative_draft(
        self,
        session: NativeAudioSessionContext,
        draft: _SpeculativeNativeDraft,
    ) -> Tuple[Optional[str], bool]:
        """
        EoT 確定時に先行ドラフトを声帯バッファ＆履歴へ即時コミットする.
        Returns: (UI表示ラベル, session.spec_draft をクリアしてよいか)
        """
        t_commit = time.perf_counter()
        user_msg_idx_for_mem = -1
        with draft.lock:
            if draft.aborted:
                return None, True
            if draft.decision == "wait":
                session.waiting_for_continuation = True
                session.turn_guard.on_wait()
                return None, True
            if draft.decision == "nudge":
                if session.nudge_fired_for_utterance:
                    session.waiting_for_continuation = True
                    session.turn_guard.on_wait()
                    return None, True
                # 480ms 以上本当に言い淀んで止まったときだけ促し相槌を放出 (それ未満の息継ぎ再開なら無音破棄)
                if session.vad.consecutive_silence_frames < self.nudge_release_silence_frames or not draft.nudge_ready:
                    return None, False
                if draft.nudge_wav is not None and draft.nudge_wav.numel() > 0:
                    session.vocal_buffer.enqueue_clause_waveform(
                        waveform_24k=draft.nudge_wav,
                        text=draft.nudge_text,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.nudge_fired_for_utterance = True
                    session.waiting_for_continuation = True
                    session.turn_guard.on_wait()
                    session.pending_events.put(
                        {"type": "ai_backchannel", "text": draft.nudge_text, "latency_ms": draft.ttft_ms}
                    )
                else:
                    session.waiting_for_continuation = True
                    session.turn_guard.on_wait()
                return None, True
            if draft.decision == "ignore":
                session.vad.reset_buffer()
                session.last_turn_check_speech_frames = 0
                session.nudge_fired_for_utterance = False
                session.turn_guard.on_commit_or_ignore()
                return None, True
            if draft.decision == "pending":
                # まだ先頭トークン判定中なので commit_requested だけ立てて、
                # 発話再開時に abort() できるよう session.spec_draft は保持したまま待つ
                if not draft.commit_requested:
                    draft.commit_requested = True
                    draft.t_commit = t_commit
                return None, False

            with session.state_lock:
                session.generation_epoch += 1
                epoch = session.generation_epoch
                draft.committed = True
                draft.committed_epoch = epoch
                draft.t_commit = t_commit
                session.vocal_buffer.start_new_assistant_turn()
                session.messages.append({"role": "user", "content": "（ユーザー発話）"})
                user_msg_idx_for_mem = len(session.messages) - 1
                session.messages.append({"role": "assistant", "content": draft.collected_text})
                draft.assistant_msg_idx = len(session.messages) - 1
                session.current_planned_assistant_text = draft.collected_text
                session.active_gen_thread = draft.worker_thread

                had_staged = len(draft.staged_clauses) > 0
                for wav, txt, pause_s, seam_xf in draft.staged_clauses:
                    session.vocal_buffer.enqueue_clause_waveform(
                        waveform_24k=wav,
                        text=txt,
                        pause_after_sec=pause_s,
                        seam_already_crossfaded=seam_xf,
                    )
                draft.staged_clauses.clear()

            if had_staged and not draft.latency_logged:
                draft.latency_logged = True
                raw_ttfa_ms = (
                    (draft.first_audio_ready_t - draft.t_spec_start) * 1000.0
                    if draft.first_audio_ready_t > 0
                    else (t_commit - draft.t_spec_start) * 1000.0
                )
                session.turn_latency_logs.append(
                    {
                        "mode": "speculative_direct_audio_hit",
                        "llm_ttft_ms": round(draft.ttft_ms, 1),
                        "llm_first_clause_ms": round(draft.llm_first_clause_ms, 1),
                        "tts_first_clause_ms": round(draft.tts_first_clause_ms, 1),
                        "raw_ttfa_ms": round(raw_ttfa_ms, 1),
                        "total_ttfa_ms": 0.2,
                    }
                )
        if user_msg_idx_for_mem >= 0:
            self._launch_async_memory_transcription(
                session,
                user_msg_idx_for_mem,
                draft.user_b64,
                wait_for_thread=draft.worker_thread,
            )
        session.vad.reset_buffer()
        session.last_turn_check_speech_frames = 0
        session.last_bc_checked_speech_frames = 0
        session.waiting_for_continuation = False
        session.nudge_fired_for_utterance = False
        session.turn_guard.on_commit_or_ignore()
        return f"🎤 音声入力 ({draft.dur_s:.1f}s)", True

    def _launch_overlap_evaluation(
        self,
        session: NativeAudioSessionContext,
        user_wav_24k: torch.Tensor,
        frame_idx: int,
    ) -> None:
        t0 = time.perf_counter()
        committed_ai, remaining_ai = session.vocal_buffer.get_current_and_remaining_text()
        with session.state_lock:
            history_snap = [dict(m) for m in session.messages[-6:]]
            persona = session.persona_prompt

        if self.is_mock:
            session.pending_events.put({"type": "overlap_yield", "frame_index": frame_idx})
            return

        user_b64, audio_level_hint = self._encode_user_audio_for_brain(session, user_wav_24k)

        def _overlap_worker() -> None:
            try:
                res, steer_iter = self.brain.evaluate_overlap_stream(
                    persona_prompt=persona,
                    committed_ai_text=committed_ai,
                    remaining_ai_text=remaining_ai,
                    user_audio_b64=user_b64,
                    recent_history=history_snap,
                    temperature=0.12,
                    max_new_tokens=self.steer_max_tokens,
                    audio_level_hint=audio_level_hint,
                    second_clause_min_comma_len=self.second_clause_min_comma_len,
                )
                session.overlap_events.append(
                    {
                        "frame_index": frame_idx,
                        "time_sec": round(frame_idx * self.frame_duration_sec, 3),
                        "action": res.action,
                        "action_latency_ms": res.action_latency_ms,
                    }
                )
                if res.action == "CONTINUE":
                    session.vocal_buffer.set_provisional_duck(False)
                    session.vocal_buffer.set_hold(False)
                    session.pending_events.put({"type": "overlap_continue", "latency_ms": res.action_latency_ms})
                elif res.action == "HOLD":
                    session.vocal_buffer.set_hold(True)
                    session.pending_events.put({"type": "overlap_hold", "frame_index": frame_idx})
                elif res.action == "YIELD":
                    session.pending_events.put({"type": "overlap_yield", "frame_index": frame_idx})
                elif res.action == "STEER":
                    with session.state_lock:
                        if session.closed:
                            return
                        session.generation_epoch += 1
                        new_epoch = session.generation_epoch
                        committed_now, rem_frames = session.vocal_buffer.truncate_after_current_clause()
                        session.vocal_buffer.set_provisional_duck(False)
                        session.current_planned_assistant_text = committed_now
                        if session.messages and session.messages[-1].get("role") == "assistant":
                            session.messages[-1]["content"] = committed_now
                        session.messages.append({"role": "user", "content": "（ユーザー割り込み発話）"})
                        steer_user_idx = len(session.messages) - 1
                        session.messages.append({"role": "assistant", "content": ""})
                        steer_asst_idx = len(session.messages) - 1
                        session.active_gen_thread = current_thread()
                    self._launch_async_memory_transcription(
                        session,
                        steer_user_idx,
                        user_b64,
                        wait_for_thread=current_thread(),
                    )
                    session.pending_events.put(
                        {
                            "type": "overlap_steer",
                            "committed": committed_now,
                            "rem_frames": rem_frames,
                            "latency_ms": res.action_latency_ms,
                        }
                    )
                    self._synthesize_and_enqueue_clauses(
                        session=session,
                        epoch=new_epoch,
                        clause_iter=steer_iter,
                        t_start=t0,
                        initial_prefix="",
                        mode="in_flight_steer",
                        assistant_msg_idx=steer_asst_idx,
                    )
            except Exception as exc:
                session.vocal_buffer.set_provisional_duck(False)
                session.pending_events.put({"type": "error", "message": str(exc)})

        th = Thread(target=_overlap_worker, daemon=True, name="route_a_overlap_ctrl")
        session.overlap_thread = th
        th.start()

    def _launch_listening_backchannel(
        self,
        session: NativeAudioSessionContext,
        user_wav_24k: torch.Tensor,
        frame_idx: int,
    ) -> None:
        """ユーザーが話している最中に生音声から自然な傾聴相槌を重ねる (非ブロッキング)."""
        if self.is_mock:
            return
        # 直近 4.5 秒窓だけ送ってレイテンシを ~130ms に固定
        max_samples = int(round(4.5 * self.config.sample_rate))
        win = user_wav_24k[-max_samples:] if user_wav_24k.numel() > max_samples else user_wav_24k
        user_b64 = encode_pcm_to_wav_base64(win, sample_rate=self.config.sample_rate, target_sr=16000)
        with session.state_lock:
            persona = session.persona_prompt
            recent_bcs = list(session.recent_backchannels[-3:])

        def _bc_worker() -> None:
            try:
                bc_txt, bc_ms = self.brain.generate_listening_backchannel(
                    persona_prompt=persona,
                    user_audio_b64=user_b64,
                    recent_backchannels=recent_bcs,
                )
                if not bc_txt:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.vocal_buffer.is_speaking_turn
                        or (session.spec_draft is not None and (session.spec_draft.commit_requested or session.spec_draft.committed))
                    ):
                        return
                wav = self.tts_backend.synthesize_clause(
                    text=bc_txt,
                    speaker=session.speaker_profile,
                    style=SpeechStyleDirective(style="natural", duration_scale=1.0, gain=0.48),
                    num_steps=self.config.first_clause_irodori_steps,
                    use_cache=False,
                    background=True,
                )
                if wav.numel() == 0:
                    return
                with session.state_lock:
                    if (
                        session.closed
                        or session.vocal_buffer.is_speaking_turn
                        or (session.spec_draft is not None and (session.spec_draft.commit_requested or session.spec_draft.committed))
                    ):
                        return
                    session.vocal_buffer.enqueue_clause_waveform(
                        waveform_24k=wav,
                        text=bc_txt,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.last_bc_frame = session.frame_index
                    session.recent_backchannels.append(bc_txt)
                    if len(session.recent_backchannels) > 6:
                        session.recent_backchannels = session.recent_backchannels[-6:]
                session.pending_events.put({"type": "ai_backchannel", "text": bc_txt, "latency_ms": bc_ms})
            except Exception:
                pass

        th = Thread(target=_bc_worker, daemon=True, name="route_a_listening_bc")
        session.bc_thread = th
        th.start()

    def step_waveform(
        self,
        session: NativeAudioSessionContext,
        user_pcm_frame: torch.Tensor,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        block_on_generation: bool = False,
    ) -> NativeFrameStepResult:
        idx = session.frame_index
        session.frame_index += 1

        # 1. バックグラウンド制御イベントの反映
        barge_in_triggered = False
        backchannel_triggered = False
        backchannel_text: Optional[str] = None
        user_bc_txt: Optional[str] = None
        rec_user_txt: Optional[str] = None
        dispatched_tool_call: Optional[str] = None
        fade_frame_override: Optional[torch.Tensor] = None

        while True:
            try:
                ev = session.pending_events.get_nowait()
            except Empty:
                break
            etype = ev.get("type")
            if etype == "ai_backchannel":
                backchannel_triggered = True
                backchannel_text = str(ev.get("text") or "")
            elif etype == "tool_call":
                dispatched_tool_call = str(ev.get("name") or "") or None
            elif etype == "turn_wait":
                session.waiting_for_continuation = True
                session.spec_draft = None
                session.turn_guard.on_wait()
                user_bc_txt = f"⏳ [WAIT] 続き待機 ({ev.get('latency_ms', 0)}ms)"
            elif etype == "turn_ignore":
                session.waiting_for_continuation = False
                session.nudge_fired_for_utterance = False
                session.spec_draft = None
                session.vad.reset_buffer()
                session.last_turn_check_speech_frames = 0
                session.last_bc_checked_speech_frames = 0
                session.turn_guard.on_commit_or_ignore()
            elif etype == "turn_commit":
                session.waiting_for_continuation = False
                session.nudge_fired_for_utterance = False
                session.spec_draft = None
                session.vad.reset_buffer()
                session.last_turn_check_speech_frames = 0
                session.last_bc_checked_speech_frames = 0
                session.turn_guard.on_commit_or_ignore()
                rec_user_txt = f"🎤 音声入力 ({ev.get('dur_s', 0.0)}s)"
            elif etype == "overlap_continue":
                user_bc_txt = f"（相槌・継続 / {ev.get('latency_ms', 0)}ms）"
                if session.vad.consecutive_silence_frames >= 1:
                    session.vad.reset_buffer()
                    session.last_overlap_check_frames = 0
                    session.overlap_continue_active = False
                else:
                    # まだ相槌の語尾を言い終わっていない場合はフラグを立て、バースト終了時に確実に破棄する
                    session.overlap_continue_active = True
            elif etype == "overlap_hold":
                session.hold_started_frame = idx
                session.overlap_continue_active = False
                user_bc_txt = "⏸ [HOLD] 様子見"
            elif etype == "overlap_steer":
                user_bc_txt = f"⚡ [STEER] 軌道修正 ({ev.get('latency_ms', 0)}ms)"
                session.steer_cooldown_until_frame = idx + 15
                session.vad.reset_buffer()
                session.last_overlap_check_frames = 0
                session.overlap_continue_active = False
            elif etype == "overlap_yield":
                with session.state_lock:
                    session.generation_epoch += 1
                    fade_frame_override, spoken_so_far = session.vocal_buffer.interrupt_barge_in()
                    if session.messages and session.messages[-1].get("role") == "assistant":
                        session.messages[-1]["content"] = (
                            f"{spoken_so_far.strip()}…（ユーザー割り込みにより譲り）"
                            if spoken_so_far.strip()
                            else "（ユーザー割り込みにより譲り）"
                        )
                barge_in_triggered = True
                session.hold_started_frame = -1
                session.last_overlap_check_frames = 0
                session.overlap_continue_active = False

        # 1b. 非同期ツール完了結果のドレイン & コールバック通知
        while True:
            try:
                tres = session.tool_result_queue.get_nowait()
            except Empty:
                break
            if on_tool_complete is not None:
                try:
                    on_tool_complete(tres.tool_name, tres.result)
                except Exception:
                    pass
            with session.state_lock:
                if not session.closed:
                    session.messages.append(
                        {
                            "role": "user",
                            "content": f"（ツール `{tres.tool_name}` の実行結果: {json.dumps(tres.result, ensure_ascii=False)}）",
                        }
                    )

        if barge_in_triggered and fade_frame_override is not None:
            return NativeFrameStepResult(
                frame_index=idx,
                ai_pcm_frame=fade_frame_override,
                text_piece="",
                is_muted=False,
                barge_in_triggered=True,
                user_backchannel_text="🛑 [YIELD] ターン譲り",
            )

        # 2. 超軽量 VAD 更新
        ai_turn_active = session.vocal_buffer.is_speaking_turn or (
            session.active_gen_thread is not None and session.active_gen_thread.is_alive()
        )
        ai_turn_just_ended = session.prev_ai_turn_active and (not ai_turn_active)
        session.prev_ai_turn_active = ai_turn_active
        is_speech, _ = session.vad.step(user_pcm_frame, ai_speaking=ai_turn_active)

        # [CONTINUE] 判定済みの聞き手相槌バーストが終わった（またはAI発話終了と重なった）らバッファを破棄して通常ターン誤爆を防ぐ
        if session.overlap_continue_active:
            if (not is_speech and session.vad.consecutive_silence_frames >= 2) or (ai_turn_just_ended and not is_speech):
                session.vad.reset_buffer()
                session.last_overlap_check_frames = 0
                session.overlap_continue_active = False
            elif ai_turn_just_ended and is_speech:
                # AI発話が終わった後もユーザーが話し続けているなら新しい本編ターンとして扱う
                session.overlap_continue_active = False

        # ユーザーが話し再開したら進行中の投機的ドラフト・[WAIT] チェックをゼロ副作用でキャンセルし、続きを蓄積する
        if is_speech and not ai_turn_active:
            session.turn_guard.on_voice_frame(session.vad.voiced_speech_frames)
            with session.state_lock:
                session.turn_check_epoch += 1
                if session.spec_draft is not None:
                    session.spec_draft.abort()
                    session.spec_draft = None
            session.waiting_for_continuation = False

        # 2b. 長時間対話の静穏境界セッション整理 (ATD SessionResetPolicy 相当)
        with session.state_lock:
            compact_reason = session.maintenance_policy.step(
                messages=session.messages,
                ai_turn_active=ai_turn_active,
                in_speech=session.vad.in_speech,
            )
            if compact_reason is not None:
                if len(session.turn_latency_logs) > 64:
                    session.turn_latency_logs = session.turn_latency_logs[-64:]
                if len(session.overlap_events) > 64:
                    session.overlap_events = session.overlap_events[-64:]

        # 3. HOLD 中にユーザーが黙り続けたら非破壊で自動再開
        if session.vocal_buffer.is_held:
            if not is_speech and session.vad.consecutive_silence_frames >= self.hold_auto_resume_silence_frames:
                session.vocal_buffer.set_hold(False)
                session.vocal_buffer.set_provisional_duck(False)
                session.vad.reset_buffer()
                session.last_overlap_check_frames = 0
                session.hold_started_frame = -1

        # 4. AI 発話中のオーバーラップ音声検知 → 有声音が確認できた場合のみ Gemma 4 E4B 音声ネイティブ制御
        overlap_busy = session.overlap_thread is not None and session.overlap_thread.is_alive()
        if ai_turn_active and session.vad.in_speech and idx >= session.steer_cooldown_until_frame:
            if session.vad.active_speech_frames == 3 and session.vad.voiced_speech_frames >= 2:
                session.vocal_buffer.set_provisional_duck(True, duck_gain=self.provisional_duck_gain)

            should_eval_overlap = (
                not overlap_busy
                and session.vad.voiced_speech_frames >= 2
                and (
                    (
                        session.last_overlap_check_frames == 0
                        and (
                            session.vad.active_speech_frames >= self.overlap_min_speech_frames
                            or (
                                session.vad.active_speech_frames >= 2
                                and session.vad.consecutive_silence_frames == 2
                            )
                        )
                    )
                    or (
                        session.last_overlap_check_frames > 0
                        and session.vad.active_speech_frames
                        >= session.last_overlap_check_frames + self.overlap_recheck_step_frames
                    )
                )
            )
            if should_eval_overlap:
                snap = session.vad.snapshot_audio()
                if snap is not None and snap.numel() > 0:
                    session.last_overlap_check_frames = session.vad.active_speech_frames
                    session.overlap_continue_active = False
                    self._launch_overlap_evaluation(session=session, user_wav_24k=snap, frame_idx=idx)
        elif not ai_turn_active and session.vad.in_speech:
            # 4b. ユーザー発話継続中に相槌が再生中ならソフトダッキングで優しく馴染ませる
            if is_speech and session.vocal_buffer.is_playing_backchannel_only:
                session.vocal_buffer.soft_duck_backchannel(duck_gain=self.config.backchannel_soft_duck_gain)

            # 4c. ユーザー発話中のリアルタイム傾聴相槌 (既定オン: 自然な息継ぎや長話の途中で短い相槌を重ねる)
            if self.enable_listening_backchannel:
                bc_busy = session.bc_thread is not None and session.bc_thread.is_alive()
                in_bc_breath = (
                    not is_speech
                    and 1 <= session.vad.consecutive_silence_frames <= 3
                    and session.vad.active_speech_frames >= self.listening_bc_min_speech_frames
                )
                in_long_monologue = (
                    is_speech
                    and session.vad.active_speech_frames >= max(40, self.listening_bc_min_speech_frames + 24)
                )
                if (
                    not bc_busy
                    and not session.vocal_buffer.is_speaking
                    and session.vad.voiced_speech_frames >= 6
                    and (idx - session.last_bc_frame) >= self.bc_cooldown_frames
                    and session.vad.active_speech_frames >= (session.last_bc_checked_speech_frames + 18)
                    and (in_bc_breath or in_long_monologue)
                ):
                    snap_bc = session.vad.snapshot_audio()
                    if snap_bc is not None and snap_bc.numel() > 0:
                        session.last_bc_checked_speech_frames = session.vad.active_speech_frames
                        self._launch_listening_backchannel(session=session, user_wav_24k=snap_bc, frame_idx=idx)

            # 5. 投機的先行ドラフト (160ms無音) ＋ EoT 即時コミット (320ms無音)
            session.last_overlap_check_frames = 0
            if not is_speech:
                has_real_voice = (
                    session.vad.active_speech_frames >= self.min_speech_frames_for_turn
                    and session.vad.voiced_speech_frames >= self.min_voiced_frames_for_turn
                )
                # (a) 非有声の物音は EoT 無音で静かに破棄
                if not has_real_voice and session.vad.consecutive_silence_frames >= self.eot_silence_frames:
                    if session.spec_draft is not None:
                        session.spec_draft.abort()
                        session.spec_draft = None
                    session.vad.reset_buffer()
                    session.last_turn_check_speech_frames = 0
                    session.last_bc_checked_speech_frames = 0
                    session.waiting_for_continuation = False
                    session.turn_guard.on_commit_or_ignore()
                elif has_real_voice:
                    # (b) 無音初期 (既定 160ms〜) でゼロ副作用の投機的ドラフトを先行起動
                    #     [YIELD] 直後に既に無音が 4 フレーム以上溜まっているケースも >= 判定で確実に捕捉する
                    if (
                        not session.waiting_for_continuation
                        and session.vad.consecutive_silence_frames >= self.spec_start_silence_frames
                        and session.spec_draft is None
                        and session.last_turn_check_speech_frames != session.vad.active_speech_frames
                    ):
                        # [YIELD] 直後など AI 発話中に始まった有声音をそのまま引き継いだ場合も turn_guard を同期
                        if not session.turn_guard.voice_since_commit and session.vad.voiced_speech_frames >= self.min_voiced_frames_for_turn:
                            session.turn_guard.on_voice_frame(session.vad.voiced_speech_frames)
                        can_eager, _ = session.turn_guard.can_launch_eager(
                            frame_idx=idx,
                            voiced_speech_frames=session.vad.voiced_speech_frames,
                        )
                        if can_eager:
                            snap = session.vad.snapshot_audio()
                            if snap is not None and snap.numel() > 0:
                                session.last_turn_check_speech_frames = session.vad.active_speech_frames
                                session.turn_guard.on_eager_launched(
                                    frame_idx=idx,
                                    voiced_speech_frames=session.vad.voiced_speech_frames,
                                )
                                self._launch_speculative_draft(session=session, user_wav_24k=snap)

                    # (c) 320ms 無音 (EoT) 確定時に先行ドラフトを即時コミット
                    if (
                        session.vad.consecutive_silence_frames >= self.eot_silence_frames
                        and session.spec_draft is not None
                    ):
                        draft = session.spec_draft
                        committed_label, clear_draft = self._commit_speculative_draft(session=session, draft=draft)
                        if clear_draft:
                            session.spec_draft = None
                        if committed_label:
                            rec_user_txt = committed_label
                    # (d) [WAIT] 判定後に 1.76 秒以上ずっと無音が続いた場合は安全タイムアウトで強制応答
                    elif (
                        session.waiting_for_continuation
                        and session.vad.consecutive_silence_frames >= self.wait_timeout_silence_frames
                    ):
                        snap = session.vad.snapshot_audio()
                        session.vad.reset_buffer()
                        session.last_turn_check_speech_frames = 0
                        session.last_bc_checked_speech_frames = 0
                        session.waiting_for_continuation = False
                        session.nudge_fired_for_utterance = False
                        session.turn_guard.on_commit_or_ignore()
                        if snap is not None and snap.numel() > 0:
                            self._launch_direct_audio_turn(
                                session=session,
                                user_wav_24k=snap,
                                block_on_generation=block_on_generation,
                                allow_wait=False,
                            )

        # 6. 声帯バッファから現フレーム (80ms) を出力
        if block_on_generation:
            while (
                not session.vocal_buffer.is_speaking
                and session.active_gen_thread is not None
                and session.active_gen_thread.is_alive()
            ):
                time.sleep(0.005)

        pcm_frame, text_piece, is_muted, is_bc_frame = session.vocal_buffer.pop_next_frame()
        return NativeFrameStepResult(
            frame_index=idx,
            ai_pcm_frame=pcm_frame,
            text_piece=text_piece,
            is_muted=is_muted,
            is_backchannel_frame=is_bc_frame,
            barge_in_triggered=False,
            backchannel_triggered=backchannel_triggered,
            backchannel_text=backchannel_text,
            user_backchannel_text=user_bc_txt,
            recognized_user_text=rec_user_txt,
            dispatched_tool_call=dispatched_tool_call,
        )
