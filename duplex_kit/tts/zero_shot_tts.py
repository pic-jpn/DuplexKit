import base64
from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import http.client
import json
import math
from pathlib import Path
import re
import socket
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from typing import Any, Deque, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from duplex_kit.audio.tts_timing import ClauseTiming, current_timing, start_wav

try:
    import pymecari as _pymecari
except ImportError:
    _pymecari = None

try:
    import pyopenjtalk as _pyopenjtalk
except ImportError:
    _pyopenjtalk = None

_G2P_LOCK = threading.Lock()
_G2P_PUNCT_RE = re.compile(r"([、。！？…\n]+)")


def _jp_text_to_hira(text: str) -> str:
    """Convert Japanese text to Tokyo pitch-accented phonetic Hiragana via google/mecari (pymecari)."""
    text = text.strip()
    if not text:
        return ""
    if _pymecari is not None:
        parts = _G2P_PUNCT_RE.split(text)
        out: list[str] = []
        with _G2P_LOCK:
            for p in parts:
                if not p:
                    continue
                if _G2P_PUNCT_RE.fullmatch(p):
                    out.append(p)
                    continue
                res = _pymecari.analyze(p)
                phrases: list[str] = []
                for ap in res.accent_phrases:
                    moras = list(ap.moras)
                    if not moras:
                        if ap.pron:
                            phrases.append(ap.pron)
                        continue
                    acc = int(ap.accent_type)
                    if 1 <= acc <= len(moras):
                        moras.insert(acc, "'")
                    phrases.append("".join(moras))
                if phrases:
                    out.append("".join(phrases))
        res_str = "".join(out).strip()
        return res_str if res_str else text
    if _pyopenjtalk is None:
        return text
    parts = _G2P_PUNCT_RE.split(text)
    out = []
    with _G2P_LOCK:
        for p in parts:
            if not p:
                continue
            if _G2P_PUNCT_RE.fullmatch(p):
                out.append(p)
            else:
                k = _pyopenjtalk.g2p(p, kana=True)
                out.append("".join(chr(ord(c) - 0x60) if 0x30A1 <= ord(c) <= 0x30F6 else c for c in k))
    res = "".join(out).strip()
    return res if res else text

from ..audio.audio_utils import AudioNormalizer
from ..config import DuplexKitConfig
from ..llm.clause_parser import SpeechStyleDirective


@dataclass
class SpeakerProfile:
    """
    ゼロショット音声クローン用の話者プロファイル.
    - プリセット話者 (`spk_bright_assistant`, `spk_polite_butler` 等)
    - 任意の外部参照音声WAVファイル (`ref_wav_path`)
    - 任意のインメモリ参照音声テンソル (`ref_waveform`)
    のすべてを統一的に扱い、文節チャンク間で一貫した話者シードを保持する.
    """

    speaker_id: str = "spk_bright_assistant"
    ref_wav_path: Optional[str] = None
    ref_wav_base64: Optional[str] = None
    seed: int = 3203
    _ref_digest: str = ""

    @staticmethod
    def _resolve_cross_os_file(raw_path: Union[str, Path], wsl_distro: str = "Ubuntu") -> Optional[Path]:
        """Windows (`D:\\...`) と WSL (`/mnt/d/...` / `/home/...`) を跨いで実在ファイルを解決する."""
        p = Path(raw_path)
        if p.is_file():
            return p
        s = str(raw_path)
        if len(s) >= 3 and s[1] == ":" and s[2] in ("\\", "/"):
            drv = s[0].lower()
            rest = s[3:].replace("\\", "/")
            cand = Path(f"/mnt/{drv}/{rest}")
            if cand.is_file():
                return cand
        if s.startswith("/"):
            cand = Path(f"\\\\wsl.localhost\\{wsl_distro}" + s.replace("/", "\\"))
            if cand.is_file():
                return cand
        return None

    @classmethod
    def from_reference(
        cls,
        speaker_id: str = "spk_bright_assistant",
        ref_wav_path: Optional[Union[str, Path]] = None,
        ref_waveform: Optional[torch.Tensor] = None,
        sample_rate: int = 24000,
        seed: Optional[int] = None,
    ) -> "SpeakerProfile":
        b64_str: Optional[str] = None
        wsl_path_str: Optional[str] = None
        ref_digest = ""

        if ref_waveform is not None and ref_waveform.numel() > 0:
            wav_bytes = AudioNormalizer.encode_wav_bytes(ref_waveform, sample_rate=sample_rate)
            b64_str = base64.b64encode(wav_bytes).decode("ascii")
            ref_digest = hashlib.sha256(wav_bytes).hexdigest()[:12]
            speaker_id = f"custom_wav_{ref_digest[:8]}"
            if seed is None:
                seed = int(ref_digest[:8], 16) % 100000
        elif ref_wav_path is not None:
            resolved = cls._resolve_cross_os_file(ref_wav_path)
            if resolved is not None:
                raw_bytes = resolved.read_bytes()
                b64_str = base64.b64encode(raw_bytes).decode("ascii")
                ref_digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
                speaker_id = resolved.stem or f"custom_file_{ref_digest[:8]}"
                if seed is None:
                    seed = int(ref_digest[:8], 16) % 100000
            else:
                wsl_path_str = str(ref_wav_path)

        if seed is None:
            preset_seeds = {
                "spk_bright_assistant": 3203,
                "spk_polite_butler": 1002,
                "spk_energetic_tutor": 1303,
                "spk_calm_operator": 1004,
            }
            if speaker_id in preset_seeds:
                seed = preset_seeds[speaker_id]
            else:
                seed = int(hashlib.md5(speaker_id.encode("utf-8")).hexdigest()[:8], 16) % 100000

        return cls(
            speaker_id=speaker_id,
            ref_wav_path=wsl_path_str,
            ref_wav_base64=b64_str,
            seed=int(seed),
            _ref_digest=ref_digest,
        )

    @property
    def cache_key(self) -> str:
        if self.ref_wav_base64:
            digest = self._ref_digest or hashlib.sha256(self.ref_wav_base64.encode("ascii")).hexdigest()[:12]
            return f"{self.speaker_id}:{digest}:{self.seed}"
        return f"{self.speaker_id}:{self.ref_wav_path or ''}:{self.seed}"


class BaseZeroShotTTSBackend:
    """テキスト・話者プロファイル・パラ言語スタイルから 24kHz 波形 (1, 1, L) を合成する基底クラス."""

    def __init__(self, sample_rate: int = 24000, max_cache_entries: int = 128):
        self.sample_rate = sample_rate
        self.normalizer = AudioNormalizer(target_sr=sample_rate, target_rms=0.075)
        self._max_cache_entries = max(16, int(max_cache_entries))
        self._cache_lock = threading.Lock()
        self._clip_cache: "OrderedDict[Tuple[str, str, str, float, int], torch.Tensor]" = OrderedDict()

    def _cache_get(self, key: Tuple[str, str, str, float, int]) -> Optional[torch.Tensor]:
        with self._cache_lock:
            wav = self._clip_cache.get(key)
            if wav is not None:
                self._clip_cache.move_to_end(key)
            return wav

    def _cache_put(self, key: Tuple[str, str, str, float, int], wav: torch.Tensor) -> None:
        with self._cache_lock:
            self._clip_cache[key] = wav
            self._clip_cache.move_to_end(key)
            while len(self._clip_cache) > self._max_cache_entries:
                self._clip_cache.popitem(last=False)

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        raise NotImplementedError

    def stream_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
        cancel_fn: Optional[Any] = None,
    ) -> Iterator[Tuple[torch.Tensor, bool]]:
        del cancel_fn
        wav = self.synthesize_clause(
            text=text,
            speaker=speaker,
            style=style,
            num_steps=num_steps,
            use_cache=use_cache,
            background=background,
            seed_offset=seed_offset,
        )
        yield wav, True

    def prewarm_phrases(
        self,
        speaker: SpeakerProfile,
        phrases: Sequence[Union[str, Tuple[str, float]]],
    ) -> None:
        for item in phrases:
            if isinstance(item, tuple):
                clean = str(item[0]).strip()
                d_scale = float(item[1])
                style = SpeechStyleDirective(duration_scale=d_scale)
            else:
                clean = str(item).strip()
                style = SpeechStyleDirective()
            if clean:
                _ = self.synthesize_clause(clean, speaker=speaker, style=style)


class HTTPZeroShotTTSBackend(BaseZeroShotTTSBackend):
    """
    Irodori-TTS (`/tts`) 等のゼロショット音声合成サーバーを呼び出すバックエンド.
    - 任意の参照音声 (`ref_wav_base64` / `ref_wav_path`) またはプリセット `speaker_id` に対応
    - 双方向パラ言語ブリッジからの `duration_scale` (話速) および `gain` (声量) を適用
    """

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:7860/tts",
        sample_rate: int = 24000,
        default_steps: int = 24,
        timeout_sec: float = 45.0,
    ):
        super().__init__(sample_rate=sample_rate)
        self.endpoint_url = endpoint_url
        self.default_steps = default_steps
        self.timeout_sec = timeout_sec
        self._parsed_url = urllib.parse.urlsplit(endpoint_url)
        self._http_lock = threading.Lock()
        self._http_conn: Optional[http.client.HTTPConnection] = None
        self._bg_http_lock = threading.Lock()
        self._bg_http_conn: Optional[http.client.HTTPConnection] = None

    def _post_tts_json(self, body_bytes: bytes, background: bool = False) -> bytes:
        parsed = self._parsed_url
        if parsed.scheme != "http" or not parsed.hostname:
            req = urllib.request.Request(
                self.endpoint_url,
                data=body_bytes,
                headers={"Content-Type": "application/json", "Accept": "audio/wav"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.read()

        path = parsed.path or "/tts"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        host = parsed.hostname
        port = parsed.port or 80

        lock = self._bg_http_lock if background else self._http_lock
        conn_attr = "_bg_http_conn" if background else "_http_conn"
        eff_timeout = min(self.timeout_sec, 6.0) if background else self.timeout_sec

        timing = current_timing()
        if timing:
            timing.mark("prepare")
        with lock:
            if timing:
                timing.mark("lock")
            last_exc: Optional[Exception] = None
            for _ in range(2):
                try:
                    conn: Optional[http.client.HTTPConnection] = getattr(self, conn_attr)
                    if conn is None:
                        conn = http.client.HTTPConnection(host, port, timeout=eff_timeout)
                        setattr(self, conn_attr, conn)
                    conn.request(
                        "POST",
                        path,
                        body=body_bytes,
                        headers={
                            "Content-Type": "application/json",
                            "Accept": "audio/wav",
                            "Connection": "keep-alive",
                        },
                    )
                    if conn.sock is not None:
                        try:
                            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        except OSError:
                            pass
                    if timing:
                        timing.mark("send")
                    resp = conn.getresponse()
                    if timing:
                        timing.mark("headers")
                        first = resp.read(1)
                        timing.mark("first_body")
                        wav_bytes = first + resp.read()
                        timing.mark("body", wav_bytes=len(wav_bytes))
                    else:
                        wav_bytes = resp.read()
                    if resp.status >= 400:
                        raise RuntimeError(f"TTS HTTP {resp.status}: {wav_bytes[:200]!r}")
                    return wav_bytes
                except (http.client.HTTPException, OSError, TimeoutError) as exc:
                    last_exc = exc
                    try:
                        conn = getattr(self, conn_attr)
                        if conn is not None:
                            conn.close()
                    except Exception:
                        pass
                    setattr(self, conn_attr, None)
            assert last_exc is not None
            raise last_exc

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        clean_text = text.strip()
        # Irodori-TTS は「！/!」で極端にテンション・ピッチが跳ね上がるため、TTS 入力時のみ「。」へ正規化する
        clean_text = re.sub(r"[！!]+", "。", clean_text)
        clean_text = re.sub(r"[、,]{2,}", "、", clean_text)
        clean_text = re.sub(r"。{2,}", "。", clean_text)
        clean_text = clean_text.strip()
        if not clean_text:
            return torch.zeros(1, 1, int(0.08 * self.sample_rate))

        st = style or SpeechStyleDirective()
        eff_steps = int(num_steps or self.default_steps)
        eff_seed = int(speaker.seed) + int(seed_offset)
        allow_cache = bool(use_cache and seed_offset == 0)
        cache_k = (speaker.cache_key, clean_text, st.style, round(st.duration_scale, 2), eff_steps)
        if allow_cache:
            cached_wav = self._cache_get(cache_k)
            if cached_wav is not None:
                if st.gain != 1.0:
                    return torch.clamp(cached_wav * float(st.gain), -0.98, 0.98)
                return cached_wav.clone()

        payload_dict = {
            "text": clean_text,
            "speaker_id": speaker.speaker_id,
            "sample_rate": self.sample_rate,
            "seed": eff_seed,
            "duration_scale": st.duration_scale,
            "num_steps": eff_steps,
            "style": st.style,
            "cfg_scale_text": st.cfg_scale_text,
            "cfg_scale_speaker": st.cfg_scale_speaker,
        }
        if speaker.ref_wav_path:
            payload_dict["ref_wav_path"] = speaker.ref_wav_path
        elif speaker.ref_wav_base64:
            payload_dict["ref_wav_base64"] = speaker.ref_wav_base64

        body_bytes = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        wav_bytes = self._post_tts_json(body_bytes, background=background)

        decoded_24k = self.normalizer.decode_wav_bytes(wav_bytes)
        cleaned_24k = self._clean_tts_tail_noise(decoded_24k, sample_rate=self.sample_rate)
        base_wav_24k = self.normalizer.normalize_waveform(cleaned_24k)
        if allow_cache:
            self._cache_put(cache_k, base_wav_24k)
        if st.gain != 1.0:
            return torch.clamp(base_wav_24k * float(st.gain), -0.98, 0.98)
        return base_wav_24k.clone()

    @staticmethod
    def _clean_tts_tail_noise(wav_3d: torch.Tensor, sample_rate: int = 24000) -> torch.Tensor:
        """
        MeanFlow / Diffusion TTS の末尾に発生しやすい微小ノイズや、
        発話終了後の無音ギャップの後にポツンと現れる孤立ノイズ（ブツッ／ザッ）を除去し、
        15ms の滑らかなコサインフェードアウトで閉じる.
        """
        wav = wav_3d.detach().cpu().float().view(-1)
        if wav.numel() < int(0.25 * sample_rate):
            return wav_3d

        frame = max(1, int(0.010 * sample_rate))  # 10ms
        n_frames = wav.numel() // frame
        if n_frames < 20:
            return wav_3d

        framed = wav[: n_frames * frame].view(n_frames, frame)
        rms = torch.sqrt(torch.mean(framed * framed, dim=1) + 1e-12)
        peak_rms = float(rms.max().item())
        if peak_rms < 0.015:
            return wav_3d

        # 発話本体の基準閾値 (低レベルな末尾ザラつきノイズを除去)
        speech_thr = max(0.006, peak_rms * 0.08)
        active = rms >= speech_thr
        if not bool(active.any().item()):
            return wav_3d

        # 末尾側の「無音ギャップ (>= 140ms) の後に孤立した短いノイズ (< 240ms) かつ弱め」を検出して除去
        last_idx = int(torch.nonzero(active, as_tuple=False)[-1].item())
        # 末尾から最大3回、孤立した末尾グリッチ／無音後の幻覚音声を剥がす
        for _ in range(3):
            # last_idx から前に戻って、この末尾塊の開始位置を探す
            seg_start = last_idx
            while seg_start > 0 and bool(active[seg_start - 1].item()):
                seg_start -= 1
            seg_len = last_idx - seg_start + 1
            if seg_start == 0:
                break
            # その直前の無音ギャップ長を測る
            gap_end = seg_start - 1
            gap_start = gap_end
            while gap_start > 0 and not bool(active[gap_start - 1].item()):
                gap_start -= 1
            gap_len = gap_end - gap_start + 1
            seg_peak = float(rms[seg_start : last_idx + 1].max().item())
            # (A) 140ms以上の無音後に 240ms未満かつ弱い音だけが出ている末尾グリッチ
            # (B) 450ms以上の完全無音（gap_start >= 60 = 前に0.6秒以上の本編発話あり）の後に現れる末尾幻覚音声
            is_small_glitch = gap_len >= 14 and seg_len <= 24 and seg_peak < peak_rms * 0.35 and gap_start > 0
            is_post_silence_hallucination = gap_len >= 45 and gap_start >= 60 and seg_len <= 140
            if is_small_glitch or is_post_silence_hallucination:
                last_idx = gap_start - 1
                while last_idx > 0 and not bool(active[last_idx].item()):
                    last_idx -= 1
            else:
                break

        # 自然な語尾余韻 40ms を残してカットし、先頭 8ms フェードイン + 末尾 160ms コサインフェードアウト
        end_sample = min(wav.numel(), (last_idx + 1) * frame + int(0.040 * sample_rate))
        if end_sample < int(0.18 * sample_rate):
            return wav_3d
        out = wav[:end_sample].clone()
        fade_in_len = min(int(0.008 * sample_rate), out.numel() // 8)
        if fade_in_len > 1:
            out[:fade_in_len] *= torch.sin(torch.linspace(0.0, math.pi * 0.5, steps=fade_in_len))
        fade_len = min(int(0.015 * sample_rate), out.numel() // 4)
        if fade_len > 1:
            out[-fade_len:] *= torch.cos(torch.linspace(0.0, math.pi * 0.5, steps=fade_len))
        return out.view(1, 1, -1)


class SpeechCppZeroShotTTSBackend(HTTPZeroShotTTSBackend):
    """
    Windows ネイティブ Vulkan `speech.cpp` (`speech serve irodori-tts-v5-pdd2 --codec-decoder w384-48k`)
    の OpenAI 互換 `/v1/audio/speech` エンドポイントを呼び出す超低遅延ゼロショット TTS バックエンド.
    """

    _STYLE_TO_INSTRUCTIONS = {
        "natural": None,
        "cheerful": "明るく親しみやすい自然な会話調",
        "excited": "嬉しそうで弾むような明るい会話調",
        "surprised": "驚いたように少し抑揚をつけて親しみやすい会話調",
        "gentle": "優しく穏やかで落ち着いた口調",
        "calm": "落ち着いて丁寧な口調",
        "apologetic": "申し訳なさそうに丁寧で控えめな口調",
        "empathetic": "共感的で温かく寄り添う口調",
    }

    _STYLE_TENSION_INSTRUCTIONS = {
        ("natural", "high"): "明るくテンポよく自然な会話調",
        ("natural", "low"): "穏やかで落ち着いた自然な会話調",
        ("cheerful", "high"): "元気で明るく弾むような親しみやすい会話調",
        ("cheerful", "low"): "穏やかに微笑むような優しい会話調",
        ("excited", "high"): "とても嬉しそうで生き生きと弾むような会話調",
        ("surprised", "high"): "ハッと驚いたように抑揚のある自然な会話調",
        ("gentle", "low"): "静かにそっと寄り添うように優しく穏やかな口調",
        ("empathetic", "low"): "落ち着いた低いトーンで温かく丁寧に寄り添う口調",
    }

    _PRESET_VOICE_CAPTIONS = {
        "spk_bright_assistant": "明るく親しみやすい若い女性の声、はっきりした標準語",
        "spk_polite_butler": "落ち着いて品のある丁寧な男性の声、穏やかな標準語",
        "spk_energetic_tutor": "元気でハキハキした若い女性の声、親しみやすい口調",
        "spk_calm_operator": "穏やかで安心感のある落ち着いた女性の声、丁寧な標準語",
    }

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:7860/v1/audio/speech",
        default_voice: str = "sample_voice",
        sample_rate: int = 24000,
        timeout_sec: float = 30.0,
        send_style_instructions_with_ref: bool = False,
        asr_model: str = "",
        use_pcm_streaming: bool = False,
    ):
        super().__init__(
            endpoint_url=endpoint_url,
            sample_rate=sample_rate,
            default_steps=2,
            timeout_sec=timeout_sec,
        )
        self.default_voice = default_voice
        self.send_style_instructions_with_ref = bool(send_style_instructions_with_ref)
        self.asr_model = str(asr_model or "").strip()
        self.use_pcm_streaming = bool(use_pcm_streaming)
        self._active_ref_digest: str = ""
        self._voice_switch_lock = threading.Lock()

    @staticmethod
    def _to_windows_path(raw_path: str) -> str:
        s = str(raw_path)
        if s.startswith("/mnt/") and len(s) >= 7 and s[6] == "/":
            drv = s[5].upper()
            rest = s[7:].replace("/", "\\")
            return f"{drv}:\\{rest}"
        return s

    def register_reference_wav(self, wav_path: str, voice_name: Optional[str] = None) -> str:
        """
        Encode a custom reference WAV via manage_win_speech_cpp.ps1 and restart speech.cpp
        (~1.6s) with the new voice registered. Skips restart if the same WAV digest is already active.
        """
        p = SpeakerProfile._resolve_cross_os_file(wav_path)
        if p is None or not p.is_file():
            raise FileNotFoundError(f"Reference WAV not found: {wav_path}")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        vname = voice_name or f"custom_{digest[:8]}"
        with self._voice_switch_lock:
            if self._active_ref_digest == digest and self.default_voice == vname:
                return vname
            win_wav = self._to_windows_path(str(p))
            mgr_script = Path(__file__).resolve().parents[2] / "scripts" / "manage_speech_cpp.ps1"
            win_script = self._to_windows_path(str(mgr_script))
            port = self._parsed_url.port or 7860
            ps_exe = "powershell" if Path("C:/Windows").exists() else "powershell.exe"
            cmd = [
                ps_exe,
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                win_script,
                "-Action",
                "restart",
                "-Port",
                str(port),
                "-RefWav",
                win_wav,
                "-VoiceName",
                vname,
            ]
            if self.asr_model:
                cmd += ["-AsrModel", self.asr_model]
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"speech.cpp voice reload failed (exit={proc.returncode})")
            self.default_voice = vname
            self._active_ref_digest = digest
            # Close stale keep-alive sockets after server restart
            with self._http_lock:
                if self._http_conn is not None:
                    try:
                        self._http_conn.close()
                    except Exception:
                        pass
                    self._http_conn = None
            with self._bg_http_lock:
                if self._bg_http_conn is not None:
                    try:
                        self._bg_http_conn.close()
                    except Exception:
                        pass
                    self._bg_http_conn = None
            return vname

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        timing = start_wav(len(text), background)
        del num_steps
        st = style or SpeechStyleDirective()
        st_name = st.style.strip().lower()
        u_tension = getattr(st, "user_tension", "mid") or "mid"
        keep_excl = bool(
            getattr(st, "preserve_exclamation", False)
            or st_name in ("excited", "surprised")
            or (st_name == "cheerful" and u_tension == "high")
        )

        clean_text = text.strip()
        if keep_excl:
            clean_text = re.sub(r"[！!]{2,}", "！", clean_text)
        else:
            clean_text = re.sub(r"[！!]+", "。", clean_text)
        clean_text = re.sub(r"[、,]{2,}", "、", clean_text)
        clean_text = re.sub(r"。{2,}", "。", clean_text)
        clean_text = clean_text.strip()
        if not clean_text:
            return torch.zeros(1, 1, int(0.08 * self.sample_rate))

        eff_seed = int(speaker.seed) + int(seed_offset)
        allow_cache = bool(use_cache and seed_offset == 0)
        has_ref = bool(speaker.ref_wav_base64 or speaker.ref_wav_path)
        voice_caption = (
            None
            if (has_ref or self.use_pcm_streaming)
            else self._PRESET_VOICE_CAPTIONS.get(speaker.speaker_id)
        )
        eff_voice = "none" if voice_caption else self.default_voice

        cache_style_key = f"{st_name}:{u_tension}:{'!' if keep_excl else '.'}"
        cache_k = (f"{speaker.cache_key}:{eff_voice}", clean_text, cache_style_key, round(st.duration_scale, 2), 2)
        if allow_cache:
            cached_wav = self._cache_get(cache_k)
            if cached_wav is not None:
                if timing:
                    timing.mark("lookup", cache="hit")
                out = torch.clamp(cached_wav * float(st.gain), -0.98, 0.98) if st.gain != 1.0 else cached_wav.clone()
                if timing:
                    timing.finish(out, self.sample_rate)
                return out

        if timing:
            timing.mark("lookup", cache="miss" if allow_cache else "off")
        is_qwentts_cpp = self.use_pcm_streaming and (eff_voice.lower() == "ai_jp")
        tts_input = _jp_text_to_hira(clean_text) if is_qwentts_cpp else clean_text
        payload_dict: dict[str, Any] = {
            "input": tts_input,
            "voice": eff_voice,
            "response_format": "wav",
            "seed": eff_seed,
        }
        if is_qwentts_cpp:
            payload_dict["max_new_tokens"] = max(24, min(300, len(tts_input) * 4 + 24))
            payload_dict["temperature"] = 0.2
            payload_dict["subtalker_temperature"] = 0.2
            payload_dict["lang"] = "japanese"
        elif self.use_pcm_streaming:
            payload_dict["language"] = "ja"
        else:
            if voice_caption:
                payload_dict["voice_caption"] = voice_caption
            speed = round(1.0 / max(0.5, float(st.duration_scale)), 3)
            if abs(speed - 1.0) >= 0.01:
                payload_dict["speed"] = max(0.5, min(2.0, speed))
            if (not has_ref) or self.send_style_instructions_with_ref:
                instr = self._STYLE_TENSION_INSTRUCTIONS.get((st_name, u_tension))
                if instr is None:
                    instr = self._STYLE_TO_INSTRUCTIONS.get(st_name)
                if instr:
                    payload_dict["instructions"] = instr

        body_bytes = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        wav_bytes = self._post_tts_json(body_bytes, background=background)

        decoded_24k = self.normalizer.decode_wav_bytes(wav_bytes)
        cleaned_24k = self._clean_tts_tail_noise(decoded_24k, sample_rate=self.sample_rate)
        if timing:
            timing.mark("tail")
        base_wav_24k = self.normalizer.normalize_waveform(cleaned_24k)
        if timing:
            timing.mark("normalize")
        if allow_cache:
            self._cache_put(cache_k, base_wav_24k)
        out = torch.clamp(base_wav_24k * float(st.gain), -0.98, 0.98) if st.gain != 1.0 else base_wav_24k.clone()
        if timing:
            timing.finish(out, self.sample_rate)
        return out

    def stream_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
        cancel_fn: Optional[Any] = None,
    ) -> Iterator[Tuple[torch.Tensor, bool]]:
        if not self.use_pcm_streaming:
            yield from super().stream_clause(
                text=text,
                speaker=speaker,
                style=style,
                num_steps=num_steps,
                use_cache=use_cache,
                background=background,
                seed_offset=seed_offset,
                cancel_fn=cancel_fn,
            )
            return

        del num_steps
        st = style or SpeechStyleDirective()
        st_name = st.style.strip().lower()
        u_tension = getattr(st, "user_tension", "mid") or "mid"
        keep_excl = bool(
            getattr(st, "preserve_exclamation", False)
            or st_name in ("excited", "surprised")
            or (st_name == "cheerful" and u_tension == "high")
        )

        clean_text = text.strip()
        if keep_excl:
            clean_text = re.sub(r"[！!]{2,}", "！", clean_text)
        else:
            clean_text = re.sub(r"[！!]+", "。", clean_text)
        clean_text = re.sub(r"[、,]{2,}", "、", clean_text)
        clean_text = re.sub(r"。{2,}", "。", clean_text)
        clean_text = clean_text.strip()
        if not clean_text:
            yield torch.zeros(1, 1, int(0.08 * self.sample_rate)), True
            return

        eff_seed = int(speaker.seed) + int(seed_offset)
        allow_cache = bool(use_cache and seed_offset == 0)
        eff_voice = self.default_voice
        cache_style_key = f"{st_name}:{u_tension}:{'!' if keep_excl else '.'}"
        cache_k = (f"{speaker.cache_key}:{eff_voice}", clean_text, cache_style_key, round(st.duration_scale, 2), 2)
        if allow_cache:
            cached_wav = self._cache_get(cache_k)
            if cached_wav is not None:
                out = torch.clamp(cached_wav * float(st.gain), -0.98, 0.98) if st.gain != 1.0 else cached_wav.clone()
                yield out, True
                return

        is_qwentts_cpp = eff_voice.lower() == "ai_jp"
        tts_input = _jp_text_to_hira(clean_text) if is_qwentts_cpp else clean_text
        payload_dict: dict[str, Any] = {
            "input": tts_input,
            "voice": eff_voice,
            "response_format": "pcm",
            "seed": eff_seed,
        }
        if is_qwentts_cpp:
            payload_dict["max_new_tokens"] = max(24, min(300, len(tts_input) * 4 + 24))
            payload_dict["temperature"] = 0.2
            payload_dict["subtalker_temperature"] = 0.2
            payload_dict["lang"] = "japanese"
        else:
            payload_dict["language"] = "ja"
        body_bytes = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")

        parsed = self._parsed_url
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/v1/audio/speech"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        eff_timeout = min(self.timeout_sec, 6.0) if background else self.timeout_sec

        # Qwen3-TTS s16le output RMS is ~0.068 vs target_rms 0.075 -> 1.10x fixed streaming gain
        stream_base_gain = 1.10
        eff_gain = stream_base_gain * float(st.gain)
        frame_bytes = 1920 * 2  # 80ms @ 24kHz mono S16LE

        conn = http.client.HTTPConnection(host, port, timeout=eff_timeout)
        collected: list[torch.Tensor] = []
        cancelled = False
        try:
            conn.connect()
            if conn.sock is not None:
                try:
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except Exception:
                    pass
            conn.request(
                "POST",
                path,
                body=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Accept": "audio/pcm",
                    "Connection": "close",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"TTS PCM stream failed ({resp.status}): {err_body[:200]}")

            pending = bytearray()
            while True:
                if cancel_fn is not None and cancel_fn():
                    cancelled = True
                    return
                raw = resp.read(frame_bytes)
                if not raw:
                    break
                pending.extend(raw)
                while len(pending) >= frame_bytes:
                    if cancel_fn is not None and cancel_fn():
                        cancelled = True
                        return
                    chunk_b = bytes(pending[:frame_bytes])
                    del pending[:frame_bytes]
                    pcm = torch.frombuffer(bytearray(chunk_b), dtype=torch.int16).to(torch.float32) / 32768.0
                    base_chunk = torch.clamp(pcm * stream_base_gain, -0.98, 0.98).view(1, 1, -1)
                    if allow_cache:
                        collected.append(base_chunk)
                    out_chunk = (
                        torch.clamp(pcm * eff_gain, -0.98, 0.98).view(1, 1, -1)
                        if st.gain != 1.0
                        else base_chunk
                    )
                    yield out_chunk, False

            # Flush any trailing whole samples
            rem_len = (len(pending) // 2) * 2
            if rem_len > 0:
                chunk_b = bytes(pending[:rem_len])
                pcm = torch.frombuffer(bytearray(chunk_b), dtype=torch.int16).to(torch.float32) / 32768.0
                base_chunk = torch.clamp(pcm * stream_base_gain, -0.98, 0.98).view(1, 1, -1)
                if allow_cache:
                    collected.append(base_chunk)
                out_chunk = (
                    torch.clamp(pcm * eff_gain, -0.98, 0.98).view(1, 1, -1)
                    if st.gain != 1.0
                    else base_chunk
                )
                yield out_chunk, True
            else:
                yield torch.zeros(1, 1, 0, dtype=torch.float32), True

            if allow_cache and not cancelled and collected:
                full_wav = torch.cat(collected, dim=-1)
                self._cache_put(cache_k, full_wav)
        finally:
            try:
                conn.close()
            except Exception:
                pass


class WSLIrodoriZeroShotTTSBackend(HTTPZeroShotTTSBackend):
    """
    WSL2 (Ubuntu: `/home/ayame/Irodori-TTS`) 上の `universal_moshi_tts_server.py` を
    自動ヘルスチェック＆起動して連携するゼロショットTTSバックエンド.
    """

    def __init__(self, config: DuplexKitConfig, auto_start_server: bool = True):
        endpoint = f"http://127.0.0.1:{config.irodori_port}/tts"
        super().__init__(
            endpoint_url=endpoint,
            sample_rate=config.sample_rate,
            default_steps=config.irodori_steps,
        )
        self.config = config
        self.base_url = f"http://127.0.0.1:{config.irodori_port}"
        if auto_start_server:
            self.ensure_server_ready()

    def is_ready(self) -> bool:
        try:
            req = urllib.request.Request(f"{self.base_url}/api/v1/ready", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                return resp.status == 200
        except Exception:
            return False

    def ensure_server_ready(self, max_wait_sec: float = 180.0) -> None:
        if self.is_ready():
            return
        start_cmd = (
            f"nohup env IRODORI_PORT={self.config.irodori_port} "
            f"IRODORI_CHECKPOINT='{self.config.irodori_checkpoint}' "
            f"IRODORI_NUM_STEPS={self.config.irodori_steps} "
            f"bash '{self.config.wsl_irodori_dir}/start_universal_moshi_tts.sh' "
            f">/tmp/universal_moshi_irodori.log 2>&1 &"
        )
        if Path("/proc/version").exists():
            subprocess.run(["bash", "-c", start_cmd], check=False)
        else:
            subprocess.run(
                ["wsl", "-d", self.config.wsl_distro, "-u", self.config.wsl_user, "bash", "-c", start_cmd],
                check=False,
            )

        t0 = time.time()
        while time.time() - t0 < max_wait_sec:
            if self.is_ready():
                return
            time.sleep(1.0)
        raise RuntimeError(
            f"WSLIrodoriZeroShotTTSBackend failed to start within {max_wait_sec}s on {self.base_url}"
        )


class ProceduralFormantTTSBackend(BaseZeroShotTTSBackend):
    """外部サーバー不要のオフライン単体テスト (`--mock`) 用フォルマントシンセサイザ."""

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        st = style or SpeechStyleDirective()
        clean = text.strip()
        num_chars = max(1, len(clean))
        dur_sec = max(0.32, num_chars * 0.11 * st.duration_scale)
        n_samples = int(round(dur_sec * self.sample_rate))
        t = torch.linspace(0.0, dur_sec, steps=n_samples)
        base_f0 = 220.0 if "butler" not in speaker.speaker_id else 130.0
        sig = (
            0.55 * torch.sin(2.0 * math.pi * base_f0 * t)
            + 0.25 * torch.sin(2.0 * math.pi * (base_f0 * 2.0) * t)
            + 0.12 * torch.sin(2.0 * math.pi * (base_f0 * 3.0) * t)
        )
        env = torch.ones_like(sig)
        fade = min(480, n_samples // 4)
        if fade > 0:
            env[:fade] = torch.linspace(0.0, 1.0, steps=fade)
            env[-fade:] = torch.linspace(1.0, 0.0, steps=fade)
        wav = (sig * env * 0.18 * st.gain).view(1, 1, -1)
        return wav


@dataclass
class QueuedAudioFrame:
    """80ms (1920 samples) の再生予約フレームと、そのフレームで発声されるテキスト断片."""

    pcm_1d: torch.Tensor  # (1920,)
    text_piece: str = ""
    is_backchannel: bool = False
    is_filler: bool = False
    clause_id: int = 0
    timing: Optional[ClauseTiming] = None


def trim_first_clause(wav: torch.Tensor, rate: int, timing: Optional[ClauseTiming] = None) -> torch.Tensor:
    """Trim only a quiet prefix of a complete mono CPU waveform. Keep weak initial consonants."""
    # Any peak above -70 dBFS stops the scan, even a single transient.
    peaks = np.abs(wav[:rate // 2].numpy())
    active = np.flatnonzero(peaks > 0.0003)
    onset = int(active[0]) if active.size else None
    cut = 0
    if onset is not None and np.isfinite(peaks).all():
        cut = min(rate * 320 // 1000, max(0, onset - rate * 48 // 1000))
    if timing:
        timing.data.update(
            onset_ms=round(onset * 1000 / rate, 2) if onset is not None else None,
            trimmed_ms=round(cut * 1000 / rate, 2),
            removed_peak=float(peaks[:cut].max()) if cut else 0.0,
        )
    return wav[cut:]


class StreamingVocalCordBuffer:
    """
    文節チャンク波形を受け取り、以下の全二重声帯機能を提供する 80ms フレームストリーマ:
    1. 文節チャンク境界での 10ms ハニングクロスフェード結合 (クリックノイズ防止)
    2. 各 80ms フレームと発声文字位置の厳密な対応付け (`spoken_text_so_far`)
    3. ユーザー割り込み (Barge-in) 時の 60ms コサインフェードアウト即時停止 ＋ 未再生テキスト破棄
    """

    def __init__(self, config: DuplexKitConfig):
        self.config = config
        self.samples_per_frame = config.samples_per_frame  # 1920
        self.crossfade_samples = int(round(config.crossfade_ms * 0.001 * config.sample_rate))  # 240
        self._lock = threading.RLock()
        self._silent_frame = torch.zeros(1, 1, self.samples_per_frame, dtype=torch.float32)
        self._cf_fade_out = (
            torch.linspace(1.0, 0.0, steps=self.crossfade_samples) if self.crossfade_samples > 0 else torch.empty(0)
        )
        self._cf_fade_in = (
            torch.linspace(0.0, 1.0, steps=self.crossfade_samples) if self.crossfade_samples > 0 else torch.empty(0)
        )
        barge_fade_len = min(round(config.sample_rate * 0.060), self.samples_per_frame)
        self._barge_fade_curve = 0.5 * (1 + torch.cos(torch.linspace(0, math.pi, barge_fade_len)))
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.frame_queue: Deque[QueuedAudioFrame] = deque()
            self._steer_fade: Optional[torch.Tensor] = None
            self._pause_at_boundary = False
            self.popped_timing: Optional[ClauseTiming] = None
            self.tail_overlap: Optional[torch.Tensor] = None
            self._stream_residual: torch.Tensor = torch.empty(0, dtype=torch.float32)
            self._pending_stream_text: str = ""
            self.spoken_assistant_text: str = ""
            self.last_interrupted_text: Optional[str] = None
            self._backchannel_ducked: bool = False
            self._provisional_duck_target: float = 1.0
            self._provisional_duck_current: float = 1.0
            self._next_clause_id: int = 1
            self._clause_playback: Dict[int, Dict[str, Any]] = {}
            self._hold_active: bool = False
            self._hold_just_entered: bool = False
            self._hold_just_resumed: bool = False

    def start_new_assistant_turn(self) -> None:
        """新しいAI発話ターン開始時に発声済みテキストカウンタ・クロスフェード残余・相槌残余をクリアする."""
        with self._lock:
            if self.frame_queue and all(f.is_backchannel for f in self.frame_queue):
                self.frame_queue.clear()
            self.tail_overlap = None
            self._stream_residual = torch.empty(0, dtype=torch.float32)
            self._pending_stream_text = ""
            self.spoken_assistant_text = ""
            self._pause_at_boundary = False
            self.last_interrupted_text = None
            self._clause_playback = {}
            self._provisional_duck_target = 1.0
            self._provisional_duck_current = 1.0
            self._hold_active = False
            self._hold_just_entered = False
            self._hold_just_resumed = False

    def pause_after_current_clause(self) -> None:
        """Keep queued clauses reversible while waiting for the final STEER decision."""
        with self._lock:
            self._pause_at_boundary = True

    def set_hold(self, active: bool) -> None:
        """非破壊一時停止 (HOLD): キューを破棄せず再生を一時停止/再開する."""
        with self._lock:
            new_state = bool(active)
            self._pause_at_boundary = False
            if new_state == self._hold_active:
                return
            self._hold_active = new_state
            if new_state:
                self._hold_just_entered = True
                self._hold_just_resumed = False
            else:
                self._hold_just_resumed = True
                self._hold_just_entered = False

    @property
    def is_held(self) -> bool:
        with self._lock:
            return self._hold_active

    def get_playback_status(self) -> Dict[str, Any]:
        """
        Return an exact snapshot of what has ACTUALLY been played through the speaker
        vs. what was generated/enqueued but has NOT been played yet.
        """
        with self._lock:
            played_clauses: List[str] = []
            playing_clauses: List[str] = []
            unplayed_clauses: List[str] = []
            for cid in sorted(self._clause_playback.keys()):
                rec = self._clause_playback[cid]
                txt = str(rec.get("text", "")).strip()
                if not txt:
                    continue
                played_f = int(rec.get("played_frames", 0))
                total_f = max(1, int(rec.get("total_frames", 1)))
                if played_f >= total_f:
                    played_clauses.append(txt)
                elif played_f > 0:
                    playing_clauses.append(txt)
                else:
                    unplayed_clauses.append(txt)
            queued_unplayed = "".join(
                f.text_piece for f in self.frame_queue if (not f.is_backchannel and f.text_piece)
            )
            return {
                "spoken_text": self.spoken_assistant_text,
                "unplayed_text": queued_unplayed,
                "played_clauses": played_clauses,
                "playing_clauses": playing_clauses,
                "unplayed_clauses": unplayed_clauses,
            }

    def get_current_and_remaining_text(self) -> Tuple[str, str]:
        """
        現在再生中の文節が終わるまでに確定するテキスト (committed_text) と、
        それ以降に予約されている未再生テキスト (remaining_text) を返す.
        """
        with self._lock:
            cur_cid = None
            for f in self.frame_queue:
                if not f.is_backchannel:
                    cur_cid = f.clause_id
                    break
            if cur_cid is None:
                return self.spoken_assistant_text, ""
            cur_tail = []
            rem_tail = []
            for f in self.frame_queue:
                if f.is_backchannel:
                    continue
                if f.clause_id == cur_cid:
                    cur_tail.append(f.text_piece)
                else:
                    rem_tail.append(f.text_piece)
            return self.spoken_assistant_text + "".join(cur_tail), "".join(rem_tail)

    def truncate_after_current_clause(self) -> Tuple[str, int]:
        """
        インフライト・ステアリング (STEER) または文節末譲り (YIELD_AT_CLAUSE) 用:
        現在再生中の文節の残りフレームだけをそのまま保持し、後続文節の予約フレームをすべて破棄する.
        Returns: (committed_text_after_current_clause, remaining_frames_in_current_clause)
        """
        with self._lock:
            cur_cid = None
            for f in self.frame_queue:
                if not f.is_backchannel:
                    cur_cid = f.clause_id
                    break
            if cur_cid is None:
                self.tail_overlap = None
                self._stream_residual = torch.empty(0, dtype=torch.float32)
                return self.spoken_assistant_text, 0

            kept: List[QueuedAudioFrame] = [
                f for f in self.frame_queue if (not f.is_backchannel and f.clause_id == cur_cid)
            ]
            # Do not start the next option just because it is at the queue head.
            if not self._clause_playback.get(cur_cid, {}).get("played_frames"):
                kept.clear()
            if kept:
                # A streamed clause may end without the usual TTS pause.
                tail = kept[-1].pcm_1d.clone()
                tail[-self._barge_fade_curve.numel():] *= self._barge_fade_curve
                kept[-1].pcm_1d = tail
            self.frame_queue = deque(kept)
            self.tail_overlap = None
            self._stream_residual = torch.empty(0, dtype=torch.float32)
            self._pending_stream_text = ""
            self._hold_active = False
            self._hold_just_entered = False
            self._hold_just_resumed = False
            committed = self.spoken_assistant_text + "".join(f.text_piece for f in kept)
            return committed, len(kept)

    def set_provisional_duck(self, active: bool, duck_gain: float = 0.35) -> None:
        """2段階Barge-inの仮ダッキング状態を切り替える (フレーム破壊せず滑らかに減衰/復帰)."""
        with self._lock:
            self._provisional_duck_target = min(max(0.15, float(duck_gain)), 0.90) if active else 1.0

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return len(self.frame_queue) > 0

    @property
    def is_speaking_turn(self) -> bool:
        """相槌以外の本編AI応答を発声中かどうかを返す (相槌再生中はユーザー発話継続をBarge-inと誤認しない)."""
        with self._lock:
            return any(not f.is_backchannel for f in self.frame_queue)

    @property
    def buffered_turn_seconds(self) -> float:
        """現在キューに積まれている本編AI応答（相槌除く）の未再生秒数を返す."""
        with self._lock:
            n_frames = sum(1 for f in self.frame_queue if not f.is_backchannel)
        return float(n_frames) * float(self.config.frame_duration_sec)

    @property
    def is_playing_backchannel_only(self) -> bool:
        """現在キューに相槌フレームのみが残っているかを返す."""
        with self._lock:
            return len(self.frame_queue) > 0 and all(f.is_backchannel for f in self.frame_queue)

    def _trim_backchannel_edges(self, wav: torch.Tensor) -> torch.Tensor:
        """相槌・短い共感クリップ前後の無音余白を詰め、最大尺上限内に安全に収める."""
        if wav.numel() == 0:
            return wav
        abs_w = wav.abs()
        peak = float(abs_w.max().item())
        thr = max(0.010, peak * 0.06)
        nz = torch.nonzero(abs_w >= thr, as_tuple=False).view(-1)
        if nz.numel() == 0:
            return wav
        pad = int(0.020 * self.config.sample_rate)
        s = max(0, int(nz[0].item()) - pad)
        e = min(wav.numel(), int(nz[-1].item()) + pad)
        trimmed = wav[s:e]
        max_sec = float(getattr(self.config, "backchannel_max_duration_sec", 1.25))
        max_samples = int(round(max(0.4, max_sec) * self.config.sample_rate))
        if trimmed.numel() > max_samples:
            trimmed = trimmed[:max_samples].clone()
            tail_fade = min(960, trimmed.numel() // 4)  # 40ms smooth tail fade
            if tail_fade > 1:
                trimmed[-tail_fade:] *= torch.cos(torch.linspace(0.0, math.pi * 0.5, steps=tail_fade))
        fade = min(96, trimmed.numel() // 4)
        if fade > 1:
            trimmed = trimmed.clone()
            trimmed[:fade] *= torch.linspace(0.0, 1.0, steps=fade)
            trimmed[-fade:] *= torch.linspace(1.0, 0.0, steps=fade)
        return trimmed

    def soft_duck_backchannel(
        self,
        duck_gain: float = 0.74,
    ) -> None:
        """
        ユーザーが発話を継続・再開した際、再生中の相槌・短い共感フレーズを途中で切らず、
        80msかけて穏やかに音量を下げたまま語尾まで自然に言い切るソフトダッキングを行う.
        """
        with self._lock:
            if self._backchannel_ducked:
                return
            if not (len(self.frame_queue) > 0 and all(f.is_backchannel for f in self.frame_queue)):
                return
            self._backchannel_ducked = True
            eff_gain = min(max(0.45, float(duck_gain)), 0.92)
            frames = list(self.frame_queue)
            self.frame_queue.clear()

            # 先頭フレーム全体 (80ms) で 1.0 -> eff_gain へ極めて滑らかに減衰させ、残りは途中破棄せず言い切る
            ramp_len = frames[0].pcm_1d.numel()
            head_pcm = frames[0].pcm_1d.clone()
            if ramp_len > 1:
                head_pcm *= torch.linspace(1.0, eff_gain, steps=ramp_len)
            else:
                head_pcm *= eff_gain
            frames[0] = QueuedAudioFrame(
                pcm_1d=head_pcm,
                text_piece=frames[0].text_piece,
                is_backchannel=True,
                is_filler=False,
            )
            for i in range(1, len(frames)):
                frames[i] = QueuedAudioFrame(
                    pcm_1d=frames[i].pcm_1d * eff_gain,
                    text_piece=frames[i].text_piece,
                    is_backchannel=True,
                    is_filler=False,
                )
            self.frame_queue.extend(frames)

    def enqueue_clause_waveform(
        self,
        waveform_24k: torch.Tensor,
        text: str,
        pause_after_sec: float = 0.12,
        is_backchannel: bool = False,
        is_filler: bool = False,
        seam_already_crossfaded: bool = False,
        is_stream_chunk: bool = False,
        timing: Optional[ClauseTiming] = None,
        first_clause: bool = False,
    ) -> None:
        if timing:
            timing.mark("ready_wait")
        wav = waveform_24k.detach().cpu().float().view(-1)
        if first_clause and not (is_stream_chunk or is_backchannel or is_filler):
            wav = trim_first_clause(wav, self.config.sample_rate, timing)
        if is_backchannel:
            if wav.numel() == 0:
                return
            wav = self._trim_backchannel_edges(wav)
            if wav.numel() == 0:
                return
            pause_after_sec = 0.0

        pause_samples = int(round(max(0.0, pause_after_sec) * self.config.sample_rate))

        with self._lock:
            if wav.numel() == 0 and (
                is_backchannel
                or (
                    self._stream_residual.numel() == 0
                    and (self.tail_overlap is None or self.tail_overlap.numel() == 0)
                    and pause_samples == 0
                )
            ):
                return

            if is_backchannel:
                self._backchannel_ducked = False

            blended_head = False
            # ポーズなし連続チャンクの直後のみ tail_overlap を滑らかにクロスフェード結合する
            # (ただし同一ストリーム内の後続チャンク等で既に継ぎ目が連続している場合はスキップ)
            if (
                not is_backchannel
                and not seam_already_crossfaded
                and self.tail_overlap is not None
                and self.tail_overlap.numel() > 0
            ):
                if wav.numel() >= self.tail_overlap.numel():
                    cf = self.tail_overlap.numel()
                    if cf == self.crossfade_samples:
                        fade_out, fade_in = self._cf_fade_out, self._cf_fade_in
                    else:
                        fade_out = torch.linspace(1.0, 0.0, steps=cf)
                        fade_in = torch.linspace(0.0, 1.0, steps=cf)
                    blended = self.tail_overlap * fade_out + wav[:cf] * fade_in
                    wav = torch.cat([blended, wav[cf:]], dim=0)
                    self.tail_overlap = None
                    blended_head = True
                elif wav.numel() == 0:
                    wav = self.tail_overlap.clone()
                    self.tail_overlap = None
                    blended_head = True

            if not is_backchannel:
                # 先にストリーム端数 (_stream_residual) を結合してから末尾フェード等を適用する
                had_residual = self._stream_residual.numel() > 0
                if had_residual:
                    wav = torch.cat([self._stream_residual, wav], dim=0)
                    self._stream_residual = torch.empty(0, dtype=torch.float32)

                if is_stream_chunk and pause_samples == 0:
                    # 同一文節ストリームの中間チャンク: tail_overlap 切り出しによる 10ms 欠損を防ぎ連続連結する
                    self.tail_overlap = None
                    # ストリーム先頭チャンクのみ 5ms フェードインで立ち上がりクリックを防止
                    if not blended_head and not seam_already_crossfaded and not had_residual:
                        edge_in = min(120, wav.numel() // 4)
                        if edge_in > 1:
                            wav = wav.clone()
                            wav[:edge_in] *= torch.linspace(0.0, 1.0, steps=edge_in)
                elif seam_already_crossfaded and pause_samples == 0:
                    # Lookahead OLA 済みストリーム中間チャンク: サンプル重複や位相差・途中フェード低下を防ぐためそのまま連結
                    self.tail_overlap = None
                elif pause_samples == 0 and wav.numel() > self.crossfade_samples * 2:
                    # 単発合成文節をポーズゼロで次文節と直結する場合のみ末尾をクロスフェード用に保持
                    self.tail_overlap = wav[-self.crossfade_samples :].clone()
                    wav = wav[: -self.crossfade_samples]
                else:
                    # 文節終端（ポーズを挟む場合）: 結合後の波形端に 5ms 微小フェードを適用してクリックを防止
                    self.tail_overlap = None
                    edge = min(120, wav.numel() // 4)
                    if edge > 1:
                        wav = wav.clone()
                        if not blended_head and not seam_already_crossfaded and not had_residual:
                            wav[:edge] *= torch.linspace(0.0, 1.0, steps=edge)
                        wav[-edge:] *= torch.linspace(1.0, 0.0, steps=edge)
                    elif wav.numel() == 0 and self.frame_queue and not self.frame_queue[-1].is_backchannel:
                        # ちょうど 1920 サンプル境界で終わったストリームの空終端チャンク:
                        # 直前フレームの末尾 5ms をフェードアウトしてポーズ無音へのステップジャンプを防ぐ
                        prev_f = self.frame_queue[-1]
                        prev_pcm = prev_f.pcm_1d.clone()
                        tail_edge = min(120, prev_pcm.numel() // 4)
                        if tail_edge > 1:
                            prev_pcm[-tail_edge:] *= torch.linspace(1.0, 0.0, steps=tail_edge)
                            self.frame_queue[-1] = QueuedAudioFrame(
                                pcm_1d=prev_pcm,
                                text_piece=prev_f.text_piece,
                                is_backchannel=prev_f.is_backchannel,
                                is_filler=prev_f.is_filler,
                                clause_id=prev_f.clause_id,
                                timing=prev_f.timing,
                            )

            if not is_backchannel and pause_samples == 0 and is_stream_chunk:
                # ストリーミング中間チャンクはゼロパディングせず 1920 サンプル境界で端数を次チャンクへ繰越す
                n_full = wav.numel() // self.samples_per_frame
                rem_samples = wav.numel() - (n_full * self.samples_per_frame)
                if rem_samples > 0:
                    self._stream_residual = wav[n_full * self.samples_per_frame :].clone()
                    wav = wav[: n_full * self.samples_per_frame]
                if wav.numel() == 0:
                    if text:
                        self._pending_stream_text += text
                    return
                num_frames = n_full
                frames_2d = wav.view(num_frames, self.samples_per_frame)
            elif not is_backchannel and pause_samples == 0:
                n_full = wav.numel() // self.samples_per_frame
                rem_samples = wav.numel() - (n_full * self.samples_per_frame)
                if rem_samples > 0:
                    self._stream_residual = wav[n_full * self.samples_per_frame :].clone()
                    wav = wav[: n_full * self.samples_per_frame]
                if wav.numel() == 0:
                    if text:
                        self._pending_stream_text += text
                    return
                num_frames = n_full
                frames_2d = wav.view(num_frames, self.samples_per_frame)
            else:
                # 文末ポーズおよび 80ms フレーム境界パディングの付加
                rem = (wav.numel() + pause_samples) % self.samples_per_frame
                pad = (self.samples_per_frame - rem) if rem != 0 else 0
                total_tail_zeros = pause_samples + pad
                if total_tail_zeros > 0:
                    wav = torch.cat([wav, torch.zeros(total_tail_zeros, dtype=torch.float32)], dim=0)
                else:
                    wav = wav.contiguous()

                num_frames = max(1, wav.numel() // self.samples_per_frame)
                frames_2d = wav.view(num_frames, self.samples_per_frame)

            # 文字を各発声フレームへモーラ重み付き＆有音区間基準で配分
            # (漢字=1.8モーラ相当・読点=1.8・括弧=0.1 とし、発声完了側フレームに紐付けることで
            #  Barge-in時に「まだ実際に声に出ていない単語」が既出扱いされるズレを防ぐ)
            if not is_backchannel and self._pending_stream_text:
                clean_t = (self._pending_stream_text + text).strip()
                self._pending_stream_text = ""
            else:
                clean_t = text.strip()
            speech_frames = max(1, num_frames - (pause_samples // self.samples_per_frame))
            char_per_frame = [""] * num_frames
            if clean_t:
                # Active speech frame indices (skip leading/trailing silence inside TTS clip)
                frame_rms = torch.sqrt(torch.mean(frames_2d[:speech_frames] * frames_2d[:speech_frames], dim=1) + 1e-12)
                active_idx = [idx for idx in range(speech_frames) if float(frame_rms[idx].item()) >= 0.008]
                if active_idx:
                    start_f = active_idx[0]
                    end_f = active_idx[-1]
                else:
                    start_f = 0
                    end_f = speech_frames - 1
                span_f = max(1, end_f - start_f + 1)

                weights: List[float] = []
                for ch in clean_t:
                    code = ord(ch)
                    if ch in "「」『』（）()【】":
                        w = 0.15
                    elif ch in "、，,":
                        w = 1.8
                    elif ch in "。！？!?…":
                        w = 2.0
                    elif ch in "ゃゅょぁぃぅぇぉャュョァィゥェォ":
                        w = 0.5
                    elif 0x4E00 <= code <= 0x9FFF:  # Kanji (~1.8 morae on average)
                        w = 1.8
                    else:
                        w = 1.0
                    weights.append(w)
                total_w = sum(weights) or 1.0
                cum_w = 0.0
                for ch, w in zip(clean_t, weights):
                    cum_w += w
                    # Map to the frame where this character finishes being spoken (conservative end-edge)
                    rel = min(span_f - 1, int(math.floor((cum_w / total_w) * span_f)))
                    f_idx = min(speech_frames - 1, start_f + rel)
                    char_per_frame[f_idx] += ch

            clause_id = 0
            if not is_backchannel:
                clause_id = self._next_clause_id
                self._next_clause_id += 1
                self._clause_playback[clause_id] = {
                    "text": clean_t,
                    "total_frames": int(num_frames),
                    "played_frames": 0,
                }
            for i in range(num_frames):
                self.frame_queue.append(
                    QueuedAudioFrame(
                        pcm_1d=frames_2d[i],
                        text_piece=char_per_frame[i],
                        is_backchannel=is_backchannel,
                        is_filler=is_filler,
                        clause_id=clause_id,
                        timing=timing,
                    )
                )
            if timing:
                timing.mark("enqueue", ahead=len(self.frame_queue) - num_frames)

    def pop_next_frame(self) -> Tuple[torch.Tensor, str, bool, bool]:
        """
        80msの次フレーム波形 `(1, 1, 1920)`、そのフレームで発声された文字断片、無音フラグ、相槌フラグを返す.
        """
        with self._lock:
            self.popped_timing = None
            if self._steer_fade is not None:
                fade, self._steer_fade = self._steer_fade, None
                return fade, "", False, False
            if not self.frame_queue:
                self._provisional_duck_target = 1.0
                self._provisional_duck_current = 1.0
                self._hold_active = False
                self._hold_just_entered = False
                self._hold_just_resumed = False
                return self._silent_frame, "", True, False

            if self._pause_at_boundary and not self.frame_queue[0].is_backchannel:
                head = self.frame_queue[0]
                if not self._clause_playback[head.clause_id]["played_frames"]:
                    self._pause_at_boundary = False
                    self._hold_active = True
                    self._hold_just_entered = False
                elif len(self.frame_queue) == 1 or self.frame_queue[1].clause_id != head.clause_id:
                    head.pcm_1d = head.pcm_1d.clone()
                    head.pcm_1d[-self._barge_fade_curve.numel():] *= self._barge_fade_curve

            if self._hold_active:
                if self._hold_just_entered:
                    self._hold_just_entered = False
                    head = self.frame_queue[0]
                    pcm = head.pcm_1d.clone() * self._provisional_duck_current
                    fade_len = min(self._barge_fade_curve.numel(), pcm.numel())
                    pcm[:fade_len] *= self._barge_fade_curve[:fade_len]
                    pcm[fade_len:] = 0.0
                    return pcm.view(1, 1, self.samples_per_frame), "", False, head.is_backchannel
                return self._silent_frame, "", True, False

            item = self.frame_queue.popleft()
            if item.timing and "ws_send_ms" not in item.timing.data:
                self.popped_timing = item.timing
                if "queue_ms" not in item.timing.data:
                    item.timing.mark("queue")
                else:
                    item.timing.data["skipped_frames"] = item.timing.data.get("skipped_frames", 0) + 1
            if not item.is_backchannel and item.clause_id in self._clause_playback:
                self._clause_playback[item.clause_id]["played_frames"] += 1
            if item.text_piece and not item.is_backchannel:
                self.spoken_assistant_text += item.text_piece
            out_piece = "" if item.is_backchannel else item.text_piece

            pcm = item.pcm_1d
            if self._hold_just_resumed:
                self._hold_just_resumed = False
                pcm = pcm.clone()
                fade_len = min(240, pcm.numel())
                pcm[:fade_len] *= torch.linspace(0.0, 1.0, steps=fade_len)
            if not item.is_backchannel and (
                abs(self._provisional_duck_current - 1.0) > 1e-3
                or abs(self._provisional_duck_target - 1.0) > 1e-3
            ):
                pcm = pcm.clone()
                if abs(self._provisional_duck_current - self._provisional_duck_target) > 1e-3:
                    ramp_len = min(480, pcm.numel())  # 20ms smooth ramp
                    pcm[:ramp_len] *= torch.linspace(
                        self._provisional_duck_current, self._provisional_duck_target, steps=ramp_len
                    )
                    pcm[ramp_len:] *= self._provisional_duck_target
                    self._provisional_duck_current = self._provisional_duck_target
                else:
                    pcm *= self._provisional_duck_current

        rms = float(torch.sqrt(torch.mean(pcm * pcm)).item())
        is_muted = rms < 1e-4
        return pcm.view(1, 1, self.samples_per_frame), out_piece, is_muted, item.is_backchannel

    def interrupt_steer(self) -> str:
        """Play the cut on the next audio tick without yielding the turn."""
        with self._lock:
            fade, spoken = self.interrupt_barge_in()
            if fade is not self._silent_frame:
                self._steer_fade = fade
            return spoken

    def interrupt_barge_in(self) -> Tuple[torch.Tensor, str]:
        """
        ユーザーの割り込み (Barge-in) 検知時に呼び出され、
        1. 現在再生途中のフレームがあれば先頭 60ms で滑らかにコサインフェードアウトした1フレームを返し、
        2. 未再生の予約フレームキューをすべて即時破棄し、
        3. 実際に口に出し終えた時点までのテキスト (`spoken_assistant_text`) を返す.
        """
        with self._lock:
            fade_frame = self._silent_frame
            self._steer_fade = None
            self._pause_at_boundary = False
            already_silent = self._hold_active and not self._hold_just_entered
            if self.frame_queue and not already_silent:
                head = self.frame_queue.popleft()
                pcm = head.pcm_1d.clone() * self._provisional_duck_current
                fade_len = min(self._barge_fade_curve.numel(), pcm.numel())
                pcm[:fade_len] *= self._barge_fade_curve[:fade_len]
                pcm[fade_len:] = 0.0
                fade_frame = pcm.view(1, 1, self.samples_per_frame)

            self.frame_queue.clear()
            self.tail_overlap = None
            self._stream_residual = torch.empty(0, dtype=torch.float32)
            self._pending_stream_text = ""
            self._provisional_duck_target = 1.0
            self._provisional_duck_current = 1.0
            self._hold_active = False
            self._hold_just_entered = False
            self._hold_just_resumed = False
            self.last_interrupted_text = self.spoken_assistant_text
            return fade_frame, self.spoken_assistant_text


class ChibiTTSZeroShotTTSBackend(BaseZeroShotTTSBackend):
    """
    In-process CPU TTS backend powered by chibi-tts (4.5M params, 24kHz) + chibi-yomi.
    Zero GPU contention with ROCm LLM; ~30-40ms full-clause synthesis after warmup.
    """

    def __init__(
        self,
        model_dir: Optional[str] = None,
        yomi_dir: Optional[str] = None,
        default_voice: str = "mio",
        sample_rate: int = 24000,
    ):
        super().__init__(sample_rate=sample_rate)
        import os
        import chibi_tts
        from chibi_tts.text import reader as chibi_reader

        local_root = Path(os.environ.get("LOCALAPPDATA", "")) / "DuplexKit" / "chibi-models"
        m_dir = Path(model_dir) if model_dir and Path(model_dir).exists() else (local_root / "chibi-tts")
        y_dir = Path(yomi_dir) if yomi_dir and Path(yomi_dir).exists() else (local_root / "chibi-yomi")
        words_tsv = y_dir / "words.tsv"

        self._chibi_tts = chibi_tts
        self.default_voice = (default_voice or "mio").strip() or "mio"
        self._synth_lock = threading.Lock()
        t0 = time.perf_counter()
        self._model = chibi_tts.load(str(m_dir))
        self._yomi = chibi_reader(str(y_dir), str(words_tsv))
        # Warm up PyTorch / chibi-yomi once at startup so Turn 1 stays ~30-40ms
        with self._synth_lock:
            _w, _ = chibi_tts.speak(self._model, self._yomi, "こんにちは。", self.default_voice)
        print(
            f"[ChibiTTS] ready & warmed up in {(time.perf_counter()-t0)*1000:.0f}ms "
            f"(voice={self.default_voice}, model={m_dir}, warm_dur={_w.numel()/24000:.2f}s)",
            flush=True,
        )

    def synthesize_clause(
        self,
        text: str,
        speaker: SpeakerProfile,
        style: Optional[SpeechStyleDirective] = None,
        num_steps: Optional[int] = None,
        use_cache: bool = True,
        background: bool = False,
        seed_offset: int = 0,
    ) -> torch.Tensor:
        del num_steps, background
        st = style or SpeechStyleDirective()
        clean_text = (text or "").strip()
        clean_text = re.sub(r"[、,]{2,}", "、", clean_text)
        clean_text = re.sub(r"。{2,}", "。", clean_text)
        if not clean_text:
            return torch.zeros(1, 1, int(0.08 * self.sample_rate))

        eff_voice = self.default_voice
        allow_cache = bool(use_cache and seed_offset == 0)
        cache_k = (f"chibi:{eff_voice}", clean_text, st.style.strip().lower(), round(st.duration_scale, 2), 1)
        if allow_cache:
            cached = self._cache_get(cache_k)
            if cached is not None:
                return torch.clamp(cached * float(st.gain), -0.98, 0.98) if st.gain != 1.0 else cached.clone()

        with self._synth_lock:
            wave, _ = self._chibi_tts.speak(self._model, self._yomi, clean_text, eff_voice)

        wav_t = wave.detach().to(torch.float32).cpu().view(1, 1, -1)
        if self.sample_rate != 24000:
            wav_t = torch.nn.functional.interpolate(
                wav_t,
                size=max(1, int(round(wav_t.shape[-1] * self.sample_rate / 24000.0))),
                mode="linear",
                align_corners=False,
            )
        norm_wav = self.normalizer.normalize_waveform(wav_t)
        if allow_cache:
            self._cache_put(cache_k, norm_wav)
        if st.gain != 1.0:
            return torch.clamp(norm_wav * float(st.gain), -0.98, 0.98)
        return norm_wav.clone()


def create_tts_backend(config: DuplexKitConfig) -> BaseZeroShotTTSBackend:
    """Create the TTS backend from DuplexKitConfig (chibi-tts / speech.cpp / qwentts.cpp or mock)."""
    if config.mock:
        return ProceduralFormantTTSBackend(sample_rate=config.sample_rate)
    model_raw = str(getattr(config.tts, "model", "") or "").strip()
    model_lc = model_raw.lower()
    if model_lc.startswith("chibi") or "chibi-tts" in model_lc:
        return ChibiTTSZeroShotTTSBackend(
            model_dir=model_raw if Path(model_raw).exists() else None,
            default_voice=config.speech_cpp_voice or "mio",
            sample_rate=config.sample_rate,
        )
    voice_lc = str(config.speech_cpp_voice or "").lower()
    use_pcm = ("qwen" in model_lc) or (voice_lc == "ai_jp")
    return SpeechCppZeroShotTTSBackend(
        endpoint_url=config.speech_cpp_endpoint_url,
        default_voice=config.speech_cpp_voice,
        sample_rate=config.sample_rate,
        send_style_instructions_with_ref=config.tts.send_style_instructions_with_ref,
        asr_model=config.asr.resolved_model(),
        use_pcm_streaming=use_pcm,
    )
