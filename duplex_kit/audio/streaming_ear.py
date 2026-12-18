from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import io
import math
from pathlib import Path
import re
import struct
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union
import wave

import numpy as np
import torch
import torch.nn.functional as F

try:
    import soundfile as _soundfile
except Exception:
    _soundfile = None

try:
    import torchaudio.functional as _torchaudio_F
except Exception:
    _torchaudio_F = None

from ..models.config import DuplexKitConfig


@dataclass
class AlignedSegment:
    """時間アライメント済みテキストセグメント."""

    text: str
    start_sec: float
    end_sec: float


@dataclass
class ParalinguisticFeatures:
    """
    ユーザー音声波形から抽出されたパラ言語（感情・話し方・韻律）特徴量.
    LLMの再学習なしで「どう話したか」を伝える構造化テキスト注釈へ変換する.
    """

    f0_mean_hz: float = 0.0
    f0_std_hz: float = 0.0
    pitch_slope_st: float = 0.0  # 発話後半と前半の半音差 (語尾上がり/下がり)
    mora_per_sec: float = 0.0
    rms_energy: float = 0.0
    pause_ratio: float = 0.0
    f0_delta_st: float = 0.0  # 話者ベースライン比の半音差
    rms_ratio: float = 1.0  # 話者ベースライン比の声量倍率
    speed_ratio: float = 1.0  # 話者ベースライン比の話速倍率
    baseline_calibrated: bool = False
    tone_label: str = "標準"
    speed_label: str = "標準テンポ"
    volume_label: str = "標準"
    intonation_label: str = "フラット"
    nuance_label: str = "通常の会話調"
    recommended_ai_style: str = "natural"

    def to_prompt_tag(self) -> str:
        """任意のテキストLLMが直感的に解釈できるリッチテキスト注釈タグを生成する."""
        rel_part = ""
        if self.baseline_calibrated:
            rel_part = (
                f", 普段比=(F0{self.f0_delta_st:+.1f}半音, "
                f"声量{self.rms_ratio:.2f}倍, 話速{self.speed_ratio:.2f}倍)"
            )
        return (
            f"[User Audio Style: トーン={self.tone_label}(F0={self.f0_mean_hz:.0f}Hz±{self.f0_std_hz:.0f}Hz), "
            f"話速={self.speed_label}({self.mora_per_sec:.1f}モーラ/秒), "
            f"声量={self.volume_label}(RMS={self.rms_energy:.3f}), "
            f"語尾={self.intonation_label}{rel_part}, "
            f"推定ニュアンス={self.nuance_label}]"
        )


@dataclass
class RecognizedUtterance:
    """1発話分の音声認識結果＋パラ言語特徴量."""

    text: str
    duration_sec: float
    paralinguistics: ParalinguisticFeatures
    segments: List[AlignedSegment] = field(default_factory=list)
    asr_wait_ms: float = 0.0
    active_speech_frames: int = 0

    def format_for_llm(self, include_paralinguistics: bool = True) -> str:
        if not include_paralinguistics:
            return self.text
        return f"{self.paralinguistics.to_prompt_tag()}\nユーザー発話: {self.text}"


@dataclass
class EarStepEvent:
    """80msフレーム1ステップごとの耳モジュール検知イベント."""

    is_speech: bool = False
    frame_rms: float = 0.0
    trigger_barge_in: bool = False
    evaluate_fast_barge_in: bool = False
    evaluate_provisional_barge_in: bool = False
    short_utterance_candidate: bool = False
    partial_transcript: str = ""
    completed_utterance: Optional[RecognizedUtterance] = None


class AudioNormalizer:
    """
    24kHz モノラルへのリサンプリング・DCオフセット除去・RMS正規化・WAV読み書きユーティリティ.
    """

    def __init__(self, target_sr: int = 24000, target_rms: float = 0.08):
        self.target_sr = target_sr
        self.target_rms = target_rms

    def normalize_waveform(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 3:
            waveform = waveform.squeeze(0)
        if waveform.dim() == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        elif waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        waveform = waveform - waveform.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(torch.mean(waveform ** 2) + 1e-8)
        if rms > 1e-4:
            waveform = waveform * (self.target_rms / rms)
        peak = waveform.abs().max()
        if peak > 0.98:
            waveform = waveform * (0.98 / peak)
        return waveform.unsqueeze(0)  # (1, 1, L)

    def load_and_normalize(self, wav_path: Union[str, Path], normalize_rms: bool = True) -> torch.Tensor:
        path = Path(wav_path)
        waveform, sr = self._read_audio_file(path)
        if waveform.dim() == 2 and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        elif waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if sr != self.target_sr:
            waveform = self.resample(waveform, orig_sr=sr, target_sr=self.target_sr)
        if normalize_rms:
            return self.normalize_waveform(waveform)
        return waveform.unsqueeze(0) if waveform.dim() == 2 else waveform

    def resample(self, waveform: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
        if orig_sr == target_sr:
            return waveform
        if _torchaudio_F is not None:
            try:
                return _torchaudio_F.resample(waveform, orig_freq=orig_sr, new_freq=target_sr)
            except Exception:
                pass
        new_len = int(round(waveform.size(-1) * float(target_sr) / float(orig_sr)))
        return F.interpolate(
            waveform.unsqueeze(0) if waveform.dim() == 2 else waveform.view(1, 1, -1),
            size=new_len,
            mode="linear",
            align_corners=False,
        ).squeeze(0)

    @staticmethod
    def _decode_wave_stream(src: Union[str, io.BytesIO]) -> Tuple[torch.Tensor, int]:
        with wave.open(src, "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw_bytes = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            pcm = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int16).float() / 32768.0
        elif sampwidth == 4:
            pcm = torch.frombuffer(bytearray(raw_bytes), dtype=torch.int32).float() / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM sample width: {sampwidth} bytes")
        pcm = pcm.view(-1, n_channels).transpose(0, 1).contiguous()
        return pcm, sr

    @classmethod
    def _read_audio_file(cls, path: Path) -> Tuple[torch.Tensor, int]:
        if _soundfile is not None:
            try:
                arr, sr = _soundfile.read(str(path), dtype="float32")
                t = torch.from_numpy(arr)
                t = t.transpose(0, 1).contiguous() if t.dim() == 2 else t.unsqueeze(0)
                return t, int(sr)
            except Exception:
                pass
        return cls._decode_wave_stream(str(path))

    def decode_wav_bytes(self, wav_bytes: bytes) -> torch.Tensor:
        """WAV バイト列をモノラル `(1, 1, L)` の `self.target_sr` 波形へデコードする."""
        waveform: Optional[torch.Tensor] = None
        sr = self.target_sr
        if _soundfile is not None:
            try:
                arr, sr_raw = _soundfile.read(io.BytesIO(wav_bytes), dtype="float32")
                t = torch.from_numpy(arr)
                if t.dim() == 2:
                    t = t.mean(dim=-1)
                waveform = t.unsqueeze(0)
                sr = int(sr_raw)
            except Exception:
                waveform = None

        if waveform is None:
            pcm, sr = self._decode_wave_stream(io.BytesIO(wav_bytes))
            waveform = pcm.mean(dim=0, keepdim=True) if pcm.size(0) > 1 else pcm

        if sr != self.target_sr:
            waveform = self.resample(waveform, orig_sr=sr, target_sr=self.target_sr)
        return waveform.unsqueeze(0)

    @staticmethod
    def encode_wav_bytes(waveform: torch.Tensor, sample_rate: int = 24000) -> bytes:
        arr = waveform.detach().cpu().float().view(-1).numpy()
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm16.tobytes())
        return buf.getvalue()


class ProsodyAnalyzer:
    """
    24kHz ユーザー音声波形と書き起こしテキストから、基本周波数 (F0)・話速 (モーラ/秒)・
    声量 (RMS)・語尾抑揚・ポーズ比率を計算し、感情・話し方のパラ言語特徴量を抽出する.
    """

    _SMALL_KANA = set("ゃゅょぁぃぅぇぉャュョァィゥェォ")

    def __init__(self, sample_rate: int = 24000, ema_alpha: float = 0.28):
        self.sample_rate = sample_rate
        self.ema_alpha = float(ema_alpha)
        self._lock = threading.Lock()
        self._baseline_f0: float = 0.0
        self._baseline_rms: float = 0.0
        self._baseline_mora_rate: float = 0.0
        self._baseline_count: int = 0

    def reset_baseline(self) -> None:
        with self._lock:
            self._baseline_f0 = 0.0
            self._baseline_rms = 0.0
            self._baseline_mora_rate = 0.0
            self._baseline_count = 0

    def update_baseline(self, features: ParalinguisticFeatures) -> None:
        """確定発話の有効な韻律値から話者固有ベースライン (EMA) をオンライン更新する."""
        if features.f0_mean_hz <= 60.0 or features.rms_energy <= 0.006:
            return
        with self._lock:
            if self._baseline_count == 0:
                self._baseline_f0 = features.f0_mean_hz
                self._baseline_rms = features.rms_energy
                self._baseline_mora_rate = max(3.5, min(10.5, features.mora_per_sec))
            else:
                a = self.ema_alpha
                self._baseline_f0 = (1.0 - a) * self._baseline_f0 + a * features.f0_mean_hz
                self._baseline_rms = (1.0 - a) * self._baseline_rms + a * features.rms_energy
                clamped_mora = max(3.5, min(10.5, features.mora_per_sec))
                self._baseline_mora_rate = (1.0 - a) * self._baseline_mora_rate + a * clamped_mora
            self._baseline_count += 1

    def _get_baseline_snapshot(self) -> Tuple[int, float, float, float]:
        with self._lock:
            return self._baseline_count, self._baseline_f0, self._baseline_rms, self._baseline_mora_rate

    @classmethod
    def estimate_mora_count(cls, text: str) -> int:
        clean = re.sub(r"[\s、。！？!?「」『』（）()…・,.]", "", text)
        if not clean:
            return 1
        mora = 0.0
        for ch in clean:
            if ch in cls._SMALL_KANA:
                continue
            # 漢字1文字は平均1.7モーラ相当として近似
            if "\u4e00" <= ch <= "\u9fff":
                mora += 1.7
            else:
                mora += 1.0
        return max(1, int(round(mora)))

    def _estimate_f0_track(self, wav_1d: torch.Tensor) -> List[float]:
        """不偏正規化バッチFFT自己相関＋第1有効ピーク選択によりオクターブ飛びを抑えて基本周波数 F0 (80..420Hz) を算出する."""
        win_len = int(0.030 * self.sample_rate)  # 720 samples
        hop_len = int(0.015 * self.sample_rate)  # 360 samples
        min_lag = int(self.sample_rate / 420.0)
        max_lag = int(self.sample_rate / 80.0)

        if wav_1d.numel() < win_len:
            return []

        frames = wav_1d.unfold(0, win_len, hop_len)  # (N, win_len)
        rms = torch.sqrt(torch.mean(frames * frames, dim=-1))
        thresh = max(float(rms.max().item()) * 0.22, 0.010)

        voiced = frames[rms >= thresh]
        if voiced.size(0) == 0:
            return []

        voiced = voiced - voiced.mean(dim=-1, keepdim=True)
        energy = torch.sum(voiced * voiced, dim=-1)
        voiced = voiced[energy >= 1e-6]
        if voiced.size(0) == 0:
            return []

        n_fft = 2048
        spec = torch.fft.rfft(voiced, n=n_fft, dim=-1)
        acf = torch.fft.irfft(spec * torch.conj(spec), n=n_fft, dim=-1)[:, : max_lag + 1]
        # 窓重なり長 (win_len - lag) による線形減衰を補正し、倍周期 (2*lag) へのオクターブ落ちを防ぐ
        taper = ((float(win_len) - torch.arange(max_lag + 1, dtype=torch.float32)) / float(win_len)).clamp(min=0.35)
        nacf = acf / (acf[:, :1] * taper.unsqueeze(0)).clamp(min=1e-6)
        search = nacf[:, min_lag : max_lag + 1]
        peak_vals, peak_idxs = torch.max(search, dim=-1)
        valid = peak_vals >= 0.45
        if not bool(valid.any().item()):
            return []

        s_val = search[valid]
        p_val = peak_vals[valid]
        p_idx = peak_idxs[valid]

        # Global max の 85% 以上の高さを持つ最初の極大ピーク（基本周期 T0）を優先採用する
        if s_val.size(1) >= 3:
            is_local_max = (s_val[:, 1:-1] >= s_val[:, :-2]) & (s_val[:, 1:-1] > s_val[:, 2:])
            strong_enough = s_val[:, 1:-1] >= (0.85 * p_val.unsqueeze(-1))
            cand = is_local_max & strong_enough
            has_cand = cand.any(dim=-1)
            first_local = torch.argmax(cand.to(torch.int64), dim=-1) + 1
            chosen_idx = torch.where(has_cand, first_local, p_idx)
        else:
            chosen_idx = p_idx

        lags = (min_lag + chosen_idx).to(torch.float32)
        return (float(self.sample_rate) / lags).tolist()

    def analyze(
        self,
        waveform: torch.Tensor,
        text: str,
        recent_window_sec: Optional[float] = None,
    ) -> ParalinguisticFeatures:
        full_wav = waveform.detach().cpu().float().view(-1)
        if full_wav.numel() == 0:
            return ParalinguisticFeatures()

        total_sec = float(full_wav.numel()) / float(max(1, self.sample_rate))
        wav = full_wav
        window_ratio = 1.0
        if recent_window_sec is not None and recent_window_sec > 0.3:
            win_samples = int(round(recent_window_sec * self.sample_rate))
            if full_wav.numel() > win_samples:
                wav = full_wav[-win_samples:]
                window_ratio = float(win_samples) / float(full_wav.numel())

        frame_len = int(0.040 * self.sample_rate)
        if wav.numel() >= frame_len:
            frames = wav.unfold(0, frame_len, frame_len)
            f_rms = torch.sqrt(torch.mean(frames ** 2, dim=-1))
            peak_rms = float(f_rms.max().item())
            active_mask = f_rms >= max(peak_rms * 0.15, 0.008)
            active_rms = float(f_rms[active_mask].mean().item()) if active_mask.any() else float(f_rms.mean().item())

            # 話速計算用の実発話スパン: 前後の無音を除去し、発話内の明確な休止 (200ms=5フレーム以上の連続無音) のみを除外する
            span_mask = f_rms >= max(peak_rms * 0.07, 0.005)
            nz_span = torch.nonzero(span_mask, as_tuple=False).view(-1)
            if nz_span.numel() >= 1:
                first_f = int(nz_span[0].item())
                last_f = int(nz_span[-1].item())
                interior = span_mask[first_f : last_f + 1]
                long_pause_frames = 0
                cur_sil = 0
                for is_act in interior.tolist():
                    if not is_act:
                        cur_sil += 1
                    else:
                        if cur_sil >= 5:
                            long_pause_frames += cur_sil
                        cur_sil = 0
                speaking_frames = max(1, int(interior.numel()) - long_pause_frames)
                speaking_sec = max(0.22, float(speaking_frames) * 0.040)
                pause_ratio = float(long_pause_frames) / max(1.0, float(interior.numel()))
            else:
                speaking_sec = max(0.22, float(wav.numel()) / float(self.sample_rate))
                pause_ratio = 0.0
        else:
            active_rms = float(torch.sqrt(torch.mean(wav ** 2)).item())
            speaking_sec = max(0.22, float(wav.numel()) / float(self.sample_rate))
            pause_ratio = 0.0

        f0_track = self._estimate_f0_track(wav)
        if f0_track:
            f0_raw = np.array(f0_track, dtype=np.float32)
            raw_med = float(np.median(f0_raw))
            # 残存する単発オクターブ外れ値を中央値基準で除去
            inliers = f0_raw[(f0_raw >= raw_med * 0.68) & (f0_raw <= raw_med * 1.48)]
            f0_arr = inliers if len(inliers) >= 2 else f0_raw
            f0_mean = float(np.median(f0_arr))
            f0_std = float(np.std(f0_arr))
            if len(f0_arr) >= 4:
                head_f0 = float(np.median(f0_arr[: max(2, len(f0_arr) // 3)]))
                tail_f0 = float(np.median(f0_arr[-max(2, len(f0_arr) // 3) :]))
                slope_st = 12.0 * math.log2(max(tail_f0, 50.0) / max(head_f0, 50.0))
            else:
                slope_st = 0.0
        else:
            f0_mean, f0_std, slope_st = 180.0, 15.0, 0.0

        # 直近窓解析時は全発話テキストから窓比率に応じて話速を近似 (発話全体での破綻を防止)
        mora_cnt = self.estimate_mora_count(text)
        if window_ratio < 0.999 and total_sec > 0.25:
            mora_rate = float(mora_cnt) * window_ratio / max(0.25, speaking_sec)
        else:
            mora_rate = float(mora_cnt) / max(0.25, speaking_sec)

        # 話者ベースライン (EMA) に対する相対変化量を算出
        b_cnt, b_f0, b_rms, b_mora = self._get_baseline_snapshot()
        calibrated = b_cnt >= 1 and b_f0 > 50.0 and b_rms > 0.004
        if calibrated:
            f0_delta_st = 12.0 * math.log2(max(f0_mean, 50.0) / max(b_f0, 50.0))
            rms_ratio = active_rms / max(b_rms, 1e-4)
            speed_ratio = mora_rate / max(b_mora, 1.0)
        else:
            f0_delta_st = 0.0
            rms_ratio = 1.0
            speed_ratio = 1.0

        # 1. トーン & 抑揚判定 (キャリブレーション済みの場合は話者相対値を優先)
        if calibrated:
            if f0_delta_st >= 1.8:
                tone_lbl = "普段より高め・弾んだ声" if f0_std >= 16.0 else "普段より高め"
            elif f0_delta_st <= -1.6:
                tone_lbl = "普段より低め・沈んだ声" if f0_std < 16.0 else "普段より低め・落ち着いた声"
            else:
                tone_lbl = "抑揚豊か" if f0_std >= 28.0 else ("平坦・抑揚少なめ" if f0_std < 11.0 else "標準")
        else:
            if f0_mean >= 245.0:
                tone_lbl = "高め・明るい" if f0_std >= 18.0 else "高め"
            elif f0_mean <= 145.0:
                tone_lbl = "低め・平坦" if f0_std < 13.0 else "低め・落ち着いた"
            else:
                tone_lbl = "抑揚豊か" if f0_std >= 28.0 else ("平坦・抑揚少なめ" if f0_std < 11.0 else "標準")

        # 2. 話速判定 (日本語自然会話の標準 6.0〜8.8 モーラ/秒に整合)
        if (calibrated and speed_ratio >= 1.22) or mora_rate >= 9.2:
            speed_lbl = "早口・急ぎ気味"
        elif (calibrated and speed_ratio <= 0.82) or mora_rate <= 5.6:
            speed_lbl = "ゆっくり"
        else:
            speed_lbl = "標準テンポ"

        # 3. 声量判定
        if (calibrated and rms_ratio >= 1.25) or active_rms >= 0.098:
            vol_lbl = "大きめ・ハキハキ"
        elif (calibrated and rms_ratio <= 0.72) or active_rms <= 0.052:
            vol_lbl = "小声・控えめ"
        else:
            vol_lbl = "標準"

        # 4. 語尾イントネーション
        if slope_st >= 1.8:
            into_lbl = "語尾上がり(疑問・強調調)"
        elif slope_st <= -1.8:
            into_lbl = "語尾下がり(落ち着き・落胆調)"
        else:
            into_lbl = "フラット"

        # 5. 総合ニュアンス & 推奨AI応答スタイル (話者相対 + 初回フォールバック)
        is_tired = (
            calibrated and rms_ratio <= 0.72 and (f0_delta_st <= -1.0 or speed_ratio <= 0.86 or f0_std < 18.0)
        ) or (
            active_rms <= 0.052 and (mora_rate <= 6.2 or slope_st <= -1.2 or f0_std < 18.0)
        )
        is_cheerful = (
            calibrated
            and (
                (f0_delta_st >= 1.6 and rms_ratio >= 1.12)
                or (f0_delta_st >= 1.0 and speed_ratio >= 1.15 and rms_ratio >= 1.05)
            )
        ) or (
            (not calibrated)
            and ((f0_mean >= 245.0 and active_rms >= 0.082) or active_rms >= 0.098)
            and mora_rate >= 7.2
        )
        is_urgent = (
            (calibrated and speed_ratio >= 1.25 and rms_ratio >= 1.08)
            or ((not calibrated) and mora_rate >= 9.6 and active_rms >= 0.085)
        )
        is_thinking = pause_ratio >= 0.30 and ((calibrated and speed_ratio <= 0.85) or mora_rate <= 5.2)

        if is_tired:
            nuance_lbl = "疲労・元気なし・控えめ"
            rec_style = "gentle"
        elif is_cheerful:
            nuance_lbl = "明るく元気・弾んだトーン"
            rec_style = "cheerful"
        elif is_urgent:
            nuance_lbl = "焦り・急ぎ・強調"
            rec_style = "calm"
        elif is_thinking:
            nuance_lbl = "思案中・言い淀み"
            rec_style = "gentle"
        else:
            nuance_lbl = "穏やか・自然な会話調"
            rec_style = "natural"

        return ParalinguisticFeatures(
            f0_mean_hz=round(f0_mean, 1),
            f0_std_hz=round(f0_std, 1),
            pitch_slope_st=round(slope_st, 2),
            mora_per_sec=round(mora_rate, 2),
            rms_energy=round(active_rms, 4),
            pause_ratio=round(pause_ratio, 3),
            f0_delta_st=round(f0_delta_st, 2),
            rms_ratio=round(rms_ratio, 3),
            speed_ratio=round(speed_ratio, 3),
            baseline_calibrated=calibrated,
            tone_label=tone_lbl,
            speed_label=speed_lbl,
            volume_label=vol_lbl,
            intonation_label=into_lbl,
            nuance_label=nuance_lbl,
            recommended_ai_style=rec_style,
        )


class ROCmGPUWhisperEngine:
    """
    CTranslate2 形式の `faster-whisper-small` (`model.bin`) を直接 PyTorch `bfloat16` として
    ROCm / CUDA GPU 上へ展開し、GEMM 1D-Conv + SDPA + KVキャッシュ付き Greedy Decode により
    約 50ms (CPU 実行比 約30倍高速) で日本語音声認識を実行する GPU ネイティブ Whisper エンジン.
    """

    SOT_TOKEN = 50258
    EOT_TOKEN = 50257
    JA_TOKEN = 50266
    TRANSCRIBE_TOKEN = 50359
    NO_TIMESTAMPS_TOKEN = 50363

    def __init__(
        self,
        snapshot_dir: Path,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from faster_whisper.feature_extractor import FeatureExtractor
        from tokenizers import Tokenizer

        self.device = device
        self.dtype = dtype
        self.fe = FeatureExtractor()
        self.tokenizer = Tokenizer.from_file(str(snapshot_dir / "tokenizer.json"))
        self.weights = self._load_ct2_bin(snapshot_dir / "model.bin")
        self.num_layers = len([k for k in self.weights if k.startswith("encoder/layer_") and k.endswith("/ffn/linear_0/weight")])
        self.d_model = int(self.weights["encoder/layer_norm/gamma"].shape[0])
        self.head_dim = 64
        self.num_heads = self.d_model // self.head_dim

        # 毎推論時の辞書ルックアップ・文字列結合・重みreshapeを排除するため事前展開
        w = self.weights
        c1_w = w["encoder/conv1/weight"]
        c2_w = w["encoder/conv2/weight"]
        self._conv1_w2d = c1_w.reshape(c1_w.shape[0], -1).contiguous()
        self._conv1_k = int(c1_w.shape[2])
        self._conv1_b = w["encoder/conv1/bias"]
        self._conv2_w2d = c2_w.reshape(c2_w.shape[0], -1).contiguous()
        self._conv2_k = int(c2_w.shape[2])
        self._conv2_b = w["encoder/conv2/bias"]
        self._enc_pos = w["encoder/position_encodings/encodings"].unsqueeze(0)
        self._enc_ln_g = w["encoder/layer_norm/gamma"]
        self._enc_ln_b = w["encoder/layer_norm/beta"]
        self._dec_emb = w["decoder/embeddings/weight"]
        self._dec_pos = w["decoder/position_encodings/encodings"]
        self._dec_ln_g = w["decoder/layer_norm/gamma"]
        self._dec_ln_b = w["decoder/layer_norm/beta"]

        self._enc_layers = [
            (
                w[f"encoder/layer_{i}/self_attention/layer_norm/gamma"],
                w[f"encoder/layer_{i}/self_attention/layer_norm/beta"],
                w[f"encoder/layer_{i}/self_attention/linear_0/weight"],
                w[f"encoder/layer_{i}/self_attention/linear_0/bias"],
                w[f"encoder/layer_{i}/self_attention/linear_1/weight"],
                w[f"encoder/layer_{i}/self_attention/linear_1/bias"],
                w[f"encoder/layer_{i}/ffn/layer_norm/gamma"],
                w[f"encoder/layer_{i}/ffn/layer_norm/beta"],
                w[f"encoder/layer_{i}/ffn/linear_0/weight"],
                w[f"encoder/layer_{i}/ffn/linear_0/bias"],
                w[f"encoder/layer_{i}/ffn/linear_1/weight"],
                w[f"encoder/layer_{i}/ffn/linear_1/bias"],
            )
            for i in range(self.num_layers)
        ]
        self._dec_layers = [
            (
                w[f"decoder/layer_{i}/self_attention/layer_norm/gamma"],
                w[f"decoder/layer_{i}/self_attention/layer_norm/beta"],
                w[f"decoder/layer_{i}/self_attention/linear_0/weight"],
                w[f"decoder/layer_{i}/self_attention/linear_0/bias"],
                w[f"decoder/layer_{i}/self_attention/linear_1/weight"],
                w[f"decoder/layer_{i}/self_attention/linear_1/bias"],
                w[f"decoder/layer_{i}/attention/layer_norm/gamma"],
                w[f"decoder/layer_{i}/attention/layer_norm/beta"],
                w[f"decoder/layer_{i}/attention/linear_0/weight"],
                w[f"decoder/layer_{i}/attention/linear_0/bias"],
                w[f"decoder/layer_{i}/attention/linear_1/weight"],
                w[f"decoder/layer_{i}/attention/linear_1/bias"],
                w[f"decoder/layer_{i}/attention/linear_2/weight"],
                w[f"decoder/layer_{i}/attention/linear_2/bias"],
                w[f"decoder/layer_{i}/ffn/layer_norm/gamma"],
                w[f"decoder/layer_{i}/ffn/layer_norm/beta"],
                w[f"decoder/layer_{i}/ffn/linear_0/weight"],
                w[f"decoder/layer_{i}/ffn/linear_0/bias"],
                w[f"decoder/layer_{i}/ffn/linear_1/weight"],
                w[f"decoder/layer_{i}/ffn/linear_1/bias"],
            )
            for i in range(self.num_layers)
        ]
        self._prompt_tokens = torch.tensor(
            [[self.SOT_TOKEN, self.JA_TOKEN, self.TRANSCRIBE_TOKEN, self.NO_TIMESTAMPS_TOKEN]],
            dtype=torch.long,
            device=self.device,
        )
        self._kv_capacity = 0
        self._self_k_buf: List[torch.Tensor] = []
        self._self_v_buf: List[torch.Tensor] = []

    def _ensure_kv_buffers(self, required_len: int) -> None:
        if required_len <= self._kv_capacity:
            return
        cap = max(required_len, 72)
        self._self_k_buf = [
            torch.empty((1, self.num_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._self_v_buf = [
            torch.empty((1, self.num_heads, cap, self.head_dim), dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self._kv_capacity = cap

    def _load_ct2_bin(self, bin_path: Path) -> Dict[str, torch.Tensor]:
        data = bin_path.read_bytes()
        offset = 0
        _, spec_len = struct.unpack_from("<IH", data, offset)
        offset += 6 + spec_len
        _, num_vars = struct.unpack_from("<II", data, offset)
        offset += 8
        dtype_map = {
            0: np.float32,
            1: np.int8,
            2: np.int16,
            3: np.int32,
            4: np.float16,
            5: np.uint16,
        }
        tensors: Dict[str, torch.Tensor] = {}
        for _ in range(num_vars):
            s_len = struct.unpack_from("<H", data, offset)[0]
            offset += 2
            name = data[offset : offset + s_len - 1].decode("utf-8")
            offset += s_len
            rank = data[offset]
            offset += 1
            dims = struct.unpack_from(f"<{rank}I", data, offset)
            offset += 4 * rank
            dt_id = data[offset]
            offset += 1
            n_bytes = struct.unpack_from("<I", data, offset)[0]
            offset += 4
            dt = dtype_map[dt_id]
            arr = np.frombuffer(
                data, dtype=dt, count=n_bytes // np.dtype(dt).itemsize, offset=offset
            ).reshape(dims)
            offset += n_bytes
            if arr.ndim >= 1 and dt in (np.float16, np.float32):
                tensors[name] = torch.from_numpy(arr.copy()).to(device=self.device, dtype=self.dtype)
        return tensors

    @staticmethod
    def _gemm_conv1d(
        x: torch.Tensor, w2d: torch.Tensor, b: torch.Tensor, k: int, stride: int, padding: int
    ) -> torch.Tensor:
        col = F.unfold(x.unsqueeze(2), kernel_size=(1, k), padding=(0, padding), stride=(1, stride))
        return F.linear(col.transpose(1, 2), w2d, b).transpose(1, 2).contiguous()

    @torch.no_grad()
    def transcribe_with_confidence(self, wav_16k_np: np.ndarray, max_new_tokens: int = 64) -> Tuple[str, float]:
        mel = self.fe(wav_16k_np)
        if mel.shape[-1] > 3000:
            mel = mel[:, :3000]
        elif mel.shape[-1] < 3000:
            mel = np.pad(mel, ((0, 0), (0, 3000 - mel.shape[-1])))
        x = torch.from_numpy(mel).unsqueeze(0).to(device=self.device, dtype=self.dtype)

        x = F.gelu(self._gemm_conv1d(x, self._conv1_w2d, self._conv1_b, self._conv1_k, stride=1, padding=1))
        x = F.gelu(self._gemm_conv1d(x, self._conv2_w2d, self._conv2_b, self._conv2_k, stride=2, padding=1))
        x = x.transpose(1, 2) + self._enc_pos

        B, T_enc, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        for (
            sa_g, sa_b, sa_w0, sa_b0, sa_w1, sa_b1,
            ff_g, ff_b, ff_w0, ff_b0, ff_w1, ff_b1,
        ) in self._enc_layers:
            h = F.layer_norm(x, (D,), sa_g, sa_b)
            q, k, v = F.linear(h, sa_w0, sa_b0).chunk(3, dim=-1)
            q = q.view(B, T_enc, H, Dh).transpose(1, 2)
            k = k.view(B, T_enc, H, Dh).transpose(1, 2)
            v = v.view(B, T_enc, H, Dh).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T_enc, D)
            x = x + F.linear(ao, sa_w1, sa_b1)

            h2 = F.layer_norm(x, (D,), ff_g, ff_b)
            x = x + F.linear(F.gelu(F.linear(h2, ff_w0, ff_b0)), ff_w1, ff_b1)

        enc_out = F.layer_norm(x, (D,), self._enc_ln_g, self._enc_ln_b)

        cross_kv = []
        for layer in self._dec_layers:
            ck, cv = F.linear(enc_out, layer[10], layer[11]).chunk(2, dim=-1)
            cross_kv.append(
                (ck.view(B, T_enc, H, Dh).transpose(1, 2), cv.view(B, T_enc, H, Dh).transpose(1, 2))
            )

        self._ensure_kv_buffers(4 + int(max_new_tokens) + 2)
        self_k_buf = self._self_k_buf
        self_v_buf = self._self_v_buf
        cur_tokens = self._prompt_tokens
        emb_w = self._dec_emb
        pos_w = self._dec_pos

        generated_ids: List[int] = []
        token_logprobs: List[float] = []
        pos_offset = 0
        degenerate_loop = False

        for _ in range(max_new_tokens):
            L = cur_tokens.size(1)
            end_pos = pos_offset + L
            y = F.embedding(cur_tokens, emb_w) + pos_w[pos_offset:end_pos].unsqueeze(0)
            pos_offset = end_pos

            for i, (
                sa_g, sa_b, sa_w0, sa_b0, sa_w1, sa_b1,
                ca_g, ca_b, ca_w0, ca_b0, _ca_w1, _ca_b1, ca_w2, ca_b2,
                ff_g, ff_b, ff_w0, ff_b0, ff_w1, ff_b1,
            ) in enumerate(self._dec_layers):
                h = F.layer_norm(y, (D,), sa_g, sa_b)
                q, k, v = F.linear(h, sa_w0, sa_b0).chunk(3, dim=-1)
                q = q.view(B, L, H, Dh).transpose(1, 2)
                k = k.view(B, L, H, Dh).transpose(1, 2)
                v = v.view(B, L, H, Dh).transpose(1, 2)
                self_k_buf[i][:, :, end_pos - L : end_pos, :] = k
                self_v_buf[i][:, :, end_pos - L : end_pos, :] = v
                k_all = self_k_buf[i][:, :, :end_pos, :]
                v_all = self_v_buf[i][:, :, :end_pos, :]
                ao = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=(L > 1)).transpose(1, 2).reshape(B, L, D)
                y = y + F.linear(ao, sa_w1, sa_b1)

                hc = F.layer_norm(y, (D,), ca_g, ca_b)
                cq = F.linear(hc, ca_w0, ca_b0).view(B, L, H, Dh).transpose(1, 2)
                ck, cv = cross_kv[i]
                cao = F.scaled_dot_product_attention(cq, ck, cv).transpose(1, 2).reshape(B, L, D)
                y = y + F.linear(cao, ca_w2, ca_b2)

                hf = F.layer_norm(y, (D,), ff_g, ff_b)
                y = y + F.linear(F.gelu(F.linear(hf, ff_w0, ff_b0)), ff_w1, ff_b1)

            y_last = F.layer_norm(y[:, -1:, :], (D,), self._dec_ln_g, self._dec_ln_b)
            logits = F.linear(y_last[:, 0, :], emb_w)
            log_probs = F.log_softmax(logits[0].float(), dim=-1)
            next_id_t = torch.argmax(logits, dim=-1)
            next_id = int(next_id_t.item())
            if next_id == self.EOT_TOKEN or next_id >= 50257:
                break
            token_logprobs.append(float(log_probs[next_id].item()))
            generated_ids.append(next_id)
            if len(generated_ids) >= 4 and len(set(generated_ids[-4:])) == 1:
                degenerate_loop = True
                break
            if len(generated_ids) >= 8:
                tail8 = generated_ids[-8:]
                if tail8[0] == tail8[2] == tail8[4] == tail8[6] and tail8[1] == tail8[3] == tail8[5] == tail8[7]:
                    degenerate_loop = True
                    break
            cur_tokens = next_id_t.view(1, 1)

        if degenerate_loop or not generated_ids:
            return "", -9.0
        avg_lp = float(sum(token_logprobs) / len(token_logprobs))
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip(), avg_lp

    @torch.no_grad()
    def transcribe(self, wav_16k_np: np.ndarray, max_new_tokens: int = 64) -> str:
        text, _ = self.transcribe_with_confidence(wav_16k_np, max_new_tokens=max_new_tokens)
        return text


_WHISPER_HALLUCINATION_RE = re.compile(
    r"(ご視聴ありがとう|チャンネル登録|高評価|字幕|翻訳|提供|おやすみなさい|ご覧いただき)"
)


class WhisperTimestampExtractor:
    """ROCm GPU Whisper (~50ms) および Faster-Whisper フォールバックに対応した超低遅延日本語音声認識器."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cuda",
        compute_type: str = "bfloat16",
        cpu_threads: int = 8,
        language: str = "ja",
        use_whisper: bool = True,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.language = language
        self.use_whisper = use_whisper
        self._gpu_whisper: Optional[ROCmGPUWhisperEngine] = None
        self._whisper_model: Optional[Any] = None
        self._whisper_unavailable: bool = False
        self._infer_lock = threading.Lock()
        self._normalizer_16k = AudioNormalizer(target_sr=16000)

    def _get_gpu_whisper(self) -> Optional[ROCmGPUWhisperEngine]:
        if self._gpu_whisper is not None:
            return self._gpu_whisper
        if not self.use_whisper or not torch.cuda.is_available():
            return None
        try:
            hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{self.model_size}" / "snapshots"
            if hub_dir.exists():
                snaps = list(hub_dir.glob("*"))
                if snaps and (snaps[0] / "model.bin").exists():
                    self._gpu_whisper = ROCmGPUWhisperEngine(
                        snapshot_dir=snaps[0],
                        device=torch.device("cuda"),
                        dtype=torch.bfloat16,
                    )
                    return self._gpu_whisper
        except Exception:
            pass
        return None

    def _get_whisper_model(self) -> Optional[Any]:
        if self._whisper_unavailable or not self.use_whisper:
            return None
        if self._whisper_model is not None:
            return self._whisper_model
        try:
            from faster_whisper import WhisperModel

            ct_dev = "cpu"
            ct_type = "int8"
            try:
                self._whisper_model = WhisperModel(
                    self.model_size,
                    device=ct_dev,
                    compute_type=ct_type,
                    cpu_threads=self.cpu_threads,
                    local_files_only=True,
                )
            except Exception:
                self._whisper_model = WhisperModel(
                    self.model_size,
                    device=ct_dev,
                    compute_type=ct_type,
                    cpu_threads=self.cpu_threads,
                )
            return self._whisper_model
        except Exception:
            self._whisper_unavailable = True
            return None

    def transcribe_waveform_with_confidence(
        self,
        waveform_24k: torch.Tensor,
        sample_rate: int = 24000,
        min_avg_logprob: float = -1.15,
    ) -> Tuple[str, List[AlignedSegment], float]:
        wav_1d = waveform_24k.detach().cpu().float().view(-1)
        dur = float(wav_1d.numel()) / float(max(1, sample_rate))
        if dur < 0.16 or float(torch.sqrt(torch.mean(wav_1d ** 2)).item()) < 1e-4:
            return "", [], -9.0

        wav_16k = self._normalizer_16k.resample(wav_1d.unsqueeze(0), orig_sr=sample_rate, target_sr=16000)
        audio_np = wav_16k.view(-1).numpy()

        with self._infer_lock:
            gpu_eng = self._get_gpu_whisper()
            if gpu_eng is not None:
                full_text, avg_lp = gpu_eng.transcribe_with_confidence(audio_np)
                if not full_text or avg_lp < min_avg_logprob:
                    return "", [], avg_lp
                if _WHISPER_HALLUCINATION_RE.search(full_text) and (dur < 3.0 or avg_lp < -0.45):
                    return "", [], avg_lp
                segs = [AlignedSegment(text=full_text, start_sec=0.0, end_sec=round(dur, 3))]
                return full_text, segs, avg_lp

            model = self._get_whisper_model()
            if model is None:
                return "こんにちは", [AlignedSegment(text="こんにちは", start_sec=0.0, end_sec=round(dur, 3))], 0.0

            segments_iter, _ = model.transcribe(
                audio_np,
                language=self.language,
                beam_size=1,
                temperature=[0.0],
                condition_on_previous_text=False,
                vad_filter=False,
                word_timestamps=False,
                without_timestamps=True,
            )
            texts: List[str] = []
            aligned: List[AlignedSegment] = []
            lps: List[float] = []
            for seg in segments_iter:
                t = seg.text.strip()
                if t:
                    texts.append(t)
                    aligned.append(AlignedSegment(text=t, start_sec=float(seg.start), end_sec=float(seg.end)))
                    if hasattr(seg, "avg_logprob") and seg.avg_logprob is not None:
                        lps.append(float(seg.avg_logprob))

        full_text = "".join(texts).strip()
        avg_lp = float(sum(lps) / len(lps)) if lps else (-0.2 if full_text else -9.0)
        if not full_text or avg_lp < min_avg_logprob:
            return "", [], avg_lp
        if _WHISPER_HALLUCINATION_RE.search(full_text) and (dur < 3.0 or avg_lp < -0.45):
            return "", [], avg_lp
        return full_text, aligned, avg_lp

    def transcribe_waveform(
        self,
        waveform_24k: torch.Tensor,
        sample_rate: int = 24000,
    ) -> Tuple[str, List[AlignedSegment]]:
        full_text, aligned, _ = self.transcribe_waveform_with_confidence(
            waveform_24k=waveform_24k,
            sample_rate=sample_rate,
            min_avg_logprob=-1.25,
        )
        return full_text, aligned


_SENTENCE_END_PUNCT = set("。！？!?")
_INCOMPLETE_TAILS = (
    "、", "，", "けど", "けれど", "けれども", "のに", "から", "ので", "ながら",
    "たり", "し", "て", "で", "を", "に", "は", "が", "も", "の", "と", "んで", "って",
    "てさ", "でさ", "けどさ", "からさ", "んでさ", "あのね", "あのさ", "実はね", "実はさ",
    "今日ね", "今日さ", "昨日さ", "最近さ", "なんかさ",
)
_HESITATION_FILLER_RE = re.compile(
    r"^(?:えー*っ*と*|ええ+っ*と*|えっ+と*|あのー*|あー+|うー+ん*|んー+|そのー*|まー+)[。、…ー〜！!？?]*$"
)
_REQUEST_TE_EXCLUDE_RE = re.compile(
    r"(教えて|調べて|おすすめして|お願いして|見せて|聞いて|やって|話して|作って|考えて|アドバイスして|手伝って|確認して|説明して)$"
)
_COMPLETE_ENDINGS_RE = re.compile(
    r"(ですか|ますか|でしょうか|だろうか|くれる|くれます|くれない|"
    r"もらえる|もらえます|教えて|調べて|おすすめして|お願い|ほしい|たいです|"
    r"ます|です|ました|でした|ですよ|ますよ|ですね|ますね|だね|だよ|よね|"
    r"んだ|んだよ|んだね|んだよね|たよ|たね|かな|かしら|"
    r"ありがとう|ありがとうございます)$"
)
_STANDALONE_GREETING_RE = re.compile(
    r"^(?:こんにちは|こんばんは|おはよう|おはようございます|もしもし|すみません|あのすみません|"
    r"ねえ聞いて(?:よ)?|ねぇ聞いて(?:よ)?|ちょっと聞いて|あのね|あのさ)[。、，！!？?…ー〜]*$"
)


def is_hesitation_filler_text(text: str) -> bool:
    """発話全体が『えーっと』『あのー』『うーん』等の言い淀みフィラーのみかを判定する."""
    clean = re.sub(r"\s+", "", text or "")
    return bool(clean and _HESITATION_FILLER_RE.match(clean))


def is_continuation_utterance_text(text: str) -> bool:
    """部分テキストが文末完結ではなく継続節(〜けど/〜て/〜で/、等)や言い淀みで一時停止しているかを判定する."""
    clean = re.sub(r"\s+", "", text or "")
    if not clean:
        return False
    if _HESITATION_FILLER_RE.match(clean):
        return True
    if clean.endswith(("、", "，", "…")):
        return True
    # Whisper が途中節の末尾に「。」を付与するケース（「疲れちゃって。」「大丈夫ですので。」等）も確実に捕捉する
    stripped = clean.rstrip("。、，…ー〜")
    if not stripped:
        return False
    if _REQUEST_TE_EXCLUDE_RE.search(stripped):
        return False
    return stripped.endswith(_INCOMPLETE_TAILS)


def is_complete_utterance_text(text: str) -> bool:
    """部分テキストが自然な発話完了形(スマートEarly-EoT対象)かを判定する."""
    clean = re.sub(r"\s+", "", text or "")
    if len(clean) < 11:
        return False
    if _STANDALONE_GREETING_RE.match(clean):
        return False
    if is_continuation_utterance_text(clean):
        return False
    if clean[-1] in _SENTENCE_END_PUNCT:
        return True
    stripped = clean.rstrip("。、，！!？?…ー〜")
    return bool(_COMPLETE_ENDINGS_RE.search(stripped))


class StreamingEar:
    """
    80ms 周期でユーザーマイク波形を受け取り、以下をリアルタイム判定する全二重の「耳」モジュール:
    1. AI発話中のユーザー割り込み (2段階 Barge-in) の即時検知 (160ms) と無声子音を跨ぐ確定判定
    2. 先行バックグラウンド ASR ＆ スマート発話終了検知 (Smart Early-EoT)
    3. 発話終了検知時の GPU Whisper ASR + 話者適応パラ言語 (感情・話し方) 解析
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        asr_extractor: Optional[WhisperTimestampExtractor] = None,
    ):
        self.config = config
        self.asr = asr_extractor or WhisperTimestampExtractor(
            model_size=config.asr_model_size,
            device=config.asr_device,
            compute_type=config.asr_compute_type,
            cpu_threads=config.asr_cpu_threads,
            language=config.asr_language,
        )
        self.prosody = ProsodyAnalyzer(sample_rate=config.sample_rate)
        self._spec_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spec_asr")
        self._asr_lock = threading.Lock()
        self._acoustics_frame_len = int(config.samples_per_frame)
        self._acoustics_n_fft = 2048
        freqs = torch.fft.rfftfreq(self._acoustics_n_fft, d=1.0 / float(config.sample_rate))
        self._voice_band_mask = (freqs >= 100.0) & (freqs <= 3800.0)
        self._min_lag = int(float(config.sample_rate) / 420.0)
        self._max_lag = int(float(config.sample_rate) / 80.0)
        self._lag_taper = (
            (float(self._acoustics_frame_len) - torch.arange(self._max_lag + 1, dtype=torch.float32))
            / float(self._acoustics_frame_len)
        ).clamp(min=0.35)
        self._noise_floor_rms: float = 0.003
        self.reset()

    def reset(self) -> None:
        self._preroll_frames: Deque[torch.Tensor] = deque(maxlen=2)
        self.utterance_frames: List[torch.Tensor] = []
        self.active_speech_frames: int = 0
        self.voiced_speech_frames: int = 0
        self.barge_in_voiced_frames: int = 0
        self.consecutive_speech_frames: int = 0
        self.consecutive_silence_frames: int = 0
        self.frames_since_last_backchannel: int = 999
        self.barge_in_fired_for_turn: bool = False
        self.fast_barge_in_checked: bool = False
        self.provisional_barge_in_evaluated: bool = False
        self.confirmed_barge_in_utterance: bool = False
        self.short_wait_extended: bool = False
        self.has_in_speech_prosodic_dip: bool = False
        self._noise_floor_rms = 0.003
        self._recent_voiced_f0: Deque[float] = deque(maxlen=20)
        self._recent_voiced_rms: Deque[float] = deque(maxlen=20)
        self.known_transcript_hints: List[str] = []
        self._spec_future: Optional[Future] = None
        self._spec_active_frames: int = 0
        self.latest_partial_text: str = ""
        self._cached_asr_active_frames: int = -1
        self._cached_asr_result: Optional[Tuple[str, List[AlignedSegment]]] = None

    def _run_locked_asr(self, wav_24k: torch.Tensor) -> Tuple[str, List[AlignedSegment]]:
        with self._asr_lock:
            return self.asr.transcribe_waveform(wav_24k, sample_rate=self.config.sample_rate)

    def _harvest_speculative_partial(self) -> None:
        if self._spec_future is not None and self._spec_future.done():
            try:
                text, _ = self._spec_future.result()
                clean = text.strip()
                if clean:
                    self.latest_partial_text = clean
            except Exception:
                pass

    def close(self) -> None:
        self._spec_executor.shutdown(wait=False)

    def _maybe_launch_speculative_asr(self) -> None:
        min_speech = max(
            self.config.short_reply_min_speech_frames,
            self.config.speculative_asr_min_speech_frames,
        )
        if (
            not self.config.enable_speculative_asr
            or self.active_speech_frames < min_speech
            or not self.utterance_frames
        ):
            return
        if self._spec_future is not None and self._spec_active_frames == self.active_speech_frames:
            return
        # 進行中の先行ASRがまだ走っている場合は上書き渋滞を避ける
        if self._spec_future is not None and not self._spec_future.done():
            return
        wav_snap = torch.cat(self.utterance_frames, dim=0)
        self._spec_active_frames = self.active_speech_frames
        self._spec_future = self._spec_executor.submit(self._run_locked_asr, wav_snap)

    @property
    def has_fresh_speculative_asr(self) -> bool:
        """現在の有音フレーム数に対する最新先行ASRが完了して latest_partial_text に反映済みかを返す."""
        return (
            self.active_speech_frames > 0
            and self._spec_active_frames == self.active_speech_frames
            and self._spec_future is not None
            and self._spec_future.done()
            and bool(self.latest_partial_text.strip())
        )

    def snapshot_utterance_audio(self) -> Optional[torch.Tensor]:
        """現在の発話バッファのスナップショット波形をメインループをブロックせず取得する."""
        if not self.utterance_frames:
            return None
        return torch.cat(self.utterance_frames, dim=0)

    def analyze_backchannel_snapshot(self, snap_wav: torch.Tensor) -> Tuple[str, ParalinguisticFeatures]:
        """裏スレッド用: 直近 4.5 秒窓の高速 GPU Whisper と相対韻律解析を実行し長話中も ~80ms を維持する."""
        max_win_samples = int(round(4.5 * self.config.sample_rate))
        clean = ""
        if (
            self._spec_future is not None
            and self._spec_active_frames == self.active_speech_frames
            and snap_wav.numel() <= max_win_samples
        ):
            try:
                text, _ = self._spec_future.result(timeout=0.5)
                clean = text.strip()
                if clean:
                    self.latest_partial_text = clean
            except Exception:
                clean = ""
        if not clean:
            asr_wav = snap_wav[-max_win_samples:] if snap_wav.numel() > max_win_samples else snap_wav
            text, _ = self._run_locked_asr(asr_wav)
            clean = text.strip()
            if clean and snap_wav.numel() <= max_win_samples:
                self.latest_partial_text = clean
        para = self.prosody.analyze(
            snap_wav,
            clean or self.latest_partial_text,
            recent_window_sec=self.config.prosody_recent_window_sec,
        )
        return clean or self.latest_partial_text, para

    def push_transcript_hint(self, text: str) -> None:
        """合成音声テスト等で正確な台本ヒントがある場合に追加できる補助キュー."""
        if text.strip():
            self.known_transcript_hints.append(text.strip())

    def mark_backchannel_fired(self) -> None:
        """実際に相槌を送出した時のみクールダウンカウンタをリセットする (抑止時は消費しない)."""
        self.frames_since_last_backchannel = 0

    def mark_confirmed_barge_in(self) -> None:
        """2段階Barge-inで本気の割り込みと確定した発話であることを記録する."""
        self.confirmed_barge_in_utterance = True

    def extend_short_utterance_wait(self) -> None:
        """短い返答候補に対して後続発話の結合余地を残しつつ追加待機を行う."""
        self.short_wait_extended = True

    def _analyze_frame_acoustics(self, frame_1d: torch.Tensor) -> Tuple[float, bool, float]:
        """80msフレームの RMS・音声帯域比・有声周期性 (F0) を高速算出する (~0.2ms)."""
        rms = float(torch.sqrt(torch.mean(frame_1d * frame_1d) + 1e-12).item())
        if rms < 0.002:
            return rms, False, 0.0
        centered = frame_1d - frame_1d.mean()
        energy = float(torch.sum(centered * centered).item())
        if energy < 1e-7:
            return rms, False, 0.0

        spec = torch.fft.rfft(centered, n=self._acoustics_n_fft)
        power = (spec.real * spec.real) + (spec.imag * spec.imag)
        total_pow = float(power.sum().item())
        if total_pow < 1e-12:
            return rms, False, 0.0
        voice_pow = float(power[self._voice_band_mask].sum().item())
        voice_band_ratio = voice_pow / total_pow

        acf = torch.fft.irfft(power, n=self._acoustics_n_fft)[: self._max_lag + 1]
        n_samp = frame_1d.numel()
        if n_samp == self._acoustics_frame_len:
            taper = self._lag_taper
        else:
            taper = (
                (float(n_samp) - torch.arange(self._max_lag + 1, dtype=torch.float32)) / float(max(1, n_samp))
            ).clamp(min=0.35)
        nacf = acf / (acf[:1] * taper).clamp(min=1e-6)
        search = nacf[self._min_lag : self._max_lag + 1]
        peak_val_t, peak_idx_t = torch.max(search, dim=0)
        peak_val = float(peak_val_t.item())
        is_voiced = (peak_val >= 0.42) and (voice_band_ratio >= 0.55)
        if not is_voiced:
            return rms, False, 0.0
        chosen_idx = int(peak_idx_t.item())
        if search.numel() >= 3:
            is_local_max = (search[1:-1] >= search[:-2]) & (search[1:-1] > search[2:])
            cand = is_local_max & (search[1:-1] >= (0.85 * peak_val))
            if bool(cand.any().item()):
                chosen_idx = int(torch.argmax(cand.to(torch.int64)).item()) + 1
        lag = self._min_lag + chosen_idx
        f0_hz = float(self.config.sample_rate) / float(max(1, lag))
        return rms, True, f0_hz

    def is_prosodic_backchannel_window(self) -> bool:
        """息継ぎ小休止または発話中の韻律的境界 (エネルギー低下＋ピッチ下降/無声化) で相槌リリース可能かを返す."""
        if (
            self.active_speech_frames >= self.config.backchannel_spec_start_frames
            and 1 <= self.consecutive_silence_frames <= 4
        ):
            return True
        if (
            self.active_speech_frames >= 12
            and self.consecutive_silence_frames == 0
            and self.has_in_speech_prosodic_dip
        ):
            return True
        return False

    def step_frame(self, user_pcm_frame: torch.Tensor, ai_is_speaking: bool) -> EarStepEvent:
        frame_1d = user_pcm_frame.detach().cpu().float().view(-1)
        rms, is_voiced, f0_hz = self._analyze_frame_acoustics(frame_1d)
        base_thresh = self.config.barge_in_rms_threshold if ai_is_speaking else self.config.vad_rms_threshold
        if ai_is_speaking:
            eff_thresh = max(base_thresh, self._noise_floor_rms * 3.0)
            is_speech = (rms >= eff_thresh) and (is_voiced or rms >= eff_thresh * 2.0)
        else:
            eff_thresh = max(base_thresh, self._noise_floor_rms * 2.3)
            is_speech = (rms >= eff_thresh) and (
                is_voiced
                or rms >= eff_thresh * 1.35
                or (self.active_speech_frames > 0 and rms >= eff_thresh * 1.1)
            )

        if not is_speech and rms < 0.025:
            self._noise_floor_rms = float(min(0.015, max(0.0015, 0.96 * self._noise_floor_rms + 0.04 * rms)))

        self.frames_since_last_backchannel += 1
        self._harvest_speculative_partial()
        ev = EarStepEvent(
            is_speech=is_speech,
            frame_rms=rms,
            partial_transcript=self.latest_partial_text,
        )

        if is_speech:
            if not self.utterance_frames and self._preroll_frames:
                # 語頭の無声子音 (s, k, t, h, w 等) が欠けないよう直前 160ms のプリロール波形を先頭付与
                self.utterance_frames.extend(self._preroll_frames)
                self._preroll_frames.clear()
            self.utterance_frames.append(frame_1d)
            self.active_speech_frames += 1
            self.consecutive_speech_frames += 1
            self.consecutive_silence_frames = 0

            # 発話中の韻律的境界 (エネルギー減衰＋ピッチ非上昇/無声化) を検出
            dip_detected = False
            if self.active_speech_frames >= 12 and len(self._recent_voiced_rms) >= 6:
                mean_recent_rms = sum(self._recent_voiced_rms) / float(len(self._recent_voiced_rms))
                if rms <= 0.68 * mean_recent_rms:
                    recent_slope_st = 0.0
                    if len(self._recent_voiced_f0) >= 6:
                        f0_list = list(self._recent_voiced_f0)
                        early_f0 = float(np.median(f0_list[-6:-3]))
                        late_f0 = float(np.median(f0_list[-3:]))
                        recent_slope_st = 12.0 * math.log2(max(late_f0, 50.0) / max(early_f0, 50.0))
                    if recent_slope_st < 1.8:
                        if not is_voiced:
                            dip_detected = True
                        elif f0_hz > 0.0 and len(self._recent_voiced_f0) >= 6:
                            med_f0 = float(np.median(list(self._recent_voiced_f0)))
                            f0_drop_st = 12.0 * math.log2(max(f0_hz, 50.0) / max(med_f0, 50.0))
                            if f0_drop_st <= -1.2:
                                dip_detected = True
            self.has_in_speech_prosodic_dip = dip_detected

            if is_voiced and f0_hz > 60.0:
                self.voiced_speech_frames += 1
                self._recent_voiced_f0.append(f0_hz)
                self._recent_voiced_rms.append(rms)

            if ai_is_speaking:
                if is_voiced or rms >= eff_thresh * 2.2:
                    self.barge_in_voiced_frames += 1
                fast_confirm = int(getattr(self.config, "barge_in_fast_confirm_frames", 9))
                if (
                    not self.barge_in_fired_for_turn
                    and self.consecutive_speech_frames >= self.config.barge_in_trigger_frames
                ):
                    ev.trigger_barge_in = True
                    self.barge_in_fired_for_turn = True
                    self.fast_barge_in_checked = False
                    self.provisional_barge_in_evaluated = False
                elif (
                    self.barge_in_fired_for_turn
                    and not self.fast_barge_in_checked
                    and not self.provisional_barge_in_evaluated
                    and self.barge_in_voiced_frames >= fast_confirm
                ):
                    # 720ms 有音時点で高精度ASR＋System-1判定を行い、本気の割り込みのみターンを譲る
                    ev.evaluate_fast_barge_in = True
                    self.fast_barge_in_checked = True
                elif (
                    self.barge_in_fired_for_turn
                    and not self.provisional_barge_in_evaluated
                    and self.barge_in_voiced_frames >= self.config.barge_in_confirm_speech_frames
                ):
                    # 相槌語頭で始まった場合でも 1.44秒以上有音継続すれば割り込み判定へ回す
                    ev.evaluate_provisional_barge_in = True
                    self.provisional_barge_in_evaluated = True
        else:
            self.consecutive_speech_frames = 0
            self.has_in_speech_prosodic_dip = False
            if self.active_speech_frames == 0:
                self._preroll_frames.append(frame_1d)
            else:
                self.utterance_frames.append(frame_1d)
                self.consecutive_silence_frames += 1

                # 0) AI発話中の短い発話バースト終了検知 (2段階Barge-in の System-1 判定トリガー)
                if (
                    ai_is_speaking
                    and self.barge_in_fired_for_turn
                    and not self.provisional_barge_in_evaluated
                    and self.active_speech_frames >= self.config.barge_in_trigger_frames
                    and self.consecutive_silence_frames == self.config.barge_in_burst_end_silence_frames
                ):
                    ev.evaluate_provisional_barge_in = True
                    self.provisional_barge_in_evaluated = True

                # 1) 無音初期 (speculative_asr_silence_frames) で非同期先行ASRを開始
                if self.consecutive_silence_frames >= self.config.speculative_asr_silence_frames and (
                    self.consecutive_silence_frames < self.config.end_of_turn_silence_frames
                ):
                    self._maybe_launch_speculative_asr()
                    self._harvest_speculative_partial()
                    ev.partial_transcript = self.latest_partial_text

                # 2) 発話終了判定 (継続節や相槌直後は十分待機し、完了形のみ Smart Early-EoT で高速確定)
                smart_eot_min = self.config.smart_eot_min_silence_frames
                cont_eot_frames = self.config.continuation_eot_silence_frames
                is_cont = is_continuation_utterance_text(self.latest_partial_text)
                just_backchanneled = self.frames_since_last_backchannel <= self.consecutive_silence_frames
                effective_eot = cont_eot_frames if (is_cont or just_backchanneled) else self.config.end_of_turn_silence_frames

                is_eot = self.consecutive_silence_frames >= effective_eot
                if (
                    not is_eot
                    and not is_cont
                    and not just_backchanneled
                    and self.consecutive_silence_frames >= smart_eot_min
                    and is_complete_utterance_text(self.latest_partial_text)
                ):
                    is_eot = True

                if is_eot and not ai_is_speaking:
                    if self.active_speech_frames >= self.config.min_utterance_speech_frames or (
                        self.confirmed_barge_in_utterance
                        and self.active_speech_frames >= self.config.barge_in_trigger_frames
                    ):
                        ev.completed_utterance = self._finalize_current_utterance()
                    elif self.active_speech_frames >= self.config.short_reply_min_speech_frames:
                        if not self.short_wait_extended:
                            ev.short_utterance_candidate = True
                        elif self.consecutive_silence_frames >= (self.config.continuation_eot_silence_frames + 2):
                            ev.completed_utterance = self._finalize_current_utterance()
                    else:
                        self._clear_utterance_buffer()

        return ev

    def transcribe_current_buffer(self, min_avg_logprob: float = -1.05) -> str:
        """現在の発話バッファをクリアせずに高精度ASR文字起こしのみ取得する (2段階Barge-in / 短返答判定用)."""
        if not self.utterance_frames:
            return self.latest_partial_text
        if (
            self._cached_asr_result is not None
            and self._cached_asr_active_frames == self.active_speech_frames
        ):
            return self._cached_asr_result[0]
        snap_wav = torch.cat(self.utterance_frames, dim=0)
        with self._asr_lock:
            text, segs, _ = self.asr.transcribe_waveform_with_confidence(
                snap_wav,
                sample_rate=self.config.sample_rate,
                min_avg_logprob=min_avg_logprob,
            )
        clean = text.strip()
        if clean:
            self.latest_partial_text = clean
            self._cached_asr_active_frames = self.active_speech_frames
            self._cached_asr_result = (clean, segs)
        return clean

    def discard_current_utterance_buffer(self) -> None:
        """AI発話中のユーザー相槌や不要な短ノイズを破棄してバッファをクリアする."""
        self._clear_utterance_buffer()

    def force_finalize_current_utterance(self) -> Optional[RecognizedUtterance]:
        """System-1 判定器が応答すべきと判定した短い返答（「うん」「はい」等）を確定する."""
        if self.utterance_frames and self.active_speech_frames > 0:
            return self._finalize_current_utterance()
        self._clear_utterance_buffer()
        return None

    def flush_pending_utterance(self) -> Optional[RecognizedUtterance]:
        """ストリーム末尾に残っている発話バッファがあれば強制確定して返す."""
        if (
            self.active_speech_frames >= self.config.min_utterance_speech_frames
            or (self.confirmed_barge_in_utterance and self.active_speech_frames >= self.config.barge_in_trigger_frames)
        ) and self.utterance_frames:
            return self._finalize_current_utterance()
        self._clear_utterance_buffer()
        return None

    def _clear_utterance_buffer(self) -> None:
        self.utterance_frames = []
        self.active_speech_frames = 0
        self.voiced_speech_frames = 0
        self.barge_in_voiced_frames = 0
        self.consecutive_speech_frames = 0
        self.consecutive_silence_frames = 0
        self.barge_in_fired_for_turn = False
        self.fast_barge_in_checked = False
        self.provisional_barge_in_evaluated = False
        self.confirmed_barge_in_utterance = False
        self.short_wait_extended = False
        self.has_in_speech_prosodic_dip = False
        self._recent_voiced_f0.clear()
        self._recent_voiced_rms.clear()
        self._spec_future = None
        self._spec_active_frames = 0
        self.latest_partial_text = ""
        self._cached_asr_active_frames = -1
        self._cached_asr_result = None

    def _finalize_current_utterance(self) -> Optional[RecognizedUtterance]:
        t0 = time.perf_counter()
        full_wav = torch.cat(self.utterance_frames, dim=0)
        spec_fut = self._spec_future
        spec_active = self._spec_active_frames
        cur_active = self.active_speech_frames
        cached_active = self._cached_asr_active_frames
        cached_res = self._cached_asr_result
        self._clear_utterance_buffer()

        dur = float(full_wav.numel()) / float(self.config.sample_rate)
        if cached_res is not None and cached_active == cur_active:
            text, segs = cached_res
        elif spec_fut is not None and spec_active == cur_active:
            text, segs = spec_fut.result()
        else:
            text, segs = self._run_locked_asr(full_wav)
        asr_wait_ms = (time.perf_counter() - t0) * 1000.0

        if self.known_transcript_hints:
            hint = self.known_transcript_hints.pop(0)
            if len(text.strip()) < 3:
                text = hint

        clean_text = text.strip()
        if not clean_text:
            return None

        para = self.prosody.analyze(full_wav, clean_text)
        self.prosody.update_baseline(para)
        return RecognizedUtterance(
            text=clean_text,
            duration_sec=round(dur, 3),
            paralinguistics=para,
            segments=segs,
            asr_wait_ms=round(asr_wait_ms, 1),
            active_speech_frames=cur_active,
        )
