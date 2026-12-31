"""Audio normalization and resampling utilities."""

from __future__ import annotations

import io
from typing import Optional, Tuple, Union
import wave

import numpy as np
import torch
import torch.nn.functional as F

from .tts_timing import current_timing

try:
    import soundfile as _soundfile
except Exception:
    _soundfile = None

try:
    import torchaudio.functional as _torchaudio_F
except Exception:
    _torchaudio_F = None


class AudioNormalizer:
    """24kHz mono resampling, DC offset removal, RMS normalization, and WAV encode/decode."""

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

    def decode_wav_bytes(self, wav_bytes: bytes) -> torch.Tensor:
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

        timing = current_timing()
        if timing:
            timing.mark("decode", input_rate=sr)
        if sr != self.target_sr:
            waveform = self.resample(waveform, orig_sr=sr, target_sr=self.target_sr)
        if timing:
            timing.mark("resample")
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


def resample_24k_to_16k_antialias(wav: torch.Tensor) -> torch.Tensor:
    """24kHz -> 16kHz (ratio 2/3) antialiased resampling with a 31-tap windowed sinc LPF."""
    if wav.numel() < 16:
        return wav
    taps = 31
    half = taps // 2
    n = torch.arange(-half, half + 1, dtype=torch.float32)
    cutoff = 0.31
    sinc = torch.where(
        n == 0,
        torch.ones_like(n) * (2.0 * cutoff),
        torch.sin(2.0 * torch.pi * cutoff * n) / (torch.pi * n),
    )
    win = torch.hann_window(taps, periodic=False, dtype=torch.float32)
    kernel = sinc * win
    kernel = (kernel / kernel.sum().clamp(min=1e-8)).view(1, 1, -1)
    padded = F.pad(wav.view(1, 1, -1), (half, half), mode="reflect")
    filtered = F.conv1d(padded, kernel).view(-1)
    n_out = max(1, int(round(float(filtered.numel()) * 16000.0 / 24000.0)))
    return F.interpolate(filtered.view(1, 1, -1), size=n_out, mode="linear", align_corners=False).view(-1)
