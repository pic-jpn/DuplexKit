"""Real-time Sub-band NLMS Adaptive Echo Canceller and Full-Duplex Audio I/O wrapper."""

from __future__ import annotations

from typing import Any, Tuple
import torch
import torch.nn as nn


class AdaptiveEchoCanceller(nn.Module):
    """Sub-band / Frame-Block NLMS + Geigel Double-Talk Detector + NLP echo canceller."""

    def __init__(
        self,
        samples_per_frame: int = 1920,
        subband_size: int = 120,
        tail_frames: int = 4,
        step_size_mu: float = 0.25,
        double_talk_ratio: float = 0.28,
        nlp_attenuation: float = 0.15,
        device: torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.samples_per_frame = samples_per_frame
        self.subband_size = subband_size
        self.blocks_per_frame = samples_per_frame // subband_size
        self.num_taps = tail_frames * self.blocks_per_frame
        self.mu = step_size_mu
        self.double_talk_ratio = double_talk_ratio
        self.nlp_attenuation = nlp_attenuation
        self.device = device

        self.register_buffer(
            "far_end_history",
            torch.zeros(self.num_taps, self.subband_size, device=device),
            persistent=False,
        )
        self.register_buffer(
            "_far_end_scratch",
            torch.zeros(self.num_taps, self.subband_size, device=device),
            persistent=False,
        )
        self.register_buffer(
            "filter_weights",
            torch.zeros(self.num_taps, self.subband_size, device=device),
            persistent=False,
        )

    def reset(self) -> None:
        self.far_end_history.zero_()
        self._far_end_scratch.zero_()
        self.filter_weights.zero_()

    @torch.no_grad()
    def process_frame(
        self,
        near_end_mic_pcm: torch.Tensor,
        far_end_speaker_pcm: torch.Tensor,
    ) -> Tuple[torch.Tensor, bool]:
        orig_shape = near_end_mic_pcm.shape
        d_frame = near_end_mic_pcm.view(self.blocks_per_frame, self.subband_size).to(self.device)
        x_frame = far_end_speaker_pcm.view(self.blocks_per_frame, self.subband_size).to(self.device)

        clean_blocks = []
        double_talk_detected = False

        for b_idx in range(self.blocks_per_frame):
            d_sub = d_frame[b_idx]
            x_sub = x_frame[b_idx]

            self._far_end_scratch[1:].copy_(self.far_end_history[:-1])
            self._far_end_scratch[0].copy_(x_sub)
            self.far_end_history, self._far_end_scratch = self._far_end_scratch, self.far_end_history

            y_hat = torch.sum(self.filter_weights * self.far_end_history, dim=0)
            err = d_sub - y_hat

            far_rms = float(torch.sqrt(torch.mean(self.far_end_history * self.far_end_history) + 1e-12).item())
            near_rms = float(torch.sqrt(torch.mean(d_sub * d_sub) + 1e-12).item())
            yhat_rms = float(torch.sqrt(torch.mean(y_hat * y_hat) + 1e-12).item())
            err_rms = float(torch.sqrt(torch.mean(err * err) + 1e-12).item())

            is_far_active = far_rms > 1e-3
            is_dt = is_far_active and (
                near_rms >= 0.018 or near_rms > self.double_talk_ratio * max(far_rms, yhat_rms)
            )

            if is_dt:
                double_talk_detected = True
                clean_blocks.append(err if err_rms < near_rms else d_sub)
            else:
                if is_far_active:
                    far_power = torch.sum(self.far_end_history * self.far_end_history) + 1e-6
                    grad = (self.mu / far_power) * err.unsqueeze(0) * self.far_end_history
                    self.filter_weights.add_(grad)
                    has_echo_corr = (yhat_rms > 0.15 * near_rms) and (err_rms < 0.88 * near_rms)
                    if has_echo_corr and err_rms < 0.016:
                        err = err * self.nlp_attenuation
                clean_blocks.append(err)

        clean_pcm = torch.cat(clean_blocks, dim=0).view(orig_shape).to(near_end_mic_pcm.device)
        return clean_pcm, double_talk_detected


class LocalFullDuplexAudioIO:
    """Connects AdaptiveEchoCanceller to the full-duplex engine on the 80ms frame loop."""

    def __init__(self, engine: Any, enable_aec: bool = False):
        self.engine = engine
        self.enable_aec = enable_aec
        self.aec = AdaptiveEchoCanceller(
            samples_per_frame=engine.samples_per_frame,
            device=torch.device("cpu"),
        )
        self.last_speaker_pcm = torch.zeros(1, 1, engine.samples_per_frame)

    def step_io_frame(
        self,
        session: Any,
        raw_mic_pcm: torch.Tensor,
        block_on_generation: bool = False,
    ) -> Tuple[Any, bool]:
        if self.enable_aec:
            clean_mic, is_dt = self.aec.process_frame(raw_mic_pcm, self.last_speaker_pcm)
        else:
            clean_mic, is_dt = raw_mic_pcm, False

        step_res = self.engine.step_frame(
            session=session,
            user_pcm_frame=clean_mic,
            block_on_generation=block_on_generation,
        )
        self.last_speaker_pcm = step_res.ai_pcm_frame.detach().cpu()
        return step_res, is_dt
