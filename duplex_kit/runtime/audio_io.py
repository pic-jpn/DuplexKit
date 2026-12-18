from typing import Any, Callable, Optional, Tuple
import torch
import torch.nn as nn

from .engine import FrameStepResult, RealtimeFullDuplexEngine, SessionContext


class AdaptiveEchoCanceller(nn.Module):
    """
    全二重 (Full-Duplex) 音声対話において、スピーカーから出力されたAI自身の声 (Far-end reference) が
    マイク入力 (Near-end signal) に回り込むことで発生する自己発話ループ・誤割り込みを防止する
    リアルタイム適応エコーキャンセラー (Sub-band / Frame-Block NLMS + Geigel Double-Talk Detector + NLP).
    """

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

            # ダブルバッファによるゼロアロケーションシフト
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
            # 肉声レベルの入力または予測エコーを大きく上回る入力は Double-Talk として保護し、声を潰さない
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
                    # 適応フィルタが実際に相関エコーを減衰させている微小残留エコー時のみ NLP を適用 (ヘッドホン時は無減衰)
                    has_echo_corr = (yhat_rms > 0.15 * near_rms) and (err_rms < 0.88 * near_rms)
                    if has_echo_corr and err_rms < 0.016:
                        err = err * self.nlp_attenuation
                clean_blocks.append(err)

        clean_pcm = torch.cat(clean_blocks, dim=0).view(orig_shape).to(near_end_mic_pcm.device)
        return clean_pcm, double_talk_detected


class LocalFullDuplexAudioIO:
    """
    `AdaptiveEchoCanceller` と `RealtimeFullDuplexEngine` を直結し、
    80ms 周期でマイク入力波形とスピーカー出力波形を双方向処理するローカルI/Oマネージャ.
    """

    def __init__(
        self,
        engine: RealtimeFullDuplexEngine,
        enable_aec: bool = True,
    ):
        self.engine = engine
        self.enable_aec = enable_aec
        self.aec = AdaptiveEchoCanceller(
            samples_per_frame=engine.samples_per_frame,
            device=torch.device("cpu"),
        )
        self.last_speaker_frame = torch.zeros(1, 1, engine.samples_per_frame, dtype=torch.float32)

    def step_io_frame(
        self,
        session: SessionContext,
        raw_mic_pcm: torch.Tensor,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        block_on_generation: bool = False,
    ) -> Tuple[FrameStepResult, bool]:
        if self.enable_aec:
            clean_mic, is_double_talk = self.aec.process_frame(
                near_end_mic_pcm=raw_mic_pcm.detach().cpu(),
                far_end_speaker_pcm=self.last_speaker_frame,
            )
        else:
            clean_mic = raw_mic_pcm
            is_double_talk = False

        res = self.engine.step_waveform(
            session=session,
            user_pcm_frame=clean_mic,
            on_tool_complete=on_tool_complete,
            block_on_generation=block_on_generation,
        )
        self.last_speaker_frame = res.ai_pcm_frame.detach().cpu()
        return res, is_double_talk
