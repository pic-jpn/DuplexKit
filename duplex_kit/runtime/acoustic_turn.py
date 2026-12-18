"""
Plan 1 (L1) 次世代 音響ターン予測モジュール:
  - MaAI (`vap_jp` + `vap_bc_jp`, shared CPC backbone, CPU 10Hz) によるリアルタイム対話状態 & 相槌タイミング予測
  - `smart-turn-v3.2-cpu.onnx` (CPU ONNX, threads=8) による高精細 End-of-Turn 確率判定
  - 日本語テキスト継続ガード (`is_continuation_utterance_text`) とのハイブリッド統合
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from duplex_kit.audio.streaming_ear import is_continuation_utterance_text


@dataclass
class AcousticTurnState:
    p_now_user: float = 0.0
    p_now_system: float = 0.0
    p_future_user: float = 0.0
    p_future_system: float = 0.0
    p_bc: float = 0.0
    p_bc_detect: bool = False
    vad_user: float = 0.0
    vad_system: float = 0.0
    vap_step_ran: bool = False
    vap_latency_ms: float = 0.0


def _resample_1d_to_16k(wav: torch.Tensor, orig_sr: int) -> np.ndarray:
    t = wav.detach().cpu().float().view(-1)
    if t.numel() == 0:
        return np.zeros(0, dtype=np.float32)
    if orig_sr == 16000:
        return np.ascontiguousarray(t.numpy(), dtype=np.float32)
    n_out = max(1, int(round(float(t.numel()) * 16000.0 / float(max(1, orig_sr)))))
    out = F.interpolate(t.view(1, 1, -1), size=n_out, mode="linear", align_corners=False)
    return np.ascontiguousarray(out.view(-1).numpy(), dtype=np.float32)


def _trim_kv_cache(cache: Optional[dict], max_frames: int) -> Optional[dict]:
    if cache is None:
        return None
    trimmed: dict = {}
    for key, (k_list, v_list) in cache.items():
        trimmed[key] = (
            [t[..., -max_frames:, :] if isinstance(t, torch.Tensor) and t.dim() >= 3 else t for t in k_list],
            [t[..., -max_frames:, :] if isinstance(t, torch.Tensor) and t.dim() >= 3 else t for t in v_list],
        )
    return trimmed


class AcousticTurnPredictor:
    """
    MaAI (shared-CPC VAP + BC on CPU @ 10Hz) と Smart-Turn v3.2 (CPU ONNX) を統合した
    0 MB VRAM の次世代音響ターン予測エンジン.
    """

    PAD_SAMPLES_16K = 320
    SMART_TURN_SR = 16000
    SMART_TURN_WINDOW_SEC = 8
    SMART_TURN_WINDOW_SAMPLES = 16000 * 8

    def __init__(
        self,
        cpc_model_path: str = "/home/ayame/.cache/cpc/60k_epoch4-d0f474de.pt",
        smart_turn_model_path: str = "/home/ayame/qwen3-asr/models/smart-turn-v3.2-cpu.onnx",
        frame_hz: float = 10.0,
        context_len_sec: float = 20.0,
        smart_turn_num_threads: int = 8,
        vap_eot_threshold: float = 0.70,
        vap_bc_threshold: float = 0.45,
        smart_turn_threshold: float = 0.55,
        maai_src_dir: str = "/home/ayame/maai_talk_workspace/repos/MaAI/src",
    ):
        self.cpc_model_path = str(cpc_model_path)
        self.smart_turn_model_path = Path(smart_turn_model_path)
        self.frame_hz = float(frame_hz)
        self.context_len_sec = float(context_len_sec)
        self.smart_turn_num_threads = int(smart_turn_num_threads)
        self.vap_eot_threshold = float(vap_eot_threshold)
        self.vap_bc_threshold = float(vap_bc_threshold)
        self.smart_turn_threshold = float(smart_turn_threshold)
        self.stride_16k = int(round(16000.0 / self.frame_hz))
        self.max_cache_frames = max(10, int(round(self.frame_hz * self.context_len_sec)) - 1)

        if Path(maai_src_dir).exists() and maai_src_dir not in sys.path:
            sys.path.insert(0, maai_src_dir)

        try:
            torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
        except RuntimeError:
            pass

        self._lock = threading.Lock()
        self._vap: Optional[Any] = None
        self._bc: Optional[Any] = None
        self._vap_cache: Optional[dict] = None
        self._bc_cache: Optional[dict] = None

        self._st_session: Optional[Any] = None
        self._st_fe: Optional[Any] = None

        self._user_fifo = np.zeros(0, dtype=np.float32)
        self._ai_fifo = np.zeros(0, dtype=np.float32)
        self._prev_user_pad = np.zeros(self.PAD_SAMPLES_16K, dtype=np.float32)
        self._prev_ai_pad = np.zeros(self.PAD_SAMPLES_16K, dtype=np.float32)
        self.latest_state = AcousticTurnState()

        self._load_models()
        self.warm_up()

    def _load_models(self) -> None:
        from maai.model import _load_vap_model
        from maai.models.config import VapConfig
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        conf_vap = VapConfig()
        conf_vap.frame_hz = self.frame_hz
        conf_vap.context_limit = int(round(self.context_len_sec * self.frame_hz))
        conf_vap.encoder_type = "cpc"

        conf_bc = VapConfig()
        conf_bc.frame_hz = self.frame_hz
        conf_bc.context_limit = int(round(self.context_len_sec * self.frame_hz))
        conf_bc.encoder_type = "cpc"

        self._vap, _ = _load_vap_model(
            conf_vap,
            mode="vap",
            lang="jp",
            mono=False,
            mc=True,
            frame_rate=self.frame_hz,
            context_len_sec=self.context_len_sec,
            device="cpu",
            cpc_model=self.cpc_model_path,
            model_type="normal",
            force_download=False,
        )
        self._bc, _ = _load_vap_model(
            conf_bc,
            mode="bc",
            lang="jp",
            mono=False,
            mc=False,
            frame_rate=self.frame_hz,
            context_len_sec=self.context_len_sec,
            device="cpu",
            cpc_model=self.cpc_model_path,
            model_type="normal",
            force_download=False,
        )
        self._vap.eval()
        self._bc.eval()

        if not self.smart_turn_model_path.is_file():
            raise FileNotFoundError(f"Smart-Turn model missing: {self.smart_turn_model_path}")
        opts = ort.SessionOptions()
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = self.smart_turn_num_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._st_session = ort.InferenceSession(
            str(self.smart_turn_model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._st_fe = WhisperFeatureExtractor(chunk_length=self.SMART_TURN_WINDOW_SEC)

    def reset(self) -> None:
        with self._lock:
            for model in (self._vap, self._bc):
                if model is None:
                    continue
                for enc_name in ("encoder1", "encoder2"):
                    enc = getattr(model, enc_name, None)
                    if enc is not None and hasattr(enc, "reset_streaming_state"):
                        enc.reset_streaming_state()
            self._vap_cache = None
            self._bc_cache = None
            self._user_fifo = np.zeros(0, dtype=np.float32)
            self._ai_fifo = np.zeros(0, dtype=np.float32)
            self._prev_user_pad = np.zeros(self.PAD_SAMPLES_16K, dtype=np.float32)
            self._prev_ai_pad = np.zeros(self.PAD_SAMPLES_16K, dtype=np.float32)
            self.latest_state = AcousticTurnState()

    def warm_up(self) -> None:
        dummy_24k = torch.zeros(2400, dtype=torch.float32)  # 100ms @ 24kHz
        for _ in range(2):
            _ = self.step_audio_24k(dummy_24k, dummy_24k, sample_rate=24000)
        _ = self.predict_smart_turn_24k(torch.zeros(12000, dtype=torch.float32), sample_rate=24000)
        self.reset()

    def _run_one_vap_step(self, chunk_u: np.ndarray, chunk_a: np.ndarray) -> AcousticTurnState:
        assert self._vap is not None and self._bc is not None
        t0 = time.perf_counter()
        w1 = np.concatenate([self._prev_user_pad, chunk_u])
        w2 = np.concatenate([self._prev_ai_pad, chunk_a])
        self._prev_user_pad = w1[-self.PAD_SAMPLES_16K :].copy()
        self._prev_ai_pad = w2[-self.PAD_SAMPLES_16K :].copy()

        with torch.inference_mode():
            x1 = torch.from_numpy(w1).to(dtype=torch.float32).view(1, 1, -1)
            x2 = torch.from_numpy(w2).to(dtype=torch.float32).view(1, 1, -1)
            z1 = self._vap.encoder1.forward_shared(x1)
            z2 = self._vap.encoder2.forward_shared(x2)

            e1 = self._vap.encoder1.forward_specific(z1)
            e2 = self._vap.encoder2.forward_specific(z2)
            if hasattr(self._vap, "decrease_dimension"):
                e1 = torch.relu(self._vap.decrease_dimension(e1))
                e2 = torch.relu(self._vap.decrease_dimension(e2))
            out_v, vap_cache = self._vap.forward(e1, e2, cache=self._vap_cache)
            self._vap_cache = _trim_kv_cache(vap_cache, self.max_cache_frames)

            # VapGPT_bc は encode_audio 内で (audio2, audio1) にスワップするため z2, z1 順で渡す
            eb1 = self._bc.encoder1.forward_specific(z2)
            eb2 = self._bc.encoder2.forward_specific(z1)
            if hasattr(self._bc, "decrease_dimension"):
                eb1 = torch.relu(self._bc.decrease_dimension(eb1))
                eb2 = torch.relu(self._bc.decrease_dimension(eb2))
            out_b, bc_cache = self._bc.forward(eb1, eb2, cache=self._bc_cache)
            self._bc_cache = _trim_kv_cache(bc_cache, self.max_cache_frames)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        vad_list = out_v["vad"]
        p_bc = float(out_b["p_bc"])
        p_bc_det = bool(float(out_b["p_bc_detect"]) >= 0.5 or p_bc >= self.vap_bc_threshold)
        return AcousticTurnState(
            p_now_user=float(out_v["p_now"][0]),
            p_now_system=float(out_v["p_now"][1]),
            p_future_user=float(out_v["p_future"][0]),
            p_future_system=float(out_v["p_future"][1]),
            p_bc=p_bc,
            p_bc_detect=p_bc_det,
            vad_user=float(vad_list[0]),
            vad_system=float(vad_list[1]),
            vap_step_ran=True,
            vap_latency_ms=round(dt_ms, 2),
        )

    def step_audio_24k(
        self,
        user_frame_24k: torch.Tensor,
        ai_frame_24k: torch.Tensor,
        sample_rate: int = 24000,
    ) -> AcousticTurnState:
        u16 = _resample_1d_to_16k(user_frame_24k, sample_rate)
        a16 = _resample_1d_to_16k(ai_frame_24k, sample_rate)
        if len(u16) == 0 and len(a16) == 0:
            return self.latest_state

        with self._lock:
            if len(u16) > 0:
                self._user_fifo = np.concatenate([self._user_fifo, u16])
            if len(a16) > 0:
                self._ai_fifo = np.concatenate([self._ai_fifo, a16])

            # 長さ差がある場合は不足側をゼロ埋めせず共通最小長まで進める
            n_avail = min(len(self._user_fifo), len(self._ai_fifo))
            ran = False
            while n_avail >= self.stride_16k:
                cu = self._user_fifo[: self.stride_16k]
                ca = self._ai_fifo[: self.stride_16k]
                self._user_fifo = self._user_fifo[self.stride_16k :]
                self._ai_fifo = self._ai_fifo[self.stride_16k :]
                self.latest_state = self._run_one_vap_step(cu, ca)
                ran = True
                n_avail = min(len(self._user_fifo), len(self._ai_fifo))

            if not ran:
                st = AcousticTurnState(
                    p_now_user=self.latest_state.p_now_user,
                    p_now_system=self.latest_state.p_now_system,
                    p_future_user=self.latest_state.p_future_user,
                    p_future_system=self.latest_state.p_future_system,
                    p_bc=self.latest_state.p_bc,
                    p_bc_detect=self.latest_state.p_bc_detect,
                    vad_user=self.latest_state.vad_user,
                    vad_system=self.latest_state.vad_system,
                    vap_step_ran=False,
                    vap_latency_ms=0.0,
                )
                self.latest_state = st
            return self.latest_state

    def predict_smart_turn_24k(
        self,
        utterance_24k: torch.Tensor,
        sample_rate: int = 24000,
    ) -> Tuple[float, float]:
        if self._st_session is None or self._st_fe is None:
            return 0.0, 0.0
        t0 = time.perf_counter()
        audio = _resample_1d_to_16k(utterance_24k, sample_rate)
        if len(audio) > self.SMART_TURN_WINDOW_SAMPLES:
            audio = audio[-self.SMART_TURN_WINDOW_SAMPLES :]
        elif len(audio) < self.SMART_TURN_WINDOW_SAMPLES:
            audio = np.pad(audio, (self.SMART_TURN_WINDOW_SAMPLES - len(audio), 0))

        inputs = self._st_fe(
            audio,
            sampling_rate=self.SMART_TURN_SR,
            return_tensors="np",
            padding="max_length",
            max_length=self.SMART_TURN_WINDOW_SAMPLES,
            truncation=True,
            do_normalize=True,
        )
        feats = np.expand_dims(inputs.input_features.squeeze(0).astype(np.float32), axis=0)
        outputs = self._st_session.run(None, {"input_features": feats})
        prob = max(0.0, min(1.0, float(outputs[0][0].item())))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return prob, round(dt_ms, 2)

    def evaluate_turn_end(
        self,
        utterance_24k: torch.Tensor,
        silence_ms: float,
        partial_text: str = "",
        sample_rate: int = 24000,
    ) -> Dict[str, Any]:
        st_prob, st_ms = self.predict_smart_turn_24k(utterance_24k, sample_rate=sample_rate)
        vap = self.latest_state
        is_cont = bool(partial_text.strip()) and is_continuation_utterance_text(partial_text)

        acoustic_ready = (
            (st_prob >= self.smart_turn_threshold and vap.p_future_system >= 0.35)
            or st_prob >= max(0.65, self.smart_turn_threshold + 0.08)
            or max(vap.p_now_system, vap.p_future_system) >= self.vap_eot_threshold
        )
        should_prefetch = (not is_cont) and acoustic_ready and silence_ms >= 150.0
        should_commit = (not is_cont) and acoustic_ready and silence_ms >= 230.0
        return {
            "should_prefetch": bool(should_prefetch),
            "should_commit": bool(should_commit),
            "smart_turn_prob": round(st_prob, 4),
            "smart_turn_ms": st_ms,
            "vap_p_future_system": round(vap.p_future_system, 4),
            "vap_p_now_system": round(vap.p_now_system, 4),
            "vap_p_bc": round(vap.p_bc, 4),
            "is_continuation_text": is_cont,
        }
