import asyncio
from dataclasses import dataclass, field
import json
from pathlib import Path
from queue import Empty, Queue
import re
from threading import Event, Lock, Thread
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from ..audio.streaming_ear import (
    ParalinguisticFeatures,
    RecognizedUtterance,
    StreamingEar,
    WhisperTimestampExtractor,
    is_complete_utterance_text,
    is_continuation_utterance_text,
    is_hesitation_filler_text,
)
from ..audio.sensevoice_ear import SenseVoiceASRExtractor, YamnetAudioGate
from .acoustic_turn import AcousticTurnPredictor
from ..llm.backends import (
    BaseLLMBackend,
    SpeechStyleDirective,
    build_duplex_system_prompt,
    create_llm_backend,
)
from ..models.config import DuplexKitConfig
from ..tts.zero_shot_tts import (
    BaseZeroShotTTSBackend,
    SpeakerProfile,
    StreamingVocalCordBuffer,
    create_tts_backend,
)
from .backchannel import (
    BackchannelDecision,
    SpeculativeBackchannelManager,
    is_direct_question_or_command_text,
    is_turn_final_or_topic_text,
)
from .tool_executor import AsyncToolExecutor, CompletedToolResult
from .turn_gate import (
    System1TurnGate,
    has_explicit_barge_in_cue,
    is_pure_user_backchannel,
    is_user_backchannel_prefix,
)


def _norm_utt_text(text: str) -> str:
    return re.sub(r"[\s、。，．・！？!?…ー〜,.]", "", (text or "").strip())


@dataclass
class _SpeculativeTurnDraft:
    """EoT確定前の無音区間 (320ms〜) に裏スレッドで本編LLM+TTSを先行合成・ステージング保持するドラフト."""

    source_norm: str
    t_start: float
    lock: Lock = field(default_factory=Lock)
    aborted: bool = False
    committed: bool = False
    committed_epoch: int = -1
    assistant_msg_idx: int = -1
    t_commit: float = 0.0
    asr_wait_ms: float = 0.0
    latency_logged: bool = False
    planned_text: str = ""
    chosen_style: SpeechStyleDirective = field(default_factory=SpeechStyleDirective)
    dispatched_json: Optional[str] = None
    llm_first_clause_ms: float = 0.0
    tts_first_clause_ms: float = 0.0
    first_clause_ready: Event = field(default_factory=Event)
    staged_clauses: List[Tuple[torch.Tensor, str, float, bool, bool]] = field(default_factory=list)
    staged_tool: Optional[Tuple[str, Dict[str, Any], str, str]] = None
    worker_thread: Optional[Thread] = None

    def abort(self) -> None:
        with self.lock:
            self.aborted = True
            self.staged_clauses.clear()
            self.staged_tool = None
        self.first_clause_ready.set()


@dataclass
class SessionContext:
    """1対話セッションの全二重状態 (耳・声帯バッファ・LLM対話履歴・話者プロファイル・非同期ツールキュー) を保持するコンテキスト."""

    persona_prompt: str
    speaker_profile: SpeakerProfile
    ear: StreamingEar
    vocal_buffer: StreamingVocalCordBuffer
    messages: List[Dict[str, str]] = field(default_factory=list)
    tools: List[Dict[str, Any]] = field(default_factory=list)
    tool_result_queue: "Queue[CompletedToolResult]" = field(default_factory=Queue)
    frame_index: int = 0
    backchannel_count: int = 0
    filler_count: int = 0
    recent_backchannels: List[str] = field(default_factory=list)
    backchannel_events: List[Dict[str, Any]] = field(default_factory=list)
    suppressed_backchannel_events: List[Dict[str, Any]] = field(default_factory=list)
    last_bc_active_frames: int = -1
    last_bc_text: str = ""
    last_bc_decision: Optional[BackchannelDecision] = None
    pending_listener_reactions: List[str] = field(default_factory=list)
    barge_in_events: List[Dict[str, Any]] = field(default_factory=list)
    user_backchannel_events: List[Dict[str, Any]] = field(default_factory=list)
    turn_gate_events: List[Dict[str, Any]] = field(default_factory=list)
    provisional_barge_in_active: bool = False
    recognized_utterances: List[RecognizedUtterance] = field(default_factory=list)
    turn_latency_logs: List[Dict[str, float]] = field(default_factory=list)
    current_planned_assistant_text: str = ""
    waiting_for_tool_result: bool = False
    generation_epoch: int = 0
    active_gen_thread: Optional[Thread] = None
    pending_dispatched_tools: "Queue[str]" = field(default_factory=Queue)
    spec_bc_manager: Optional[SpeculativeBackchannelManager] = None
    spec_turn_draft: Optional[_SpeculativeTurnDraft] = None
    last_ai_pcm_frame: Optional[torch.Tensor] = None
    sv_bargein_checked_frames: int = 0
    sv_bc_suppress_until_frame: int = 0
    last_turn_eval_active_frames: int = -1
    last_turn_eval: Optional[Dict[str, Any]] = None
    yamnet_rejected_count: int = 0
    acoustic_turn_events: List[Dict[str, Any]] = field(default_factory=list)

    def pop_dispatched_tool(self) -> Optional[str]:
        try:
            return self.pending_dispatched_tools.get_nowait()
        except Empty:
            return None

    def close(self) -> None:
        """セッション終了・リセット時にバックグラウンドの先行ASR・先行ターン生成・動的相槌スレッドを確実に解放する."""
        self.generation_epoch += 1
        self.waiting_for_tool_result = False
        if self.spec_turn_draft is not None:
            self.spec_turn_draft.abort()
            self.spec_turn_draft = None
        if self.spec_bc_manager is not None:
            self.spec_bc_manager.close()
        self.ear.close()


@dataclass
class FrameStepResult:
    """80ms (1フレーム) のリアルタイム全二重ステップ実行結果."""

    frame_index: int
    ai_pcm_frame: torch.Tensor  # (1, 1, 1920) 24kHz 80ms AI出力音声波形
    text_piece: str  # この80msフレームで発声されたAI本編テキスト断片
    is_muted: bool  # AI出力が無音かどうか
    is_backchannel_frame: bool = False  # このフレームが相槌オーバーラップ音声かどうか
    barge_in_triggered: bool = False  # ユーザーの割り込みによってAI発話が即時停止されたか
    backchannel_triggered: bool = False  # 相槌オーバーラップが発火したか
    backchannel_text: Optional[str] = None  # 発火したAI相槌テキスト (UI表示・ログ用)
    user_backchannel_text: Optional[str] = None  # AI発話中に検知された聞き手ユーザーの相槌テキスト
    recognized_user_text: Optional[str] = None  # 確定したユーザー発話テキスト
    user_paralinguistics: Optional[ParalinguisticFeatures] = None  # 抽出されたユーザーの感情・話し方特徴
    ai_style_directive: Optional[SpeechStyleDirective] = None  # AI応答に適用された感情・話速スタイル
    dispatched_tool_call: Optional[str] = None  # 裏スレッドへディスパッチされたツール呼び出しJSON


class RealtimeFullDuplexEngine:
    """
    完全学習フリー・モジュラー全二重 (Full-Duplex) 音声対話エンジン.
    - 耳 (`StreamingEar`): 80ms VAD + 160ms Barge-in検知 + Faster-Whisper ASR + パラ言語 (F0/話速/声量/抑揚) 抽出
    - 脳 (`BaseLLMBackend`): 任意の既存LLM (HuggingFace / llama.cpp GGUF / OpenAI互換) を再学習ゼロでプラグイン
    - 声帯 (`BaseZeroShotTTSBackend` + `StreamingVocalCordBuffer`): Irodori-TTS 等による任意参照音声のゼロショットクローン、
      相槌・フィラーの事前プリウォームキャッシュ、文節ストリーミング合成、および Barge-in 時の発声済み文字同期
    - ツール (`AsyncToolExecutor`): ハイブリッド・フィラー発話＋非同期バックグラウンド実行
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        llm_backend: Optional[BaseLLMBackend] = None,
        tts_backend: Optional[BaseZeroShotTTSBackend] = None,
        tool_executor: Optional[AsyncToolExecutor] = None,
        device: Optional[torch.device] = None,
    ):
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.llm_backend = llm_backend or create_llm_backend(config)
        self.tts_backend = tts_backend or create_tts_backend(config)
        self.tool_executor = tool_executor or AsyncToolExecutor()
        self.turn_gate = System1TurnGate(config=config)
        if config.asr_backend == "sensevoice":
            self.shared_asr: Any = SenseVoiceASRExtractor(
                model_dir=config.sensevoice_model_dir,
                num_threads=config.sensevoice_num_threads,
                language=config.asr_language,
            )
        else:
            self.shared_asr = WhisperTimestampExtractor(
                model_size=config.asr_model_size,
                device=config.asr_device,
                compute_type=config.asr_compute_type,
                cpu_threads=config.asr_cpu_threads,
                language=config.asr_language,
            )
            # 起動時にWhisperを1回実波形ウォームアップしてセッション開始後の初回ロード遅延をゼロにする
            _ = self.shared_asr.transcribe_waveform(
                torch.randn(1, 1, config.sample_rate // 2) * 0.02,
                sample_rate=config.sample_rate,
            )

        self.yamnet_gate: Optional[YamnetAudioGate] = (
            YamnetAudioGate(
                model_path=config.yamnet_model_path,
                labels_path=config.yamnet_labels_path,
                speech_threshold=config.yamnet_speech_threshold,
            )
            if config.enable_yamnet_gate
            else None
        )
        self.acoustic_turn: Optional[AcousticTurnPredictor] = (
            AcousticTurnPredictor(
                cpc_model_path=config.vap_cpc_model_path,
                smart_turn_model_path=config.smart_turn_model_path,
                frame_hz=config.vap_frame_hz,
                context_len_sec=config.vap_context_len_sec,
                smart_turn_num_threads=config.smart_turn_num_threads,
                vap_eot_threshold=config.vap_eot_threshold,
                vap_bc_threshold=config.vap_bc_threshold,
                smart_turn_threshold=config.smart_turn_threshold,
            )
            if config.turn_predictor_backend == "vap_smart_turn"
            else None
        )

        self.frame_duration_sec = config.frame_duration_sec  # 0.080s
        self.samples_per_frame = config.samples_per_frame  # 1920 samples @ 24kHz

    def start_session(
        self,
        persona_prompt: str = "あなたは明るく親しみやすい標準語を話すAIアシスタント『アイ』です。自然なテンポで相槌を打ち、わかりやすく丁寧に応答します。",
        speaker_id: Optional[str] = None,
        ref_wav_path: Optional[Union[str, Path]] = None,
        ref_audio_waveform: Optional[torch.Tensor] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        prewarm_phrases: Optional[bool] = None,
    ) -> SessionContext:
        """
        新しい全二重セッションを開始し、指定された参照音声 (またはプリセット話者) で
        相槌・待機フィラー音声をプリウォーム合成する.
        """
        spk_profile = SpeakerProfile.from_reference(
            speaker_id=speaker_id or self.config.default_speaker_id,
            ref_wav_path=ref_wav_path,
            ref_waveform=ref_audio_waveform,
            sample_rate=self.config.sample_rate,
        )

        do_prewarm = self.config.prewarm_phrases_on_start if prewarm_phrases is None else bool(prewarm_phrases)
        if do_prewarm and (self.config.filler_phrases or self.config.turn_predictor_backend == "vap_smart_turn"):
            filler_items = [(p, 1.0) for p in self.config.filler_phrases]
            if self.config.turn_predictor_backend == "vap_smart_turn":
                filler_items.extend([("うん。", 1.0), ("なるほど。", 1.0), ("はい。", 1.0)])
            self.tts_backend.prewarm_phrases(speaker=spk_profile, phrases=filler_items)

        if (
            do_prewarm
            and self.config.enable_dynamic_backchannel
            and getattr(self.config, "enable_backchannel_prewarm", False)
        ):
            # 明示的にプリウォーム有効時のみ補助接続で基本相槌を事前生成 (既定はFalse=毎回ライブ動的合成)
            is_polite = ("執事" in persona_prompt) or ("敬語" in persona_prompt)
            core_bcs = (
                [("👌はい", 1.0), ("👌ええ", 1.0), ("🤔なるほど", 1.0), ("👌左様ですか", 1.0)]
                if is_polite
                else [("😊うん", 1.0), ("👌はい", 1.0), ("😆へぇ〜", 0.95), ("🫶そっかぁ", 1.10), ("🤔なるほど", 1.0)]
            )

            def _bg_bc_warm() -> None:
                for txt, d_sc in core_bcs:
                    try:
                        self.tts_backend.synthesize_clause(
                            text=txt,
                            speaker=spk_profile,
                            style=SpeechStyleDirective(duration_scale=d_sc, gain=1.0),
                            num_steps=self.config.first_clause_irodori_steps,
                            use_cache=True,
                            background=True,
                        )
                    except Exception:
                        pass

            Thread(target=_bg_bc_warm, daemon=True, name="bg_bc_prewarm").start()

        active_tools = list(tools) if tools is not None else self.tool_executor.get_tool_schemas()
        sys_prompt = build_duplex_system_prompt(
            persona_prompt=persona_prompt,
            tools=active_tools,
            enable_paralinguistic_bridge=self.config.enable_paralinguistic_bridge,
            enable_kana_reading_assist=self.config.enable_kana_reading_assist,
        )

        if self.acoustic_turn is not None:
            self.acoustic_turn.reset()

        ear = StreamingEar(config=self.config, asr_extractor=self.shared_asr)
        vocal_buf = StreamingVocalCordBuffer(config=self.config)
        spec_bc_mgr = SpeculativeBackchannelManager(
            config=self.config,
            llm_backend=self.llm_backend,
            tts_backend=self.tts_backend,
            turn_gate=self.turn_gate,
        )

        session = SessionContext(
            persona_prompt=persona_prompt,
            speaker_profile=spk_profile,
            ear=ear,
            vocal_buffer=vocal_buf,
            messages=[{"role": "system", "content": sys_prompt}],
            tools=active_tools,
            spec_bc_manager=spec_bc_mgr,
        )
        self._warm_session_kv_async(session)
        return session

    def _warm_session_kv_async(self, session: SessionContext) -> None:
        if not self.config.enable_llm_kv_prefill or self.config.llm_backend == "mock":
            return
        msgs_snap = [dict(m) for m in session.messages]
        Thread(
            target=lambda: self.llm_backend.warm_kv_prefix(msgs_snap),
            daemon=True,
            name="kv_prefill_warm",
        ).start()

    @staticmethod
    def _compute_anchored_turn_style(
        utt_para: ParalinguisticFeatures,
        last_bc: Optional[BackchannelDecision],
    ) -> Tuple[SpeechStyleDirective, str, str]:
        """直前に打った相槌の声色・話速から本編第1文節へのトーン慣性ブリッジを算出する."""
        base_style = SpeechStyleDirective.from_name(utt_para.recommended_ai_style)
        if last_bc is None:
            return base_style, "", ""

        bc_style_name = last_bc.style.style
        rec_name = base_style.style
        if bc_style_name in ("gentle", "empathetic") and rec_name == "cheerful":
            anchored_name = "calm"
        elif bc_style_name == "cheerful" and rec_name in ("gentle", "empathetic"):
            anchored_name = "natural"
        else:
            anchored_name = rec_name

        anchored_base = SpeechStyleDirective.from_name(anchored_name)
        blended_scale = round(
            0.55 * float(last_bc.style.duration_scale) + 0.45 * float(anchored_base.duration_scale),
            3,
        )
        anchored_style = SpeechStyleDirective(
            style=anchored_name,
            duration_scale=blended_scale,
            pause_after_sec=anchored_base.pause_after_sec,
            gain=anchored_base.gain,
        )
        emoji_map = {
            "gentle": "🫶",
            "empathetic": "🫶",
            "cheerful": "😊",
            "calm": "🤔",
            "natural": "",
        }
        first_clause_emoji = emoji_map.get(anchored_name, "")
        if anchored_name == bc_style_name and last_bc.emoji in ("🫶", "😥", "🤔", "😊", "😆"):
            first_clause_emoji = last_bc.emoji

        tone_desc_map = {
            "gentle": "しっとり落ち着いた寄り添い",
            "empathetic": "優しく寄り添う共感",
            "cheerful": "明るく温かな共感",
            "calm": "落ち着いた傾聴",
            "natural": "穏やかで自然な調子",
        }
        tone_desc = tone_desc_map.get(bc_style_name, "自然な調子")
        bc_spoken = last_bc.spoken_text or last_bc.text
        llm_tone_note = (
            f"[直前のあなたの相槌: 「{bc_spoken}」(声のトーン: {tone_desc} / {bc_style_name}) "
            f"— 同じ相槌の繰り返しや急なテンション変化は避け、このトーンのまま自然に本題へ繋げてください]"
        )
        return anchored_style, first_clause_emoji, llm_tone_note

    def _launch_llm_tts_worker(
        self,
        session: SessionContext,
        default_style: SpeechStyleDirective,
        allow_tool_calls: bool,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        asr_wait_ms: float = 0.0,
        record_latency: bool = True,
        thread_name: str = "duplex_llm_tts_stream",
        first_clause_tone_emoji: str = "",
    ) -> Tuple[Event, Dict[str, Any]]:
        """LLM文節ストリーム→TTS合成→声帯バッファ投入を行うバックグラウンドワーカーを起動する."""
        session.generation_epoch += 1
        my_epoch = session.generation_epoch

        first_clause_ready = Event()
        state_holder: Dict[str, Any] = {
            "chosen_style": default_style,
            "dispatched_json": None,
            "llm_first_clause_ms": 0.0,
            "tts_first_clause_ms": 0.0,
        }
        messages_snapshot = [dict(m) for m in session.messages]
        session.messages.append({"role": "assistant", "content": ""})
        assistant_msg_idx = len(session.messages) - 1

        def _bg_worker() -> None:
            t_start = time.perf_counter()
            clauses_emitted: List[str] = []
            chosen_style = default_style
            latency_logged = False

            def _record_first_ready_latency() -> None:
                nonlocal latency_logged
                if latency_logged or not record_latency or session.generation_epoch != my_epoch:
                    return
                latency_logged = True
                first_ready_ms = (time.perf_counter() - t_start) * 1000.0
                session.turn_latency_logs.append(
                    {
                        "asr_wait_ms": round(asr_wait_ms, 1),
                        "llm_first_clause_ms": round(float(state_holder["llm_first_clause_ms"]), 1),
                        "tts_first_clause_ms": round(float(state_holder["tts_first_clause_ms"]), 1),
                        "total_ttfa_ms": round(asr_wait_ms + first_ready_ms, 1),
                    }
                )

            def _emit_filler_if_needed() -> None:
                if clauses_emitted or not self.config.filler_phrases or session.generation_epoch != my_epoch:
                    return
                state_holder["llm_first_clause_ms"] = (time.perf_counter() - t_start) * 1000.0
                filler_txt = self.config.filler_phrases[
                    session.filler_count % len(self.config.filler_phrases)
                ]
                session.filler_count += 1
                clauses_emitted.append(filler_txt)
                session.current_planned_assistant_text = "".join(clauses_emitted).strip()
                session.messages[assistant_msg_idx]["content"] = session.current_planned_assistant_text
                t_tts0 = time.perf_counter()
                f_wav = self.tts_backend.synthesize_clause(
                    text=filler_txt,
                    speaker=session.speaker_profile,
                    style=SpeechStyleDirective(style="natural"),
                    num_steps=self.config.irodori_steps,
                )
                if session.generation_epoch != my_epoch:
                    return
                state_holder["tts_first_clause_ms"] = (time.perf_counter() - t_tts0) * 1000.0
                session.vocal_buffer.enqueue_clause_waveform(
                    waveform_24k=f_wav,
                    text=filler_txt,
                    pause_after_sec=0.18,
                    is_filler=True,
                )
                _record_first_ready_latency()
                first_clause_ready.set()

            try:
                for ev in self.llm_backend.stream_duplex_events(
                    messages=messages_snapshot,
                    default_style=chosen_style,
                    temperature=self.config.llm_temperature,
                    max_new_tokens=self.config.max_new_tokens,
                    first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                    second_clause_min_comma_len=self.config.second_clause_min_comma_len,
                    comma_pause_after_sec=self.config.comma_pause_after_sec,
                    tools=session.tools if allow_tool_calls and session.tools else None,
                ):
                    if session.generation_epoch != my_epoch:
                        break

                    if ev.kind == "clause" and ev.text:
                        is_first = len(clauses_emitted) == 0
                        if is_first:
                            state_holder["llm_first_clause_ms"] = (time.perf_counter() - t_start) * 1000.0
                        chosen_style = ev.style
                        state_holder["chosen_style"] = chosen_style
                        clauses_emitted.append(ev.text)
                        session.current_planned_assistant_text = "".join(clauses_emitted).strip()
                        session.messages[assistant_msg_idx]["content"] = session.current_planned_assistant_text

                        t_tts0 = time.perf_counter()
                        steps_to_use = (
                            self.config.first_clause_irodori_steps
                            if is_first
                            else self.config.irodori_steps
                        )
                        synth_text = (
                            f"{first_clause_tone_emoji}{ev.text}"
                            if (is_first and first_clause_tone_emoji)
                            else ev.text
                        )
                        first_chunk_emitted = False
                        for chunk_wav, is_final in self.tts_backend.stream_clause(
                            text=synth_text,
                            speaker=session.speaker_profile,
                            style=ev.style,
                            num_steps=steps_to_use,
                            cancel_fn=lambda: session.generation_epoch != my_epoch,
                        ):
                            if session.generation_epoch != my_epoch:
                                break
                            if chunk_wav.numel() == 0 and (not is_final or not first_chunk_emitted):
                                continue
                            if is_first and not first_chunk_emitted:
                                state_holder["tts_first_clause_ms"] = (time.perf_counter() - t_tts0) * 1000.0
                            session.vocal_buffer.enqueue_clause_waveform(
                                waveform_24k=chunk_wav,
                                text=(ev.text if not first_chunk_emitted else ""),
                                pause_after_sec=(ev.style.pause_after_sec if is_final else 0.0),
                                seam_already_crossfaded=((not is_final) or first_chunk_emitted),
                            )
                            first_chunk_emitted = True
                            if is_first:
                                _record_first_ready_latency()
                                first_clause_ready.set()
                        if session.generation_epoch != my_epoch:
                            break

                    elif allow_tool_calls and ev.kind == "tool_call_start":
                        _emit_filler_if_needed()

                    elif allow_tool_calls and ev.kind == "tool_call" and ev.tool_name:
                        _emit_filler_if_needed()
                        if session.generation_epoch != my_epoch:
                            break
                        call_obj = {"name": ev.tool_name, "arguments": ev.tool_arguments or {}}
                        dispatched_json = json.dumps(call_obj, ensure_ascii=False)
                        state_holder["dispatched_json"] = dispatched_json
                        session.pending_dispatched_tools.put(dispatched_json)
                        session.waiting_for_tool_result = True
                        hist_text = f"{session.current_planned_assistant_text} <tool_call>{dispatched_json}</tool_call>".strip()
                        session.messages[assistant_msg_idx]["content"] = hist_text
                        self.tool_executor.dispatch(
                            tool_name=ev.tool_name,
                            arguments=ev.tool_arguments or {},
                            result_queue=session.tool_result_queue,
                            on_complete=on_tool_complete,
                            epoch=my_epoch,
                        )
                        _record_first_ready_latency()
                        first_clause_ready.set()
                        break
            finally:
                first_clause_ready.set()
                if session.generation_epoch == my_epoch and clauses_emitted:
                    self._warm_session_kv_async(session)

        bg_thread = Thread(target=_bg_worker, daemon=True, name=thread_name)
        session.active_gen_thread = bg_thread
        bg_thread.start()
        return first_clause_ready, state_holder

    def _maybe_launch_speculative_turn_prefetch(
        self,
        session: SessionContext,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        force_fresh_asr: bool = False,
    ) -> None:
        """
        EoT確定前の無音初期 (既定 320ms) で先行ASRテキストが得られていれば、
        音声出力や履歴を一切変更せずに裏スレッドで本編LLM+TTSの先行合成を開始する.
        ユーザーが話し続けた場合はゼロコストで無音破棄し、EoT確定時は完成済み音声を 0ms 即時再生する.
        """
        if not getattr(self.config, "enable_speculative_turn_prefetch", True):
            return
        if self.config.llm_backend == "mock":
            return
        # 160ms無音時点で起動された最新先行ASRが完了してから1回だけ正確に先行合成を開始する (古い途中テキストでの無駄打ち防止)
        if not force_fresh_asr and not session.ear.has_fresh_speculative_asr:
            return
        partial = session.ear.latest_partial_text.strip()
        norm_p = _norm_utt_text(partial)
        if len(norm_p) < 3:
            return
        if is_continuation_utterance_text(partial) or is_hesitation_filler_text(partial):
            return

        if session.spec_turn_draft is not None:
            if not session.spec_turn_draft.aborted and session.spec_turn_draft.source_norm == norm_p:
                return
            session.spec_turn_draft.abort()
            session.spec_turn_draft = None

        snap_wav = session.ear.snapshot_utterance_audio()
        para = (
            session.ear.prosody.analyze(snap_wav, partial)
            if snap_wav is not None and snap_wav.numel() > 0
            else ParalinguisticFeatures()
        )
        prov_input = (
            f"{para.to_prompt_tag()}\nユーザー発話: {partial}"
            if self.config.enable_paralinguistic_bridge
            else partial
        )
        rec_style, first_clause_tone_emoji, llm_tone_note = self._compute_anchored_turn_style(
            para,
            session.last_bc_decision,
        )
        if llm_tone_note:
            prov_input += f"\n{llm_tone_note}"
        elif session.last_bc_active_frames != -1:
            prov_input += (
                f"\n[直前相槌済み: {session.last_bc_text} — 同じ相槌・感嘆の重複は避け、自然に本題へ繋げて簡潔に応答してください]"
            )
        if session.pending_listener_reactions:
            reactions_str = " / ".join(session.pending_listener_reactions[-3:])
            prov_input += f"\n[AI前回発話中のユーザー反応: 「{reactions_str}」]"

        messages_snapshot = [dict(m) for m in session.messages] + [{"role": "user", "content": prov_input}]
        draft = _SpeculativeTurnDraft(
            source_norm=norm_p,
            t_start=time.perf_counter(),
            chosen_style=rec_style,
        )
        session.spec_turn_draft = draft

        def _draft_worker() -> None:
            clauses_emitted: List[str] = []

            def _record_commit_latency_if_needed() -> None:
                if draft.latency_logged or draft.aborted or not draft.committed:
                    return
                if session.generation_epoch != draft.committed_epoch:
                    return
                draft.latency_logged = True
                post_eot_ms = max(0.0, (time.perf_counter() - draft.t_commit) * 1000.0)
                session.turn_latency_logs.append(
                    {
                        "asr_wait_ms": round(draft.asr_wait_ms, 1),
                        "llm_first_clause_ms": round(draft.llm_first_clause_ms, 1),
                        "tts_first_clause_ms": round(draft.tts_first_clause_ms, 1),
                        "total_ttfa_ms": round(draft.asr_wait_ms + post_eot_ms, 1),
                    }
                )

            def _stage_or_emit_filler() -> None:
                if clauses_emitted or not self.config.filler_phrases or draft.aborted:
                    return
                draft.llm_first_clause_ms = (time.perf_counter() - draft.t_start) * 1000.0
                filler_txt = self.config.filler_phrases[session.filler_count % len(self.config.filler_phrases)]
                t_tts0 = time.perf_counter()
                f_wav = self.tts_backend.synthesize_clause(
                    text=filler_txt,
                    speaker=session.speaker_profile,
                    style=SpeechStyleDirective(style="natural"),
                    num_steps=self.config.irodori_steps,
                )
                draft.tts_first_clause_ms = (time.perf_counter() - t_tts0) * 1000.0
                with draft.lock:
                    if draft.aborted:
                        return
                    clauses_emitted.append(filler_txt)
                    draft.planned_text = "".join(clauses_emitted).strip()
                    if draft.committed and session.generation_epoch == draft.committed_epoch:
                        session.filler_count += 1
                        session.current_planned_assistant_text = draft.planned_text
                        session.messages[draft.assistant_msg_idx]["content"] = draft.planned_text
                        session.vocal_buffer.enqueue_clause_waveform(
                            waveform_24k=f_wav,
                            text=filler_txt,
                            pause_after_sec=0.18,
                            is_filler=True,
                        )
                        _record_commit_latency_if_needed()
                    else:
                        draft.staged_clauses.append((f_wav, filler_txt, 0.18, True, False))
                    draft.first_clause_ready.set()

            try:
                for ev in self.llm_backend.stream_duplex_events(
                    messages=messages_snapshot,
                    default_style=rec_style,
                    temperature=self.config.llm_temperature,
                    max_new_tokens=self.config.max_new_tokens,
                    first_clause_min_comma_len=self.config.first_clause_min_comma_len,
                    second_clause_min_comma_len=self.config.second_clause_min_comma_len,
                    comma_pause_after_sec=self.config.comma_pause_after_sec,
                    tools=session.tools if session.tools else None,
                ):
                    if draft.aborted:
                        break
                    if draft.committed and session.generation_epoch != draft.committed_epoch:
                        break

                    if ev.kind == "clause" and ev.text:
                        is_first = len(clauses_emitted) == 0
                        if is_first:
                            draft.llm_first_clause_ms = (time.perf_counter() - draft.t_start) * 1000.0
                        t_tts0 = time.perf_counter()
                        steps_to_use = (
                            self.config.first_clause_irodori_steps if is_first else self.config.irodori_steps
                        )
                        synth_text = (
                            f"{first_clause_tone_emoji}{ev.text}"
                            if (is_first and first_clause_tone_emoji)
                            else ev.text
                        )
                        first_chunk_emitted = False
                        for chunk_wav, is_final in self.tts_backend.stream_clause(
                            text=synth_text,
                            speaker=session.speaker_profile,
                            style=ev.style,
                            num_steps=steps_to_use,
                            cancel_fn=lambda: draft.aborted or (
                                draft.committed and session.generation_epoch != draft.committed_epoch
                            ),
                        ):
                            if draft.aborted:
                                break
                            if draft.committed and session.generation_epoch != draft.committed_epoch:
                                break
                            if chunk_wav.numel() == 0 and (not is_final or not first_chunk_emitted):
                                continue
                            if is_first and not first_chunk_emitted:
                                draft.tts_first_clause_ms = (time.perf_counter() - t_tts0) * 1000.0
                            with draft.lock:
                                if draft.aborted:
                                    break
                                draft.chosen_style = ev.style
                                if not first_chunk_emitted:
                                    clauses_emitted.append(ev.text)
                                    draft.planned_text = "".join(clauses_emitted).strip()
                                chunk_txt = ev.text if not first_chunk_emitted else ""
                                chunk_pause = ev.style.pause_after_sec if is_final else 0.0
                                seam_ola = (not is_final) or first_chunk_emitted
                                if draft.committed and session.generation_epoch == draft.committed_epoch:
                                    session.current_planned_assistant_text = draft.planned_text
                                    session.messages[draft.assistant_msg_idx]["content"] = draft.planned_text
                                    session.vocal_buffer.enqueue_clause_waveform(
                                        waveform_24k=chunk_wav,
                                        text=chunk_txt,
                                        pause_after_sec=chunk_pause,
                                        seam_already_crossfaded=seam_ola,
                                    )
                                    if is_first and not first_chunk_emitted:
                                        _record_commit_latency_if_needed()
                                else:
                                    draft.staged_clauses.append((chunk_wav, chunk_txt, chunk_pause, False, seam_ola))
                                first_chunk_emitted = True
                                if is_first:
                                    draft.first_clause_ready.set()

                    elif ev.kind == "tool_call_start":
                        _stage_or_emit_filler()

                    elif ev.kind == "tool_call" and ev.tool_name:
                        _stage_or_emit_filler()
                        call_obj = {"name": ev.tool_name, "arguments": ev.tool_arguments or {}}
                        disp_json = json.dumps(call_obj, ensure_ascii=False)
                        with draft.lock:
                            if draft.aborted:
                                break
                            draft.dispatched_json = disp_json
                            hist_text = f"{draft.planned_text} <tool_call>{disp_json}</tool_call>".strip()
                            if draft.committed and session.generation_epoch == draft.committed_epoch:
                                session.pending_dispatched_tools.put(disp_json)
                                session.waiting_for_tool_result = True
                                session.messages[draft.assistant_msg_idx]["content"] = hist_text
                                self.tool_executor.dispatch(
                                    tool_name=ev.tool_name,
                                    arguments=ev.tool_arguments or {},
                                    result_queue=session.tool_result_queue,
                                    on_complete=on_tool_complete,
                                    epoch=draft.committed_epoch,
                                )
                                _record_commit_latency_if_needed()
                            else:
                                draft.staged_tool = (
                                    ev.tool_name,
                                    ev.tool_arguments or {},
                                    disp_json,
                                    hist_text,
                                )
                            draft.first_clause_ready.set()
                        break
            finally:
                draft.first_clause_ready.set()
                if draft.committed and not draft.aborted and session.generation_epoch == draft.committed_epoch and clauses_emitted:
                    self._warm_session_kv_async(session)

        th = Thread(target=_draft_worker, daemon=True, name="spec_turn_prefetch")
        draft.worker_thread = th
        th.start()

    def _commit_speculative_draft(
        self,
        session: SessionContext,
        draft: _SpeculativeTurnDraft,
        asr_wait_ms: float,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        block_on_generation: bool = False,
    ) -> Tuple[Optional[SpeechStyleDirective], Optional[str]]:
        """EoT確定時にテキストが一致した先行合成ドラフトを 0ms で本編声帯バッファへコミットする."""
        if session.active_gen_thread is not None and session.active_gen_thread.is_alive():
            session.generation_epoch += 1
        session.vocal_buffer.start_new_assistant_turn()
        session.current_planned_assistant_text = ""
        session.generation_epoch += 1
        my_epoch = session.generation_epoch

        session.messages.append({"role": "assistant", "content": ""})
        assistant_msg_idx = len(session.messages) - 1

        with draft.lock:
            draft.committed = True
            draft.committed_epoch = my_epoch
            draft.assistant_msg_idx = assistant_msg_idx
            draft.t_commit = time.perf_counter()
            draft.asr_wait_ms = asr_wait_ms
            session.active_gen_thread = draft.worker_thread
            session.current_planned_assistant_text = draft.planned_text
            session.messages[assistant_msg_idx]["content"] = draft.planned_text

            had_staged_audio = len(draft.staged_clauses) > 0
            for wav, txt, pause_s, is_fill, seam_ola in draft.staged_clauses:
                if is_fill:
                    session.filler_count += 1
                session.vocal_buffer.enqueue_clause_waveform(
                    waveform_24k=wav,
                    text=txt,
                    pause_after_sec=pause_s,
                    is_filler=is_fill,
                    seam_already_crossfaded=seam_ola,
                )
            draft.staged_clauses.clear()

            if draft.staged_tool is not None:
                t_name, t_args, disp_json, hist_text = draft.staged_tool
                draft.staged_tool = None
                session.pending_dispatched_tools.put(disp_json)
                session.waiting_for_tool_result = True
                session.messages[assistant_msg_idx]["content"] = hist_text
                self.tool_executor.dispatch(
                    tool_name=t_name,
                    arguments=t_args,
                    result_queue=session.tool_result_queue,
                    on_complete=on_tool_complete,
                    epoch=my_epoch,
                )
                had_staged_audio = True

            if had_staged_audio and not draft.latency_logged:
                draft.latency_logged = True
                session.turn_latency_logs.append(
                    {
                        "asr_wait_ms": round(asr_wait_ms, 1),
                        "llm_first_clause_ms": round(draft.llm_first_clause_ms, 1),
                        "tts_first_clause_ms": round(draft.tts_first_clause_ms, 1),
                        "total_ttfa_ms": round(asr_wait_ms + 0.1, 1),
                    }
                )

        if block_on_generation:
            draft.first_clause_ready.wait(timeout=15.0)
        return draft.chosen_style, draft.dispatched_json

    def _consume_llm_turn_into_vocal_buffer(
        self,
        session: SessionContext,
        default_style: Optional[SpeechStyleDirective] = None,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        asr_wait_ms: float = 0.0,
        block_on_generation: bool = False,
        first_clause_tone_emoji: str = "",
    ) -> Tuple[Optional[SpeechStyleDirective], Optional[str]]:
        """
        LLM→TTS 非同期ストリーミングパイプラインを起動する.
        - リアルタイム対話 (`block_on_generation=False`): 80ms フレームループを一切止めずに即時復帰し、
          第1文節の合成が完了したフレームから自然に発声を開始する（マイク滞留・冒頭欠け防止）.
        - オフライン高速一括検証 (`block_on_generation=True`): 第1文節の合成完了まで待機してから復帰する.
        """
        if session.active_gen_thread is not None and session.active_gen_thread.is_alive():
            session.generation_epoch += 1
            if block_on_generation:
                session.active_gen_thread.join(timeout=0.5)

        session.vocal_buffer.start_new_assistant_turn()
        session.current_planned_assistant_text = ""

        chosen_default = default_style or SpeechStyleDirective()
        first_clause_ready, state_holder = self._launch_llm_tts_worker(
            session=session,
            default_style=chosen_default,
            allow_tool_calls=True,
            on_tool_complete=on_tool_complete,
            asr_wait_ms=asr_wait_ms,
            record_latency=True,
            thread_name="duplex_llm_tts_stream",
            first_clause_tone_emoji=first_clause_tone_emoji,
        )

        if block_on_generation:
            first_clause_ready.wait(timeout=15.0)
            return state_holder["chosen_style"], state_holder["dispatched_json"]
        return chosen_default, None

    def _poll_completed_tool_results(
        self,
        session: SessionContext,
    ) -> Optional[SpeechStyleDirective]:
        """バックグラウンドで完了したツール結果があれば非同期スレッドでLLMへ注入し、フィラー再生の裏で最終回答を合成する."""
        if session.active_gen_thread is not None and session.active_gen_thread.is_alive():
            return None

        raw_items: List[CompletedToolResult] = []
        while True:
            try:
                raw_items.append(session.tool_result_queue.get_nowait())
            except Empty:
                break

        if not raw_items:
            return None

        # Barge-in やリセットで無効化された過去エポックの古いツール結果は破棄する
        valid_list = [it for it in raw_items if it.epoch == session.generation_epoch]
        if not valid_list:
            session.waiting_for_tool_result = False
            return None

        # ユーザーがまさに追加発話・訂正発話中であれば発話完了まで結果注入を保留して被りを防ぐ
        if session.ear.active_speech_frames >= 2:
            for it in valid_list:
                session.tool_result_queue.put(it)
            return None

        session.waiting_for_tool_result = False
        for item in valid_list:
            payload = json.dumps(
                {"name": item.tool_name, "result": item.result},
                ensure_ascii=False,
            )
            session.messages.append(
                {
                    "role": "user",
                    "content": f"[TOOL_RESULT] {payload}\n上記のツール実行結果をもとに、ユーザーへ自然な話し言葉で回答してください。",
                }
            )

        chosen_style = SpeechStyleDirective()
        self._launch_llm_tts_worker(
            session=session,
            default_style=chosen_style,
            allow_tool_calls=False,
            record_latency=False,
            thread_name="duplex_tool_followup",
        )
        return chosen_style

    def step_waveform(
        self,
        session: SessionContext,
        user_pcm_frame: torch.Tensor,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
        block_on_generation: bool = False,
    ) -> FrameStepResult:
        """
        80ms (1,920サンプル @ 24kHz) のユーザーマイク波形を1フレーム処理し、
        対応する 80ms のAI出力波形と全二重イベント情報を返す.
        """
        idx = session.frame_index
        session.frame_index += 1

        # 1. バックグラウンドのツール完了結果ポーリング
        applied_style = self._poll_completed_tool_results(session)

        # 2. 耳モジュールで 80ms フレームの VAD / Barge-in / 発話完了判定
        # 相槌クリップ再生中はユーザー自身のターン継続中なので本編発声中 (または本編生成中) のみを AI ターンとみなす
        ai_turn_active = session.vocal_buffer.is_speaking_turn or (
            session.active_gen_thread is not None and session.active_gen_thread.is_alive()
        )
        ear_ev = session.ear.step_frame(
            user_pcm_frame=user_pcm_frame,
            ai_is_speaking=ai_turn_active,
        )

        vap_state = None
        if self.acoustic_turn is not None:
            prev_ai = (
                session.last_ai_pcm_frame
                if session.last_ai_pcm_frame is not None
                else torch.zeros_like(user_pcm_frame.detach().cpu().float().view(-1))
            )
            vap_state = self.acoustic_turn.step_audio_24k(
                user_frame_24k=user_pcm_frame,
                ai_frame_24k=prev_ai,
                sample_rate=self.config.sample_rate,
            )

        # ユーザーが再び話し始めたら EoT 前の投機的本編ドラフトは即座にゼロコスト破棄する
        if ear_ev.is_speech:
            session.last_turn_eval = None
            session.last_turn_eval_active_frames = -1
            if session.spec_turn_draft is not None:
                session.spec_turn_draft.abort()
                session.spec_turn_draft = None

        use_turn_gate = self.config.enable_system1_turn_gate and self.config.llm_backend != "mock"
        use_provisional_barge_in = use_turn_gate or (self.config.asr_backend == "sensevoice")
        user_bc_txt: Optional[str] = None

        # 3. ユーザーの割り込み (Barge-in) 制御
        # AI の文末とユーザー発話の頭が重なった場合も、確定済み重なり発話として認識漏れを防ぐ
        if session.provisional_barge_in_active and not ai_turn_active:
            session.provisional_barge_in_active = False
            session.sv_bargein_checked_frames = 0
            session.vocal_buffer.set_provisional_duck(False)
            if session.ear.active_speech_frames >= self.config.barge_in_trigger_frames:
                session.ear.mark_confirmed_barge_in()

        if ear_ev.trigger_barge_in and ai_turn_active:
            if not use_turn_gate and self.config.asr_backend == "sensevoice" and idx < session.sv_bc_suppress_until_frame:
                session.ear.discard_current_utterance_buffer()
            elif use_provisional_barge_in:
                session.provisional_barge_in_active = True
                session.sv_bargein_checked_frames = 0
                session.vocal_buffer.set_provisional_duck(
                    True, duck_gain=self.config.barge_in_provisional_duck_gain
                )
            else:
                return self._execute_confirmed_barge_in(session=session, idx=idx)

        if session.provisional_barge_in_active and ai_turn_active and session.ear.barge_in_voiced_frames >= 8:
            session.vocal_buffer.set_provisional_duck(True, duck_gain=0.68)

        # 3a-plan1. SenseVoice 240ms + YAMNet 超高速割り込み判定 (System-1不要・相槌誤停止0%)
        if (
            not use_turn_gate
            and self.config.asr_backend == "sensevoice"
            and session.provisional_barge_in_active
            and ai_turn_active
        ):
            fast_frames = max(3, int(round(self.config.sensevoice_bargein_check_ms / 80.0)))
            should_check_sv = (
                (session.ear.active_speech_frames >= fast_frames and session.sv_bargein_checked_frames == 0)
                or (session.ear.active_speech_frames >= fast_frames + 1 and session.sv_bargein_checked_frames == 1)
                or (session.ear.active_speech_frames >= fast_frames + 3 and session.sv_bargein_checked_frames == 2)
                or ear_ev.evaluate_fast_barge_in
                or ear_ev.evaluate_provisional_barge_in
            )
            if should_check_sv:
                snap_bi = session.ear.snapshot_utterance_audio()
                ym_is_speech = True
                if self.yamnet_gate is not None and snap_bi is not None and snap_bi.numel() > 0:
                    ym_res = self.yamnet_gate.classify_waveform_24k(snap_bi, sample_rate=self.config.sample_rate)
                    ym_is_speech = bool(ym_res.get("is_speech", True))
                if not ym_is_speech:
                    session.provisional_barge_in_active = False
                    session.sv_bargein_checked_frames = 0
                    session.vocal_buffer.set_provisional_duck(False)
                    session.ear.discard_current_utterance_buffer()
                    session.turn_gate_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "mode": "yamnet_barge_in_reject",
                            "action": "continue_ai",
                        }
                    )
                else:
                    sv_burst = session.ear.transcribe_current_buffer()
                    ai_ctx = session.vocal_buffer.spoken_assistant_text or session.current_planned_assistant_text
                    if not sv_burst:
                        if session.sv_bargein_checked_frames >= 2 or ear_ev.evaluate_provisional_barge_in:
                            session.provisional_barge_in_active = False
                            session.sv_bargein_checked_frames = 0
                            session.sv_bc_suppress_until_frame = idx + 14
                            session.vocal_buffer.set_provisional_duck(False)
                            session.ear.discard_current_utterance_buffer()
                        else:
                            session.sv_bargein_checked_frames += 1
                    elif is_pure_user_backchannel(sv_burst):
                        session.provisional_barge_in_active = False
                        session.sv_bargein_checked_frames = 0
                        session.sv_bc_suppress_until_frame = idx + 14
                        session.vocal_buffer.set_provisional_duck(False)
                        session.ear.discard_current_utterance_buffer()
                        user_bc_txt = sv_burst
                        session.pending_listener_reactions.append(sv_burst)
                        if len(session.pending_listener_reactions) > 3:
                            session.pending_listener_reactions = session.pending_listener_reactions[-3:]
                        session.user_backchannel_events.append(
                            {
                                "frame_index": idx,
                                "time_sec": round(idx * self.frame_duration_sec, 3),
                                "user_text": sv_burst,
                                "ai_spoken_so_far": ai_ctx[-60:],
                                "gate_mode": "sensevoice_240ms",
                            }
                        )
                    elif has_explicit_barge_in_cue(sv_burst) or (
                        not is_user_backchannel_prefix(sv_burst) and len(_norm_utt_text(sv_burst)) >= 3
                    ):
                        session.turn_gate_events.append(
                            {
                                "frame_index": idx,
                                "time_sec": round(idx * self.frame_duration_sec, 3),
                                "mode": "sensevoice_fast_barge_in",
                                "ai_context": ai_ctx[-60:],
                                "user_text": sv_burst,
                                "action": "barge_in",
                            }
                        )
                        return self._execute_confirmed_barge_in(session=session, idx=idx)
                    elif session.sv_bargein_checked_frames >= 2 or ear_ev.evaluate_provisional_barge_in:
                        session.provisional_barge_in_active = False
                        session.sv_bargein_checked_frames = 0
                        session.sv_bc_suppress_until_frame = idx + 14
                        session.vocal_buffer.set_provisional_duck(False)
                        session.ear.discard_current_utterance_buffer()
                        user_bc_txt = sv_burst
                    else:
                        session.sv_bargein_checked_frames += 1

        # 3a-fast. 極性反転型 720ms 譲り判定 (デフォルト=AI継続: 明確な割り込みキューまたはSystem-1確定時のみ中断)
        if (
            use_turn_gate
            and ear_ev.evaluate_fast_barge_in
            and session.provisional_barge_in_active
            and ai_turn_active
        ):
            fast_burst = session.ear.transcribe_current_buffer(min_avg_logprob=-1.05)
            ai_ctx = session.vocal_buffer.spoken_assistant_text or session.current_planned_assistant_text
            if fast_burst and not is_user_backchannel_prefix(fast_burst):
                if has_explicit_barge_in_cue(fast_burst):
                    session.turn_gate_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "mode": "fast_barge_in_explicit",
                            "ai_context": ai_ctx[-60:],
                            "user_text": fast_burst,
                            "action": "barge_in",
                            "latency_ms": 0.0,
                            "used_ai": False,
                        }
                    )
                    return self._execute_confirmed_barge_in(session=session, idx=idx)

                gate_dec = self.turn_gate.decide_during_ai_speech(
                    ai_spoken_text=ai_ctx,
                    user_text=fast_burst,
                )
                session.turn_gate_events.append(
                    {
                        "frame_index": idx,
                        "time_sec": round(idx * self.frame_duration_sec, 3),
                        "mode": "fast_barge_in_720ms",
                        "ai_context": ai_ctx[-60:],
                        "user_text": fast_burst,
                        "action": gate_dec.action,
                        "latency_ms": gate_dec.latency_ms,
                        "used_ai": gate_dec.used_ai,
                    }
                )
                if gate_dec.action == "barge_in":
                    return self._execute_confirmed_barge_in(session=session, idx=idx)

                session.provisional_barge_in_active = False
                session.vocal_buffer.set_provisional_duck(False)
                session.ear.discard_current_utterance_buffer()
                user_bc_txt = fast_burst
                session.pending_listener_reactions.append(fast_burst)
                if len(session.pending_listener_reactions) > 3:
                    session.pending_listener_reactions = session.pending_listener_reactions[-3:]
                session.user_backchannel_events.append(
                    {
                        "frame_index": idx,
                        "time_sec": round(idx * self.frame_duration_sec, 3),
                        "user_text": fast_burst,
                        "ai_spoken_so_far": ai_ctx[-60:],
                        "gate_latency_ms": gate_dec.latency_ms,
                    }
                )

        if (
            use_turn_gate
            and ear_ev.evaluate_provisional_barge_in
            and session.provisional_barge_in_active
            and ai_turn_active
        ):
            user_burst = session.ear.transcribe_current_buffer(min_avg_logprob=-1.05)
            ai_ctx = session.vocal_buffer.spoken_assistant_text or session.current_planned_assistant_text
            if not user_burst:
                session.provisional_barge_in_active = False
                session.vocal_buffer.set_provisional_duck(False)
                session.ear.discard_current_utterance_buffer()
                session.turn_gate_events.append(
                    {
                        "frame_index": idx,
                        "time_sec": round(idx * self.frame_duration_sec, 3),
                        "mode": "during_ai_speech",
                        "ai_context": ai_ctx[-60:],
                        "user_text": "",
                        "action": "continue_ai",
                        "latency_ms": 0.0,
                        "used_ai": False,
                    }
                )
            else:
                gate_dec = self.turn_gate.decide_during_ai_speech(
                    ai_spoken_text=ai_ctx,
                    user_text=user_burst,
                )
                session.turn_gate_events.append(
                    {
                        "frame_index": idx,
                        "time_sec": round(idx * self.frame_duration_sec, 3),
                        "mode": "during_ai_speech",
                        "ai_context": ai_ctx[-60:],
                        "user_text": user_burst,
                        "action": gate_dec.action,
                        "latency_ms": gate_dec.latency_ms,
                        "used_ai": gate_dec.used_ai,
                    }
                )
                session.provisional_barge_in_active = False
                if gate_dec.action == "continue_ai":
                    # 聞き手側の相槌（「あー」「そうですねぇ」「あ〜、確かに…」等）なのでAI音量を復帰して話し続ける
                    session.vocal_buffer.set_provisional_duck(False)
                    session.ear.discard_current_utterance_buffer()
                    user_bc_txt = user_burst
                    session.pending_listener_reactions.append(user_burst)
                    if len(session.pending_listener_reactions) > 3:
                        session.pending_listener_reactions = session.pending_listener_reactions[-3:]
                    session.user_backchannel_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "user_text": user_burst,
                            "ai_spoken_so_far": ai_ctx[-60:],
                            "gate_latency_ms": gate_dec.latency_ms,
                        }
                    )
                else:
                    return self._execute_confirmed_barge_in(session=session, idx=idx)

        # 3b. ユーザーが発話を再開した場合は、再生中の相槌・短い共感フレーズをソフトダッキングで自然に減衰させる
        if (
            ear_ev.is_speech
            and session.ear.consecutive_speech_frames >= 3
            and session.vocal_buffer.is_playing_backchannel_only
        ):
            session.vocal_buffer.soft_duck_backchannel(
                duck_gain=self.config.backchannel_soft_duck_gain,
            )

        # 3c. 予測ステージング型 Open-Vocabulary 相槌監視 (発話中＋息継ぎ小休止で裏ステージング, 割り込み発話中は抑止)
        in_breath_pause = (
            not ear_ev.is_speech
            and session.ear.active_speech_frames >= self.config.backchannel_spec_start_frames
            and 1 <= session.ear.consecutive_silence_frames <= 4
        )
        if (
            (ear_ev.is_speech or in_breath_pause)
            and session.spec_bc_manager is not None
            and self.acoustic_turn is None
            and self.config.enable_dynamic_backchannel
            and not ai_turn_active
            and not session.provisional_barge_in_active
            and not session.ear.confirmed_barge_in_utterance
            and not session.waiting_for_tool_result
        ):
            session.spec_bc_manager.poll_continuous(
                ear=session.ear,
                speaker_profile=session.speaker_profile,
                persona_prompt=session.persona_prompt,
                messages_snapshot=[dict(m) for m in session.messages[-6:]],
                recent_backchannels=list(session.recent_backchannels),
            )

        # 3c-pre. YAMNet 非言語音ゲート ＋ 80ms無音時点での SenseVoice 先行文字起こしキャッシュ
        yamnet_suppressed = False
        sil_check_target = 1 if self.acoustic_turn is not None else 2
        if (
            not ai_turn_active
            and session.ear.active_speech_frames >= 3
            and (
                session.ear.consecutive_silence_frames == sil_check_target
                or (self.acoustic_turn is not None and session.ear.active_speech_frames == 3 and session.ear.consecutive_silence_frames == 2)
            )
        ):
            snap_idle = session.ear.snapshot_utterance_audio()
            if self.yamnet_gate is not None and snap_idle is not None and snap_idle.numel() > 0:
                ym_idle = self.yamnet_gate.classify_waveform_24k(snap_idle, sample_rate=self.config.sample_rate)
                if not ym_idle.get("is_speech", True):
                    yamnet_suppressed = True
                    session.yamnet_rejected_count += 1
                    session.ear.discard_current_utterance_buffer()
                    session.turn_gate_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "mode": "yamnet_idle_reject",
                            "kind": ym_idle.get("kind"),
                            "events": ym_idle.get("events", [])[:2],
                        }
                    )
            if (
                not yamnet_suppressed
                and self.acoustic_turn is not None
                and self.config.asr_backend == "sensevoice"
                and session.ear.active_speech_frames >= 4
                and session.ear.consecutive_silence_frames == 1
            ):
                fast_warm = session.ear.transcribe_current_buffer()
                if fast_warm.strip():
                    session.ear.latest_partial_text = fast_warm.strip()
                    if (
                        not ai_turn_active
                        and not session.waiting_for_tool_result
                        and (
                            not session.ear.confirmed_barge_in_utterance
                            or len(_norm_utt_text(session.ear.latest_partial_text)) >= 10
                        )
                        and session.ear.active_speech_frames >= 8
                        and is_complete_utterance_text(session.ear.latest_partial_text)
                    ):
                        self._maybe_launch_speculative_turn_prefetch(
                            session=session,
                            on_tool_complete=on_tool_complete,
                            force_fresh_asr=True,
                        )

        # 3d. EoT確定前の投機的ターン先行生成 + 次世代音響EoT早期確定
        just_backchanneled = session.ear.frames_since_last_backchannel <= (
            session.ear.consecutive_silence_frames + 2
        )
        acoustic_completed_utt: Optional[RecognizedUtterance] = None
        if (
            self.acoustic_turn is not None
            and not yamnet_suppressed
            and not ear_ev.is_speech
            and ear_ev.completed_utterance is None
            and not ai_turn_active
            and not session.waiting_for_tool_result
            and session.ear.active_speech_frames >= 4
            and session.ear.consecutive_silence_frames in (2, 3, 4)
        ):
            sil_f = session.ear.consecutive_silence_frames
            bi_starter_hold = (
                session.ear.confirmed_barge_in_utterance
                and len(_norm_utt_text(session.ear.latest_partial_text)) <= 7
            )
            if (
                sil_f >= 3
                and not bi_starter_hold
                and session.last_turn_eval_active_frames == session.ear.active_speech_frames
                and session.last_turn_eval is not None
                and session.last_turn_eval.get("should_prefetch")
                and session.ear.latest_partial_text.strip()
            ):
                acoustic_completed_utt = session.ear.force_finalize_current_utterance()
                session.last_turn_eval = None
                session.last_turn_eval_active_frames = -1
            else:
                if self.config.asr_backend == "sensevoice":
                    fast_partial = session.ear.transcribe_current_buffer()
                    if fast_partial.strip():
                        session.ear.latest_partial_text = fast_partial.strip()
                snap_eot = session.ear.snapshot_utterance_audio()
                if snap_eot is not None and snap_eot.numel() > 0:
                    turn_eval = self.acoustic_turn.evaluate_turn_end(
                        utterance_24k=snap_eot,
                        silence_ms=float(sil_f) * 80.0,
                        partial_text=session.ear.latest_partial_text,
                        sample_rate=self.config.sample_rate,
                    )
                    if session.ear.confirmed_barge_in_utterance and len(_norm_utt_text(session.ear.latest_partial_text)) <= 7:
                        turn_eval["should_commit"] = False
                        turn_eval["should_prefetch"] = False
                    session.last_turn_eval = turn_eval
                    session.last_turn_eval_active_frames = session.ear.active_speech_frames
                    session.acoustic_turn_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "silence_ms": round(float(sil_f) * 80.0, 1),
                            "partial_text": session.ear.latest_partial_text[-40:],
                            **turn_eval,
                        }
                    )
                    if turn_eval["should_prefetch"]:
                        self._maybe_launch_speculative_turn_prefetch(
                            session=session,
                            on_tool_complete=on_tool_complete,
                            force_fresh_asr=(self.config.asr_backend == "sensevoice"),
                        )
                    if turn_eval["should_commit"] and session.ear.latest_partial_text.strip():
                        acoustic_completed_utt = session.ear.force_finalize_current_utterance()
                        session.last_turn_eval = None
                        session.last_turn_eval_active_frames = -1
        elif (
            not yamnet_suppressed
            and not ear_ev.is_speech
            and ear_ev.completed_utterance is None
            and not ai_turn_active
            and not just_backchanneled
            and not session.waiting_for_tool_result
            and session.ear.active_speech_frames >= self.config.speculative_asr_min_speech_frames
            and session.ear.consecutive_silence_frames >= self.config.speculative_turn_prefetch_silence_frames
        ):
            self._maybe_launch_speculative_turn_prefetch(
                session=session,
                on_tool_complete=on_tool_complete,
            )

        # 4. 音響的・韻律的境界 / VAP同期 リリース相槌再生
        backchannel_fired = False
        fired_bc_txt: Optional[str] = None
        if (
            not yamnet_suppressed
            and ear_ev.completed_utterance is None
            and acoustic_completed_utt is None
            and not ear_ev.short_utterance_candidate
            and not session.vocal_buffer.is_speaking
            and not ai_turn_active
            and not session.provisional_barge_in_active
            and not session.ear.confirmed_barge_in_utterance
            and not session.waiting_for_tool_result
            and self.config.enable_dynamic_backchannel
            and session.spec_bc_manager is not None
        ):
            cur_partial_vap = session.ear.latest_partial_text or ""
            raw_vap = cur_partial_vap.strip()
            stripped_vap = raw_vap.rstrip("。、，…ー〜")
            norm_vap_len = len(_norm_utt_text(cur_partial_vap))
            # 単語・格助詞途中 (「ランチに」「和食が」「魅力を」) や時刻表現 (「午後から」) では相槌を打たず、節区切り・接続助詞末尾でのみ打つ
            _bc_pause_tails = (
                "けど", "けれど", "けれども", "のに", "だから", "ますから", "ですから",
                "たから", "いから", "ないから", "てるから", "るから", "ので", "ながら",
                "たり", "し", "て", "で", "んで", "って",
                "ですが", "ますが", "んですが", "のですが", "たが", "だが",
                "てね", "ってね", "てさ", "ってさ", "けどさ", "からさ", "よね",
            )
            has_bc_clause_tail = (
                raw_vap.endswith(("、", "，", "…"))
                or stripped_vap.endswith(_bc_pause_tails)
            )
            is_comp_vap = is_complete_utterance_text(cur_partial_vap)
            is_q_or_topic = is_direct_question_or_command_text(cur_partial_vap) or is_turn_final_or_topic_text(cur_partial_vap)
            sil_cur = session.ear.consecutive_silence_frames
            vap_signal = (
                vap_state is not None
                and vap_state.vap_step_ran
                and (vap_state.p_bc_detect or vap_state.p_bc >= self.config.vap_bc_threshold)
            )
            # Case A: 明確な節区切りポーズ (1..3 frames 無音) + VAP信号 + 接続/節境界末尾
            case_a_pause_bc = (
                sil_cur in (1, 2, 3)
                and session.ear.active_speech_frames >= 14
                and has_bc_clause_tail
                and vap_signal
            )
            # Case B: 長時間の連続発話 (>= 2.88s) 中の韻律谷 + 強いVAP信号 + 接続/節境界
            case_b_long_dip_bc = (
                session.ear.active_speech_frames >= 36
                and session.ear.has_in_speech_prosodic_dip
                and vap_state is not None
                and vap_state.vap_step_ran
                and (vap_state.p_bc_detect or vap_state.p_bc >= max(0.58, self.config.vap_bc_threshold))
                and vap_state.p_now_user >= 0.45
                and not is_comp_vap
                and has_bc_clause_tail
            )
            vap_bc_ready = (
                vap_state is not None
                and norm_vap_len >= 8
                and not is_q_or_topic
                and session.ear.frames_since_last_backchannel >= max(36, self.config.backchannel_cooldown_frames)
                and (case_a_pause_bc or case_b_long_dip_bc)
            )
            prepared = session.spec_bc_manager.pop_ready_on_prosodic_window(session.ear)
            if prepared is None and vap_bc_ready:
                bc_choices = ("うん。", "なるほど。", "はい。")
                bc_phrase = bc_choices[session.backchannel_count % len(bc_choices)]
                bc_wav = self.tts_backend.synthesize_clause(
                    text=bc_phrase,
                    speaker=session.speaker_profile,
                    style=SpeechStyleDirective(style="natural", duration_scale=1.0, gain=0.42),
                    background=True,
                )
                if bc_wav.numel() > 0:
                    session.ear.mark_backchannel_fired()
                    session.backchannel_count += 1
                    session.last_bc_active_frames = session.ear.active_speech_frames
                    session.last_bc_text = bc_phrase
                    session.recent_backchannels.append(bc_phrase)
                    session.vocal_buffer.enqueue_clause_waveform(
                        waveform_24k=bc_wav,
                        text=bc_phrase,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.backchannel_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "partial_text": cur_partial_vap,
                            "p_bc": round(vap_state.p_bc, 4),
                            "selected_phrase": bc_phrase,
                            "spoken_text": bc_phrase,
                            "acquire_status": "vap_bc_synced",
                        }
                    )
                    backchannel_fired = True
                    fired_bc_txt = bc_phrase
            elif prepared is not None and prepared.waveform_24k is not None:
                cur_sil = session.ear.consecutive_silence_frames
                cur_partial = session.ear.latest_partial_text or prepared.partial_text
                # 直接質問・依頼、または明らかな完結文の長い無音 (320ms以上) 時のみ駆け込み相槌を抑止 (Whisper自動「。」は許容)
                if (
                    is_direct_question_or_command_text(cur_partial)
                    or (cur_sil >= 4 and is_complete_utterance_text(cur_partial))
                ):
                    session.suppressed_backchannel_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "partial_text": cur_partial,
                            "reason": "near_eot_or_question",
                        }
                    )
                else:
                    decision = prepared.decision
                    spoken_clean = decision.spoken_text or decision.text
                    live_prosody = prepared.prosody
                    session.ear.mark_backchannel_fired()
                    session.backchannel_count += 1
                    session.last_bc_active_frames = session.ear.active_speech_frames
                    session.last_bc_text = spoken_clean
                    session.last_bc_decision = decision
                    session.recent_backchannels.append(spoken_clean)
                    if len(session.recent_backchannels) > 8:
                        session.recent_backchannels = session.recent_backchannels[-8:]
                    session.vocal_buffer.enqueue_clause_waveform(
                        waveform_24k=prepared.waveform_24k,
                        text=spoken_clean,
                        pause_after_sec=0.0,
                        is_backchannel=True,
                    )
                    session.backchannel_events.append(
                        {
                            "frame_index": idx,
                            "time_sec": round(idx * self.frame_duration_sec, 3),
                            "partial_text": prepared.partial_text,
                            "user_nuance": live_prosody.nuance_label,
                            "f0_delta_st": live_prosody.f0_delta_st,
                            "rms_ratio": live_prosody.rms_ratio,
                            "baseline_calibrated": live_prosody.baseline_calibrated,
                            "category": decision.category,
                            "emoji": decision.emoji,
                            "selected_phrase": decision.text,
                            "spoken_text": spoken_clean,
                            "duration_scale": decision.style.duration_scale,
                            "gain": decision.style.gain,
                            "acquire_status": "prosodic_staged_0ms",
                            "wait_at_pause_ms": 0.0,
                            "spec_asr_ms": prepared.asr_ms,
                            "spec_gate_ms": prepared.gate_ms,
                            "spec_llm_ms": prepared.llm_ms,
                            "spec_tts_ms": prepared.tts_ms,
                            "spec_total_ms": prepared.total_ms,
                        }
                    )
                    backchannel_fired = True
                    fired_bc_txt = spoken_clean

        # 5. ユーザー発話が完了した場合 (短い「うん」「はい」や言い淀み「えーっと」等も System-1 / フォールバックで応答要否を判断)
        rec_user_txt: Optional[str] = None
        rec_para: Optional[ParalinguisticFeatures] = None
        dispatched_tool: Optional[str] = None
        completed_utt = acoustic_completed_utt or ear_ev.completed_utterance
        if completed_utt is not None and yamnet_suppressed:
            completed_utt = None
        if completed_utt is not None and self.yamnet_gate is not None and not completed_utt.text.strip():
            completed_utt = None

        if completed_utt is None and ear_ev.short_utterance_candidate:
            if use_turn_gate:
                short_txt = session.ear.transcribe_current_buffer()
                after_bc = session.last_bc_active_frames != -1
                last_ai_txt = session.last_bc_text if after_bc else self._get_last_assistant_text(session)
                gate_dec = self.turn_gate.decide_user_turn_complete(
                    ai_last_text=last_ai_txt,
                    user_text=short_txt,
                    after_ai_backchannel=after_bc,
                )
                session.turn_gate_events.append(
                    {
                        "frame_index": idx,
                        "time_sec": round(idx * self.frame_duration_sec, 3),
                        "mode": "short_reply_eot",
                        "ai_context": last_ai_txt[-60:],
                        "user_text": short_txt,
                        "action": gate_dec.action,
                        "latency_ms": gate_dec.latency_ms,
                        "used_ai": gate_dec.used_ai,
                    }
                )
                if gate_dec.action == "respond":
                    completed_utt = session.ear.force_finalize_current_utterance()
                elif after_bc or not short_txt.strip() or is_hesitation_filler_text(short_txt):
                    session.ear.discard_current_utterance_buffer()
                else:
                    # AI発話直後の短い返答（「うん！」等）で続きを待った場合は即座に捨てず、後続発話結合または1.44秒無音での確定へ回す
                    session.ear.extend_short_utterance_wait()
            else:
                session.ear.discard_current_utterance_buffer()

        # 言い淀みフィラー単体（「えーっと…」「あのー…」「うーん…」）またはAI相槌直後の短い聞き返し頷き（「うん」等）は待機
        if completed_utt is not None and use_turn_gate and (
            is_hesitation_filler_text(completed_utt.text)
            or (session.last_bc_active_frames != -1 and is_pure_user_backchannel(completed_utt.text))
        ):
            after_bc_flag = session.last_bc_active_frames != -1
            last_ai_txt = session.last_bc_text if after_bc_flag else self._get_last_assistant_text(session)
            gate_dec = self.turn_gate.decide_user_turn_complete(
                ai_last_text=last_ai_txt,
                user_text=completed_utt.text,
                after_ai_backchannel=after_bc_flag,
            )
            session.turn_gate_events.append(
                {
                    "frame_index": idx,
                    "time_sec": round(idx * self.frame_duration_sec, 3),
                    "mode": "hesitation_eot" if is_hesitation_filler_text(completed_utt.text) else "after_bc_eot",
                    "ai_context": last_ai_txt[-60:],
                    "user_text": completed_utt.text,
                    "action": gate_dec.action,
                    "latency_ms": gate_dec.latency_ms,
                    "used_ai": gate_dec.used_ai,
                }
            )
            if gate_dec.action == "wait_user":
                completed_utt = None

        if completed_utt is not None:
            if session.spec_bc_manager is not None:
                session.spec_bc_manager.invalidate()
            utt = completed_utt
            session.recognized_utterances.append(utt)
            rec_user_txt = utt.text
            rec_para = utt.paralinguistics

            formatted_input = utt.format_for_llm(
                include_paralinguistics=self.config.enable_paralinguistic_bridge
            )
            rec_default_style, first_clause_emoji, llm_tone_note = self._compute_anchored_turn_style(
                utt.paralinguistics,
                session.last_bc_decision,
            )
            if llm_tone_note:
                formatted_input += f"\n{llm_tone_note}"
            elif session.last_bc_active_frames != -1:
                formatted_input += (
                    f"\n[直前相槌済み: {session.last_bc_text} — 同じ相槌・感嘆の重複は避け、自然に本題へ繋げて簡潔に応答してください]"
                )
            if session.pending_listener_reactions:
                reactions_str = " / ".join(session.pending_listener_reactions[-3:])
                formatted_input += f"\n[AI前回発話中のユーザー反応: 「{reactions_str}」]"
                session.pending_listener_reactions.clear()

            session.last_bc_active_frames = -1
            session.last_bc_decision = None
            session.messages.append({"role": "user", "content": formatted_input})

            draft = session.spec_turn_draft
            session.spec_turn_draft = None
            if (
                draft is not None
                and not draft.aborted
                and draft.source_norm == _norm_utt_text(utt.text)
            ):
                applied_style, dispatched_tool = self._commit_speculative_draft(
                    session=session,
                    draft=draft,
                    asr_wait_ms=utt.asr_wait_ms,
                    on_tool_complete=on_tool_complete,
                    block_on_generation=block_on_generation,
                )
            else:
                if draft is not None:
                    draft.abort()
                applied_style, dispatched_tool = self._consume_llm_turn_into_vocal_buffer(
                    session=session,
                    default_style=rec_default_style,
                    on_tool_complete=on_tool_complete,
                    asr_wait_ms=utt.asr_wait_ms,
                    block_on_generation=block_on_generation,
                    first_clause_tone_emoji=first_clause_emoji,
                )

        # 6. 声帯バッファから現フレーム (80ms) のAI音声を取り出す
        # (オフライン一括シミュレーション `block_on_generation=True` 時のみ裏スレッドの次文節完了を待つ)
        if block_on_generation:
            while (
                not session.vocal_buffer.is_speaking
                and session.active_gen_thread is not None
                and session.active_gen_thread.is_alive()
            ):
                time.sleep(0.005)

        pcm_frame, text_piece, is_muted, is_bc_frame = session.vocal_buffer.pop_next_frame()
        session.last_ai_pcm_frame = pcm_frame.detach().cpu().float().view(-1)
        queued_tool = session.pop_dispatched_tool()
        final_dispatched = dispatched_tool or queued_tool
        return FrameStepResult(
            frame_index=idx,
            ai_pcm_frame=pcm_frame,
            text_piece=text_piece,
            is_muted=is_muted,
            is_backchannel_frame=is_bc_frame,
            barge_in_triggered=False,
            backchannel_triggered=backchannel_fired,
            backchannel_text=fired_bc_txt,
            user_backchannel_text=user_bc_txt,
            recognized_user_text=rec_user_txt,
            user_paralinguistics=rec_para,
            ai_style_directive=applied_style,
            dispatched_tool_call=final_dispatched,
        )

    @staticmethod
    def _pop_frame_step_result(
        session: SessionContext,
        recognized_user_text: Optional[str] = None,
        user_paralinguistics: Optional[ParalinguisticFeatures] = None,
        ai_style_directive: Optional[SpeechStyleDirective] = None,
        dispatched_tool_override: Optional[str] = None,
    ) -> FrameStepResult:
        pcm, piece, muted, is_bc = session.vocal_buffer.pop_next_frame()
        idx = session.frame_index
        session.frame_index += 1
        queued_tool = session.pop_dispatched_tool()
        return FrameStepResult(
            frame_index=idx,
            ai_pcm_frame=pcm,
            text_piece=piece,
            is_muted=muted,
            is_backchannel_frame=is_bc,
            recognized_user_text=recognized_user_text,
            user_paralinguistics=user_paralinguistics,
            ai_style_directive=ai_style_directive,
            dispatched_tool_call=dispatched_tool_override or queued_tool,
        )

    def flush_session(
        self,
        session: SessionContext,
        on_tool_complete: Optional[Callable[[str, Any], None]] = None,
    ) -> List[FrameStepResult]:
        """
        ストリーム終了時に未確定のユーザー発話やバックグラウンドツール完了、
        および声帯バッファ内の残りフレームをすべて最後まで処理して返す.
        """
        results: List[FrameStepResult] = []
        if session.spec_turn_draft is not None:
            session.spec_turn_draft.abort()
            session.spec_turn_draft = None
        if session.spec_bc_manager is not None:
            session.spec_bc_manager.invalidate()
        pending_utt = session.ear.flush_pending_utterance()
        if pending_utt is not None:
            session.recognized_utterances.append(pending_utt)
            session.messages.append(
                {
                    "role": "user",
                    "content": pending_utt.format_for_llm(
                        include_paralinguistics=self.config.enable_paralinguistic_bridge
                    ),
                }
            )
            rec_style = SpeechStyleDirective.from_name(pending_utt.paralinguistics.recommended_ai_style)
            style_used, disp_tool = self._consume_llm_turn_into_vocal_buffer(
                session=session,
                default_style=rec_style,
                on_tool_complete=on_tool_complete,
                asr_wait_ms=pending_utt.asr_wait_ms,
                block_on_generation=True,
            )
            results.append(
                self._pop_frame_step_result(
                    session,
                    recognized_user_text=pending_utt.text,
                    user_paralinguistics=pending_utt.paralinguistics,
                    ai_style_directive=style_used,
                    dispatched_tool_override=disp_tool,
                )
            )

        # バックグラウンドの第2文節以降の合成スレッドおよび非同期ツールが実行中の場合は完了を待って全フレームを回収
        if session.active_gen_thread is not None and session.active_gen_thread.is_alive():
            session.active_gen_thread.join(timeout=15.0)

        t0 = time.time()
        while session.waiting_for_tool_result and (time.time() - t0) < 10.0:
            if session.active_gen_thread is not None and session.active_gen_thread.is_alive():
                session.active_gen_thread.join(timeout=5.0)
            st = self._poll_completed_tool_results(session)
            if st is not None:
                break
            if session.vocal_buffer.is_speaking:
                results.append(self._pop_frame_step_result(session))
            else:
                time.sleep(0.02)

        while (
            session.active_gen_thread is not None and session.active_gen_thread.is_alive()
        ) or session.vocal_buffer.is_speaking:
            if not session.vocal_buffer.is_speaking:
                time.sleep(0.01)
                continue
            results.append(self._pop_frame_step_result(session))
        return results

    def _execute_confirmed_barge_in(self, session: SessionContext, idx: int) -> FrameStepResult:
        """確定した本気の割り込み (Barge-in) を実行し、裏スレッド生成停止・5msフェードアウト・履歴切り詰めを行う."""
        session.provisional_barge_in_active = False
        session.last_bc_active_frames = -1
        session.last_bc_decision = None
        session.generation_epoch += 1
        session.waiting_for_tool_result = False
        session.active_gen_thread = None
        if session.spec_turn_draft is not None:
            session.spec_turn_draft.abort()
            session.spec_turn_draft = None
        while True:
            try:
                session.tool_result_queue.get_nowait()
            except Empty:
                break
        if session.spec_bc_manager is not None:
            session.spec_bc_manager.invalidate()
        session.ear.mark_confirmed_barge_in()
        fade_frame, spoken_so_far = session.vocal_buffer.interrupt_barge_in()
        session.last_ai_pcm_frame = fade_frame.detach().cpu().float().view(-1)
        self._truncate_last_assistant_message(session, spoken_so_far)
        session.barge_in_events.append(
            {
                "frame_index": idx,
                "time_sec": round(idx * self.frame_duration_sec, 3),
                "spoken_text_before_cutoff": spoken_so_far,
                "planned_text": session.current_planned_assistant_text,
            }
        )
        return FrameStepResult(
            frame_index=idx,
            ai_pcm_frame=fade_frame,
            text_piece="",
            is_muted=False,
            barge_in_triggered=True,
        )

    @staticmethod
    def _get_last_assistant_text(session: SessionContext) -> str:
        for i in range(len(session.messages) - 1, -1, -1):
            if session.messages[i].get("role") == "assistant":
                return str(session.messages[i].get("content") or "").strip()
        return ""

    @staticmethod
    def _truncate_last_assistant_message(session: SessionContext, spoken_so_far: str) -> None:
        for i in range(len(session.messages) - 1, -1, -1):
            if session.messages[i].get("role") == "assistant":
                trimmed = spoken_so_far.strip()
                if trimmed:
                    session.messages[i]["content"] = f"{trimmed}…（ユーザー割り込みにより発話中断）"
                else:
                    session.messages[i]["content"] = "（ユーザー割り込みにより発話中断）"
                return

    async def run_realtime_loop(
        self,
        session: SessionContext,
        user_pcm_stream: AsyncIterator[torch.Tensor],
        enforce_80ms_pacing: bool = True,
    ) -> AsyncIterator[FrameStepResult]:
        """非同期オーディオ入力ストリームから 80ms チャンクを順次受け取り、リアルタイムに応答波形をストリーム出力する."""
        next_deadline = time.monotonic()
        async for user_pcm_frame in user_pcm_stream:
            next_deadline += self.frame_duration_sec
            res = self.step_waveform(session=session, user_pcm_frame=user_pcm_frame)
            yield res
            if enforce_80ms_pacing:
                now = time.monotonic()
                sleep_sec = next_deadline - now
                if sleep_sec > 0:
                    await asyncio.sleep(sleep_sec)
                else:
                    next_deadline = now
