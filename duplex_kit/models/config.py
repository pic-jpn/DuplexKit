from dataclasses import dataclass, field
from pathlib import Path
import os
from typing import Any, Dict, List, Literal, Optional


def resolve_wsl_local_storage_path(
    subpath: str = "universal_moshi_workspace",
    wsl_distro: str = "Ubuntu",
    wsl_user: str = "ayame",
) -> Path:
    """WSL ローカルディスク (`/home/<user>/...`) または `\\\\wsl.localhost\\...` パスを解決する."""
    clean_sub = subpath.lstrip("/")
    if os.name == "nt":
        return Path(f"\\\\wsl.localhost\\{wsl_distro}\\home\\{wsl_user}") / Path(clean_sub)
    return Path(f"/home/{wsl_user}") / Path(clean_sub)


@dataclass
class DuplexKitConfig:
    """
    完全学習フリー・モジュラー全二重 (Full-Duplex) 音声対話システム設定.
    - 任意の既存LLM (HuggingFace / llama.cpp GGUF / OpenAI互換API) を無学習でプラグイン可能
    - 学習済みゼロショットTTS (Irodori-TTS 等) による任意参照音声の即時クローン
    - 双方向パラ言語ブリッジ (入力韻律・感情タグ抽出 ＋ 出力話速・トーン・ポーズ動的制御)
    - 80ms (12.5Hz) ストリーミング全二重制御 (160ms Barge-in停止 + 発声済み文字同期 + 相槌オーバーラップ)
    """

    # 1. オーディオ＆リアルタイムフレーム基本仕様 (24kHz / 80ms = 1920 samples)
    sample_rate: int = 24000
    frame_rate: float = 12.5
    crossfade_ms: float = 10.0

    # 2. 全二重 VAD・割り込み (Barge-in)・投機的ターン先行生成・相槌 (Backchannel) 制御パラメータ
    vad_rms_threshold: float = 0.007
    barge_in_rms_threshold: float = 0.014
    barge_in_trigger_frames: int = 3  # 3フレーム (240ms) 連続有音で控えめな仮ダッキング開始
    barge_in_provisional_duck_gain: float = 0.82  # 極性反転Barge-in仮ダッキング時の穏やかなAI音量倍率 (-1.7dB)
    barge_in_fast_confirm_frames: int = 9  # 720ms有音時点で高精度ASR＋System-1判定により本気割り込みのみ確定
    barge_in_confirm_speech_frames: int = 18  # 相槌語頭で始まった場合も1.44秒以上有音継続すれば割り込み再判定
    barge_in_burst_end_silence_frames: int = 2  # AI発話中の短い発話終了後160ms無音で完全な語形に対してSystem-1判定を実行
    short_reply_min_speech_frames: int = 3  # 240ms以上の短い返答（「うん」「はい」等）をSystem-1判定対象にする
    min_utterance_speech_frames: int = 7  # 560ms以上の有音発話を対話ターンとして認識
    speculative_asr_silence_frames: int = 2  # 160msの無音時点で先行バックグラウンドASRを即開始 (~80msで最新全文を確定)
    speculative_asr_min_speech_frames: int = 5  # 400ms以上の発話から先行ASRを適用（「こんにちは」等の短発話も高速化）
    enable_speculative_turn_prefetch: bool = True  # EoT確定前の無音400ms〜時点で本編LLM+TTSを裏で投機的先行合成（発話再開時は無音破棄）
    speculative_turn_prefetch_silence_frames: int = 5  # 400ms無音時点で最新先行ASRが完了していれば投機的本編生成を開始（80〜320ms息継ぎ相槌とのGPU競合を回避）
    smart_eot_min_silence_frames: int = 7  # 560ms時点で明確な文完結形(12文字以上)なら即時ターン確定（先行合成と重なり実時間ギャップ ~750ms）
    end_of_turn_silence_frames: int = 11  # 880msの無音で通常発話完了判定（文間の自然な息継ぎ500〜650msを保護しつつ先行合成完了で即再生）
    continuation_eot_silence_frames: int = 16  # 継続節(〜けど/〜てさ等)・言い淀み・相槌直後は1.28秒まで後続発話を待機
    enable_dynamic_backchannel: bool = True  # 予測ステージング＋音響・韻律境界リリース型 Open-Vocabulary 全二重相槌
    enable_backchannel_prewarm: bool = False  # 固定フレーズの事前プリウォームは既定無効（毎回ライブ動的合成）
    backchannel_spec_start_frames: int = 8  # 0.64秒の発話から予測ステージングを開始
    backchannel_stream_poll_frames: int = 4  # 320ms周期で予測ステージング監視 (ウィンドウGPU Whisper + System-1 + Irodori-TTS)
    backchannel_cooldown_frames: int = 28  # 相槌の最小間隔 (2.24秒: 自然な傾聴テンポを維持)
    backchannel_min_new_chars: int = 5  # 新規発話が5文字以上進んだ節に対してステージング判定
    backchannel_spec_max_stale_frames: int = 40  # 3.20秒以上前の古いステージング候補は破棄
    backchannel_gain: float = 0.48  # 話し手の声を邪魔せずしっかり存在感が伝わる傾聴音量
    backchannel_max_duration_sec: float = 1.65  # 豊かな相槌表現（「あ〜、確かに…」等）の語尾切れを防ぐ最大尺上限
    backchannel_soft_duck_gain: float = 0.74  # ユーザー発話再開時の穏やかなソフトダッキング音量倍率 (ブツ切り感防止)
    prosody_recent_window_sec: float = 2.8  # 長話中のリアルタイム韻律解析に使う直近窓長 (秒)

    # 3. 耳モジュール (ROCm GPU Whisper ASR + 双方向パラ言語ブリッジ)
    asr_model_size: str = "small"
    asr_device: str = "cuda"
    asr_compute_type: str = "bfloat16"
    asr_cpu_threads: int = 8
    asr_language: str = "ja"
    enable_speculative_asr: bool = True
    enable_paralinguistic_bridge: bool = True
    asr_backend: Literal["whisper", "sensevoice"] = "whisper"
    sensevoice_model_dir: str = "/home/ayame/universal_moshi_workspace/gate2_models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
    sensevoice_num_threads: int = 4
    enable_yamnet_gate: bool = False
    yamnet_model_path: str = "/home/ayame/qwen3-asr/models/yamnet.pth"
    yamnet_labels_path: str = "/home/ayame/qwen3-asr/models/yamnet_labels.txt"
    yamnet_speech_threshold: float = 0.20

    # 3b. 次世代全二重 音響ターン予測 (MaAI VAP+BC + Smart-Turn v3.2 CPU)
    turn_predictor_backend: Literal["legacy_vad", "vap_smart_turn"] = "legacy_vad"
    vap_frame_hz: float = 10.0
    vap_context_len_sec: float = 20.0
    vap_cpc_model_path: str = "/home/ayame/.cache/cpc/60k_epoch4-d0f474de.pt"
    vap_eot_threshold: float = 0.70
    vap_bc_threshold: float = 0.56
    smart_turn_model_path: str = "/home/ayame/qwen3-asr/models/smart-turn-v3.2-cpu.onnx"
    smart_turn_num_threads: int = 8
    smart_turn_threshold: float = 0.55
    acoustic_prefetch_silence_ms: float = 160.0
    sensevoice_bargein_check_ms: float = 240.0

    # 4. プラガブル LLM バックエンド設定 (最低ライン Gemma-4-E4B 以上 / 再学習ゼロ差し替え)
    llm_backend: Literal["hf", "openai_compat", "llama_cpp", "mock"] = "llama_cpp"
    llm_model_name_or_path: str = "google/gemma-4-E4B-it"
    llm_api_base_url: str = "http://127.0.0.1:8080/v1"
    llm_api_key: str = "EMPTY"
    gguf_model_path: str = "/home/ayame/llm-cpu/models/gemma4-e4b/gemma4-e4b-q4_k_m.gguf"
    llama_vulkan_exe: str = ""
    llama_local_gguf_win_path: str = ""
    llm_port: int = 8080
    llm_ctx_size: int = 6144
    llm_parallel_slots: int = 2  # スロット0=本編マルチターン履歴KV保持, スロット1=裏スレッド動的相槌生成
    enable_system1_turn_gate: bool = True  # Jev型ローカル超軽量System-1判定器 (sarashina2.2-3b port 8081)
    turn_gate_port: int = 8081
    turn_gate_model_name: str = "sarashina2.2-3b"
    turn_gate_timeout_sec: float = 0.50
    max_new_tokens: int = 640
    llm_temperature: float = 0.4
    first_clause_min_comma_len: int = 6
    second_clause_min_comma_len: int = 18
    comma_pause_after_sec: float = 0.06
    enable_kana_reading_assist: bool = False
    enable_llm_kv_prefill: bool = False

    # 4b. Route-A 音声ネイティブ全二重 制御・前処理・選択的思考パラメータ
    native_audio_min_speech_frames: int = 3  # 240ms以上の有音発話をターン対象に（「うん」「それで？」「続けて」等の短い促しを取りこぼさない）
    native_audio_min_voiced_frames: int = 2
    native_audio_overlap_min_frames: int = 4  # 320ms有音でAI発話中の掛け合い・割り込みを素早く評価
    native_audio_overlap_recheck_frames: int = 6  # +480msごとに継続発話を再評価
    native_audio_enable_listening_bc: bool = True  # ユーザー発話中のリアルタイム傾聴相槌を既定有効化
    native_audio_listening_bc_min_speech_frames: int = 18  # 1.44秒以上の発話から自然な息継ぎで相槌を許可
    native_audio_listening_bc_cooldown_frames: int = 32  # 相槌の最小間隔 (2.56秒)
    native_audio_steer_max_tokens: int = 360  # [STEER] 軌道修正時も必要に応じてしっかり説明を続けられるトークン上限
    native_audio_clause_batch_chars: int = 26  # TTS結合上限を抑えて [STEER] 軌道修正の切り替え粒度を 0.5〜1秒程度へ高速化
    native_audio_max_normalize_gain: float = 2.0  # 過度な増幅(5x)で遠くの第三者発話が前景化するのを防止
    native_audio_preserve_relative_level: bool = True  # メイン話者基準の相対音量レベルを保持
    native_audio_distant_voice_db_threshold: float = -9.0  # メイン話者比でこの dB 以下なら遠方/第三者発話ヒントを付与
    native_audio_eager_cooldown_frames: int = 2  # 投機的ドラフト連続発火防止クールダウン (160ms)
    native_audio_session_soft_history_messages: int = 24  # 静穏境界で履歴コンパクションを発火するメッセージ数上限
    native_audio_session_hard_history_messages: int = 40  # 強制的に履歴コンパクションするメッセージ数上限
    native_audio_session_keep_recent_messages: int = 12  # コンパクション後に残す直近メッセージ数
    native_audio_session_quiet_reset_frames: int = 6  # ソフトリセットに必要な連続静穏フレーム数 (480ms)
    native_audio_selective_thinking_mode: Literal["off", "auto", "on"] = "auto"  # auto=ツール登録時または長発話設定時のみ<think>有効
    native_audio_complex_turn_thinking_min_sec: float = 0.0  # >0 の場合、この秒数以上の長発話でも選択的<think>を有効化 (0=通常雑談はオフ)
    native_audio_thinking_budget_tokens: int = 96  # 選択的<think>時の思考トークン上限目安

    # 5. ゼロショット声帯モジュール (speech.cpp / Irodori-TTS / MioTTS / 任意WAVクローン / フィラープリウォームキャッシュ)
    tts_backend: Literal["speech_cpp", "wsl_irodori", "http", "formant_mock", "local_miotts"] = "speech_cpp"
    tts_endpoint_url: str = "http://127.0.0.1:7860/tts"
    speech_cpp_port: int = 7860
    speech_cpp_endpoint_url: str = "http://127.0.0.1:7860/v1/audio/speech"
    speech_cpp_voice: str = "sample_voice"
    wsl_distro: str = "Ubuntu"
    wsl_user: str = "ayame"
    wsl_irodori_dir: str = "/home/ayame/Irodori-TTS-v5"
    irodori_port: int = 7860
    irodori_checkpoint: str = "dena-ai/Irodori-TTS-v5-Small-PDD-2step"
    first_clause_irodori_steps: int = 2  # Irodori-TTS v5 PDD 2-step (Guidance蒸留済み・2 forward pass)
    irodori_steps: int = 2  # Irodori-TTS v5 PDD 2-step (全文2-step統一)
    miotts_model_dir: str = ""
    miocodec_model_dir: str = ""
    miotts_chunk_tokens: int = 8
    miotts_lookahead_tokens: int = 4
    miotts_context_tokens: int = 16
    miotts_temperature: float = 0.8
    miotts_top_p: float = 1.0
    miotts_repetition_penalty: float = 1.0
    default_speaker_id: str = "spk_bright_assistant"
    prewarm_phrases_on_start: bool = True
    filler_phrases: List[str] = field(
        default_factory=lambda: [
            "すぐにお調べしますね。",
            "少々お待ちくださいね。",
        ]
    )

    @classmethod
    def preset_nextgen_l1(cls, **overrides: Any) -> "DuplexKitConfig":
        """Plan 1 (L1 次世代デュアルストリーミング全二重) 向けの最適化プリセットを生成する."""
        defaults: Dict[str, Any] = {
            "asr_backend": "sensevoice",
            "enable_yamnet_gate": True,
            "turn_predictor_backend": "vap_smart_turn",
            "enable_system1_turn_gate": False,
            "enable_kana_reading_assist": True,
            "enable_llm_kv_prefill": True,
            "tts_backend": "local_miotts",
            "miotts_chunk_tokens": 8,
            "miotts_lookahead_tokens": 3,
            "miotts_temperature": 0.75,
            "miotts_top_p": 0.95,
            "miotts_repetition_penalty": 1.0,
            "first_clause_min_comma_len": 6,
            "vap_bc_threshold": 0.45,
            "llm_backend": "llama_cpp",
        }
        defaults.update(overrides)
        return cls(**defaults)

    @property
    def samples_per_frame(self) -> int:
        return int(round(self.sample_rate / self.frame_rate))

    @property
    def frame_duration_sec(self) -> float:
        return 1.0 / float(self.frame_rate)
