# DuplexKit — モジュール構成・APIリファレンス

## 1. ディレクトリ・モジュール構成

### コアランタイム（Route-B ストリーミング KV 追記型全二重 / Route-A 音声ネイティブ全二重）

- [streaming_kv_server.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/llm/streaming_kv_server.py)
  - Windows ネイティブ ROCm の `llama.dll` + `mtmd.dll`（`mtmd_audio_stream`）を Python 標準ライブラリのみで直接駆動する Keep-Alive HTTP/SSE サーバー（既定 port `8080`）。
  - `StreamingKVBrain`: `seq_id=0`（通常ターン連続 KV 追記・1 トークン確率プローブ `W/B/S/I`・KV ロールバック・直接 SSE 生成 `/v1/duplex/turn/speak_stream`・1 語相槌生成 `/v1/duplex/turn/gen_bc`）と `seq_id=1`（SWA 対応常駐オーバーラップ制御・4 択確率プローブ `C/H/Y/T`・直接 SSE 軌道修正 `/v1/duplex/overlap/steer_stream`）を提供。
- [streaming_kv_duplex.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/streaming_kv_duplex.py)
  - `StreamingKVBrainClient`: `streaming_kv_server.py` に対する `TCP_NODELAY` Keep-Alive HTTP/SSE クライアント。
  - `StreamingKVDuplexEngine`: `NativeAudioDuplexEngine` 完全互換（`LocalFullDuplexAudioIO` / `FullDuplexWebServer` へそのまま差し替え可能）の Route-B エンジン。適応マイクゲイン正規化、`P(S)` 文脈ターン確定（`sil >= 2` 語尾保護）、80ms 休止同期相槌（`pause_sync_80ms` ＋ 直前相槌重複回避 ＋ 本編冒頭の重複感嘆詞除去）、`is_speaking_turn` 基準の `seq_id=1` オーバーラップ制御を統合。
- [native_audio_duplex.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/native_audio_duplex.py)
  - `NativeAudioDuplexEngine`: 80ms（12.5Hz / 24kHz・1,920 サンプル）ノンブロッキング全二重対話エンジン。`start_session` / `step_waveform` を提供し、投機的ターン先行生成（`_SpeculativeNativeDraft`: 160ms 無音で先行起動 → 320ms 無音で EoT 即時コミット）、AI 発話中のオーバーラップ制御（240ms 仮ダッキング → 480ms で `CONTINUE` / `HOLD` / `YIELD` / `STEER` 判定）、文脈ディレクター（第 2 文節以降結合 `_coalesce_post_first_clauses` ＋ ポーズ算出 `_compute_natural_pause_sec`）、非同期メモリ書き起こし（`_launch_async_memory_transcription`）を統合。
  - `NativeAudioDuplexBrain`: `llama-server`（`--mmproj` 付き Gemma 4, `-np 3`）に対するスロット別 Keep-Alive + `TCP_NODELAY` クライアント。Slot 0（`respond_direct_audio_stream`: `[WAIT]` / `[NUDGE]` / `[IGNORE]` / `[C|G|E|N]` 統合判定）、Slot 1（`evaluate_overlap_stream`: 4 行動＋`STEER` ストリーム）、Slot 2（`transcribe_user_audio_for_memory`）、および任意有効の傾聴相槌 `generate_listening_backchannel` を提供。
  - `_SimpleAudioVAD` / `encode_pcm_to_wav_base64` / `load_wav_to_base64_16k`: 100–3800Hz 帯域比＋自己相関ピッチ有声判定（約 0.2ms / 240ms プリロール）と、DC 除去・前後無音トリム・安全ピーク正規化・窓付き sinc ローパス付き 24kHz→16kHz 変換。
  - `NativeAudioSessionContext` / `NativeFrameStepResult` / `NativeDuplexControlResult`: セッション状態・80ms ステップ出力・制御結果データクラス。
- [config.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/models/config.py)
  - `DuplexKitConfig`: 24kHz / 80ms フレーム仕様、VAD・Barge-in・投機的先行生成、LLM（`:8080`）、ゼロショット TTS（`wsl_irodori` / `http` / `formant_mock`）の全設定。
  - `resolve_wsl_local_storage_path`: Windows (`\\wsl.localhost\...`) / WSL (`/home/...`) 間のパス解決ヘルパー。
- [backends.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/llm/backends.py)
  - `ClauseStreamParser` / `LLMStreamEvent` / `SpeechStyleDirective` / `STYLE_PRESETS`: インライン表現タグ（`[C]/[G]/[E]/[N]`, `[style: ...]`）および文脈ポーズタグ（`[p:s]/[p:m]/[p:l]`）の抽出・除去、`<tool_call>` 分離、文節切り出しを行うパーサとスタイル制御ディレクティブ。
  - `BaseLLMBackend` / `OpenAICompatibleLLMBackend` / `HuggingFaceLLMBackend` / `RuleBasedMockLLMBackend` / `create_llm_backend`: プラガブル LLM バックエンド群。
- [zero_shot_tts.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/tts/zero_shot_tts.py)
  - `SpeakerProfile`: プリセット話者・外部参照 WAV パス（Windows/WSL 自動解決）・インメモリ波形テンソルを統一管理し、一貫した話者シードと SHA-256 キャッシュキーを提供。
  - `BaseZeroShotTTSBackend` / `HTTPZeroShotTTSBackend` / `WSLIrodoriZeroShotTTSBackend` / `ProceduralFormantTTSBackend` / `create_tts_backend`: 本編用・バックグラウンド相槌用で独立した HTTP Keep-Alive 接続と `stream_clause` / `synthesize_clause` インターフェースを持つゼロショット TTS バックエンド群。
  - `StreamingVocalCordBuffer` / `QueuedAudioFrame`: `RLock` 保護、非破壊 `set_hold` / `set_provisional_duck`、文節末差し替え `truncate_after_current_clause`、5ms コサインフェードアウト停止 `interrupt_barge_in`、発声済み文字同期、相槌ソフトダッキング `soft_duck_backchannel` を備えた 80ms フレームストリーマ。
- [audio_io.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/audio_io.py)
  - `AdaptiveEchoCanceller` / `LocalFullDuplexAudioIO`: ダブルバッファ NLMS + RMS Geigel DTD + ERLE 相関ゲート付き NLP エコーキャンセラーと、80ms 双方向ノンブロッキング I/O ラッパー（`step_io_frame`）。
- [tool_executor.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/tool_executor.py)
  - `AsyncToolExecutor` / `ToolDefinition` / `CompletedToolResult`: エポック管理付き・同期／非同期 (`async`) 両対応のバックグラウンドツール実行器。

### 比較・実験用モジュール

- [engine.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/engine.py) / [streaming_ear.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/audio/streaming_ear.py) / [sensevoice_ear.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/audio/sensevoice_ear.py) / [acoustic_turn.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/acoustic_turn.py) / [turn_gate.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/turn_gate.py) / [backchannel.py](file:///d:/Google%20Drive/DuplexKit/duplex_kit/runtime/backchannel.py): ASR（Whisper / SenseVoice + YAMNet）や音響ターン予測（MaAI VAP + Smart-Turn）、別体判定器を用いるカスケード比較・実験用モジュール群。

### スクリプト (`scripts/`) ＆ Web UI (`web/`)

- [start_web_ui.ps1](file:///d:/Google%20Drive/DuplexKit/scripts/start_web_ui.ps1): Windows `llama-server`（または `-StreamingKV` 指定時は `streaming_kv_server.py`）、Windows Vulkan `speech.cpp`（`:7860`）、WSL2 Web UI サーバー（`:8765`）を一括起動し、`Ctrl+C` で自動停止する統合ランチャー。`-StreamingKV` / `-Mock` / `-RefWav` / `-SpeakerId` / `-KeepServicesRunning` に対応。
- [manage_win_streaming_kv.ps1](file:///d:/Google%20Drive/DuplexKit/scripts/manage_win_streaming_kv.ps1): Windows ネイティブ ROCm `streaming_kv_server.py`（port `8080`, `-ModelSize 4B|12B`, `-CtxSize`）の管理スクリプト（`start` / `stop` / `restart` / `status`）。
- [manage_win_llama_vulkan.ps1](file:///d:/Google%20Drive/DuplexKit/scripts/manage_win_llama_vulkan.ps1): Windows ネイティブ `llama-server`（port `8080`, `-Backend ROCm|Vulkan`, `-ModelSize 4B|12B`, `-EnableAudio`）の管理スクリプト。`-c 3072 -np 3 -fa on -ctk q8_0 -ctv q8_0 --reasoning off --cache-reuse 256` で起動し、12B 時は MTP 投機デコードを自動有効化。起動時に全 3 スロットへ無音 WAV ウォームアップを実行して Turn 1 の JIT 遅延を排除。
- [manage_win_speech_cpp.ps1](file:///d:/Google%20Drive/DuplexKit/scripts/manage_win_speech_cpp.ps1): Windows ネイティブ Vulkan `speech.cpp` サーバー（port `7860` / `irodori-tts-v5-pdd2` Q8_0 + `w384-48k`）の管理スクリプト（`start` / `stop` / `restart` / `status` / `encode-voice` / `test`）。参照 WAV の変更を SHA-256 で検知し `.voice.gguf` を自動生成。
- [manage_wsl_irodori_tts.ps1](file:///d:/Google%20Drive/DuplexKit/scripts/manage_wsl_irodori_tts.ps1): WSL2 ROCm `Irodori-TTS v5` サーバー（port `7860` / `dena-ai/Irodori-TTS-v5-Small-PDD-2step`）の互換管理スクリプト（`start` / `stop` / `status` / `test` / `generate-refs` / `setup-rocm`）。
- [web_server.py](file:///d:/Google%20Drive/DuplexKit/scripts/web_server.py) / [run_web_server_wsl.sh](file:///d:/Google%20Drive/DuplexKit/scripts/run_web_server_wsl.sh) / [web/index.html](file:///d:/Google%20Drive/DuplexKit/web/index.html) / [web/app.js](file:///d:/Google%20Drive/DuplexKit/web/app.js) / [web/audio-processor.js](file:///d:/Google%20Drive/DuplexKit/web/audio-processor.js): `NativeAudioDuplexEngine` をバックエンドとする aiohttp 統合 HTTP + WebSocket サーバーと `AudioWorklet` ベース Web UI。
- [verify_streaming_kv_e2e.py](file:///d:/Google%20Drive/DuplexKit/scripts/verify_streaming_kv_e2e.py) / [eval_streaming_kv_full.py](file:///d:/Google%20Drive/DuplexKit/scripts/eval_streaming_kv_full.py): Route-B（`StreamingKVDuplexEngine` + `streaming_kv_server.py` + `speech.cpp`）の E2E 検証および 6 シナリオ実時間 80ms 評価・ステレオ WAV 録音スクリプト（`eval_outputs/streaming_kv_eval/`）。
- [poc_streaming_kv_probe.py](file:///d:/Google%20Drive/DuplexKit/scripts/poc_streaming_kv_probe.py) / [poc_backchannel_tuning.py](file:///d:/Google%20Drive/DuplexKit/scripts/poc_backchannel_tuning.py) / [poc_overlap_kv_probe.py](file:///d:/Google%20Drive/DuplexKit/scripts/poc_overlap_kv_probe.py): `llama.dll` + `mtmd.dll` 直接制御のオフライン PoC・ロジット解析スクリプト群。
- [verify_route_a_e2e.py](file:///d:/Google%20Drive/DuplexKit/scripts/verify_route_a_e2e.py): Route-A のダイレクト音声ターンおよび AI 発話中オーバーラップ制御の E2E 検証スクリプト。
- [bench_route_a_realtime_ttfa.py](file:///d:/Google%20Drive/DuplexKit/scripts/bench_route_a_realtime_ttfa.py) / [bench_route_a_full_e2e.py](file:///d:/Google%20Drive/DuplexKit/scripts/bench_route_a_full_e2e.py) / [bench_route_a_native_audio.py](file:///d:/Google%20Drive/DuplexKit/scripts/bench_route_a_native_audio.py): 80ms 実時間ペーシングでの TTFA・音声出力・オーバーラップ判定ベンチマーク群。

---

## 2. Web UI / WebSocket サーバー API (`scripts/web_server.py`)

### HTTP エンドポイント
- `GET /`: Web UI（[index.html](file:///d:/Google%20Drive/DuplexKit/web/index.html)）を配信。
- `GET /static/{filename}`: CSS / JS / `AudioWorklet` プロセッサを配信。
- `GET /api/info`: サンプルレート、フレーム長、現在の LLM/TTS バックエンド、プリセット話者一覧、既定参照 WAV パスを JSON で返却。
- `POST /api/upload_ref_wav`: ゼロショット音声クローン用の参照 WAV ファイルをマルチパートでアップロードし、サーバー側一時パスを返却。

### WebSocket ストリーム (`GET /ws`)
- **バイナリフレーム（双方向）**: 24kHz モノラル Float32 PCM、1 フレーム = `1,920 samples`（80ms / `7,680 bytes`）。
- **クライアント → サーバー JSON コマンド**:
  - `{"command": "reset", "persona_prompt": "...", "speaker_id": "...", "ref_wav_path": "...", "enable_aec": false}`: セッション・話者・ペルソナ・AEC 設定をリセットして再開始。
  - `{"command": "set_aec", "enable_aec": true|false}`: サーバー側 NLMS AEC のオン／オフ切替。
  - `{"command": "ping", "ts": ...}`: 疎通確認。
- **サーバー → クライアント JSON イベント**:
  - `session_started` / `session_reset` / `aec_updated` / `pong`
  - `frame_metadata`: 発声文字断片（`text_piece`）、Barge-in / 相槌 / オーバーラップ制御状態（`barge_in_triggered`, `backchannel_triggered`, `backchannel_text`, `user_backchannel_text`, `recognized_user_text`）、ターン遅延（`turn_latency`）、サーバー処理時間（`server_step_ms`）を通知。Barge-in 発生時は 5ms フェードアウトフレームの直前にメタデータを先行送信。

---

## 3. 実行例

### ブラウザ Web UI で実会話する（全サーバー一括起動）
```powershell
# Route-B: ストリーミング KV 追記型全二重 (Gemma 4 4B llama.dll+mtmd.dll + speech.cpp)
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV

# Route-A: 従来の llama-server 構成 (Gemma 4 4B + speech.cpp + voice/sample_voice.wav)
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1

# Gemma 4 12B (+ MTP) で起動
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -ModelSize 12B

# 任意の参照音声 WAV を指定してゼロショット音声クローン
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -RefWav "D:\path\to\ref.wav"

# 外部 LLM/TTS サーバー不要の軽量モックモード
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -Mock
```
起動後、ブラウザで `http://127.0.0.1:8765` を開きます（`Ctrl+C` でバックグラウンドの LLM / TTS サーバーも自動停止）。

### 個別サーバーの起動・状態確認
```powershell
# Windows ネイティブ ROCm llama-server (Gemma 4 + 音声エンコーダ, port 8080)
powershell -ExecutionPolicy Bypass -File .\scripts\manage_win_llama_vulkan.ps1 -Action restart -EnableAudio -ModelSize 4B

# WSL2 ROCm Irodori-TTS サーバー (port 7860)
powershell -ExecutionPolicy Bypass -File .\scripts\manage_wsl_irodori_tts.ps1 -Action start
powershell -ExecutionPolicy Bypass -File .\scripts\manage_wsl_irodori_tts.ps1 -Action status
```

### Route-B / Route-A E2E 検証 ＆ 80ms 実時間評価
```bash
# Route-B: streaming_kv_server (:8080) + speech.cpp (:7860) 起動済み前提
python3 scripts/verify_streaming_kv_e2e.py
python3 scripts/eval_streaming_kv_full.py

# Route-A: llama-server (:8080) + speech.cpp (:7860) 起動済み前提
python3 scripts/verify_route_a_e2e.py
python3 scripts/bench_route_a_realtime_ttfa.py --tts-backend http --out-dir eval_outputs/route_a_bench
```
