# DuplexKit

[English](README.en.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg) ![Full-Duplex](https://img.shields.io/badge/Audio-24kHz%20%2F%2080ms%20Full--Duplex-38bdf8.svg) ![Powered by duplex.cpp](https://img.shields.io/badge/Native%20Shim-duplex.cpp-orange.svg) ![TTS](https://img.shields.io/badge/TTS-speech.cpp%20(Irodori--TTS)-34d399.svg)

**`DuplexKit`** は、ローカル GPU（VRAM 16 GB クラス）で動作する **リアルタイム・フルデュプレックス（全二重）日本語音声対話システム** です。

音声対応マルチモーダル LLM（Gemma 4 E4B など）へ 240ms 間隔でマイク音声を直接 KV キャッシュ投入し、**超低遅延応答（TTFA ~300–430ms）・自然な相槌（Backchannel）・言い淀み待機・発話中の割り込み（Barge-in / HOLD / YIELD / STEER）** を実現します。

ネイティブ KV 制御層は別リポジトリの **[`duplex.cpp`](https://github.com/pic-jpn/duplex.cpp)** として分離されています。

---

## 主な特徴

- **Streaming KV 全二重対話（Route-B）**: ASR（音声認識）を挟まず、音声フレームを直接 KV キャッシュへ逐次追記しながら 1 ステップの Logit Probe でターンテイキング判定（`WAIT` / `BACKCHANNEL` / `SPEAK` / `INTERRUPT`）を実行します。
- **2 トラック全二重スタジオ Web UI**:
  - **1. セットアップ画面**: 話者・参照音声 WAV・ペルソナ・AEC・音量を事前設定＆ローカル保存
  - **2. 全幅デモ画面**: 上段（ユーザー入力波形）と下段（AI 出力波形＋リアルタイムテキスト）を 20ms 解像度で完全時間同期表示し、Double-Talk・相槌（緑波形）・Barge-in（赤マーカー）を可視化
- **3 モード自動切替のモデル非依存構成**: [`duplex.cpp`](https://github.com/pic-jpn/duplex.cpp)（Layer 1）＋ `kv_profiles.py`（Layer 2）により、起動時のケーパビリティ判定だけで以下 3 モードを透過的に切り替えます（モデル名ハードコードなし）：
  - **`AUDIO_STREAM`**: Gemma 4 E4B のような Causal Streaming Audio Encoder（音声を直接 KV 投入）
  - **`AUDIO_BATCH`**: Non-Causal Audio Encoder（PCM 蓄積＋再エンコード）
  - **`TEXT_ONLY`（Streaming ASR → テキスト KV）**: `mmproj` を持たない **任意のテキスト GGUF LLM**（Gemma 4 12B / Qwen3 8B 等）を CPU `sherpa-onnx` SenseVoiceSmall INT8 + LCP 差分ロールバックでそのまま全二重対話化
- **超低遅延ゼロショット TTS**: [`speech.cpp`](https://github.com/nyosegawa/speech.cpp)（[Irodori-TTS](https://github.com/Aratako/Irodori-TTS) v5 + `w384-48k`）と連携し、TTS 初回生成 ~30–110ms で自然な日本語発話を合成します。
- **1 モデル共有マルチエージェント対応**: `n_seq_max=4` による KV シーケンス分離で、1 つの GPU モデル上で 2 体の AI 同士がリアルタイムに全二重会話するデモ（`scripts/record_ai_to_ai_demo.py`）も動作します。

---

## アーキテクチャ

```mermaid
flowchart TB
    subgraph UI["Web UI (web/index.html + AudioWorklet)"]
        U1["上段: マイク 24kHz/80ms 入力 & リアルタイム波形"]
        U2["下段: AI 24kHz/80ms 出力波形 & ストリーミングテキスト"]
    end

    subgraph Runtime["DuplexKit (Python Runtime)"]
        R1["web_server.py (WebSocket / 80ms Full-Duplex Loop)"]
        R2["StreamingKVDuplexEngine (VAD / ターン制御 / 相槌 / 割り込み / 先読み)"]
        R3["kv_profiles.py (モデル自動判定・キャリブレーション)"]
    end

    subgraph Native["Native Backends"]
        N1["duplex.cpp (duplex.dll / libduplex.so) + llama.cpp + mtmd"]
        N2["speech.cpp (Irodori-TTS v5 / Vulkan)"]
    end

    U1 & U2 <-->|"WebSocket (PCM float32 + JSON)"| R1
    R1 <--> R2
    R2 <--> R3
    R2 <-->|"streaming_kv_server (:8080) or In-Process"| N1
    R2 <-->|"HTTP /v1/audio/speech (:7860)"| N2
```

より詳細な設計背景については [Architecture.md](Architecture.md) を参照してください。

---

## セットアップ手順

### 1. 前提コンポーネントの準備

1. **`duplex.cpp` のビルド**
   - [pic-jpn/duplex.cpp](https://github.com/pic-jpn/duplex.cpp) を本リポジトリの兄弟フォルダ（`../duplex.cpp`）に配置してビルドすると、`DuplexKit` が `../duplex.cpp/build/duplex.dll`（または `libduplex.so` / `libduplex.dylib`）を自動検出します。
   - 別の場所に置く場合は環境変数 `DUPLEX_KV_SHIM_PATH` または `--shim-path` で指定してください。

2. **GGUF モデル・`llama.cpp`・`speech.cpp` の配置（Windows 既定パス）**
   既定では `%LOCALAPPDATA%\DuplexKit\` 配下を参照します（環境変数 `DUPLEX_LLAMA_DIR` / `DUPLEX_MODEL_4B` / `DUPLEX_MMPROJ_4B` 等で上書き可能）：
   - `%LOCALAPPDATA%\DuplexKit\llama-rocm\` — `llama.cpp` 実行バイナリ・DLL 群（`llama.dll`, `mtmd.dll`, `ggml-*.dll`）
   - `%LOCALAPPDATA%\DuplexKit\models\` — 推奨モデル：
     - `gemma-4-E4B-it-Q8_0.gguf`（約 7.7 GB、16 GB VRAM 推奨）
     - `mmproj-gemma-4-E4B-it-BF16.gguf`（約 946 MB）
   - `%LOCALAPPDATA%\DuplexKit\speech-cpp\` — [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) の `speech.exe`（[`irodori-tts-v5-pdd2`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) + `w384-48k`）

3. **参照音声 WAV の用意（重要）**
   - **音声の権利関係への配慮から、本リポジトリには参照音声ファイルを含めていません。**
   - 任意のクリーンな日本語音声（3〜10 秒程度、モノラル WAV）をご自身で用意・録音または生成し、`voice/sample_voice.wav` に配置するか、Web UI のセットアップ画面からアップロードしてください。
   - 参照音声を設定しない場合は、プリセットの `voice_caption` によるゼロショット合成にフォールバックします（声質を文節間で完全に固定したい場合は参照音声 WAV の設定を推奨します）。

### 2. Web UI の起動（Windows）

```powershell
# 1. 音声ネイティブ Streaming KV（Gemma 4 E4B + mmproj）で起動
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV

# 2. 任意のテキスト専用 GGUF モデル（TEXT_ONLY + CPU SenseVoice ASR）で起動
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -Model "$env:LOCALAPPDATA\DuplexKit\models\Qwen3-8B-Q4_K_M.gguf"

# 3. Gemma 4 12B（音声非対応モデル）を TEXT_ONLY + ASR で起動
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -TextOnly -ModelSize 12B
```

起動後、ブラウザで `http://127.0.0.1:8765` を開きます。
1. **セットアップ画面** で話者・参照 WAV・ペルソナを設定して保存
2. **「設定を保存してデモ画面へ進む →」** から **「通話開始 (マイク接続)」** をクリック

軽量モックモード（GPU・モデル不要で UI だけ確認）：
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -Mock
```

---

## テスト・評価スクリプト

- **KV アダプタ単体・結合テスト（モデル不要・高速）**:
  ```powershell
  python scripts/test_kv_adapter.py
  ```
- **6 シナリオ自動音声評価（通常発話・言い淀み・長話相槌・オーバーラップ 3 種）**:
  ```powershell
  python scripts/eval_streaming_kv_full.py
  ```
- **モデル別キャリブレーション補助**:
  ```powershell
  python scripts/calibrate_kv_profile.py --help
  ```
- **AI × AI 全二重自律対話デモ（1 モデル共有 / `n_seq_max=4`）**:
  ```powershell
  python scripts/record_ai_to_ai_demo.py
  ```

---

## 使用上の注意点

- **推奨 VRAM**: `Gemma 4 E4B Q8_0 + BF16 mmproj` ＋ `speech.cpp` で合計 **約 12.5〜13.5 GB**（VRAM 16 GB GPU で快適に動作）。VRAM 8〜12 GB の環境では `Q4_K_M` を使用してください。
- **エコー対策**: スピーカー出力で使う場合はブラウザ側 AEC（既定 ON）を有効にするか、ヘッドセット／イヤホンの使用を推奨します。
- **Windows OpenMP 競合**: `streaming_kv_server.py` を別プロセスとして起動する構成（既定）では発生しませんが、`numpy` / `PyTorch` と `duplex.dll` を同一プロセス内で動かすスクリプトでは環境変数 `KMP_DUPLICATE_LIB_OK=TRUE` が必要になる場合があります。

---

## 関連・参考プロジェクト

- **[duplex.cpp](https://github.com/pic-jpn/duplex.cpp)** — 本プロジェクトのネイティブ C/C++ Streaming KV シム
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — GGUF 推論エンジン & `mtmd` マルチモーダル音声エンコーダ
- **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — 高速ネイティブ TTS サーバー（Irodori-TTS v5 実行基盤）
- **[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)** — 日本語ゼロショット TTS モデル（[`dena-ai/Irodori-TTS-v5-Small-PDD-2step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) を含む）
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — フルデュプレックス音声対話の先駆的モデル
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — ターンテイキング予測研究
