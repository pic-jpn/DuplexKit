# DuplexKit

[Live Studio のエージェント設定](docs/live-studio-agent.md) — Live2D、Web・画像検索、音声で依頼したときだけの画面認識、OpenAI への任意の相談。

[English README](README.en.md)

**DuplexKit** は、**`duplex.cpp` のリファレンス実装・動作確認環境** として使える、シンプルな **Single-Model Multi-Seq TextKV** 全二重（Full-Duplex）音声対話アプリケーションです。

学習済みの汎用 LLM（GGUF / `llama.cpp`）と音声サーバー（`speech.cpp`）をそのまま組み合わせ、**OpenAI Realtime API 互換サーバー (`server/`)** と **独立した Web UI (`ui/`)** に分離した構成で、低遅延なリアルタイム全二重対話の動作を手軽に検証・カスタマイズできます。

---

## リファレンス構成（3層分離）

DuplexKit は「音声 I/O（ASR/TTS）」「OpenAI 互換 API サーバー（LLM KV 管理＋全二重制御）」「画面表示（Web UI）」を明確に分離しています。

```text
[Browser / OpenAI Realtime Client]   (ui/ :3000 — ビルド不要の静的クライアント)
        │  WebSocket /v1/realtime (24kHz PCM16 双方向 + duplex.* 可視化イベント)
        │  REST /v1/models, /v1/chat/completions, /v1/duplex/config, /v1/duplex/voices
        ▼
[DuplexKit API Server]               (server/ :8000 — 単一プロセス)
  ├── StreamingKVDuplexEngine        80ms (24kHz / 1,920 samples) 全二重制御ループ
  └── StreamingKVBrain (in-process)  duplex.cpp / llama.cpp による1モデル・マルチKV共有
        ├── seq_id=0 : 前景リアルタイム対話 (TextKV 増分プリフィル)
        ├── seq_id=1 : AI発話中の割り込み・掛け合い監視 (C / H / Y / T)
        ├── seq_id=2 : 裏思考ボード更新器 (Thinker / Thought Board)
        └── seq_id=3 : 画面解析（画像対応時）
        │  OpenAI 互換 /v1/audio/transcriptions & /v1/audio/speech
        ▼
[speech.cpp Server]                  (:7860 — 外部音声バックエンド)
  ├── ASR : cohere-transcribe-2.0-nano
  └── TTS : irodori-tts-v5-pdd2 (+ w384-48k ゼロショット音声クローン)
```

- **標準 API 互換**: `/v1/realtime` は OpenAI Realtime API のイベント形式（24kHz PCM16）に準拠しており、汎用クライアントからも接続できます。相槌・裏思考ボード・レイテンシ等の可視化情報は `duplex.*` 拡張イベントとして送信します。
- **設定の外部化とライブ編集**: すべてのパス・ポート・チューニング値は [config.example.toml](config.example.toml)（ローカル用 `config.toml`）と `prompts/` に分離されており、主要パラメータは Web UI から説明付きで即時変更・保存できます。

---

## 全二重“らしい”会話を実現する DuplexKit の制御

専用の音声対話ファインチューニングを行わず、既存の汎用 LLM と TTS の組み合わせで自然な掛け合いを実現するため、DuplexKit 側では以下の制御を行っています。

1. **1モデル・マルチシーケンス KV 共有（`seq_id=0 / 1 / 2 / 3`）**
   - ロードした単一モデル（例：Gemma 4 12B Q4_K_M）の重みを共有したまま、会話・割り込み・思考に加え、画像対応プリセットでは画面解析に専用の KV を割り当てます。
   - 前景の `seq_id=0` はストリーミング ASR の差分テキストを LCP（最長共通接頭辞）で増分プリフィルし、裏側の `seq_id=2`（Thinker）は `_PriorityRLock` の `background()` で 1 トークン刻みにプリエンプティブ実行するため、前景の応答レイテンシを邪魔しません（[duplex_kit/llm/streaming_kv_brain.py](duplex_kit/llm/streaming_kv_brain.py)）。

   ```python
   # duplex_kit/llm/streaming_kv_brain.py
   # seq_id=0 (foreground), seq_id=1 (overlap), seq_id=2 (thinker), seq_id=3 (vision)
   with self._lock.background():
       if _is_aborted():
           break
       state.pos = self.driver.decode_tokens(
           [tid], state.pos, seq_id=state.seq_id, need_last_logit=True
       )
   ```

2. **無音タイマーに頼らない Logit 駆動ターンテイキング（`[W] / [B] / [S] / [I]`）**
   - 固定の無音時間（例：800ms 待ち）で発話終了を待つ代わりに、約 240ms ごとに先頭 1 トークンの制御タグ確率 **`[W]`（待機）/ `[B]`（相槌）/ `[S]`（応答開始）/ `[I]`（無視）** をプローブし、直後に `seq_rm` でプローブ末尾だけロールバックして KV を連続状態のまま保ちます（[duplex_kit/llm/streaming_kv_brain.py](duplex_kit/llm/streaming_kv_brain.py)）。
   - 軽量な純 NumPy 韻律解析（[duplex_kit/audio/prosody_lite.py](duplex_kit/audio/prosody_lite.py)：語尾ピッチ下降・疑問の上昇調・語尾伸び・声のテンション）を一時コンテキストとして添えることで、言い淀みや継続節を待ったり、文完結と同時に約 300〜400ms の TTFA で話し始めたりできます。

   ```python
   # duplex_kit/llm/streaming_kv_brain.py (turn_push_probe)
   delta_bw = raw["B"] - raw["W"]
   delta_sw = raw["S"] - raw["W"]

   # Roll back probe suffix (+ ephemeral prosody note) so KV remains contiguous
   self.driver.seq_rm(self._seq_main, pos_before_probe, -1)
   self.pos0 = pos_before_probe
   ```

3. **文脈に合う傾聴相槌（Backchannel）**
   - ユーザーが話している途中で `p_b` や `delta_bw`（`lB - lW`）のスパイクと息継ぎ・節境界が重なった瞬間だけ、`[B]` から 2〜6 文字の短い相槌を生成して控えめな音量でオーバーラップ再生します（[duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)）。

   ```python
   # duplex_kit/runtime/duplex_engine.py
   direct_pb_bc = (
       can_bc
       and in_breath_pause
       and has_fresh_seg
       and turn_age_frames >= 8
       and st.turn_voiced_frames >= 6
       and p_b >= 0.20
   )
   ```

4. **AI 発話中の非破壊オーバーラップ判定＆割り込み同期（`C / H / Y / T`）**
   - AI が話している間にユーザーが声を発すると、`seq_id=1` を開いて **`CONTINUE (C)` / `HOLD (H)` / `YIELD (Y)` / `STEER (T)`** を即座に判定します。
   - 本気の割り込み（`YIELD`）時は 5ms コサインフェードアウトで即停止し、**「実際に声に出し終えた文字位置 (`spoken_text`)」** だけを `seq_id=0` の KV 履歴へ同期して未発話部分を破棄します（[duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)）。

   ```python
   # duplex_kit/runtime/duplex_engine.py (_sync_yield)
   self.kv_client.overlap_end()
   self.kv_client.turn_sync_interrupt(action="YIELD", spoken_text=spoken_txt)
   ```

5. **文節ストリーミング TTS とゼロショット声質の安定化**
   - 第 1 文節は最速で合成・再生して初動（TTFA）を短縮しつつ、長い文は助詞・句読点境界で一定文字数（既定 `tts_max_clause_chars = 28`）以内に自動分割して合成することで、長文応答でもゼロショット参照音声の声質が崩れにくくしています（[duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)）。

   ```python
   # duplex_kit/runtime/duplex_engine.py (_launch_kv_speak_stream)
   sub_clauses = self._split_long_clause_for_tts(clause_text, max_chars=self.tts_max_clause_chars)
   for sub_idx, sub_text in enumerate(sub_clauses):
       wav = self.tts_backend.synthesize_clause(sub_text, session.speaker_profile, style=style)
       session.vocal_buffer.enqueue_clause_waveform(
           wav, text=sub_text, pause_after_sec=style.pause_after_sec if sub_idx == len(sub_clauses) - 1 else 0.14
       )
   ```

---

## ディレクトリ構成

- `config.example.toml` — 設定テンプレート（`config.toml` にコピーして使用）
- `prompts/` — 前景システムプロンプト (`foreground_system.txt`)・裏思考プロンプト (`thinker_system.txt`)
- `duplex_kit/` — コアライブラリ（TOML 設定、TextKV Brain、Thought Board、全二重ランタイム、speech.cpp ASR/TTS、軽量韻律解析）
- `server/` — OpenAI 互換 API サーバー（`python -m server`）
- `ui/` — 独立 Web UI クライアント（`python -m ui`）
- `scripts/` — Windows (`start.ps1`) / Linux (`start.sh`) 一括起動ランチャー

---

## クイックスタート

### 1. 設定ファイルの準備
```bash
cp config.example.toml config.toml
# config.toml の [llm] model_path / llama_dir 等を環境に合わせて編集
```

### 2. モックモードで動作確認（GPU・モデル不要）

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Mock
```

**Linux:**
```bash
./scripts/start.sh --mock
```

起動完了メッセージが表示されたら、ブラウザで `http://127.0.0.1:3000` を開きます。

### 3. フル構成で起動（Single-Model Multi-Seq TextKV + speech.cpp）

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

**Linux:**
```bash
./scripts/start.sh
```

### 4. API サーバーと Web UI を個別に起動する
```bash
# API サーバー (:8000)
python -m server --config config.toml

# 独立 Web UI (:3000)
python -m ui --config config.toml
```

---

## 主なエンドポイント (`server/`)

| エンドポイント | プロトコル | 説明 |
|---|---|---|
| `/v1/realtime` | WebSocket | OpenAI Realtime API 互換（24kHz PCM16 双方向 ＋ `duplex.*` 拡張イベント） |
| `/v1/models` | GET | ロード中モデル一覧（OpenAI 互換） |
| `/v1/chat/completions` | POST | OpenAI 互換 Chat Completions（SSE ストリーミング対応、`seq_id=2` 実行） |
| `/v1/duplex/info` | GET | UI セットアップ用メタデータ・話者プリセット一覧 |
| `/v1/duplex/config` | GET / POST | ランタイム設定の取得（説明付き）・即時反映・`config.toml` 保存 |
| `/v1/duplex/voices` | POST | ゼロショット音声クローン用 参照 WAV アップロード |
| `/health` | GET | ヘルスチェック |

---

## ライセンス

`duplex.cpp` と同じく [MIT License](LICENSE) のもとで公開されています。
