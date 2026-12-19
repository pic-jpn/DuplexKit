# DuplexKit — 音声ネイティブ全二重（Full-Duplex）アーキテクチャ設計書

## 1. 概要と設計思想

本プロジェクトは、**「音声対応マルチモーダル LLM（Gemma 4 + `--mmproj`）へ生音声を直接入力し、追加学習ゼロのまま 1 回のストリーミング推論で応答生成・文脈ターン判定・AI 発話中のオーバーラップ制御（`CONTINUE` / `HOLD` / `YIELD` / `STEER`）を統合実行し、ゼロショット TTS 声帯バッファと組み合わせて 80ms 周期で全二重（Full-Duplex）対話を行うシステム」**（Route-A: Audio-Native Perception + In-Flight Steering）です。

従来のカスケード型（VAD → ASR 文字化 → 正規表現・別体判定器 → 破棄して再生成）では、ASR 遅延と誤認識が後段すべてに波及し、声色・笑い・語尾イントネーションといったパラ言語情報も失われていました。本アーキテクチャでは、**ASR や別体の System-1 判定モデルを排した Single-Brain 構成** を採用し、以下の 3 層を 80ms（12.5Hz / 24kHz・1,920 サンプル）の完全ノンブロッキングループ上で並列稼働させます。

1. **80ms 音響有声 VAD（`_SimpleAudioVAD`）**: 帯域エネルギー比と自己相関ピッチ周期性により、約 0.2ms で人声のみを抽出（打鍵音・クリック音等の非人声ノイズを除外）し、240ms プリロールを保持。
2. **音声ネイティブ Single-Brain（`NativeAudioDuplexBrain` / `llama-server --mmproj`）**: 3 スロット並列（`-np 3`）と KV キャッシュ再利用（`--cache-reuse 256`）により、本編応答・発話中オーバーラップ制御・非同期メモリ書き起こしを相互にブロックせず実行。
3. **非破壊・文節同期 ゼロショット声帯（`StreamingVocalCordBuffer` + `Irodori-TTS`）**: 任意参照 WAV からのゼロショット音声クローン、非破壊 `HOLD` / 仮ダッキング、文節末シームレス差し替え（`STEER`）、5ms フェードアウト停止（`YIELD`）を実装。

```mermaid
flowchart TD
    Mic["マイク入力 (24kHz / 80ms) → AEC → 有声VAD"]

    Mic -->|"① ユーザーが話し終えたとき\n(160ms無音で先行 / 320msで確定)"| S0
    Mic -->|"② AI発話中にユーザー音声が入ったとき\n(240ms仮ダック → 480msで判定)"| S1

    subgraph Brain["Gemma 4 + 音声エンコーダ (llama-server :8080 / 3スロット並列)"]
        S0["Slot 0: 本編応答 & 発話完結判定\n・途中なら WAIT / NUDGE / IGNORE\n・完結ならトーン＆間タグ付きで応答生成"]
        S1["Slot 1: 発話中オーバーラップ制御\n・CONTINUE (継続) / HOLD (一時停止)\n・YIELD (即譲り) / STEER (軌道修正)"]
        S2["Slot 2: 非同期メモリ書き起こし\n・ターン完了後の空き時間に履歴をテキスト化"]
    end

    S0 -->|"応答テキスト\n(第1文節即送出 / 第2文節以降結合)"| TTS["speech.cpp (:7860 / Vulkan)\nIrodori-TTS v5 PDD-2step + w384-48k"]
    S1 -->|"STEER 時のみ\n修正テキスト"| TTS
    S1 -->|"CONTINUE / HOLD / YIELD\n直接制御"| Vocal

    TTS --> Vocal["StreamingVocalCordBuffer\n80ms再生 / HOLD / 文節末STEER差し替え / 5ms停止"]
    Vocal --> Spk["スピーカー出力 (Web AudioWorklet)"]

    S0 -.->|"ターン完了後"| S2
```

---

## 2. コアアーキテクチャ詳細

### 2.1 超軽量 80ms 音響有声 VAD ＆ 音声前処理 (`duplex_kit/runtime/native_audio_duplex.py`)
- **`_SimpleAudioVAD`**:
  - 単純な音量（RMS）判定ではなく、`100–3800Hz` の音声帯域エネルギー比と FFT 自己相関による声帯ピッチ周期性（`80–420Hz`）を約 0.2ms で算出し、キーボード打鍵音・マウスクリック・衝撃音・風切り音を除外します。
  - 直前 3 フレーム（240ms）のプリロール波形を常時保持し、発話開始時の語頭子音欠けを防ぎます。
  - 適応ノイズフロアにより環境雑音レベルへ自動追従します。
- **音声エンコード (`encode_pcm_to_wav_base64`)**:
  - DC オフセット除去、前後無音トリム（オーディオエンコーダの無駄トークン削減による TTFT 短縮）、主話者基準 RMS（`_SimpleAudioVAD.primary_speaker_rms`）に対する相対音量保持正規化（既定上限 2.0 倍・遠方低音量時は 1.25 倍以下に抑制し、第三者発話の前景化を防止）、窓付き sinc ローパスフィルタ付き 24kHz → 16kHz アンチエイリアス・リサンプリングを行い、16-bit mono WAV Base64 として `llama-server` へ送信します。主話者比で著しく小さい遠方音声（既定 `-9 dB` 以下）には軽量の音量メモを添え、第三者発話の `[IGNORE]` / `[CONTINUE]` 判定を補助します。

### 2.2 3 スロット並列 Single-Brain ＆ 非同期メモリ補完 (`NativeAudioDuplexBrain`)
`llama-server`（Windows ネイティブ ROCm または Vulkan, port `8080`）を `-np 3 -c 3072 --cache-reuse 256 --reasoning off` で起動し、スロット別の Keep-Alive + `TCP_NODELAY` コネクションで役割を完全分離しています（12B モデル時は MTP 投機デコード `--spec-type draft-mtp` も自動有効化）。

| スロット | 用途 | 役割と最適化 |
| --- | --- | --- |
| **Slot 0** | 本編ターン応答・文脈 EoT 判定 | システムプロンプト＋直近テキスト履歴の Prefix KV を常時ヒットさせ、生音声入力から直接応答文節を生成。 |
| **Slot 1** | AI 発話中オーバーラップ制御 | 発声済みテキスト・未発声予定テキストとユーザー割り込み生音声を同時入力し、4 行動（`CONTINUE/HOLD/YIELD/STEER`）を単一ストリームで判定。 |
| **Slot 2** | 非同期メモリ書き起こし | 本編 LLM＋TTS 合成が完了した後のアイドル時間にのみ起動し、確定ユーザー音声を簡潔なテキストへ書き起こして履歴へ補完。過去ターンの生音声を再エンコードしないため、マルチターンでも TTFT が劣化しない。 |

### 2.3 投機的ターン先行生成 ＆ 文脈ベース EoT 制御 (`_SpeculativeNativeDraft`)
- **160ms 無音でのゼロ副作用先行起動**:
  - ユーザー発話（400ms 以上の有音）後に 160ms（2 フレーム）の無音を検知した時点で、音声出力や会話履歴を一切変更しないドラフト状態で `respond_direct_audio_stream(..., allow_wait=True)` と第 1 文節 TTS 合成を裏起動します。
- **1 回推論での先頭タグ分岐**:
  - `[WAIT]`: 接続表現や息継ぎ（「〜んだけど」「〜て」「昨日さ、」等）による発話途中 → バッファを保持したまま続きを待機（1.76 秒無音継続時は安全タイムアウトで確定応答）。
  - `[NUDGE]`: 「えーっと…」「あのー…」等の言い淀み → 480ms 以上無音が続いた場合のみ、続きを促す極短相槌（「うんうん」「はい、どうぞ」等）を放出。
  - `[IGNORE]`: 物音・雑音・無音のみ → バッファを静かに破棄。
  - `[C]` / `[G]` / `[E]` / `[N]`: 発話完結 → そのまま同じ推論ストリームで応答本文を生成。
- **ゼロ副作用アボート ＆ 状態機械ガード（`_TurnStateGuard` / `_SessionMaintenancePolicy`）**:
  - ユーザーが話し再開した場合は `turn_check_epoch` 更新と同時にドラフトを即座に破棄し、フライング発話を完全に防止します。
  - `_TurnStateGuard` により、有声未観測時の孤立 EoT 遮断（`orphan_eager_dropped`）、`[WAIT]` や直前投機後の重複発火マスク＋有声再アーム（`voice_rearmed` ＋ 160ms クールダウン）を保証します。
  - そのまま 320ms（4 フレーム）無音に達して EoT 確定した時点で、ステージング済みの第 1 文節音声を即座に声帯バッファへコミットします。
  - 長時間対話では `_SessionMaintenancePolicy` が静穏境界（480ms 無音）またはハード上限で履歴を `user` 起点に安全コンパクションします。
- **選択的 `<think>` ＆ 過去ターン思考ブロック自動削除**:
  - 通常雑談は `enable_thinking=False` で低 TTFT を維持しつつ、ツール登録セッション等では `native_audio_selective_thinking_mode="auto"` により `<think>...</think>` 思考と `<tool_call>` 抽出を自動有効化します。
  - `ClauseStreamParser` と `_build_clean_history_messages` により `<think>...</think>` が音声出力や過去履歴 KV キャッシュへ漏れるのを防ぎます。

### 2.4 AI 発話中オーバーラップ制御 ＆ インフライト・ステアリング
AI が本編発話中にユーザーの有声音を検知すると、以下の 2 段階で全二重制御を行います。

1. **240ms 非破壊仮ダッキング**: 有音 3 フレーム（240ms）で音量を `0.74` 倍（`-2.6dB`）へ滑らかに減衰（フレーム破棄なし）。
2. **480ms（または短バースト終了）音声ネイティブ 4 択判定**:
   - **`[CONTINUE]`**（相槌・頷き・笑い・物音）: 仮ダッキングを解除して AI はそのまま発話を継続。
   - **`[HOLD]`**（言いかけ・ためらい）: 声帯バッファを破棄せず一時停止し、ユーザーが 640ms 黙り続ければ非破壊で自動再開。
   - **`[YIELD]`**（明確な制止・ストップ要求）: 先頭 5ms コサインフェードアウトで即停止し、実際に口に出し終えた文字までを履歴へ記録してターンを譲る。
   - **`[STEER]`**（感想・ツッコミ・要望・話題変更）: 同じ推論ストリームのまま直後に修正済み応答文節を生成し、`StreamingVocalCordBuffer.truncate_after_current_clause()` により **現在再生中の 1 文節を言い切った直後に後続キューをシームレス差し替え** る。

### 2.5 文脈ディレクター（トーン＆間制御）＆ ゼロショット声帯
- **インライン表現タグ**: LLM が文頭・文中で出力する 1 文字トーンタグ `[C]`（cheerful）/ `[G]`（gentle）/ `[E]`（empathetic）/ `[N]`（natural）と、文末ポーズタグ `[p:s]`（短い間 0.24s）/ `[p:m]`（標準 0.48s）/ `[p:l]`（深い間 0.72s）を `ClauseStreamParser` で解析し、TTS の話速（`duration_scale`）・抑揚 CFG・文間ポーズを動的制御します。
- **第 1 文節最速送出 ＆ 第 2 文節以降の結合合成 (`_coalesce_post_first_clauses`)**:
  - 第 1 文節は TTFA 最優先で即座に TTS へ送出し、第 2 文節以降は同一トーンが続く限り最大 48 文字まで 1 回の合成へまとめることで、文間の息継ぎ・抑揚・感情の一貫性を保ちます。
  - 既定の **`speech.cpp`（Windows ネイティブ Vulkan `:7860` / `irodori-tts-v5-pdd2` Q8_0 + `w384-48k` 蒸留デコーダ）** では、事前エンコード済み話者（`.voice.gguf`）を用いて全文を 2-step で一貫合成し、`instructions` と `speed` でトーン・話速を制御します（`tts_first_clause_ms` 約 `47〜70 ms`）。
- **声帯バックエンド**: 既定の Windows ネイティブ Vulkan `speech.cpp`（`speech_cpp`）のほか、WSL2 ROCm `Irodori-TTS`（`wsl_irodori` / `http`）やオフライン動作確認用 `formant_mock` に対応します。

---

## 3. 実測パフォーマンス（Route-A 80ms 実時間ペーシング検証値）

AMD Radeon RX 9060 XT 環境（Windows ネイティブ ROCm `llama-server` Gemma 4 4B + `--mmproj` `:8080 -np 3` ＋ Windows ネイティブ Vulkan `speech.cpp` `irodori-tts-v5-pdd2` Q8_0 + `w384-48k` `:7860`）での実測値（`eval_outputs/route_a_speech_cpp_bench`）：

- **LLM 先頭トークン遅延 (`llm_ttft_ms`, KV キャッシュヒット時)**: **`96.0〜168.3 ms`**
- **投機的先行合成有効時の通常ターン応答**:
  - `llm_first_clause_ms` **`249.3〜316.2 ms`** / `tts_first_clause_ms` **`67.4〜70.0 ms`** / EoT 確定後 `total_ttfa_ms` **`159.2〜223.3 ms`**（発話終了〜初回発声ギャップ **`480〜720 ms`**）
- **AI 発話中オーバーラップ制御**:
  - 相槌クリップ → **`[CONTINUE]`** 判定（中断なし）
  - 割り込み・話題転換 → **`[YIELD]`** / **`[STEER]`** 判定（`in_flight_steer` 時 `tts_first_clause_ms` **`47.5 ms`** / 発話終了〜軌道修正発声ギャップ **`80 ms`**）

---

## 4. Route-B: ストリーミング KV 追記型・文脈主導全二重アーキテクチャ（`llama.dll` + `mtmd.dll` 直接制御）

Route-A の HTTP `llama-server` 構成では、LLM 推論自体は文脈ベースであっても「いつ LLM を呼び出すか」のトリガーに無音時間タイマーが必要でした。Route-B では **`llama-server` を外し、Windows ネイティブ ROCm の `llama.dll` + `mtmd.dll` を直接駆動する専用サーバー（`streaming_kv_server.py`）** を導入し、**無音時間ではなく文脈と韻律の連続確率分布（ロジット）でターン制御・相槌・割り込みを一元実行**します。

```mermaid
flowchart TD
    Mic["マイク入力 (24kHz / 80ms) → 適応ゲイン正規化 → 16kHz PCM"]

    Mic -->|"通常ターン: 400msチャンク追記\n(mtmd_audio_stream 状態保持エンコード)"| Seq0
    Mic -->|"AI本編発話中: 240ms有音で開始\n→ 400msチャンク追記"| Seq1

    subgraph WinBrain["streaming_kv_server.py (:8080 / Windows ROCm llama.dll + mtmd.dll)"]
        Seq0["seq_id=0: 本編ターン連続KV\n・音声埋め込み追記 (~3-6ms)\n・1トークン確率プローブ P(W/B/S/I) → KVロールバック\n・[S]確定時は再エンコードゼロで直接SSE応答生成\n・休止同期時は /turn/gen_bc で1語相槌生成 → ロールバック"]
        Seq1["seq_id=1: 常駐オーバーラップ制御KV (SWA対応)\n・0.05msで seq_rm リセット + AI発話状態prefill (~5ms)\n・4択確率プローブ P(C/H/Y/T) → KVロールバック\n・[T]確定時はそのまま直接SSE軌道修正生成"]
    end

    Seq0 -->|"応答SSE / 相槌1語"| TTS["speech.cpp (:7860 / Vulkan)\nIrodori-TTS v5 PDD-2step + w384-48k"]
    Seq1 -->|"STEER修正SSE"| TTS
    Seq1 -->|"CONTINUE / HOLD / YIELD"| Vocal

    TTS --> Vocal["StreamingVocalCordBuffer\n80ms再生 / is_speaking_turn 判定 / 文節末STEER差し替え"]
    Vocal --> Spk["スピーカー出力 (Web AudioWorklet)"]
```

### 4.1 コアメカニズム
- **状態保持型ストリーミング音声エンコード（`mtmd_audio_stream`）**:
  - Gemma 4 E4B の音声トークン（25Hz / 40ms per token / `non_causal=False`）を、エンコーダ内部状態を維持したまま 400ms 単位で追記するため、チャンク境界の品質劣化がなく一括入力と同一水準の理解精度を保ちます。
- **1 トークン・ロジットプローブ ＆ KV ロールバック（`llama_memory_seq_rm`）**:
  - 400ms ごとに一時的に `<audio|><turn|>\n<|turn>model\n<|channel>thought\n<channel|>[` を追記して 1 トークン目の確率分布 `P(W)` / `P(B)` / `P(S)` / `P(I)` および `lB - lW` を観測し、即座にプローブ分だけを KV から巻き戻します。これにより、ユーザー音声の埋め込みが KV 上で途切れず連続保持されます。
  - 語尾被せ防止のため、`P(S)` 確定時は最低 `160ms`（`sil >= 2`）の音節終了を確認してから応答を開始し、応答生成時は `[S]「`（`STEER` 時は `[T]「`、`gen_bc` 時は `[B]「`）を強制プレフィックスとして思考文の混入を防ぎます。
- **80ms 休止同期の自然な相槌 ＆ 重複感嘆詞の抑止**:
  - 400ms チャンク境界を待たず、80ms ループ上で `320ms` 休止（`sil == 4`）かつ直前プローブが `P(W) >= 0.85` の瞬間に `POST /v1/duplex/turn/gen_bc` を即起動し、発話の「間」に合わせて 1 語相槌を放出します。
  - 直前 3 回の相槌語を回避リストとして渡し、5 秒クールダウンを設けることで単調さを防ぎます。また相槌直後の本編応答では、先頭の重複感嘆詞（「わあ、」「へえ、」等）を除去して自然に本題へ繋ぎます。
  - 声帯バッファ側は `is_speaking_turn`（相槌以外の本編発話中のみ `True`）を参照することで、AI 自身の相槌音声によるユーザーターン誤リセットを防止しています。
- **SWA 対応 `seq_id=1` 常駐オーバーラップ制御**:
  - Gemma 4 は SWA（Sliding Window Attention）層を持ち `llama_memory_seq_cp` が使えないため、`seq_id=1` にオーバーラップ制御用システムプロンプトを常駐させ、割り込み発生ごとに `llama_memory_seq_rm`（約 `0.05ms`）で巻き戻して `seq_id=0` を一切汚さずに `C / H / Y / T` を連続判定します。

### 4.2 実測パフォーマンス（Route-B 80ms 実時間ペーシング評価値）
AMD Radeon RX 9060 XT 環境（Windows ネイティブ ROCm `streaming_kv_server.py` Gemma 4 4B + `speech.cpp` `:7860` / `eval_outputs/streaming_kv_eval`）：
- **1 ステップの連続プローブ遅延 (`probe_ms`)**: **`58〜66 ms`**（音声エンコード `~24ms` + KV 追記 `~3-6ms` + ロジットプローブ `~30ms` + ロールバック `< 0.1ms`）
- **通常ターン応答**: `llm_ttft_ms` **`54.3〜67.2 ms`** / `tts_first_clause_ms` **`79.1〜108.1 ms`** / `total_ttfa_ms` **`282.9〜485.4 ms`**（語尾被せゼロ）
- **途中休止・長話の相槌生成 (`gen_bc`)**: **`74〜98 ms`**（休止開始から約 `380〜450ms` で「間」に同期して放出）
- **AI 発話中オーバーラップ制御**: 相槌（`CONTINUE`, `p_int=0.001`）は誤中断ゼロ、明確な制止（`HOLD 0.991 → YIELD 0.969`）は即停止、話題転換（`HOLD 0.885 → STEER 0.820`）は文節末でシームレス軌道修正。

### 4.3 `TEXT_ONLY` モード（Streaming ASR → LCP 差分テキスト KV による全テキスト LLM 対応）
`duplex.cpp` のケーパビリティ判定（`duplex_kv_get_input_mode()`）が `DUPLEX_KV_INPUT_TEXT_ONLY`（`mmproj` なし、または音声非対応 `mmproj`）を返した場合、`StreamingKVBrain` はモデル名ハードコードなしで自動的に `_TextTurnInputFeeder` へ切り替わります。

- **LCP（最長共通プレフィックス）差分 KV 同期（`duplex_kv_text_sync`）**:
  - 240ms ごとに CPU `sherpa-onnx` SenseVoiceSmall INT8（`duplex_kit/audio/sherpa_streaming_asr.py`）が仮認識テキストを出力し、前回 KV へ書き込んだトークン列との LCP を算出して変化した末尾以降だけを `seq_rm` → `decode_tokens` します。
  - 発話中から KV プリフィルが完了しているため、従来のカスケード型（無音待ち → ASR → 全文プリフィル）とは異なり、音声ネイティブ版とほぼ同等の低遅延応答・休止同期相槌・`seq_id=1` オーバーラップ制御がそのまま動作します。
- **実測評価（6 シナリオ / CPU SenseVoice + `speech.cpp` `sample_voice`）**:
  - **`Gemma-4-12B-It` (`Q4_K_M`, 音声エンコーダ非搭載)**: 全 6 シナリオ完走（通常発話 LLM TTFT `93.4ms`、言い淀み・16 秒長話ともに早とちりゼロ＆相槌 2 回、発話中相槌 `CONTINUE` 誤中断ゼロ、制止 `YIELD` `p_int=1.0` で即停止）。
  - **`Qwen3-8B` (`Q4_K_M`, `<think>` 自動抑制)**: 1 ステップ `60〜90ms` で軽快動作し、言い淀み待機・16 秒長話の 3 回相槌・発話中 `CONTINUE` / `YIELD` を高精度に実行。
