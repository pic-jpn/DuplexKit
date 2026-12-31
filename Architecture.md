# DuplexKit — Single-Model Multi-Seq TextKV 全二重アーキテクチャ設計書

## 1. 概要と設計思想

**DuplexKit** は、追加ファインチューニングを行わない既存の汎用テキスト LLM（GGUF / `llama.cpp` + `duplex.cpp`）と高速音声サーバー（`speech.cpp` / `qwentts.cpp`）を組み合わせ、**80ms（12.5Hz / 24kHz・1,920 サンプル）** のリアルタイム全二重（Full-Duplex）音声対話を実現するリファレンス実装です。

「全二重らしさ」を決定づける以下の **5 つの不変条件** を単一プロセス・単一モデル重み共有のまま満たすよう設計されています。

1. **予測的ターン交代とフロア保持の非対称性**: 完結発話には 200〜400ms 台で応答を開始する一方、言い淀み・語尾伸び・長話（「最後まで聞いてね」等）では息継ぎで割り込まない。
2. **二層の傾聴相槌（Fast Continuer × Contextual Assessment）**: 通常の息継ぎでは事前キャッシュ済みの `neutral` 相槌（「はい」「ええ」等）を 0ms 合成待ちで即座に返し、感情変化や深い休止でのみ文脈に応じた `empathy` 相槌を生成する（直後の本編冒頭での重複感嘆詞も自動除去）。
3. **発話中オーバーラップの段階的制御（Graduated Overlap）**: AI 発話中にユーザーの声が入っても即座に単語途中でハードミュートせず、まずソフトダッキング（音量減衰）で現在の文節を滑らかに保ちながら聴き取り、相槌（`CONTINUE`）・文節末軌道修正（`STEER`）・即時停止譲り（`YIELD`）へ分岐する。
4. **スピーカー再生位置（Playout）に接地した共有現実**: LLM が内部生成したテキストではなく、**実際にスピーカーから再生された文字位置**のみをモーラ重み付きで追跡し、割り込み時は未再生トークンを `seq_rm` で KV キャッシュから厳密に巻き戻す。
5. **反射（Talker）と計画（Planner）の一貫性**: 単一モデルの KV キャッシュを 3 シーケンス（`seq_id=0/1/2`）に分離し、Talker の先行生成スロットリング隙間で Planner が `[plan]` ホワイトボードを更新する。途中反応合流（Reaction Merge）では Talker の受け一言（Bridge）を Planner へ引き継いで二重判断の矛盾を防ぐ。

```mermaid
flowchart TD
    Client["Browser / OpenAI Realtime Client (:3000)\nWebSocket /v1/realtime (24kHz PCM16 双方向)"]
    Client <-->|"80ms PCM16 + duplex.* イベント"| Engine["StreamingKVDuplexEngine (:8000)\n80ms ループ / 有声VAD / TurnPolicy"]

    Engine -->|"音響フレーム"| VAP["MaAI VAP (CPU 12.5Hz)\n音響ターン終了確率 p_now"]
    Engine -->|"16kHz PCM"| Prosody["prosody_lite (純NumPy)\n語尾伸び・疑問上昇調・声のテンション"]
    Engine -->|"増分音声"| ASR["speech.cpp ASR (:7860)\ncohere-transcribe-2.0-nano"]

    subgraph Brain["StreamingKVBrain (単一GGUFモデル・3シーケンスKV共有)"]
        Seq0["seq_id=0: Talker (前景対話)\n・LCP差分TextKV同期 + 句ピン留め\n・1トークンプローブ P(W/B/S/I) → seq_rm\n・文節KVチェックポイント + Lookaheadスロットル"]
        Seq1["seq_id=1: Overlap (発話中監視)\n・再生済/未再生コンテキスト常駐\n・C / H / Y / T プローブ → seq_rm"]
        Seq2["seq_id=2: Planner / Thinker (背景思考)\n・_PriorityRLock 1トークン刻みプリエンプション\n・[facts] / [steer] / [plan] ホワイトボード更新"]
    end

    ASR -->|"LCP差分テキスト"| Seq0
    ASR -->|"割り込みテキスト"| Seq1
    Prosody -->|"輪郭メモ (エフェメラル)"| Seq0
    VAP -->|"2段階判定"| Engine
    Seq0 <-->|"Bridge引き継ぎ / [plan]合流"| Seq2
    Seq1 -->|"CONTINUE / HOLD / YIELD / STEER"| Engine

    Seq0 -->|"文節テキスト + スタイル指令"| TTS["speech.cpp / qwentts.cpp (:7860/:7861)\nゼロショットTTS (WAV / 80ms PCM Stream)"]
    TTS --> Vocal["StreamingVocalCordBuffer\nモーラ再生位置追跡 / ソフトダック / 文節末STEER切替 / 5ms停止"]
    Vocal --> Engine
```

---

## 2. コアコンポーネント詳細

### 2.1 単一モデル 3 シーケンス KV 管理 (`duplex_kit/llm/streaming_kv_brain.py`)

単一の GGUF モデル（例: Gemma 4 12B `Q4_K_M`）をインプロセスでロードし、KV キャッシュを 3 つの独立シーケンスに分割して駆動します。

| シーケンス | 役割 | 主なメカニズム |
| :--- | :--- | :--- |
| **`seq_id=0`** | 前景 Talker & 意味プローブ | `_TextTurnInputFeeder` が ASR 仮説の LCP（最長共通接頭辞）差分のみを KV へ追記。2.6 秒以上の有声＋息継ぎ無音で句をピン留めし、長話でも ASR 窓長を一定に保つ。プローブ時は制御タグ `[W]/[B]/[S]/[I]` の 1 トークン確率を観測後に `seq_rm` で即ロールバックする。 |
| **`seq_id=1`** | AI 発話中オーバーラップ判定 | システムプロンプトを常駐させ、AI 発話中のユーザー発声検知時に「AI 再生済みテキスト」「AI 未再生予定テキスト」「割り込み発話」をプリフィルして `CONTINUE (C)` / `HOLD (H)` / `YIELD (Y)` / `STEER (T)` を判定する。 |
| **`seq_id=2`** | 背景 Planner / Thinker | `_PriorityRLock.background()` により前景を 15〜25ms 以上ブロックせず 1 トークン刻みで実行。発話中の `[facts]` / `[steer]` / `[plan]` 起票・リプランと、ターン完了後の `committed_board` 要約蒸留を担当する。 |

- **未発話中断時の KV 汚染防止**: 発声完了前（`spoken_text == ""`）に `YIELD` やロールバックが発生した場合は、`[S]「…」` を書き込まずサイレントタグ `[I]` で閉じることで、次ターン以降で LLM が無言（`…`）を自己模倣するループを防止します。

### 2.2 2 段階ターンテイキングと韻律・フロア保持 (`duplex_kit/runtime/turn_policy.py`, `duplex_kit/audio/`)

正規表現によるテキスト判定を一切使わず、**音響（MaAI VAP）× 意味（LLM ロジット）** の 2 段階で判定します。

- **Stage 1（主経路）**: `MaAI VAP` の `p_now >= vap_turn_end_thr` かつ LLM プローブが `[S]` 優勢（`P(S) >= speak_prob_paused_threshold` かつ `P(S) > P(W)`）。
- **Stage 2（フォールバック）**: VAP が慎重な場合（または未導入環境）でも、LLM が明確に完結（`P(S) >= 0.70`）かつ `llm_fallback_sil_frames` 以上の無音が続いた場合に応答開始。
- **韻律輪郭エフェメラルメモ (`prosody_lite.py`)**: 無音秒数のようなタイマー文字列は LLM に見せず、ASR テキストから欠落する **「語尾伸び継続中」** と **「語尾上昇・疑問調」** のみをプローブ直前に一時注入（直後に `seq_rm` で除去）します。
- **長話フロア保持**: 連続有声が 100 フレーム（8 秒）を超える朗読・長話では、文間の短い息継ぎ（80〜320ms）を吸気休止として扱い、早とちりカットインを抑止します。

### 2.3 二層傾聴相槌と冒頭重複除去 (`duplex_kit/runtime/duplex_engine.py`)

- **Layer 1（Fast Neutral Continuer）**: セッション開始時にペルソナ別の促し相槌（「はい」「ええ」「なるほど」等）を TTS キャッシュへ事前合成。通常の息継ぎ休止で `BACKCHANNEL` 判定が出た際は、LLM 生成・HTTP TTS 合成を待たず **0ms キャッシュヒット**で控えめな音量（`backchannel_gain`）にて即送出します。
- **Layer 2（Contextual Empathy Assessment）**: ユーザーの声のテンション・感情が変化した場面や、1 回目の促し後の深い休止でのみ文脈相槌を生成します（連続発火は抑止）。
- **冒頭重複フィルタ (`_dedup_bc_opener_iter`)**: 聴取中に「いいですね」等の相槌を打った直後の本編応答で、1 文節目に同じ感嘆詞（「わあ、いいですね！」）が繰り返された場合は自動的にスキップして本題から話し始めます。

### 2.4 段階的オーバーラップ制御と文節末シームレス合流 (`duplex_engine.py`, `thought_board.py`, `zero_shot_tts.py`)

AI 発話中にユーザーの声を検知した際、以下のグラデーションで応答します。

1. **ソフトダッキング聴取**: `HOLD` や `STEER` 途中の短い反応ではハードミュートせず、音量を `overlap_duck_gain`（既定 `0.55`）へ滑らかに減衰させたまま現在の文節を途切れさせずにユーザー発話を聴き取ります。
2. **`CONTINUE`（相槌）**: ダッキングを解除して AI はそのまま発話を継続し、ユーザーの反応履歴を次ターンのメモに保持します。
3. **`YIELD`（明確な制止・別質問）**: 5ms コサインフェードアウトで即座に再生停止し、実際に再生された文字位置（`spoken_assistant_text`）までを `seq_id=0` に同期したうえで、割り込み音声を欠落なく次ターンの聴取バッファへ引き継ぎます。
4. **`STEER`（選択・条件補足・リアクション合流）**:
   - `StreamingVocalCordBuffer.truncate_after_current_clause()` により、**現在再生中の文節を最後まで自然に言い切りつつ**、それ以降の未再生予約文節のみを破棄します（再生済み `committed_spoken` と未再生 `discarded_remaining` を重複なく厳密分離）。
   - Talker（`seq_id=0`）が再生済み範囲のみに接地した短い受け一言（Bridge、未再生内容へのフライング反応時は「まだお話ししてないですよ！」等の自然な受け）を生成して再生予約し、その確定 Bridge テキストを引き継いだ Planner（`seq_id=2`）が矛盾のない新 `[plan]` を起票して Phase 2 本編へとシームレスに合流します。

---

## 3. 評価スイート (`benchmarks/suite/`)

15 ケース（カテゴリ A: 一問一答・言い淀み、カテゴリ B: 発話中相槌・制止 YIELD・条件 STEER・同調・3 案選択リプラン・未再生フライング反応、カテゴリ C: 相槌タイミングとスパム防止、カテゴリ D: マルチターン条件上書き・途中中断既出想起・長文朗読記憶）を WebSocket `/v1/realtime` 経由の実時間 80ms ペーシングで自動計測できます。

```powershell
python -m benchmarks.suite --eagerness medium
```

各ケースについて TTFA・フライング割り込み数・相槌回数と多様性・STEER 遷移ギャップ（`steer_transition_gap_ms`）・相槌冒頭重複（`bc_echoed_in_opener`）・ステレオ録音 WAV（L=ユーザー男性声 / R=AI 女性声）が出力されます。

## 4. セッション内の反応と発話権の調整

`runtime/conversation.py` の `ConversationState` をセッションごとに保持します。発話の開始フレームと通常聴取・重複発話の区別で認識履歴を切り替えます。途中の文字起こしを確定履歴としては使用しません。

- **聴取中**　Thinker の空き時間に逐次 ASR の最新の書き起こしを渡します。モデルは発話内容から待機（W）、感情への相槌（R）、語句補完（C）、矛盾の確認（Q）を選択します。プロセス内の推論では最初の1トークンを4択に絞り、W 以外では同じ推論の続きとして短い発声文を生成します。入力に対する語句辞書や数値条件の照合は行いません。
- **AI発話中**　重複中は生成の先読み上限を0.45秒、反応直後の25フレームは0.85秒に抑えます。設定値がこれより短い場合は設定値を優先します。合成済みの音声をこの時間に切り詰める処理ではありません。
- **聞き返し・横質問**　「えっ？」「要点だけ」「ちなみに無料ですか？」などの確定した反応を受けて新しい方針を作ります。横質問には再生済みの末尾と未発話の下書きを区別して渡し、短く回答してから説明を再開するよう指示します。明示的な制止には譲ります。
- **発声の調停**　認識結果の追記は許可し、元の発話が訂正された場合、ターンが変わった場合、再生期限を過ぎた場合はキャンセルします。相槌の合成と本回答の先読みの競合を抑えるため、短い間だけ応答確定と先読みを保留します。通常の相槌と回数・間隔の制限を共有し、追加発声は1発話1回までです。これらの追加発声には Thinker が必要です。Audio KV ではバックグラウンド ASR も必要です。

`[duplex]` の `turn_eagerness` は既定の `medium` に加え、`auto` で同一発話内の休止に適応します。80ms単位で2〜12フレームの休止後に発話が再開した場合のみ記録し、4回目から移動平均に応じて判定を切り替えます。セッションをまたぐ保存はありません。`low` では上下限の確認と語句補完を控えます。`enable_listening_backchannel = false` で聴取中の追加発声を無効化できます。

追加の実機評価は次のコマンドで実行できます。標準15ケースの集計対象には含めません。

```powershell
python -m benchmarks.suite --case P1 P2 P3 P4 --eagerness auto --out-dir eval_outputs/listener
```

自動採点では相槌の有無と早すぎる本回答などを検査します。発声内容の妥当性は、レポートの `ai_backchannels` と録音、サーバーログの `[Listener]` と `BACKCHANNEL` を照合してください。P1 は出来事に即した反応、P2 は横質問への回答と説明再開、P3 は言葉探しの間の候補提示、P4 は両立しない条件を具体的に問い返すことが評価の目的です。
