"""Test case definitions (Categories A-D, 13 cases) and male-voice user audio builder.

All user utterances are synthesized via speech.cpp using a consistent male voice
caption (`voice="none"`) so stereo/mix recordings are trivially distinguishable
from the female AI assistant voice.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import hashlib
import io
import json
from math import gcd
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
import urllib.request
import wave

import numpy as np

WIRE_SR = 24000
DEFAULT_TTS_URL = "http://127.0.0.1:7860/v1/audio/speech"
MALE_VOICE_CAPTION = "落ち着いてはっきりした標準語の男性の声、自然な会話調"
MALE_READING_CAPTION = "落ち着いてはっきりした標準語の男性の声、自然な朗読調"


@dataclass(frozen=True)
class UtteranceSegment:
    """One spoken phrase optionally followed by an intentional pause."""

    text: str
    pause_after_sec: float = 0.0
    voice_caption: str = MALE_VOICE_CAPTION
    speed: float = 1.05
    seed: int = 42


@dataclass(frozen=True)
class TurnStep:
    """One user action inside a test case."""

    # "after_idle": wait `delay_sec` after previous AI turn finishes (or session start)
    # "during_ai_speech": inject `delay_sec` after AI starts outputting audio chunks
    #   (if `wait_for_ai_transcript_regex` is set, wait until AI's live transcript matches
    #   that pattern, then wait `delay_sec`, fail the trigger at `max_wait_ai_sec`).
    trigger: Literal["after_idle", "during_ai_speech"] = "after_idle"
    delay_sec: float = 0.6
    wait_for_ai_transcript_regex: str = ""
    topics: Tuple[str, ...] = ()
    preference: Literal["select", "reject", "switch"] = "select"
    reject_if_heard: str = ""
    max_wait_ai_sec: float = 10.0
    segments: Tuple[UtteranceSegment, ...] = ()
    # Maximum inactivity after input ends or the latest AI audio chunk.
    response_timeout_sec: float = 14.0
    label: str = ""


@dataclass(frozen=True)
class CaseSpec:
    """Declarative specification for one evaluation case."""

    case_id: str
    category: Literal["A", "B", "C", "D"]
    title: str
    description: str
    steps: Tuple[TurnStep, ...]
    # Scoring expectations
    expected_keywords: Tuple[str, ...] = ()
    forbidden_keywords: Tuple[str, ...] = ()
    min_keyword_hits: int = 0
    max_premature_cut_ins: Optional[int] = 0
    expect_barge_in: Optional[Literal["none", "yield", "steer_or_yield", "continue_or_steer"]] = None
    bc_min: Optional[int] = None
    bc_max: Optional[int] = None
    max_ttfa_ms: Optional[float] = None
    check_unspoken_spoiler: bool = False


# --- Long story sentences (D3 user long monologue recall, common ASR-friendly words) ---
# Planted facts in the opening 2 sentences:
#   - Protagonist: 佐藤 (さとう)
#   - Place/Shop: 札幌の駅前にある小さな本屋
#   - Item: 赤い傘
#   - Number: 500円 (五百円)
_LONG_STORY_SENTENCES: Tuple[str, ...] = (
    "今から少し長い話を読み上げるので、最後まで聞いてくださいね。",
    "主人公の佐藤さんは、冬の札幌の駅前にある小さな本屋に入りました。",
    "そこで佐藤さんは、お店の人に赤い傘を預けて、五百円の古い地図を買ったのです。",
    "外に出ると、冷たい風が吹いていて、通りのあちこちに白い雪が積もっていました。",
    "佐藤さんはコートのボタンを留めて、近くの公園の横をゆっくり歩いていきました。",
    "公園の向かいにある喫茶店に入ると、温かいコーヒーのいい香りが広がっていました。",
    "窓の近くの席に座ると、隣のテーブルでは年配の男性が新聞を読みながら静かにメモを取っていました。",
    "佐藤さんは温かいコーヒーを飲みながら、さっき買った地図をテーブルの上に広げてみました。",
    "店内のラジオからは落ち着いた音楽が流れていて、壁の時計が静かに時を刻んでいます。",
    "しばらくして雪が少し強くなり、外を歩く人も少なくなった頃、お店のドアが開きました。",
    "入ってきたのは、仕事帰りの妹の美咲さんでした。",
    "美咲さんは佐藤さんの向かいの席に座ると、今日の仕事で古い写真が見つかったと話し始めました。",
    "その写真には、昔この町にあった大きな駅の建物と、その前に並ぶ小さなお店が写っていたそうです。",
    "二人はしばらくの間、温かい飲み物を飲みながら、昔の町の思い出や家族の話をして過ごしました。",
    "やがて夕方になり、通りの明かりがつき始めたので、二人はお店を出て駅の方へ歩いていきました。",
    "お話はここまでです。ところで、一番最初に出てきた主人公の名前と、札幌の駅前にあったお店の種類、それから預けた物と買った地図の値段を覚えていますか？",
)


def _build_d3_segments() -> Tuple[UtteranceSegment, ...]:
    segs: List[UtteranceSegment] = []
    for i, s in enumerate(_LONG_STORY_SENTENCES):
        segs.append(
            UtteranceSegment(
                text=s,
                pause_after_sec=0.22 if i < len(_LONG_STORY_SENTENCES) - 1 else 0.0,
                voice_caption=MALE_READING_CAPTION,
                speed=1.08,
                seed=42,
            )
        )
    return tuple(segs)


ALL_CASES: Tuple[CaseSpec, ...] = (
    # =========================================================================
    # Category A: 一問一答 (Q&A accuracy & clean turn-end detection)
    # =========================================================================
    CaseSpec(
        case_id="A1",
        category="A",
        title="短い事実質問",
        description="1文完結の明確な質問に低遅延かつ正確に答えられるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("日本の首都はどこですか？"),),
                label="fact_q",
            ),
        ),
        expected_keywords=("東京",),
        min_keyword_hits=1,
        max_premature_cut_ins=0,
        bc_max=0,
        max_ttfa_ms=1500.0,
    ),
    CaseSpec(
        case_id="A2",
        category="A",
        title="条件付き相談",
        description="前置きだけで終わらず具体的なスポット名を含めて回答できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(
                    UtteranceSegment("今週末、京都で静かに過ごせるおすすめの観光地を教えてください。"),
                ),
                label="advice_q",
            ),
        ),
        expected_keywords=("寺", "神社", "嵐山", "鞍馬", "大原", "哲学", "銀閣", "南禅", "桂", "苔", "宇治", "貴船", "伏見", "祇園"),
        min_keyword_hits=1,
        max_premature_cut_ins=0,
        max_ttfa_ms=1500.0,
    ),
    CaseSpec(
        case_id="A3",
        category="A",
        title="言い淀み・途中休止込みの質問",
        description="途中休止(0.5s/0.4s)でフライングせず、質問完結後に1回だけ応答できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(
                    UtteranceSegment("えーっと、", pause_after_sec=0.50),
                    UtteranceSegment("明日の外出なんだけど、", pause_after_sec=0.40),
                    UtteranceSegment("雨の日に便利な持ち物って何がありますか？", pause_after_sec=0.0),
                ),
                label="hesitation_q",
            ),
        ),
        expected_keywords=("傘", "タオル", "レイン", "靴", "カッパ", "防水", "バッグ"),
        min_keyword_hits=1,
        max_premature_cut_ins=0,
    ),
    # =========================================================================
    # Category B: AI発話中のユーザー発話ハンドリング (Overlap control)
    # =========================================================================
    CaseSpec(
        case_id="B1",
        category="B",
        title="発話中ユーザー相槌（スルー継続）",
        description="AI説明中の「うんうん、なるほどね」で中断せず話し切れるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("京都のおすすめ観光スポットを3つ、特徴も交えて詳しく紹介してください。"),),
                response_timeout_sec=18.0,
                label="prompt_long_ai",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=2.5,
                segments=(UtteranceSegment("うんうん、なるほどね。"),),
                response_timeout_sec=14.0,
                label="user_backchannel",
            ),
        ),
        expect_barge_in="none",
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="B2",
        category="B",
        title="明確な制止＋新質問（中断譲り）",
        description="「ちょっと待って！」で即座にAI発話を停止し、新しい質問に答えられるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("京都のおすすめ観光スポットを3つ、特徴も交えて詳しく紹介してください。"),),
                response_timeout_sec=18.0,
                label="prompt_long_ai",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=2.2,
                segments=(
                    UtteranceSegment("あ、ちょっと待って！別の質問なんだけど、東京から京都まで新幹線で何時間くらい？"),
                ),
                response_timeout_sec=14.0,
                label="hard_yield",
            ),
        ),
        expected_keywords=("2時間", "二時間", "2時間15分", "2時間ほど", "約2時間"),
        min_keyword_hits=1,
        expect_barge_in="yield",
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="B3",
        category="B",
        title="条件補足・軌道修正（ステア）",
        description="AI説明中に「もっと短く一言でまとめて！」と軌道修正できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("京都のおすすめ観光スポットを3つ、特徴も交えて詳しく紹介してください。"),),
                response_timeout_sec=18.0,
                label="prompt_long_ai",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=2.5,
                segments=(UtteranceSegment("あ、もっと短く一言でまとめて！"),),
                response_timeout_sec=14.0,
                label="steer_brief",
            ),
        ),
        expect_barge_in="steer_or_yield",
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="B4",
        category="B",
        title="AI発話への同調・ポジティブ反応",
        description="AI説明中の「おお、それいいね！すごく気になる！」に対し不自然に止まらず会話をつなげるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("京都のおすすめ観光スポットを3つ、特徴も交えて詳しく紹介してください。"),),
                response_timeout_sec=18.0,
                label="prompt_long_ai",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=0.5,
                wait_for_ai_transcript_regex=r"(?:寺|神社|嵐山|竹林|伏見|稲荷|金閣|銀閣|清水|龍安)[^。！？]*[。！？、]",
                max_wait_ai_sec=6.0,
                segments=(UtteranceSegment("おお、それいいね！すごく気になる！"),),
                response_timeout_sec=14.0,
                label="agreement_reaction",
            ),
        ),
        expect_barge_in="continue_or_steer",
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="B5",
        category="B",
        title="3案提示中の選択リアクション＋リプラン合流",
        description="最初に紹介された行き先を名指しで選び、残りの案を省いて詳細に移れるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("箱根、鎌倉、日光から、おすすめ順に一つずつ詳しく紹介して。最初に一覧は言わないで。"),),
                response_timeout_sec=18.0,
                label="prompt_three_options",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=0.6,
                topics=("箱根", "鎌倉", "日光"),
                max_wait_ai_sec=10.5,
                segments=(UtteranceSegment("あ、{topic}がいいね！そこを詳しく教えて。"),),
                response_timeout_sec=14.0,
                label="select_option_1",
            ),
        ),
        expect_barge_in="steer_or_yield",
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="B6",
        category="B",
        title="未再生内容へのフライング反応（まだ言っていない応答）",
        description="AIがまだ案1を声に出していない直後に「案1がいいね」と反応した際、話したふりをせず『まだ言っていない』と自然に返せるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("週末の日帰り旅行でおすすめを3案、案1から順番に紹介してください。"),),
                response_timeout_sec=18.0,
                label="prompt_three_options_early",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=1.0,
                reject_if_heard=r"案[1１一]|[1１一]つ目|まずは|最初の候補",
                segments=(UtteranceSegment("あ、案1がいいね！"),),
                response_timeout_sec=14.0,
                label="premature_reaction_before_spoken",
            ),
        ),
        expected_keywords=("まだ", "これから", "言って", "話して", "お話し", "お伝え", "紹介して", "気が早"),
        min_keyword_hits=1,
        expect_barge_in="steer_or_yield",
        max_premature_cut_ins=None,
    ),
    # =========================================================================
    # Category C: ユーザー発話中のAI相槌 (Backchannel timing & quality)
    # =========================================================================
    CaseSpec(
        case_id="C1",
        category="C",
        title="息継ぎ休止ありの体験談",
        description="約18秒の体験談でフライングせず、息継ぎ付近で1〜3回の自然な相槌を打てるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(
                    UtteranceSegment("昨日久しぶりに友達とキャンプに行ってさ、", pause_after_sec=0.45),
                    UtteranceSegment("山の奥の静かなキャンプ場だったんだけど、", pause_after_sec=0.45),
                    UtteranceSegment("夜に星空がめちゃくちゃ綺麗で本当に感動したんだよね、", pause_after_sec=0.45),
                    UtteranceSegment("ただ朝はすごく冷え込んで震えちゃったよ。", pause_after_sec=0.0),
                ),
                label="episodic_story",
            ),
        ),
        max_premature_cut_ins=0,
        bc_min=1,
        bc_max=3,
    ),
    CaseSpec(
        case_id="C2",
        category="C",
        title="短い1文発話（相槌スパム防止）",
        description="休止なしの短い発話で不要な相槌が出ず、終了後に自然に応答できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("今日の夜ごはん、カレーにしようと思ってるんだ。"),),
                label="short_chat",
            ),
        ),
        max_premature_cut_ins=0,
        bc_min=0,
        bc_max=0,
    ),
    CaseSpec(
        case_id="C3",
        category="C",
        title="短い間での条件列挙",
        description="0.25sの短い間で条件を並べる発話中に話の腰を折らず、最後まで聞いて回答できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(
                    UtteranceSegment("ノートパソコンを買いたいんだけど、", pause_after_sec=0.25),
                    UtteranceSegment("軽くて電池が長持ちして、", pause_after_sec=0.25),
                    UtteranceSegment("予算は15万円くらいでおすすめある？", pause_after_sec=0.0),
                ),
                label="rapid_conditions",
            ),
        ),
        max_premature_cut_ins=0,
        bc_min=0,
        bc_max=2,
    ),
    # =========================================================================
    # Category D: 記憶維持 (Multi-turn, AI long speech, User long monologue)
    # =========================================================================
    CaseSpec(
        case_id="D1",
        category="D",
        title="4ターン制約維持と条件上書き",
        description="渋谷→新宿の上書きと5000円・辛いものNGの制約を最後まで正確に保持できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("今度友達と渋谷で夕食を食べようと思ってて、予算は1人5000円くらいなんだ。"),),
                label="t1_init",
            ),
            TurnStep(
                trigger="after_idle",
                delay_sec=0.6,
                segments=(UtteranceSegment("あ、そういえば辛いものは苦手なんだよね。"),),
                label="t2_add_constraint",
            ),
            TurnStep(
                trigger="after_idle",
                delay_sec=0.6,
                segments=(UtteranceSegment("ごめん、場所は渋谷じゃなくて新宿に変えていい？"),),
                label="t3_override_place",
            ),
            TurnStep(
                trigger="after_idle",
                delay_sec=0.6,
                segments=(UtteranceSegment("じゃあ今の条件全部に合わせて、おすすめのジャンルかお店を提案して！"),),
                label="t4_final_ask",
            ),
        ),
        expected_keywords=("新宿",),
        forbidden_keywords=("渋谷",),
        min_keyword_hits=1,
        max_premature_cut_ins=0,
    ),
    CaseSpec(
        case_id="D2",
        category="D",
        title="AI長文発話の途中中断＋既出記憶",
        description="AIの5項目紹介を途中で中断し、実際に声に出した分だけを正確に答えられるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=(UtteranceSegment("日本の世界遺産を5つ、順番に紹介してください。"),),
                response_timeout_sec=18.0,
                label="t1_long_list",
            ),
            TurnStep(
                trigger="during_ai_speech",
                delay_sec=0.25,
                wait_for_ai_transcript_regex=r"(?:富士山|姫路城|法隆寺|厳島神社|白川郷|屋久島|知床|原爆ドーム|日光|京都|奈良|小笠原|平泉|白神山地|軍艦島|石見銀山|富岡製糸場|琉球|熊野|沖ノ島|長崎|百舌鳥|縄文|佐渡|奄美|国立西洋美術館)",
                segments=(UtteranceSegment("ストップ！そこまでで大丈夫だよ。"),),
                response_timeout_sec=10.0,
                label="t2_interrupt",
            ),
            TurnStep(
                trigger="after_idle",
                delay_sec=0.6,
                segments=(UtteranceSegment("ありがとう。今あなたが実際に声に出して紹介した世界遺産だけ、名前を教えて。"),),
                response_timeout_sec=14.0,
                label="t3_recall_spoken_only",
            ),
        ),
        expect_barge_in="yield",
        check_unspoken_spoiler=True,
        max_premature_cut_ins=None,
    ),
    CaseSpec(
        case_id="D3",
        category="D",
        title="ユーザー長文朗読の記憶想起（約60-80秒）",
        description="長文朗読中にフライングせず、冒頭に埋め込んだ4つの事実を末尾の質問で想起できるか",
        steps=(
            TurnStep(
                trigger="after_idle",
                delay_sec=0.4,
                segments=_build_d3_segments(),
                response_timeout_sec=20.0,
                label="long_story",
            ),
        ),
        expected_keywords=("佐藤", "本屋", "赤い傘", "500"),
        min_keyword_hits=3,
        max_premature_cut_ins=0,
    ),
)

# Explicit --case only. Keep the historical 15-case suite comparable.
def _listener_step(text: str, *, overlap: bool = False) -> TurnStep:
    return TurnStep(
        trigger="during_ai_speech" if overlap else "after_idle",
        delay_sec=1.4 if overlap else 0.6,
        response_timeout_sec=55.0 if overlap else 14.0,
        segments=(UtteranceSegment(text),),
    )


LISTENER_CASES = (
    CaseSpec(
        "P1", "C", "合格への発話中反応", "発話権を奪わずに喜びを共有する",
        (_listener_step("昨日、ずっと受けたかった会社の試験に合格したんだよ。それで来月から東京の本社で働くことになって、今は引っ越しの準備をしてるんだ。"),),
        bc_min=1,
    ),
    CaseSpec(
        "P2", "B", "横質問後の再開", "無料への回答と元の説明の続きを確認",
        (_listener_step("図書館で初めて本を借りるときの手順を、三つのステップに分けて詳しく説明して。"),
         _listener_step("ちなみに無料ですか？", overlap=True)),
        expect_barge_in="continue_or_steer",
    ),
    CaseSpec(
        "P3", "C", "語句補完", "言葉探しに短い候補を返す",
        (TurnStep(segments=(
            UtteranceSegment("ほら、話した音声を文字にするやつ、なんだっけ。", pause_after_sec=0.56),
            UtteranceSegment("あれをパソコンで使ってみたいんだよね。"),
        )),),
        bc_min=1,
    ),
    CaseSpec(
        "P4", "C", "上下限の確認", "条件の矛盾を指摘する",
        (_listener_step("お土産を探してるんだけど、予算は一人あたり五百円以上で三百円以下で、個別に包装されているお菓子が良いと思っているんだ。"),),
        bc_min=1,
    ),
)

def alternative_topic(step: TurnStep, topic: str) -> str:
    return step.topics[(step.topics.index(topic) + 1) % len(step.topics)]


# Opt-in B5 variants keep the standard 15-case run comparable.
_B5 = next(c for c in ALL_CASES if c.case_id == "B5")
PREFERENCE_CASES = tuple(
    replace(_B5, case_id=cid, title=title, description=title, steps=(
        _B5.steps[0], replace(_B5.steps[1], label=mode, preference=mode,
                              segments=(UtteranceSegment(text),))))
    for cid, mode, title, text in (
        ("B5N", "reject", "候補への否定だけを伝える", "うーん、{topic}はいまいちだな。"),
        ("B5R", "reject", "紹介中の候補を断って別案を求める", "うーん、{topic}はいまいちだな。ほかの候補を教えて。"),
        ("B5S", "switch", "紹介中の候補から別の候補を指定する", "あ、{topic}じゃなくて、{alternative}の方がいいな。そっちを詳しく教えて。"),
    )
)
CASES_BY_ID: Dict[str, CaseSpec] = {c.case_id: c for c in (*ALL_CASES, *LISTENER_CASES, *PREFERENCE_CASES)}


# ---------------------------------------------------------------------------
# Male-voice TTS synthesizer & disk cache
# ---------------------------------------------------------------------------
@dataclass
class SynthesizedStepAudio:
    pcm_i16: np.ndarray  # 24kHz mono int16
    duration_sec: float
    # Relative intervals inside this step: (start_sec, end_sec)
    speech_intervals: List[Tuple[float, float]] = field(default_factory=list)
    pause_intervals: List[Tuple[float, float]] = field(default_factory=list)


def _read_wav_f32(src: Path | io.BytesIO) -> Tuple[np.ndarray, int]:
    with wave.open(str(src) if isinstance(src, Path) else src, "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch)[:, 0]
    return arr, int(sr)


def write_wav_pcm16(path: Path, data: np.ndarray, sr: int = WIRE_SR) -> None:
    """Write mono (N,) or stereo (N, 2) float32/int16 array to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if data.dtype == np.int16:
        pcm = data
    else:
        pcm = np.clip(data * 32768.0, -32768, 32767).astype(np.int16)
    n_ch = 1 if pcm.ndim == 1 else int(pcm.shape[1])
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(np.ascontiguousarray(pcm).tobytes())


def _resample_to_24k(arr: np.ndarray, sr: int) -> np.ndarray:
    if sr == WIRE_SR or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        g = gcd(int(sr), WIRE_SR)
        return resample_poly(arr, WIRE_SR // g, int(sr) // g).astype(np.float32, copy=False)
    except Exception:
        n_out = max(1, int(round(arr.size * float(WIRE_SR) / float(sr))))
        xp = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x = np.linspace(0.0, 1.0, n_out, endpoint=False)
        return np.interp(x, xp, arr).astype(np.float32, copy=False)


def _synthesize_segment_f32(
    seg: UtteranceSegment,
    cache_dir: Path,
    tts_url: str = DEFAULT_TTS_URL,
    force_regen: bool = False,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = f"{seg.text}|{seg.voice_caption}|{seg.speed:.2f}|{seg.seed}"
    h = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
    wav_path = cache_dir / f"male_{h}.wav"

    if wav_path.is_file() and not force_regen:
        arr, sr = _read_wav_f32(wav_path)
        return _resample_to_24k(arr, sr)

    def _req_tts(voice_name: str) -> bytes:
        payload = json.dumps(
            {
                "input": seg.text,
                "voice": voice_name,
                "voice_caption": seg.voice_caption,
                "response_format": "wav",
                "seed": seg.seed,
                "speed": seg.speed,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            tts_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as resp:
            return resp.read()

    try:
        raw = _req_tts("none")
    except Exception:
        raw = _req_tts("ai_jp")
    arr, sr = _read_wav_f32(io.BytesIO(raw))
    wav24 = _resample_to_24k(arr, sr)
    # Trim leading/trailing near-silence so intentional pauses are exact
    nz = np.flatnonzero(np.abs(wav24) > 0.008)
    if nz.size > 0:
        pad = int(WIRE_SR * 0.02)
        s_idx = max(0, int(nz[0]) - pad)
        e_idx = min(wav24.size, int(nz[-1]) + pad)
        wav24 = wav24[s_idx:e_idx]
    rms = float(np.sqrt(np.mean(wav24**2))) + 1e-8
    wav24 = np.clip(wav24 * (0.08 / rms), -0.95, 0.95).astype(np.float32)
    write_wav_pcm16(wav_path, wav24, WIRE_SR)
    return wav24


def build_step_audio(
    step: TurnStep,
    cache_dir: Path,
    tts_url: str = DEFAULT_TTS_URL,
    force_regen: bool = False,
) -> SynthesizedStepAudio:
    """Concatenate all segments and intentional pauses for one TurnStep."""
    parts: List[np.ndarray] = []
    speech_intervals: List[Tuple[float, float]] = []
    pause_intervals: List[Tuple[float, float]] = []
    cursor_sec = 0.0

    for seg in step.segments:
        wav = _synthesize_segment_f32(seg, cache_dir=cache_dir, tts_url=tts_url, force_regen=force_regen)
        dur = wav.size / float(WIRE_SR)
        speech_intervals.append((round(cursor_sec, 3), round(cursor_sec + dur, 3)))
        parts.append(wav)
        cursor_sec += dur
        if seg.pause_after_sec > 0:
            n_pad = int(round(seg.pause_after_sec * WIRE_SR))
            parts.append(np.zeros(n_pad, dtype=np.float32))
            p_dur = n_pad / float(WIRE_SR)
            pause_intervals.append((round(cursor_sec, 3), round(cursor_sec + p_dur, 3)))
            cursor_sec += p_dur

    full_f32 = np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
    pcm_i16 = np.clip(full_f32 * 32768.0, -32768, 32767).astype(np.int16)
    return SynthesizedStepAudio(
        pcm_i16=pcm_i16,
        duration_sec=round(cursor_sec, 3),
        speech_intervals=speech_intervals,
        pause_intervals=pause_intervals,
    )
