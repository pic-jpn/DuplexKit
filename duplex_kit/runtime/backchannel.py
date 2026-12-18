from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import json
import re
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from ..audio.streaming_ear import (
    ParalinguisticFeatures,
    StreamingEar,
    _REQUEST_TE_EXCLUDE_RE,
    is_complete_utterance_text,
    is_continuation_utterance_text,
    is_hesitation_filler_text,
)
from ..llm.backends import BaseLLMBackend, SpeechStyleDirective
from ..models.config import DuplexKitConfig
from ..tts.zero_shot_tts import BaseZeroShotTTSBackend, SpeakerProfile
from .turn_gate import System1TurnGate

_DIRECT_QUESTION_OR_REQUEST_RE = re.compile(
    r"(ですか|ますか|でしょうか|だろうか|かな|かしら|"
    r"くれる|くれ|くれます|くれない|くれるの|もらえる|もらえるの|もらえます|もらえるかな|もらえますか|"
    r"教えて|調べて|おすすめして|お願い|ほしい|たいです|いいかな|どうかな|どう思う|どう思います|"
    r"ありますか|いませんか|できますか|いいですか)$"
)
_TURN_FINAL_QUESTION_RE = re.compile(
    r"(ですか|ますか|でしょうか|だろうか|かな|かね|かしら|"
    r"くれる|くれ|くれます|くれない|くれるの|もらえる|もらえるの|もらえます|もらえるかな|もらえますか|"
    r"教えて|調べて|おすすめして|お願い|ほしい|たいです|いいかな|どうかな|ありますか|いませんか|できますか|いいですか|"
    r"んだ|んだよ|んだね|だよね|だよ|だね|ます|です|した|ました|でした)[。！!？?]*$"
)
_EXPLICIT_CONTINUATION_RE = re.compile(
    r"(けど|けれど|けれども|のに|から|ので|ながら|たり|ていて|てて|てるんだけど|"
    r"なんだけど|んだけど|んですが|んで|んでさ|でさ|てさ|けどさ|からさ|続きで|してて|って|というか|あと|それで)$"
)
_TRAILING_CLAUSE_TE_DE_RE = re.compile(r"[^\s]{3,}(?:[てで]|ており|まして)$")
_TOPIC_MARKER_TE_EXCLUDE_RE = re.compile(
    r"(について|に関して|に対して|にとって|として|によって|において|にかけて|をめぐって|にあたって)"
)
_INTERROGATIVE_CUE_RE = re.compile(
    r"(なに|何|どこ|いつ|だれ|誰|どう|なぜ|なんで|どれ|いくつ|いくら|どんな|どのよう)"
)
_CLAUSE_CUE_ANYWHERE_RE = re.compile(
    r"(けど|けれど|けれども|のに|から|ので|ながら|たり|ていて|てて|てるんだけど|"
    r"なんだけど|んだけど|んですが|んで|んでさ|でさ|てさ|けどさ|からさ|続きで|してて|というか|ねえ聞いてよ)"
)
_CLAUSE_TE_DE_ANYWHERE_RE = re.compile(r"[^\s、。]{4,}(?:[てで]|ており|まして)(?:[、，]|.{0,4}$)")
_REQUEST_OR_AUX_TE_ANYWHERE_RE = re.compile(
    r"(教えて|調べて|考えて|相談して|おすすめして|提案して|確認して|探して|待って|聞かせて|見せて|手伝って|説明して|"
    r"てくれ|てもら|てくだ|ていただ|てほし|てもいい|ていい|てみ|こんだて|献立|すべて|全て|はじめて|初めて|おもて|あさって)"
)
_PAUSE_CLAUSE_END_RE = re.compile(
    r"(?:けど|けれど|けれども|のに|から|ので|ながら|たり|し|て|で|んで|"
    r"てさ|でさ|けどさ|からさ|んでさ|続きで|してて|聞いてよ)[。、，…ー〜]*$"
)

_DISALLOWED_AI_BC_MAIN_RE = re.compile(
    r"(?:私は|僕は|わたしは|ますよ|ですよ|ください|しましょう|いたします|"
    r"お調べ|教え|おすすめ|でしょうか|<tool_call)"
)

_ALLOWED_EMOJIS = ("😊", "😆", "🫶", "😥", "😲", "🤔", "👌")
_EMOJI_STRIP_RE = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")
_BRACKET_STRIP_RE = re.compile(r"[\[\]「」『』\"'`\*#]|<[^>]*>")


@dataclass(frozen=True)
class BackchannelDecision:
    """発言内容・声の相対テンション・話者ペルソナに合わせて動的生成された相槌・短い共感仕様."""

    text: str  # TTS入力用 (感情絵文字付き: 例 "😥それは大変だ…")
    category: str  # 動的カテゴリ / 感情ラベル
    style: SpeechStyleDirective
    spoken_text: str = ""  # 絵文字を除いた純粋な発話テキスト (ログ・本編プロンプト引き継ぎ用)
    emoji: str = "👌"
    is_skip: bool = False


@dataclass
class PreparedBackchannel:
    """裏スレッドで投機的に生成・合成が完了した相槌音声パッケージ."""

    epoch: int
    speech_frames: int
    partial_text: str
    prosody: ParalinguisticFeatures
    decision: BackchannelDecision
    waveform_24k: Optional[torch.Tensor]
    asr_ms: float = 0.0
    gate_ms: float = 0.0
    llm_ms: float = 0.0
    tts_ms: float = 0.0
    total_ms: float = 0.0


def is_direct_question_or_command_text(text: str) -> bool:
    """部分テキストが明確な直接質問・依頼であり相槌で被せるべきでないかを判定する (Whisper自動句点「。」は無視)."""
    clean = re.sub(r"\s+", "", text or "")
    if not clean:
        return False
    if clean.endswith(("?", "？")):
        return True
    stripped = clean.rstrip("。、，！!…ー〜")
    if not stripped:
        return False
    if _DIRECT_QUESTION_OR_REQUEST_RE.search(stripped):
        return True
    if len(clean) < 28 and _INTERROGATIVE_CUE_RE.search(clean) and not _CLAUSE_CUE_ANYWHERE_RE.search(clean):
        return True
    return False


def is_turn_final_or_topic_text(text: str) -> bool:
    """部分テキストが直接質問・依頼・短い話題導入（「〜について」等）で相槌不適かどうかを返す."""
    clean = re.sub(r"\s+", "", text or "")
    if not clean:
        return False
    if is_direct_question_or_command_text(clean):
        return True
    stripped = clean.rstrip("。、，")
    return bool(
        len(stripped) < 18
        and stripped.endswith(("について", "に関して", "に対して", "にとって", "として", "によって", "において"))
    )


def _clean_and_validate_ai_backchannel(raw_text: str) -> Optional[str]:
    """
    Open-Vocabulary 相槌テキスト（「あ〜、確かに…」「そうですねぇ」等）を読点・長音を保ったまま検証する.
    本編の回答文や長すぎる文のみ構造的に除外する.
    """
    spoken = _EMOJI_STRIP_RE.sub("", raw_text or "")
    spoken = _BRACKET_STRIP_RE.sub("", spoken).strip()
    if not spoken:
        return None
    spoken = re.split(r"[。\n]", spoken)[0].strip()
    if not spoken or spoken.upper().startswith("SKIP"):
        return None
    if "?" in spoken or "？" in spoken:
        return None
    if _DISALLOWED_AI_BC_MAIN_RE.search(raw_text or "") or _DISALLOWED_AI_BC_MAIN_RE.search(spoken):
        return None
    core = re.sub(r"[\s、，・！!？?…ー〜.,]+", "", spoken)
    if not (1 <= len(core) <= 16):
        return None
    return spoken


def has_backchannel_cue(
    partial_text: str,
    new_segment: str = "",
    is_in_pause: bool = False,
    prosody: Optional[ParalinguisticFeatures] = None,
) -> bool:
    """
    連続発話中（節境界の数文字先まで進んだスナップショットを含む）および息継ぎ小休止において、
    自然な相槌ポイントが存在するかを判定する（単発質問・依頼途中・短い挨拶は除外）.
    """
    clean = re.sub(r"\s+", "", partial_text or "")
    if len(clean) <= 2:
        return True
    if len(clean) < 10 or is_hesitation_filler_text(clean):
        return False
    if is_turn_final_or_topic_text(clean):
        return False
    if _REQUEST_TE_EXCLUDE_RE.search(clean.rstrip("。、，")):
        return False
    if _REQUEST_OR_AUX_TE_ANYWHERE_RE.search(clean[-18:]):
        return False

    # 単発疑問文（「今日の夕ご飯どんなのが…」「いくつか詳しく…」等）の途中は相槌を入れない
    if len(clean) < 32 and _INTERROGATIVE_CUE_RE.search(clean) and not _CLAUSE_CUE_ANYWHERE_RE.search(clean):
        return False

    if (
        prosody is not None
        and prosody.pitch_slope_st >= 2.4
        and len(clean) >= 12
        and not _CLAUSE_CUE_ANYWHERE_RE.search(clean[-16:])
    ):
        return False

    # 息継ぎ小休止 (240〜320ms) は、母音無声化による名詞句途中（「〜を」「〜の」）を除き明確な節区切りで止まった時のみ頷く
    if is_in_pause:
        return bool(_PAUSE_CLAUSE_END_RE.search(clean)) and not _TOPIC_MARKER_TE_EXCLUDE_RE.search(clean[-8:])

    seg = re.sub(r"\s+", "", new_segment or "") or clean
    recent_tail = seg[-20:] if len(seg) > 20 else seg

    if _CLAUSE_CUE_ANYWHERE_RE.search(recent_tail):
        return True

    if (
        _CLAUSE_TE_DE_ANYWHERE_RE.search(recent_tail)
        and not _REQUEST_TE_EXCLUDE_RE.search(recent_tail.rstrip("。、，"))
        and not _REQUEST_OR_AUX_TE_ANYWHERE_RE.search(recent_tail)
        and not _TOPIC_MARKER_TE_EXCLUDE_RE.search(recent_tail)
    ):
        return True

    return False


def should_allow_backchannel(
    partial_text: str,
    prosody: Optional[ParalinguisticFeatures] = None,
) -> bool:
    """
    発話途中の明示的な継続節（「〜だけど」「〜残業続きで」「〜なので」等）でのみ相槌を許可し、
    文末・質問・平叙文終端（「〜でさ」「〜んだ」「〜くれるかな」「〜ですか？」等）での相槌誤爆と
    相槌直後のAI連続発話を根本抑止する.
    """
    clean = re.sub(r"\s+", "", partial_text or "")
    # モック音声等で部分ASRが極短/空になる場合のみフォールバック許可
    if len(clean) <= 2:
        return True

    if clean.endswith(("?", "？", "!", "！", "。")):
        return False

    stripped = clean.rstrip("、，")
    if _TURN_FINAL_QUESTION_RE.search(stripped):
        return False

    if (
        prosody is not None
        and prosody.pitch_slope_st >= 2.2
        and len(stripped) >= 12
        and not _EXPLICIT_CONTINUATION_RE.search(stripped)
    ):
        return False

    if _EXPLICIT_CONTINUATION_RE.search(stripped):
        return True

    if (
        _TRAILING_CLAUSE_TE_DE_RE.search(stripped)
        and not _REQUEST_TE_EXCLUDE_RE.search(stripped)
        and not _TOPIC_MARKER_TE_EXCLUDE_RE.search(stripped)
    ):
        return True

    return False


class DynamicBackchannelPlanner:
    """
    既存プラガブルLLMを使い、話者ペルソナ・直近会話文脈・話者適応相対テンションに応じて
    極短相槌〜短い共感フレーズ (〜1.2秒) と感情絵文字・話速・音量を動的生成するプランナ.
    """

    _SYSTEM_PROMPT = (
        "音声会話の聞き手として、話し手の邪魔にならない自然な相槌・短い共感フレーズ（2〜14文字）を1行で出力せよ。\n"
        "出力形式: 絵文字|相槌|話速|音量  (質問・依頼の途中や冒頭導入のみで打つべきでない時は SKIP のみ)\n"
        "絵文字(声のテンション制御): 😊(温か) 😆(明るい) 🫶(寄り添い) 😥(心配) 😲(驚き) 🤔(共感・納得) 👌(落ち着き)\n"
        "話速: 0.86〜1.14 / 音量: 0.36〜0.50（常に控えめ）\n"
        "厳守:\n"
        "- 単調な一語（「うん」「はい」等）の連発を避け、文脈や口調に合う多様な相槌（あ〜、確かに… / そうですねぇ / うんうん、なるほど / いやぁ、大変だ… / へぇ〜、すごい！ 等）を使い分ける\n"
        "- 質問への本編回答・会話の主導権奪取は禁止。疑問・依頼中は SKIP\n"
        "- 疲労・困りごと等のネガティブな話題では話し手の声が大きくても 😆 を使わず 🫶 / 😥 / 🤔 を使う\n"
        "- ペルソナの口調を守る（丁寧語・敬語・執事ならタメ口禁止）\n"
        "- 直近の相槌と重複禁止。迷ったら SKIP\n"
        "例: 😊|そうですねぇ|0.96|0.46  /  🤔|あ〜、確かに…|0.94|0.45  /  🫶|いやぁ、大変だ…|0.90|0.44  /  😆|へぇ〜、すごい！|1.04|0.48  /  SKIP"
    )

    @staticmethod
    def _summarize_recent_messages(messages: Sequence[Dict[str, str]], max_turns: int = 3) -> str:
        relevant = [m for m in messages if m.get("role") in ("user", "assistant")]
        tail = relevant[-max_turns:]
        if not tail:
            return "なし"
        lines: List[str] = []
        for m in tail:
            role = "話者" if m.get("role") == "user" else "自分"
            content = str(m.get("content") or "")
            # パラ言語タグ行を削って要旨だけ残す
            content = re.sub(r"\[User Audio Style:[^\]]*\]\s*", "", content)
            content = re.sub(r"\[直前相槌済み:[^\]]*\]\s*", "", content)
            content = re.sub(r"\s+", " ", content).strip()
            if len(content) > 70:
                content = content[:70] + "…"
            if content:
                lines.append(f"{role}: {content}")
        return " / ".join(lines) if lines else "なし"

    @staticmethod
    def _format_prosody_summary(prosody: ParalinguisticFeatures) -> str:
        rel = ""
        if prosody.baseline_calibrated:
            rel = (
                f" / 普段比: F0{prosody.f0_delta_st:+.1f}半音, "
                f"声量{prosody.rms_ratio:.2f}倍, 話速{prosody.speed_ratio:.2f}倍"
            )
        return (
            f"トーン={prosody.tone_label}, 話速={prosody.speed_label}, "
            f"声量={prosody.volume_label}, ニュアンス={prosody.nuance_label}{rel}"
        )

    @staticmethod
    def _infer_fallback_emoji(prosody: ParalinguisticFeatures, spoken: str) -> str:
        if prosody.recommended_ai_style == "gentle" or any(k in spoken for k in ("大変", "お疲れ", "つら", "心配")):
            return "🫶"
        if prosody.recommended_ai_style == "cheerful" or any(k in spoken for k in ("すご", "最高", "嬉し", "素敵", "素晴らし")):
            return "😆"
        if any(k in spoken for k in ("えっ", "マジ", "本当", "まさか")):
            return "😲"
        if any(k in spoken for k in ("なるほど", "たしかに", "ふむ")):
            return "🤔"
        return "😊"

    @staticmethod
    def _norm_bc_token(text: str) -> str:
        return re.sub(r"[…ー〜っ！!？?、。，\s]", "", text or "")

    @classmethod
    def _build_decision(
        cls,
        raw_emoji: str,
        raw_text: str,
        speed: float,
        gain: float,
        prosody: ParalinguisticFeatures,
    ) -> Optional[BackchannelDecision]:
        spoken = _clean_and_validate_ai_backchannel(raw_text)
        if not spoken:
            return None

        emoji = raw_emoji if raw_emoji in _ALLOWED_EMOJIS else cls._infer_fallback_emoji(prosody, spoken)
        speed = min(max(0.85, float(speed)), 1.16)
        duration_scale = round(1.0 / speed, 3)

        gain = float(gain)
        if prosody.baseline_calibrated:
            gain *= min(max(0.90, 0.80 + 0.20 * prosody.rms_ratio), 1.12)
        eff_gain = round(min(max(0.38, gain), 0.54), 3)

        style_map = {
            "😊": "natural",
            "😆": "cheerful",
            "🫶": "gentle",
            "😥": "gentle",
            "😲": "natural",
            "🤔": "calm",
            "👌": "natural",
        }
        style_name = style_map.get(emoji, prosody.recommended_ai_style or "natural")
        return BackchannelDecision(
            text=f"{emoji}{spoken}",
            category=f"dynamic_{style_name}",
            style=SpeechStyleDirective(
                style=style_name,
                duration_scale=duration_scale,
                pause_after_sec=0.0,
                gain=eff_gain,
            ),
            spoken_text=spoken,
            emoji=emoji,
            is_skip=False,
        )

    @classmethod
    def deduplicate_decision(
        cls,
        decision: Optional[BackchannelDecision],
        recent_backchannels: Sequence[str],
        persona_prompt: str,
        prosody: ParalinguisticFeatures,
    ) -> Optional[BackchannelDecision]:
        """直近の相槌と同じ語彙が連続した場合にペルソナ・トーンを維持したまま豊かな別表現へローテーションする."""
        if decision is None or decision.is_skip or not recent_backchannels:
            return decision
        recent_norms = {cls._norm_bc_token(x) for x in recent_backchannels[-4:] if x}
        if cls._norm_bc_token(decision.spoken_text) not in recent_norms:
            return decision

        p = persona_prompt or ""
        is_formal = any(k in p for k in ("執事", "敬語", "ございます", "オペレーター", "フォーマル"))
        if is_formal:
            pool = [
                ("👌", "そうですねぇ"),
                ("🤔", "ええ、確かに…"),
                ("👌", "なるほど"),
                ("👌", "左様でございますか"),
                ("👌", "ええ"),
            ]
        elif decision.style.style == "gentle":
            pool = [
                ("🫶", "あ〜、そっかぁ…"),
                ("🫶", "うんうん…"),
                ("😥", "それは大変だ…"),
                ("🤔", "あ〜、確かに…"),
                ("🫶", "ええ…"),
            ]
        elif decision.style.style == "cheerful":
            pool = [
                ("😆", "へぇ〜、すごい！"),
                ("😊", "いいですねぇ"),
                ("😲", "おおっ、なるほど"),
                ("😊", "うんうん！"),
                ("😆", "へぇ〜！"),
            ]
        else:
            pool = [
                ("🤔", "あ〜、確かに…"),
                ("😊", "そうですねぇ"),
                ("👌", "なるほどねぇ"),
                ("😊", "うんうん"),
                ("😆", "へぇ〜"),
            ]

        for alt_emoji, alt_txt in pool:
            if cls._norm_bc_token(alt_txt) not in recent_norms:
                return BackchannelDecision(
                    text=f"{alt_emoji}{alt_txt}",
                    category=decision.category,
                    style=decision.style,
                    spoken_text=alt_txt,
                    emoji=alt_emoji,
                    is_skip=False,
                )
        return decision

    @classmethod
    def _parse_llm_output(
        cls,
        raw: str,
        prosody: ParalinguisticFeatures,
        fallback_gain: float = 0.45,
    ) -> Optional[BackchannelDecision]:
        if not raw:
            return None
        cleaned = re.sub(r"<[^>]+>", "", raw).strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", cleaned).strip()
        first_line = cleaned.splitlines()[0].strip() if cleaned else ""
        if not first_line:
            return None
        if first_line.upper().startswith("SKIP"):
            return BackchannelDecision(
                text="",
                category="skip",
                style=SpeechStyleDirective(),
                spoken_text="",
                emoji="",
                is_skip=True,
            )

        # 1. 高速パイプ形式: 絵文字|相槌|話速|音量
        if "|" in first_line and not first_line.startswith("{"):
            parts = [p.strip() for p in first_line.split("|")]
            if len(parts) >= 2:
                raw_emoji = parts[0]
                raw_text = parts[1]
                try:
                    speed = float(parts[2]) if len(parts) >= 3 and parts[2] else 1.0
                except ValueError:
                    speed = 1.0
                try:
                    gain = float(parts[3]) if len(parts) >= 4 and parts[3] else fallback_gain
                except ValueError:
                    gain = fallback_gain
                return cls._build_decision(raw_emoji, raw_text, speed, gain, prosody)

        # 2. JSON フォールバック
        m = re.search(r"\{[^{}]*\}", cleaned, re.S)
        if m is None:
            return None
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        if obj.get("skip") is True:
            return BackchannelDecision(
                text="",
                category="skip",
                style=SpeechStyleDirective(),
                spoken_text="",
                emoji="",
                is_skip=True,
            )
        try:
            speed = float(obj.get("speed", 1.0))
        except (TypeError, ValueError):
            speed = 1.0
        try:
            gain = float(obj.get("gain", fallback_gain))
        except (TypeError, ValueError):
            gain = fallback_gain
        return cls._build_decision(
            str(obj.get("emoji") or "").strip(),
            str(obj.get("text") or "").strip(),
            speed,
            gain,
            prosody,
        )

    @classmethod
    def plan(
        cls,
        llm_backend: BaseLLMBackend,
        partial_text: str,
        prosody: ParalinguisticFeatures,
        persona_prompt: str,
        recent_messages: Sequence[Dict[str, str]],
        recent_backchannels: Sequence[str],
        fallback_gain: float = 0.45,
        timeout_sec: float = 2.0,
    ) -> Tuple[Optional[BackchannelDecision], float]:
        persona_short = re.sub(r"\s+", " ", (persona_prompt or "").strip())
        if len(persona_short) > 90:
            persona_short = persona_short[:90] + "…"
        recent_ctx = cls._summarize_recent_messages(recent_messages, max_turns=2)
        prosody_str = cls._format_prosody_summary(prosody)
        recent_bc_str = "/".join(recent_backchannels[-3:]) if recent_backchannels else "なし"

        user_msg = (
            f"ペルソナ:{persona_short or '親しみやすい丁寧なAI'}\n"
            f"直近:{recent_ctx}\n"
            f"途中発話:「{partial_text}」\n"
            f"声:{prosody_str}\n"
            f"重複禁止:{recent_bc_str}"
        )
        msgs = [
            {"role": "system", "content": cls._SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        t0 = time.perf_counter()
        try:
            raw = llm_backend.complete_short(
                messages=msgs,
                temperature=0.4,
                max_new_tokens=22,
                timeout_sec=timeout_sec,
            )
        except Exception:
            raw = ""
        llm_ms = (time.perf_counter() - t0) * 1000.0
        decision = cls._parse_llm_output(raw, prosody=prosody, fallback_gain=fallback_gain)
        return decision, llm_ms


class SpeculativeBackchannelManager:
    """
    全二重・常時ストリーミング監視型 動的相槌マネージャ (アプローチA).
    ユーザー発話中に無音を待たず約 480ms 周期で裏スレッドが
      1. GPU Whisper + 直近窓の相対韻律解析
      2. System-1 判定器 (sarashina2.2-3b, ~30ms) による「今相槌を打つべきか (bc_now)」判定
      3. `bc_now` 時のみ軽量 LLM + Irodori-TTS 動的合成
    を実行し、準備完了した瞬間にユーザー発話へ重ねて 0ms 即時再生する.
    EoT / Barge-in 時はエポック番号のインクリメントで即時無効化し、本編応答を最優先する.
    """

    def __init__(
        self,
        config: DuplexKitConfig,
        llm_backend: BaseLLMBackend,
        tts_backend: BaseZeroShotTTSBackend,
        turn_gate: Optional[System1TurnGate] = None,
    ):
        self.config = config
        self.llm_backend = llm_backend
        self.tts_backend = tts_backend
        self.turn_gate = turn_gate
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spec_bc")
        self._lock = threading.Lock()
        self._utterance_epoch: int = 0
        self._last_launch_speech_frames: int = -1
        self._last_launch_in_pause: bool = False
        self._last_bc_speech_frames: int = 0
        self._last_bc_tail: str = ""
        self._inflight_future: Optional[Future] = None
        self._inflight_epoch: int = -1
        self._ready_candidate: Optional[PreparedBackchannel] = None
        self._synth_counter: int = 0

    def invalidate(self) -> None:
        """EoT / Barge-in / ターンリセット時に進行中の監視・生成と待機候補を非ブロッキングで即時無効化する."""
        with self._lock:
            self._utterance_epoch += 1
            self._last_launch_speech_frames = -1
            self._last_launch_in_pause = False
            self._last_bc_speech_frames = 0
            self._last_bc_tail = ""
            self._ready_candidate = None
            self._inflight_future = None
            self._inflight_epoch = -1

    def close(self) -> None:
        self.invalidate()
        self._executor.shutdown(wait=False)

    def poll_continuous(
        self,
        ear: StreamingEar,
        speaker_profile: SpeakerProfile,
        persona_prompt: str,
        messages_snapshot: List[Dict[str, str]],
        recent_backchannels: List[str],
    ) -> bool:
        """
        ユーザー発話開始後 (`backchannel_spec_start_frames`=0.64s〜) から裏スレッドで
        Open-Vocabulary 相槌を予測ステージングし、韻律・息継ぎ境界での 0ms 再生に備える.
        """
        if not self.config.enable_dynamic_backchannel:
            return False
        active_frames = ear.active_speech_frames
        is_in_pause = 1 <= ear.consecutive_silence_frames <= 4
        if active_frames < self.config.backchannel_spec_start_frames:
            return False
        if ear.frames_since_last_backchannel < self.config.backchannel_cooldown_frames:
            return False

        poll_interval = max(2, int(getattr(self.config, "backchannel_stream_poll_frames", 4)))
        with self._lock:
            if self._ready_candidate is not None and self._ready_candidate.epoch == self._utterance_epoch:
                # 既にあるステージング候補から12フレーム (0.96秒) 以上発話が進んでいたら最新文脈へリフレッシュする
                if (active_frames - self._ready_candidate.speech_frames) < 12:
                    return False
            if self._inflight_future is not None and not self._inflight_future.done():
                return False
            if self._last_launch_speech_frames != -1:
                frames_advanced = active_frames - self._last_launch_speech_frames
                if is_in_pause:
                    if self._last_launch_in_pause and frames_advanced == 0:
                        return False
                elif frames_advanced < poll_interval:
                    return False

            snap_wav = ear.snapshot_utterance_audio()
            if snap_wav is None or snap_wav.numel() == 0:
                return False

            my_epoch = self._utterance_epoch
            last_bc_frames = self._last_bc_speech_frames
            last_bc_tail = self._last_bc_tail
            self._synth_counter += 1
            my_synth_idx = self._synth_counter
            self._last_launch_speech_frames = active_frames
            self._last_launch_in_pause = is_in_pause
            self._inflight_epoch = my_epoch
            self._inflight_future = self._executor.submit(
                self._run_continuous_tick,
                my_epoch,
                active_frames,
                is_in_pause,
                last_bc_frames,
                last_bc_tail,
                my_synth_idx,
                snap_wav,
                ear,
                speaker_profile,
                persona_prompt,
                messages_snapshot,
                recent_backchannels,
            )
            return True

    def _is_epoch_current(self, epoch: int) -> bool:
        with self._lock:
            return self._utterance_epoch == epoch

    @staticmethod
    def _extract_new_segment(clean_partial: str, last_bc_tail: str) -> str:
        if not last_bc_tail:
            return clean_partial
        idx = clean_partial.rfind(last_bc_tail)
        if idx != -1:
            return clean_partial[idx + len(last_bc_tail) :]
        # 4.5秒スライディング窓で先頭が流れた場合は部分一致で新規末尾を取り出す
        for k in range(min(len(last_bc_tail), 10), 3, -1):
            sub = last_bc_tail[-k:]
            pos = clean_partial.rfind(sub)
            if pos != -1:
                return clean_partial[pos + len(sub) :]
        return clean_partial

    def _run_continuous_tick(
        self,
        epoch: int,
        speech_frames: int,
        is_in_pause: bool,
        last_bc_frames: int,
        last_bc_tail: str,
        synth_idx: int,
        snap_wav: torch.Tensor,
        ear: StreamingEar,
        speaker_profile: SpeakerProfile,
        persona_prompt: str,
        messages_snapshot: List[Dict[str, str]],
        recent_backchannels: List[str],
    ) -> Optional[PreparedBackchannel]:
        t_total0 = time.perf_counter()
        if not self._is_epoch_current(epoch):
            return None

        # 1. 直近 4.5s 窓の高速 GPU Whisper (~80ms) + 相対韻律解析
        t_asr0 = time.perf_counter()
        try:
            partial_text, prosody = ear.analyze_backchannel_snapshot(snap_wav)
        except Exception:
            return None
        asr_ms = (time.perf_counter() - t_asr0) * 1000.0
        if not self._is_epoch_current(epoch):
            return None

        clean_partial = re.sub(r"\s+", "", partial_text or "")
        new_segment = self._extract_new_segment(clean_partial, last_bc_tail)
        min_new = int(getattr(self.config, "backchannel_min_new_chars", 5))
        if last_bc_frames > 0 and (speech_frames - last_bc_frames) < 18:
            return None
        if self.config.llm_backend != "mock" and len(clean_partial) < 6:
            return None
        if len(clean_partial) > 2 and (len(clean_partial) < 6 or len(new_segment) < min_new):
            return None
        if is_hesitation_filler_text(clean_partial) or is_direct_question_or_command_text(partial_text):
            return None

        # 2. 専用 System-1 (port 8081, 独立スロット) で Open-Vocabulary 相槌選択と SKIP 判定を実行
        gate_ms = 0.0
        llm_ms = 0.0
        decision: Optional[BackchannelDecision] = None
        if self.turn_gate is not None and self.turn_gate.is_available:
            persona_short = re.sub(r"\s+", " ", (persona_prompt or "").strip())[:80] or "親しみやすい丁寧なAI"
            prosody_str = DynamicBackchannelPlanner._format_prosody_summary(prosody)
            recent_bc_str = "/".join(recent_backchannels[-4:]) if recent_backchannels else "なし"
            raw_plan, gate_ms = self.turn_gate.plan_backchannel(
                persona_short=persona_short,
                partial_text=partial_text,
                new_segment=new_segment or partial_text,
                prosody_str=prosody_str,
                recent_bc_str=recent_bc_str,
            )
            if raw_plan is not None:
                decision = DynamicBackchannelPlanner._parse_llm_output(
                    raw_plan, prosody=prosody, fallback_gain=self.config.backchannel_gain
                )

        if decision is None:
            decision, llm_ms = DynamicBackchannelPlanner.plan(
                llm_backend=self.llm_backend,
                partial_text=partial_text,
                prosody=prosody,
                persona_prompt=persona_prompt,
                recent_messages=messages_snapshot,
                recent_backchannels=recent_backchannels,
                fallback_gain=self.config.backchannel_gain,
                timeout_sec=1.5,
            )

        decision = DynamicBackchannelPlanner.deduplicate_decision(
            decision=decision,
            recent_backchannels=recent_backchannels,
            persona_prompt=persona_prompt,
            prosody=prosody,
        )

        if not self._is_epoch_current(epoch) or decision is None or decision.is_skip:
            return None

        # 明確な質問・依頼に変化した場合や、既に文完結EoT直前無音に入っている場合のみステージングを中止
        latest_txt = ear.latest_partial_text or partial_text
        if is_direct_question_or_command_text(latest_txt):
            return None
        if ear.consecutive_silence_frames >= 5 and is_complete_utterance_text(latest_txt):
            return None

        # 3. ゼロショット声帯で毎回ライブ動的合成 (use_cache=False + per-utterance seed_offset で自然な揺らぎを付与)
        t_tts0 = time.perf_counter()
        try:
            bc_wav = self.tts_backend.synthesize_clause(
                text=decision.text,
                speaker=speaker_profile,
                style=decision.style,
                num_steps=self.config.first_clause_irodori_steps,
                use_cache=False,
                background=True,
                seed_offset=(synth_idx % 997) + 1,
            )
        except Exception:
            return None
        tts_ms = (time.perf_counter() - t_tts0) * 1000.0
        if not self._is_epoch_current(epoch):
            return None

        prep = PreparedBackchannel(
            epoch=epoch,
            speech_frames=speech_frames,
            partial_text=partial_text,
            prosody=prosody,
            decision=decision,
            waveform_24k=bc_wav,
            asr_ms=round(asr_ms, 1),
            gate_ms=round(gate_ms, 1),
            llm_ms=round(llm_ms, 1),
            tts_ms=round(tts_ms, 1),
            total_ms=round((time.perf_counter() - t_total0) * 1000.0, 1),
        )
        with self._lock:
            if self._utterance_epoch == epoch:
                self._ready_candidate = prep
        return prep

    def pop_ready_on_prosodic_window(
        self,
        ear: StreamingEar,
    ) -> Optional[PreparedBackchannel]:
        """
        予測ステージング済みの相槌を保持し、音響的・韻律的な境界（息継ぎ小休止または発話内ポーズ/ピッチ低下）
        が訪れた瞬間にのみ 0ms でポップして再生へ回す.
        """
        max_stale = int(getattr(self.config, "backchannel_spec_max_stale_frames", 40))
        with self._lock:
            cur_epoch = self._utterance_epoch
            cand = self._ready_candidate
            if cand is None or cand.epoch != cur_epoch:
                return None
            if (ear.active_speech_frames - cand.speech_frames) > max_stale:
                self._ready_candidate = None
                return None
            if is_direct_question_or_command_text(ear.latest_partial_text or cand.partial_text):
                self._ready_candidate = None
                return None
            if not ear.is_prosodic_backchannel_window():
                return None
            self._ready_candidate = None
            if cand.decision.is_skip or cand.waveform_24k is None:
                return None
            self._last_bc_speech_frames = ear.active_speech_frames
            clean_p = re.sub(r"\s+", "", cand.partial_text or "")
            self._last_bc_tail = clean_p[-14:] if clean_p else ""
            return cand

    def pop_ready(
        self,
        current_active_speech_frames: Optional[int] = None,
    ) -> Optional[PreparedBackchannel]:
        """
        80ms フレームループから無音に関係なく呼び出し、準備完了した動的相槌があれば 0ms で即時取得する.
        """
        max_stale = int(getattr(self.config, "backchannel_spec_max_stale_frames", 40))
        with self._lock:
            cur_epoch = self._utterance_epoch
            cand = self._ready_candidate
            if cand is None or cand.epoch != cur_epoch:
                return None
            self._ready_candidate = None
            if (
                current_active_speech_frames is not None
                and (current_active_speech_frames - cand.speech_frames) > max_stale
            ):
                return None
            if cand.decision.is_skip or cand.waveform_24k is None:
                return None
            self._last_bc_speech_frames = current_active_speech_frames or cand.speech_frames
            clean_p = re.sub(r"\s+", "", cand.partial_text or "")
            self._last_bc_tail = clean_p[-14:] if clean_p else ""
            return cand
