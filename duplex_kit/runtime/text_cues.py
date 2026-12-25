"""Lightweight Japanese text heuristics for backchannels and barge-in detection."""

from __future__ import annotations

import re
from typing import Any, Optional

from ..audio.audio_utils import _REQUEST_TE_EXCLUDE_RE, is_hesitation_filler_text

_PUNCT_SPACE_RE = re.compile(r"[\s、。，・！!？?….,]+")
_ELONG_MULTI_RE = re.compile(r"ー{2,}")

_USER_CONTINUER_UNIT = (
    r"(?:うーん|うん+|んー|ん+|はい+|ええ+|え[ーえぇ]?|"
    r"へ[ーえぇ]+|ふーん|ふん+|ふむ+|"
    r"なるほど(?:ね[ーえぇ]?)?|そっか[ーあぁ]?|そうか[ーあぁ]?|そうそう|"
    r"そうだ(?:ね[ーえぇ]?|よね[ーえぇ]?|な[ーあぁ]?)|"
    r"そうです(?:ね[ーえぇ]?|よね[ーえぇ]?)|"
    r"そうなんだ(?:ね|よね)?[ーあぁ]?|そうなんです(?:ね[ーえぇ]?|よね[ーえぇ]?)|"
    r"たしかに[ーいぃ]?|確かに[ーいぃ]?|"
    r"わかる[ーうぅ]?|わかります[ーうぅ]?|わかるわ[ーあぁ]?|"
    r"ほんと(?:に|ですか)?|本当(?:に|ですか)?|"
    r"まじ(?:で|ですか)?|マジ(?:で|ですか)?|"
    r"すご[ーいっ]+|すげ[ーえぇ]+|いいね[ーえぇ]?|いいじゃん|いいな[ーあぁ]?|"
    r"おお+|おー|ああ+|あー|あっ|あ|"
    r"いや[ーあぁ]?|そう|りょうかい|了解|さようですか|左様ですか)"
)
_USER_REACTION_UNIT = (
    r"(?:最高|さいこう|やば[いっ]?|ヤバ[いっ]?|"
    r"おもしろ[いっ]?|面白[いっ]?|めっちゃいい)"
)
_USER_BC_UNIT = rf"(?:{_USER_CONTINUER_UNIT}|{_USER_REACTION_UNIT})"
_USER_BACKCHANNEL_FULL_RE = re.compile(rf"^(?:{_USER_CONTINUER_UNIT})+$")
_USER_REACTION_BACKCHANNEL_FULL_RE = re.compile(
    rf"^(?:{_USER_BC_UNIT})*(?:{_USER_REACTION_UNIT})(?:{_USER_BC_UNIT})*$"
)
_USER_BC_PARTIAL_TAIL = (
    r"(?:そう|そうで|そうです|そうなん|そうなんです|そっ|たしか|確|なるほ|わか|わかり|"
    r"ほん|ほんと|本当|まじ|マジ|すご|すげ|いい|やば|ヤバ|おも|おもし|面白|最高|さいこ|"
    r"いや|りょう|りょうか|了|さよ|左|左様|"
    r"へぇ|へえ|へ|ふ|ふー|ふむ|う|うん|うー|ん|あ|あー|ああ|お|おー|おお|え|えー|ええ|は|はい)"
)
_USER_BACKCHANNEL_PREFIX_FULL_RE = re.compile(rf"^(?:{_USER_BC_UNIT})*(?:{_USER_BC_PARTIAL_TAIL})$")
_EXPLICIT_BARGE_IN_CUE_RE = re.compile(
    r"(?:ちょっと待って|待って|ストップ|やめて|違う|ちがう|そうじゃなくて|じゃなくて|"
    r"ごめん|すみません|すいません|あのさ|あのね|ところで|その前に|先に|教えて|調べて|"
    r"なんで|何で|どうして|どこで|誰が)"
)
_EXPLICIT_ITSU_RE = re.compile(r"(?:^|[、。，\s])いつ(?:$|[、。，？?\s]|から|まで|頃|ごろ|に|の|です|か)")

_DIRECT_QUESTION_OR_REQUEST_RE = re.compile(
    r"(ですか|ますか|でしょうか|だろうか|かな|かしら|"
    r"くれる|くれ|くれます|くれない|くれるの|もらえる|もらえるの|もらえます|もらえるかな|もらえますか|"
    r"教えて|調べて|おすすめして|お願い|ほしい|たいです|いいかな|どうかな|どう思う|どう思います|"
    r"ありますか|いませんか|できますか|いいですか)$"
)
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


def extract_new_segment(prev_text: str, cur_text: str) -> str:
    """Return the newly added suffix between two incremental ASR snapshots."""
    prev = (prev_text or "").strip()
    cur = (cur_text or "").strip()
    if not prev:
        return cur
    if cur.startswith(prev):
        return cur[len(prev) :].strip()
    # Find longest common prefix
    n = min(len(prev), len(cur))
    i = 0
    while i < n and prev[i] == cur[i]:
        i += 1
    return cur[i:].strip()


def _normalize_jp_backchannel_surface(text: str) -> str:
    s = _PUNCT_SPACE_RE.sub("", text or "")
    if not s:
        return ""
    s = s.replace("〜", "ー")
    return _ELONG_MULTI_RE.sub("ー", s)


def has_explicit_barge_in_cue(text: str) -> bool:
    raw = (text or "").strip()
    if not raw:
        return False
    if _EXPLICIT_ITSU_RE.search(raw):
        return True
    norm = _normalize_jp_backchannel_surface(raw)
    return bool(_EXPLICIT_BARGE_IN_CUE_RE.search(norm))


def is_pure_user_backchannel(text: str) -> bool:
    """Quiet continuer backchannels (e.g. 'うん', 'はい', 'なるほど') that should CONTINUE without interrupting."""
    if has_explicit_barge_in_cue(text):
        return False
    norm = _normalize_jp_backchannel_surface(text)
    if not norm:
        return False
    return bool(_USER_BACKCHANNEL_FULL_RE.match(norm))


def is_user_reaction_backchannel(text: str) -> bool:
    """Expressive user reactions (e.g. 'マジで？', 'すごい！', 'いいね！', 'たしかに！') that merit an in-flight STEER acknowledgement."""
    if has_explicit_barge_in_cue(text):
        return False
    norm = _normalize_jp_backchannel_surface(text)
    if not norm:
        return False
    return bool(_USER_REACTION_BACKCHANNEL_FULL_RE.match(norm))


def is_user_backchannel_prefix(text: str) -> bool:
    if has_explicit_barge_in_cue(text):
        return False
    norm = _normalize_jp_backchannel_surface(text)
    if not norm:
        return True
    if _USER_BACKCHANNEL_FULL_RE.match(norm) or _USER_REACTION_BACKCHANNEL_FULL_RE.match(norm):
        return True
    return bool(_USER_BACKCHANNEL_PREFIX_FULL_RE.match(norm))


def is_direct_question_or_command_text(text: str) -> bool:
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


def has_backchannel_cue(
    partial_text: str,
    new_segment: str = "",
    is_in_pause: bool = False,
    prosody: Optional[Any] = None,
) -> bool:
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
    if len(clean) < 32 and _INTERROGATIVE_CUE_RE.search(clean) and not _CLAUSE_CUE_ANYWHERE_RE.search(clean):
        return False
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
