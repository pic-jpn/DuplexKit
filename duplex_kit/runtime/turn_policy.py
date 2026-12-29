"""Pure 2-stage Turn-Taking Policy: MaAI (Acoustic VAP) x LLM (Semantic Probe).

Separates acoustic turn-end judgment (MaAI VAP) from semantic turn-end,
backchannel, and overlap judgment (LLM logit probes), with clean eagerness
profiles and zero text-regex heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple


EagernessLevel = Literal["low", "medium", "high"]
TurnAction = Literal["WAIT", "BACKCHANNEL", "SPEAK", "CANCEL"]
OverlapFinalAction = Literal["CONTINUE", "HOLD", "YIELD", "STEER"]


@dataclass(frozen=True)
class EagernessProfile:
    """Unified acoustic (MaAI) + semantic (LLM) + backchannel thresholds for one eagerness level."""

    name: EagernessLevel
    # MaAI p_now_ai threshold for acoustic end-of-turn (both listening & overlap)
    vap_turn_end_thr: float
    # Silence frames (80ms/frame) before LLM-complete fallback fires if MaAI stays cautious
    # (also used as the primary silence threshold when MaAI is unavailable)
    llm_fallback_sil_frames: int
    # Final deadlock-prevention silence timeout (80ms/frame; 25 = 2.0s)
    safety_commit_sil_frames: int = 25
    # Backchannel (breath-pause P(B) only)
    bc_min_age_frames: int = 16
    bc_min_voiced_frames: int = 10
    bc_cooldown_frames: int = 30
    bc_max_per_turn: int = 3
    bc_pb_threshold: float = 0.22


EAGERNESS_PROFILES: Dict[str, EagernessProfile] = {
    "low": EagernessProfile(
        name="low",
        vap_turn_end_thr=0.55,
        llm_fallback_sil_frames=12,  # 0.96s
        safety_commit_sil_frames=25,  # 2.00s
        bc_min_age_frames=30,
        bc_min_voiced_frames=16,
        bc_cooldown_frames=50,  # 4.00s
        bc_max_per_turn=2,
        bc_pb_threshold=0.30,
    ),
    "medium": EagernessProfile(
        name="medium",
        vap_turn_end_thr=0.35,
        llm_fallback_sil_frames=7,  # 0.56s
        safety_commit_sil_frames=25,  # 2.00s
        bc_min_age_frames=16,
        bc_min_voiced_frames=10,
        bc_cooldown_frames=30,  # 2.40s
        bc_max_per_turn=3,
        bc_pb_threshold=0.22,
    ),
    "high": EagernessProfile(
        name="high",
        vap_turn_end_thr=0.25,
        llm_fallback_sil_frames=4,  # 0.32s
        safety_commit_sil_frames=25,  # 2.00s
        bc_min_age_frames=10,
        bc_min_voiced_frames=6,
        bc_cooldown_frames=20,  # 1.60s
        bc_max_per_turn=4,
        bc_pb_threshold=0.18,
    ),
}


def normalize_eagerness(value: Optional[str]) -> EagernessLevel:
    v = str(value or "medium").strip().lower()
    if v in ("low", "medium", "high"):
        return v  # type: ignore[return-value]
    return "medium"


def get_eagerness_profile(value: Optional[str]) -> EagernessProfile:
    return EAGERNESS_PROFILES[normalize_eagerness(value)]


@dataclass(frozen=True)
class TurnProbeInput:
    """Inputs to the 2-stage listening-turn decision."""

    p_w: float
    p_b: float
    p_s: float
    p_i: float
    vap_p_now: float
    vap_ready: bool
    voiced_frames: int
    silence_frames: int
    turn_age_frames: int
    has_asr_text: bool
    has_fresh_bc_segment: bool
    bc_count: int
    frames_since_last_bc: int
    kv_near_full: bool = False
    enable_backchannel: bool = True


@dataclass(frozen=True)
class TurnDecision:
    action: TurnAction
    reason: str


class TurnPolicy:
    """Stateless 2-stage (MaAI Acoustic x LLM Semantic) turn-taking & overlap policy."""

    def __init__(
        self,
        speak_prob_paused_threshold: float = 0.52,
        bc_cooldown_floor_frames: int = 25,
        overlap_sustained_yield_frames: int = 18,
    ) -> None:
        self.speak_prob_paused_threshold = float(speak_prob_paused_threshold)
        self.bc_cooldown_floor_frames = int(bc_cooldown_floor_frames)
        self.overlap_sustained_yield_frames = int(overlap_sustained_yield_frames)

    def profile(self, eagerness: Optional[str]) -> EagernessProfile:
        return get_eagerness_profile(eagerness)

    def effective_bc_cooldown(self, eagerness: Optional[str]) -> int:
        prof = self.profile(eagerness)
        return max(self.bc_cooldown_floor_frames, prof.bc_cooldown_frames)

    def is_llm_turn_complete(self, p_w: float, p_b: float, p_s: float) -> bool:
        """Semantic completion signal from LLM probe probabilities (strictly [S] dominant)."""
        return (
            p_s >= self.speak_prob_paused_threshold
            and p_s > p_w
            and p_s >= p_b
        )

    def decide_listening_turn(self, inp: TurnProbeInput, eagerness: Optional[str]) -> TurnDecision:
        """Decide SPEAK / CANCEL / BACKCHANNEL / WAIT on a listening-turn probe."""
        prof = self.profile(eagerness)

        # 0. KV capacity protection
        if inp.kv_near_full and inp.voiced_frames >= 1:
            return TurnDecision("SPEAK", "kv_near_full")

        # 1. Turn-End Detection (2-stage: MaAI acoustic + LLM semantic)
        has_speech = inp.voiced_frames >= 3 or (inp.has_asr_text and inp.voiced_frames >= 1)
        if has_speech and inp.silence_frames >= 1:
            llm_ready = self.is_llm_turn_complete(inp.p_w, inp.p_b, inp.p_s)
            if inp.vap_ready:
                # Stage 1 (primary): MaAI acoustic EoT AND LLM semantic completion
                if inp.vap_p_now >= prof.vap_turn_end_thr and llm_ready:
                    return TurnDecision("SPEAK", "maai_and_llm")
                # Stage 2 (fallback): LLM clearly complete + sustained silence when MaAI stays cautious
                if inp.silence_frames >= prof.llm_fallback_sil_frames and inp.p_s >= 0.70 and inp.p_s > inp.p_w:
                    return TurnDecision("SPEAK", "llm_complete_fallback")
            else:
                # Fallback when MaAI is not installed
                if inp.silence_frames >= prof.llm_fallback_sil_frames and llm_ready:
                    return TurnDecision("SPEAK", "silence_and_llm")

        # 2. Pure noise / non-speech abort ([I])
        if (
            inp.p_i >= 0.90
            and inp.silence_frames >= 5
            and inp.voiced_frames <= 2
            and inp.turn_age_frames <= 12
        ):
            return TurnDecision("CANCEL", "ignore_noise")

        # 3. Single-lane breath-pause backchannel (P(B) based)
        eff_cooldown = self.effective_bc_cooldown(eagerness)
        in_breath_pause = 2 <= inp.silence_frames <= 15
        if (
            inp.enable_backchannel
            and in_breath_pause
            and inp.p_s < 0.35
            and inp.p_b >= prof.bc_pb_threshold
            and inp.has_fresh_bc_segment
            and inp.turn_age_frames >= prof.bc_min_age_frames
            and inp.voiced_frames >= prof.bc_min_voiced_frames
            and inp.bc_count < prof.bc_max_per_turn
            and inp.frames_since_last_bc >= eff_cooldown
        ):
            return TurnDecision("BACKCHANNEL", "breath_pause_pb")

        return TurnDecision("WAIT", "continue_listening")

    def should_safety_commit(
        self,
        eagerness: Optional[str],
        silence_frames: int,
        voiced_frames: int,
        has_asr_text: bool,
        last_p_i: float,
        is_text_only: bool = True,
    ) -> Tuple[bool, bool]:
        """Stage 3 deadlock prevention. Returns ``(timeout_reached, should_commit_as_speech)``."""
        prof = self.profile(eagerness)
        if silence_frames < prof.safety_commit_sil_frames:
            return False, False
        can_commit = (
            (voiced_frames >= 4 or (is_text_only and has_asr_text))
            and last_p_i < 0.95
            and ((not is_text_only) or has_asr_text)
        )
        return True, can_commit

    def should_prefetch_first_clause(
        self,
        voiced_frames: int,
        silence_frames: int,
        p_w: float,
        p_b: float,
        p_s: float,
        is_text_only: bool = True,
    ) -> bool:
        """Whether to speculatively prefetch the 1st clause ahead of final turn commit."""
        if voiced_frames < 6:
            return False
        if is_text_only:
            return (silence_frames >= 2 and p_s >= 0.30) or (
                silence_frames >= 1 and p_s >= 0.60 and p_w < 0.20
            )
        return (silence_frames >= 1 and (p_s >= 0.16 or (p_s + p_b) >= 0.25)) or (
            silence_frames == 0 and p_s >= 0.42
        )

    def is_overlap_user_finished(
        self,
        eagerness: Optional[str],
        vap_p_now: float,
        vap_ready: bool,
        silence_frames: int,
    ) -> bool:
        """Acoustic check (MaAI or silence fallback) for when overlapping user speech ends."""
        if silence_frames < 1:
            return False
        # Even when MaAI VAP is active, cap silence wait at 4 frames (320ms) so AI playback
        # does not keep vap_p_now artificially depressed and delay overlap finalization.
        if silence_frames >= 4:
            return True
        if vap_ready:
            return vap_p_now >= self.profile(eagerness).vap_turn_end_thr
        return False

    def should_immediate_yield(
        self,
        llm_action: str,
        user_finished: bool,
        p_y: float,
        consec_yield: int,
    ) -> bool:
        """Whether an LLM YIELD probe should immediately stop AI playback."""
        if llm_action != "YIELD":
            return False
        return user_finished or p_y >= 0.85 or consec_yield >= 2

    def should_sustained_speech_yield(self, overlap_voiced_frames: int, last_action: str) -> bool:
        """Safety yield if user speaks continuously over AI and LLM did not judge CONTINUE."""
        return (
            overlap_voiced_frames >= self.overlap_sustained_yield_frames
            and last_action in ("HOLD", "YIELD", "STEER")
        )
