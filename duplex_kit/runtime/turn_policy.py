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
        vap_turn_end_thr=0.62,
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
        vap_turn_end_thr=0.58,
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
        vap_turn_end_thr=0.42,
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
    vowel_stretch: bool = False
    vap_p_fut: float = 0.5
    first_clause_ready: bool = False
    audio_stream: bool = False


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
        gemma12_text: bool = False,
    ) -> None:
        self.gemma12_text = gemma12_text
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

        # 1. Turn-End Detection (2-stage: MaAI acoustic + LLM semantic, with long-monologue floor holding)
        has_speech = inp.voiced_frames >= 3 or (inp.has_asr_text and inp.voiced_frames >= 1)
        actively_stretching = inp.vowel_stretch and inp.silence_frames <= 2
        # Once a speaker has held the floor for >= 90 voiced frames (~7.2s continuous monologue/story),
        # require >= 15 silence frames (1.20s) so dramatic ~1.0s inter-sentence pauses never cut in.
        in_long_monologue = inp.voiced_frames >= 90
        min_stage1_sil = 15 if in_long_monologue else 1
        if self.gemma12_text and not inp.audio_stream and inp.has_asr_text:
            # A long reading can have sentence gaps beyond 1.2 s. Keep the
            # floor through 1.6 s, including speculative first-clause rechecks.
            if inp.voiced_frames >= 375:
                min_stage1_sil = 20
            elif not in_long_monologue and inp.vap_ready and prof.name == "medium":
                # ASR can punctuate a phrase before the request resumes.
                # Keep a 720 ms pause when the projected shift is uncertain.
                if inp.vap_p_fut < 0.70:
                    min_stage1_sil = 9
                # Gemma can keep voting for a backchannel or WAIT after a
                # short answer. Require both horizons to project a handover.
                if (inp.voiced_frames >= 6 and not inp.vowel_stretch and inp.p_i < 0.25
                        and inp.silence_frames >= 9
                        and inp.vap_p_now >= 0.72 and inp.vap_p_fut >= prof.vap_turn_end_thr):
                    return TurnDecision("SPEAK", "text_acoustic_handover")
        eff_vap_thr = max(prof.vap_turn_end_thr, 0.50) if in_long_monologue else prof.vap_turn_end_thr
        eff_fallback_sil = max(prof.llm_fallback_sil_frames, 15) if in_long_monologue else prof.llm_fallback_sil_frames

        # Acoustic×semantic early gate: when LLM is decisive AND MaAI already projects a turn shift on both
        # p_now and p_future, do NOT wait for the energy VAD to count silence frames (reverb/breath tails
        # often keep sil=0 for one extra 240ms probe even though the user has clearly finished).
        maai_llm_early = (
            not in_long_monologue
            and inp.vap_ready
            and inp.p_s >= 0.95
            and inp.p_w <= 0.03
            and inp.vap_p_now >= 0.50
            and inp.vap_p_fut >= 0.75
        )
        if has_speech and not actively_stretching and maai_llm_early:
            return TurnDecision("SPEAK", "maai_llm_early")

        if has_speech and not actively_stretching and inp.silence_frames >= min_stage1_sil:
            llm_ready = self.is_llm_turn_complete(inp.p_w, inp.p_b, inp.p_s)
            if inp.vap_ready:
                # Stage 1a (primary): MaAI acoustic EoT AND LLM semantic completion ([S] dominant).
                # For very short pauses (sil <= 2, <=160ms), also require vap_p_fut >= eff_vap_thr
                # so brief mid-sentence comma pauses (vap_p_now ~0.40-0.53) never trigger cut-ins.
                if (
                    inp.vap_p_now >= eff_vap_thr
                    and (inp.silence_frames >= 3 or inp.vap_p_fut >= eff_vap_thr)
                    and llm_ready
                ):
                    return TurnDecision("SPEAK", "maai_and_llm")
                # Stage 1a-fast: When LLM is >=92% decisive ([S]>=0.92, [W]<=0.04) after >=160ms silence
                # and MaAI future projection already predicts AI turn shift (>=0.72), commit immediately
                # without waiting an extra 240ms chunk for vap_p_now to catch up.
                if (
                    not in_long_monologue
                    and inp.silence_frames >= 2
                    and inp.p_s >= 0.92
                    and inp.p_w <= 0.04
                    and inp.vap_p_fut >= 0.72
                ):
                    return TurnDecision("SPEAK", "maai_fut_and_decisive_llm")
                # Stage 1b (casual remark shift): MaAI predicts sustained turn shift (both p_now & p_future
                # favor AI) AND LLM is >=94% certain user stopped holding ([W] <= 0.06) with non-trivial [S].
                if (
                    not in_long_monologue
                    and inp.silence_frames >= 4
                    and inp.vap_p_now >= max(eff_vap_thr, 0.50)
                    and inp.vap_p_fut >= 0.52
                    and inp.p_w <= 0.06
                    and inp.p_s >= 0.12
                ):
                    return TurnDecision("SPEAK", "maai_shift_and_low_pw")
                # Stage 2 (fallback): LLM clearly complete + sustained silence when MaAI stays cautious
                if inp.silence_frames >= eff_fallback_sil and inp.p_s >= 0.70 and inp.p_s > inp.p_w:
                    return TurnDecision("SPEAK", "llm_complete_fallback")
            else:
                # Fallback when MaAI is not installed
                if inp.silence_frames >= eff_fallback_sil and (
                    llm_ready or (not in_long_monologue and inp.p_w <= 0.06 and inp.p_s >= 0.15)
                ):
                    return TurnDecision("SPEAK", "silence_and_llm")

        # Streaming audio can keep predicting WAIT on silent encoder chunks.
        # Protect narrative pauses and require a longer pause when MaAI predicts HOLD.
        # In narration a strong acoustic shift is common between sentences.
        # Only accelerate stalled WAIT probes there, not ambiguous W/S votes.
        if (inp.audio_stream and inp.vap_ready and inp.voiced_frames >= 6
                and inp.p_i < 0.5 and (not in_long_monologue or inp.p_s < 0.15)):
            shift = inp.vap_p_now >= 0.72 and inp.vap_p_fut >= 0.65
            pause = 7 if shift else 13
            if in_long_monologue:
                pause = 19
            if inp.first_clause_ready and not inp.vowel_stretch:
                pause = min(pause, 12 if in_long_monologue else 9)
            if inp.silence_frames >= max(pause, prof.llm_fallback_sil_frames):
                return TurnDecision("SPEAK", "audio_shift" if shift else "audio_sustained_pause")

        # 2. Pure noise / non-speech abort ([I])
        if (
            inp.p_i >= 0.90
            and inp.silence_frames >= 5
            and inp.voiced_frames <= 2
            and inp.turn_age_frames <= 12
        ):
            return TurnDecision("CANCEL", "ignore_noise")

        # 3. During a short pause a strong B vote can coexist with a small S vote.
        eff_cooldown = self.effective_bc_cooldown(eagerness)
        in_breath_pause = 2 <= inp.silence_frames <= (6 if inp.audio_stream else 15)
        vap_user_keeps_floor = (not inp.vap_ready) or (inp.vap_p_fut < 0.52)
        if (
            inp.enable_backchannel
            and in_breath_pause
            and vap_user_keeps_floor
            and inp.p_s < (0.20 if inp.audio_stream and inp.p_b >= .35 else .10)
            and (inp.p_w + inp.p_b) >= (0.80 if inp.audio_stream else .85)
            and inp.p_b >= prof.bc_pb_threshold
            and inp.has_fresh_bc_segment
            and inp.turn_age_frames >= prof.bc_min_age_frames
            and inp.voiced_frames >= prof.bc_min_voiced_frames
            and inp.bc_count < prof.bc_max_per_turn
            and inp.frames_since_last_bc >= eff_cooldown
        ):
            return TurnDecision("BACKCHANNEL", "breath_pause_pb")

        return TurnDecision("WAIT", "continue_listening")

    @staticmethod
    def narrative_boundary(p_s: float, p_i: float, vap_now: float, vap_future: float) -> bool:
        # A projected handover inside narration is a possible clause boundary.
        # Low VAP on both horizons often indicates a gap inside a phrase.
        return p_s < 0.10 and p_i < 0.25 and vap_now >= 0.45 and vap_future >= 0.40

    def acoustic_continuer(self, *, voiced: int, silence: int, since_bc: int, count: int,
                           p_s: float, p_i: float, vap_now: float, vap_future: float,
                           eagerness: Optional[str]) -> bool:
        """One opportunity per breath, independent of encoder chunk boundaries."""
        profile = self.profile(eagerness)
        return (
            silence == 3 and voiced >= max(90, profile.bc_min_voiced_frames)
            and since_bc >= max(100, self.effective_bc_cooldown(eagerness))
            and count < min(profile.bc_max_per_turn, 1 + voiced // 150)
            and self.narrative_boundary(p_s, p_i, vap_now, vap_future)
        )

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
        vap_p_fut: float = 0.5,
        vap_ready: bool = False,
        listener_reacted: bool = False,
    ) -> bool:
        """Whether to speculatively prefetch the 1st clause ahead of final turn commit."""
        if voiced_frames < 6:
            return False
        if is_text_only:
            # Never launch a ~1s blocking GPU prefetch while sil==0 (user still speaking);
            # doing so starves the next turn_push_probe() and causes sil=0 -> sil=28 TTFA spikes.
            return silence_frames >= 1 and p_s >= 0.35
        # Avoid speculative work on a likely continuer or mid-sentence vowel.
        if not silence_frames:
            return p_s >= 0.85 and vap_ready and vap_p_fut >= 0.60
        if p_s >= 0.35:
            return True
        if not vap_ready:
            return False
        if voiced_frames >= 90:
            # Once the listener has responded it will not contend for synthesis
            # again during this utterance. Prepare earlier but keep the floor.
            return silence_frames >= (7 if listener_reacted else 12)
        return silence_frames >= 6 or (silence_frames >= 2 and vap_p_fut >= 0.65)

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
        # Even when MaAI VAP is active, cap silence wait at 6 frames (480ms) so AI playback
        # does not keep vap_p_now artificially depressed while avoiding premature cut on brief
        # intra-utterance pauses (e.g. "あ、案1がいいね！" + 250ms + "それ詳しく教えて。").
        if silence_frames >= 6:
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
        if last_action == "STEER":
            # Allow user to finish full steering instructions ("あ、もっと短く一言でまとめて！" ~1.8-3.0s)
            # instead of cutting STEER into a broken YIELD mid-sentence at 1.44s!
            return overlap_voiced_frames >= max(45, self.overlap_sustained_yield_frames * 2)
        return (
            overlap_voiced_frames >= self.overlap_sustained_yield_frames
            and last_action in ("HOLD", "YIELD")
        )
