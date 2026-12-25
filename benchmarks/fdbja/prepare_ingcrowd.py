"""Prepare IngCrowd/japanese-themed-dialogue for Full-Duplex-Bench-JA (layout: generic).

Downloads speaker-separated WAVs and ELAN (.eaf) transcripts from Hugging Face,
merges individual_audio1 (ch0 = speaker A) and individual_audio2 (ch1 = speaker B)
into stereo WAVs, and converts the ELAN annotations into character-level jchat JSON.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

REPO_ID = "IngCrowd/japanese-themed-dialogue"
_SKIP_RE = re.compile(r"[\s　、。！？,.!?\-—…・（）()「」『』\[\]【】<>＜＞]+")


def eaf_to_jchat(eaf_path: str) -> list[dict]:
    """Convert an ELAN .eaf file (speaker_1 -> A, speaker_2 -> B) to jchat JSON."""
    root = ET.parse(eaf_path).getroot()
    slots = {
        s.attrib["TIME_SLOT_ID"]: int(s.attrib["TIME_VALUE"]) / 1000.0
        for s in root.findall(".//TIME_SLOT")
    }
    tier_map = {"speaker_1": "A", "speaker_2": "B"}
    items: list[dict] = []

    for tier in root.findall("TIER"):
        tid = tier.attrib.get("TIER_ID", "")
        spk = tier_map.get(tid)
        if not spk:
            continue
        for ann in tier.findall("ANNOTATION"):
            aa = ann.find("ALIGNABLE_ANNOTATION")
            if aa is None:
                continue
            t0 = slots.get(aa.attrib.get("TIME_SLOT_REF1", ""))
            t1 = slots.get(aa.attrib.get("TIME_SLOT_REF2", ""))
            val = aa.find("ANNOTATION_VALUE")
            text = (val.text or "").strip() if val is not None else ""
            if t0 is None or t1 is None or t1 <= t0 or not text:
                continue
            # Strip non-speech tags like <laugh> or punctuation for character timing
            cleaned = re.sub(r"<[^>]+>", "", text)
            cleaned = _SKIP_RE.sub("", cleaned)
            if not cleaned:
                continue
            n = len(cleaned)
            dur = (t1 - t0) / n
            for i, ch in enumerate(cleaned):
                items.append(
                    {
                        "speaker": spk,
                        "word": ch,
                        "start": round(t0 + i * dur, 3),
                        "end": round(t0 + (i + 1) * dur, 3),
                    }
                )

    items.sort(key=lambda x: (x["start"], x["end"], x["speaker"]))
    return items


def prepare_sessions(out_dir: Path, sessions: list[int]) -> None:
    audio_dir = out_dir / "audio"
    text_dir = out_dir / "text"
    audio_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    for idx in sessions:
        stem = f"japanese-themed-dialogue{idx:02d}"
        wav_out = audio_dir / f"{stem}.wav"
        json_out = text_dir / f"{stem}.json"

        print(f"[prepare] {stem}: downloading from {REPO_ID} ...")
        eaf_local = hf_hub_download(
            REPO_ID, f"{stem}/{stem}.eaf", repo_type="dataset"
        )
        wav1_local = hf_hub_download(
            REPO_ID, f"{stem}/{stem}_individual_audio1.wav", repo_type="dataset"
        )
        wav2_local = hf_hub_download(
            REPO_ID, f"{stem}/{stem}_individual_audio2.wav", repo_type="dataset"
        )

        if not wav_out.exists():
            a1, sr1 = sf.read(wav1_local, dtype="float32")
            a2, sr2 = sf.read(wav2_local, dtype="float32")
            if sr1 != sr2:
                raise ValueError(f"Sample rate mismatch: {sr1} vs {sr2}")
            if a1.ndim == 2:
                a1 = a1[:, 0]
            if a2.ndim == 2:
                a2 = a2[:, 0]
            n = min(len(a1), len(a2))
            stereo = np.stack([a1[:n], a2[:n]], axis=1)
            sf.write(str(wav_out), stereo, sr1, subtype="PCM_16")
            print(f"[prepare] wrote stereo WAV: {wav_out} ({n / sr1:.1f}s @ {sr1}Hz)")
        else:
            print(f"[prepare] stereo WAV already exists: {wav_out}")

        jchat = eaf_to_jchat(eaf_local)
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(jchat, f, ensure_ascii=False)
        print(f"[prepare] wrote jchat JSON: {json_out} ({len(jchat)} chars)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare IngCrowd Japanese dialogue corpus for fdbja")
    parser.add_argument(
        "--out",
        default="eval_outputs/fdbja/corpus",
        help="Output corpus root (creates audio/ and text/ inside)",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Dialogue indices to download (1..10)",
    )
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    prepare_sessions(Path(args.out), args.sessions)


if __name__ == "__main__":
    main()
