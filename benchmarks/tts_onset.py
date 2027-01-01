"""Compare identical synthesized utterances before/after first-clause trimming."""
import argparse
import json
from pathlib import Path

import torch

from benchmarks.suite.runner import voiced
from duplex_kit.audio.audio_utils import AudioNormalizer, resample_24k_to_16k_antialias
from duplex_kit.audio.speech_cpp_asr import SpeechCppASR
from duplex_kit.audio.tts_timing import ClauseTiming
from duplex_kit.config import load_config
from duplex_kit.tts.zero_shot_tts import SpeakerProfile, StreamingVocalCordBuffer, create_tts_backend


TEXTS = (
    "はい、日本の首都は東京です。", "静かな場所がおすすめです。", "札幌は雪です。",
    "普通の電車で行けます。", "京都に行きましょう。", "東京から京都までは新幹線で約二時間です。",
    "近くに駅があります。", "次の質問です。", "今日は晴れです。", "すぐに確認します。",
    "パソコンを選びましょう。", "明日のお出かけですね。", "キャンプは楽しいですね。",
    "雨が降りそうです。", "風が強いですね。", "ひとつ確認させてください。",
)


def main(root):
    root.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    assert cfg.sample_rate == 24000
    backend = create_tts_backend(cfg)
    speaker = SpeakerProfile.from_reference(speaker_id=cfg.default_speaker_id,
        ref_wav_path=cfg.tts.resolved_ref_wav(), sample_rate=cfg.sample_rate)
    asr = SpeechCppASR()
    rows = []
    clips = []
    for idx, text in enumerate(TEXTS):
        wav = backend.synthesize_clause(text, speaker, use_cache=False).flatten()
        trace = ClauseTiming("bench")
        row = dict(text=text)
        pair = []
        for label in ("before", "after"):
            buf = StreamingVocalCordBuffer(cfg)
            buf.enqueue_clause_waveform(wav.clone(), text, first_clause=label == "after",
                                        timing=trace if label == "after" else None)
            frames = []
            skipped = 0
            while buf.frame_queue:
                pcm, piece, muted, _ = buf.pop_next_frame()
                if not frames and muted and not piece:
                    skipped += 1
                    continue
                frames.append(pcm.flatten())
            speech = torch.cat(frames)
            row[label + "_skipped"] = skipped
            row[label + "_voiced_frame"] = skipped + next(
                i for i, frame in enumerate(frames)
                if voiced((frame.clamp(-1, 1) * 32767).short().numpy())
            )
            row[label + "_asr"] = asr._post_wav(asr._encode_wav_bytes(
                resample_24k_to_16k_antialias(speech).numpy(), 16000))
            (root / f"{idx:02}_{label}.wav").write_bytes(AudioNormalizer.encode_wav_bytes(speech))
            clips.extend([speech[:24000], torch.zeros(6000)])
            pair.append(speech)
        cut = round(trace.data["trimmed_ms"] * 24)
        start = int(torch.nonzero(wav.abs() > 0.0003)[0].item())
        end = min(start + 12000, wav.numel() - 120)
        row.update(trace.data)
        for label, audio, offset in zip(("before", "after"), pair, (0, cut)):
            pos = start - offset - row[label + "_skipped"] * cfg.samples_per_frame
            row[label + "_onset_ms"] = pos / 24
            row[label + "_intact"] = pos >= 0 and torch.equal(audio[pos:pos + end - start], wav[start:end])
        rows.append(row)
        (root / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    (root / "pairs.wav").write_bytes(AudioNormalizer.encode_wav_bytes(torch.cat(clips)))
    asr.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    main(parser.parse_args().out_dir)
