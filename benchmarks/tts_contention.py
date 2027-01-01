"""Run after the live suite with the E4B environment and a local speech.cpp service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time
import wave

import numpy as np

from benchmarks.tts_latency import TEXTS, SpeakerProfile, create_tts_backend, profile_clause, summary
from duplex_kit.audio.speech_cpp_asr import SpeechCppASR
from server.app import apply_model_preset, create_duplex_engine, load_config


def measure(root, brain, backend, speaker):
    with wave.open(str(root / "live/A1_A_stereo.wav")) as src:
        assert src.getnchannels() == 2 and src.getsampwidth() == 2
        user = np.frombuffer(src.readframes(src.getnframes()), "<i2")[::2] / 32768
        rate = src.getframerate()
    speech = np.interp(np.arange(48000) * rate / 16000, np.arange(len(user)), user).astype("<f4")
    asr = SpeechCppASR()
    # Repeated identical audio hits the client transcript cache. Exercise the service each time.
    asr_wav = asr._encode_wav_bytes(speech, 16000)
    prompt = "京都の観光名所を十か所、詳しく説明してください。"

    def load(kind, ready, stop):
        count = 0
        while not stop.is_set():
            if kind == "asr":
                if not asr._post_wav(asr_wav):
                    raise ValueError("ASR returned no text")
            elif kind == "probe":
                for block in np.array_split(speech, 6):
                    brain.turn_push_probe(pcm_f32_bytes=block.tobytes())
                    ready.set()
                brain.turn_cancel()
            else:
                if kind == "thinker":
                    stream = brain.think_chat_stream([dict(role="user", content=prompt)], max_tokens=96)
                else:
                    brain.turn_push_probe(text=prompt)
                    stream = brain.turn_speak_stream(max_tokens=96)
                for token in stream:
                    if token:
                        ready.set()
                if not ready.is_set():
                    raise ValueError("Empty generation")
            count += 1
            ready.set()
        return count

    def synth():
        with profile_clause("bench") as trace:
            backend.synthesize_clause(TEXTS[3], speaker, use_cache=False)
        return trace.data

    synth()
    with ThreadPoolExecutor(1) as pool, (root / "contention.jsonl").open("w") as log:
        for kind in ("idle", "speak", "probe", "thinker", "asr", "idle_end"):
            brain.reset_session()
            ready, stop = threading.Event(), threading.Event()
            future = None
            rows = []
            try:
                if not kind.startswith("idle"):
                    future = pool.submit(load, kind, ready, stop)
                    deadline = time.monotonic() + 30
                    while not ready.wait(0.1):
                        if future.done():
                            future.result()
                        if time.monotonic() > deadline:
                            raise TimeoutError(kind)
                for i in range(20):
                    row = dict(synth(), load=kind, iteration=i)
                    rows.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
            finally:
                stop.set()
                cycles = future.result() if future else 0
            print(kind, cycles, summary(rows)["tts_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    cfg = load_config()
    apply_model_preset(cfg, "gemma4_e4b_q4_audio_kv")
    engine = create_duplex_engine(cfg)
    try:
        speaker = SpeakerProfile.from_reference(speaker_id=cfg.default_speaker_id,
            ref_wav_path=cfg.tts.resolved_ref_wav(), sample_rate=cfg.sample_rate)
        measure(args.out_dir, engine.kv_brain, create_tts_backend(cfg), speaker)
    finally:
        engine.close()
