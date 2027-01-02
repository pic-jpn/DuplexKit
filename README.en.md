# DuplexKit

[日本語 README](README.md)

**DuplexKit** is a clean, minimal **Single-Model Multi-Seq TextKV** full-duplex voice dialogue application designed as the **reference implementation and verification harness for `duplex.cpp`**.

It combines an off-the-shelf GGUF LLM (`llama.cpp` / `duplex.cpp`) with an OpenAI-compatible speech server (`speech.cpp`), separated cleanly into an **OpenAI Realtime API compatible server (`server/`)** and a zero-build **standalone Web UI (`ui/`)**.

---

## Reference Architecture (3-Layer Separation)

DuplexKit separates Speech I/O (`speech.cpp`), the OpenAI-compatible API Server (in-process KV Brain + full-duplex runtime), and the browser UI into independent layers:

```text
[Browser / OpenAI Realtime Client]   (ui/ :3000 — zero-build static client)
        │  WebSocket /v1/realtime (24kHz PCM16 duplex + duplex.* observability events)
        │  REST /v1/models, /v1/chat/completions, /v1/duplex/config, /v1/duplex/voices
        ▼
[DuplexKit API Server]               (server/ :8000 — single process)
  ├── StreamingKVDuplexEngine        80ms (24kHz / 1,920 samples) full-duplex loop
  └── StreamingKVBrain (in-process)  Single-model multi-seq KV sharing via duplex.cpp / llama.cpp
        ├── seq_id=0 : Foreground real-time dialogue (incremental TextKV)
        ├── seq_id=1 : Overlap & barge-in monitor while AI is speaking (C / H / Y / T)
        ├── seq_id=2 : Background Thinker (Thought Board memory & steering)
        └── seq_id=3 : Screen analysis (vision enabled)
        │  OpenAI-compatible /v1/audio/transcriptions & /v1/audio/speech
        ▼
[speech.cpp Server]                  (:7860 — external speech backend)
  ├── ASR : cohere-transcribe-2.0-nano
  └── TTS : irodori-tts-v5-pdd2 (+ w384-48k zero-shot voice cloning)
```

- **OpenAI API Compatibility**: `/v1/realtime` follows the OpenAI Realtime API event protocol (24kHz PCM16), allowing generic Realtime clients to connect directly. DuplexKit-specific observability (backchannels, Thought Board updates, latency telemetry) is emitted under `duplex.*` extension events.
- **Externalized Config & Live Tuning**: Paths, ports, prompts, and duplex tuning thresholds live in [config.example.toml](config.example.toml) (`config.toml` locally) and `prompts/`. Key runtime parameters can be inspected with descriptions, applied live, and saved back to `config.toml` from the Web UI.

---

## How DuplexKit Achieves "Full-Duplex-Like" Conversation

Rather than requiring end-to-end duplex fine-tuning, DuplexKit orchestrates standard text LLMs and zero-shot TTS with five real-time control mechanisms:

1. **Single-Model Multi-Seq KV Sharing (`seq_id=0 / 1 / 2 / 3`)**
   - A single loaded GGUF model (e.g. Gemma 4 12B Q4_K_M) shares its weights across three conversation sequences and, for vision presets, a fourth sequence for screen analysis.
   - `seq_id=0` incrementally prefills streaming ASR transcripts via Longest Common Prefix (LCP) diffing, while `seq_id=2` (Thinker) runs in short preemptive `_PriorityRLock.background()` slices so foreground latency stays low ([duplex_kit/llm/streaming_kv_brain.py](duplex_kit/llm/streaming_kv_brain.py)).

   ```python
   # duplex_kit/llm/streaming_kv_brain.py
   # seq_id=0 (foreground), seq_id=1 (overlap), seq_id=2 (thinker), seq_id=3 (vision)
   with self._lock.background():
       if _is_aborted():
           break
       state.pos = self.driver.decode_tokens(
           [tid], state.pos, seq_id=state.seq_id, need_last_logit=True
       )
   ```

2. **Logit-Driven Turn-Taking (No Fixed Silence-Duration EoT Timer)**
   - Instead of waiting for a fixed silence timeout, every ~240ms chunk probes 1-token control logits (**`[W]` Wait / `[B]` Backchannel / `[S]` Speak / `[I]` Ignore**) and immediately rolls back the probe suffix via `seq_rm` so the KV cache stays contiguous ([duplex_kit/llm/streaming_kv_brain.py](duplex_kit/llm/streaming_kv_brain.py)).
   - Lightweight pure-NumPy prosody cues ([duplex_kit/audio/prosody_lite.py](duplex_kit/audio/prosody_lite.py): pitch cadence drop, rising intonation, vowel stretch, vocal tension) are injected transiently at probe time, enabling ~300–400ms TTFA once a turn completes.

   ```python
   # duplex_kit/llm/streaming_kv_brain.py (turn_push_probe)
   delta_bw = raw["B"] - raw["W"]
   delta_sw = raw["S"] - raw["W"]

   # Roll back probe suffix (+ ephemeral prosody note) so KV remains contiguous
   self.driver.seq_rm(self._seq_main, pos_before_probe, -1)
   self.pos0 = pos_before_probe
   ```

3. **Context-Aware Listening Backchannels**
   - When `p_b` or `delta_bw` (`lB - lW`) spikes at natural clause/breath boundaries while the user is still speaking, `seq_id=0` generates a brief 2–6 character backchannel (`[B]`) and mixes it at reduced gain without taking the floor ([duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)).

   ```python
   # duplex_kit/runtime/duplex_engine.py
   direct_pb_bc = (
       can_bc
       and in_breath_pause
       and has_fresh_seg
       and turn_age_frames >= 8
       and st.turn_voiced_frames >= 6
       and p_b >= 0.20
   )
   ```

4. **Non-Destructive Overlap & Barge-In Synchronization (`C / H / Y / T`)**
   - When user speech is detected during AI playback, `seq_id=1` evaluates **`CONTINUE (C)` / `HOLD (H)` / `YIELD (Y)` / `STEER (T)`** in real time.
   - On genuine interruption (`YIELD`), playback stops with a smooth 5ms cosine fade-out and **only the exact text already spoken aloud (`spoken_text`)** is synced back into `seq_id=0` KV history ([duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)).

   ```python
   # duplex_kit/runtime/duplex_engine.py (_sync_yield)
   self.kv_client.overlap_end()
   self.kv_client.turn_sync_interrupt(action="YIELD", spoken_text=spoken_txt)
   ```

5. **Clause-Level Streaming TTS with Zero-Shot Voice Stability**
   - The first clause is synthesized immediately for low TTFA, while longer sentences are automatically split on natural phrase boundaries (`tts_max_clause_chars = 28` by default) so zero-shot reference voice timbre stays consistent even on long replies ([duplex_kit/runtime/duplex_engine.py](duplex_kit/runtime/duplex_engine.py)).

   ```python
   # duplex_kit/runtime/duplex_engine.py (_launch_kv_speak_stream)
   sub_clauses = self._split_long_clause_for_tts(clause_text, max_chars=self.tts_max_clause_chars)
   for sub_idx, sub_text in enumerate(sub_clauses):
       wav = self.tts_backend.synthesize_clause(sub_text, session.speaker_profile, style=style)
       session.vocal_buffer.enqueue_clause_waveform(
           wav, text=sub_text, pause_after_sec=style.pause_after_sec if sub_idx == len(sub_clauses) - 1 else 0.14
       )
   ```

---

## Repository Layout

- `config.example.toml` — Configuration template (copy to `config.toml`)
- `prompts/` — Externalized system prompts (`foreground_system.txt`, `thinker_system.txt`)
- `duplex_kit/` — Core library (TOML config, TextKV Brain, Thought Board, full-duplex runtime, `speech.cpp` ASR/TTS, lightweight prosody)
- `server/` — OpenAI-compatible Realtime & REST API server (`python -m server`)
- `ui/` — Standalone Web UI client (`python -m ui`)
- `scripts/` — Windows (`start.ps1`) and Linux (`start.sh`) all-in-one launchers

---

## Quick Start

### 1. Prepare Configuration
```bash
cp config.example.toml config.toml
# Edit [llm] model_path / llama_dir in config.toml for your environment
```

### 2. Try Mock Mode (No GPU / Model Required)

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1 -Mock
```

**Linux:**
```bash
./scripts/start.sh --mock
```

Once the `DuplexKit is READY!` banner appears, open `http://127.0.0.1:3000` in your browser.

### 3. Run Full Single-Model Multi-Seq TextKV Stack

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

**Linux:**
```bash
./scripts/start.sh
```

### 4. Run API Server & Web UI Independently
```bash
# API Server (:8000)
python -m server --config config.toml

# Standalone Web UI (:3000)
python -m ui --config config.toml
```

---

## API Endpoints (`server/`)

| Endpoint | Protocol | Description |
|---|---|---|
| `/v1/realtime` | WebSocket | OpenAI Realtime API compatible (24kHz PCM16 duplex + `duplex.*` extension events) |
| `/v1/models` | GET | OpenAI-compatible loaded model list |
| `/v1/chat/completions` | POST | OpenAI-compatible Chat Completions (SSE streaming supported, runs on `seq_id=2`) |
| `/v1/duplex/info` | GET | Session setup metadata & speaker presets |
| `/v1/duplex/config` | GET / POST | Inspect runtime parameters with descriptions, apply live, or save to `config.toml` |
| `/v1/duplex/voices` | POST | Upload reference WAV for zero-shot voice cloning |
| `/health` | GET | Health check |

---

## License

Released under the [MIT License](LICENSE), consistent with `duplex.cpp`.
