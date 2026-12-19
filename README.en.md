# DuplexKit

[日本語](README.md)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg) ![Full-Duplex](https://img.shields.io/badge/Audio-24kHz%20%2F%2080ms%20Full--Duplex-38bdf8.svg) ![Powered by duplex.cpp](https://img.shields.io/badge/Native%20Shim-duplex.cpp-orange.svg) ![TTS](https://img.shields.io/badge/TTS-speech.cpp%20(Irodori--TTS)-34d399.svg)

**`DuplexKit`** is a local, real-time **full-duplex spoken dialogue system** designed to run on consumer 16 GB VRAM GPUs.

It streams 240ms microphone audio chunks directly into a multimodal LLM's KV cache (such as Gemma 4 E4B) without waiting for ASR, enabling **ultra-low-latency replies (~300–430ms TTFA), natural backchannels, hesitation waiting, and mid-speech barge-in / steering (HOLD / YIELD / STEER)**.

The native C/C++ KV control layer is maintained in a separate repository: **[`duplex.cpp`](https://github.com/pic-jpn/duplex.cpp)**.

---

## Key Features

- **Direct Streaming KV Full-Duplex (Route-B)**: Appends audio chunks incrementally into the KV cache and runs 1-step logit probes (`WAIT` / `BACKCHANNEL` / `SPEAK` / `INTERRUPT`) every chunk (~50–65ms/step).
- **2-Track Full-Duplex Studio Web UI**:
  - **Step 1 — Setup Screen**: Configure speaker, reference voice WAV, persona prompt, AEC, and volume (persisted in `localStorage`).
  - **Step 2 — Full-Width Demo Studio**: Synchronized 20ms-resolution scrolling waveforms for User (top, cyan) and AI (bottom, indigo / emerald for backchannels) with live Double-Talk bands, Barge-in markers, and real-time streaming text.
- **Capability-Driven 3-Mode Model-Agnostic Architecture**: Powered by [`duplex.cpp`](https://github.com/pic-jpn/duplex.cpp) (Layer 1) + `kv_profiles.py` (Layer 2), automatically switching modes at runtime with zero model-name hardcoding:
  - **`AUDIO_STREAM`**: Causal streaming audio encoders (e.g., Gemma 4 E4B) feeding audio embeddings directly into KV.
  - **`AUDIO_BATCH`**: Non-causal audio encoders via PCM accumulation + KV rollback re-encoding.
  - **`TEXT_ONLY` (Streaming ASR -> Incremental Text KV)**: Turns **any text-only GGUF LLM** (e.g., Gemma 4 12B, Qwen3 8B) into a full-duplex voice agent using CPU `sherpa-onnx` SenseVoiceSmall INT8 + Longest Common Prefix (LCP) diff rollback.
- **Low-Latency Zero-Shot TTS**: Integrates with [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) ([Irodori-TTS](https://github.com/Aratako/Irodori-TTS) v5 + `w384-48k`) for ~30–110ms first-clause audio synthesis.
- **Shared-Model Multi-Agent Mode**: Supports running two autonomous full-duplex AI agents on a **single** loaded GPU model via `n_seq_max=4` (`scripts/record_ai_to_ai_demo.py`).

---

## Architecture

```mermaid
flowchart TB
    subgraph UI["Web UI (web/index.html + AudioWorklet)"]
        U1["Top Track: Mic 24kHz/80ms Input & Live Waveform"]
        U2["Bottom Track: AI 24kHz/80ms Output Waveform & Streaming Text"]
    end

    subgraph Runtime["DuplexKit (Python Runtime)"]
        R1["web_server.py (WebSocket / 80ms Full-Duplex Loop)"]
        R2["StreamingKVDuplexEngine (VAD / Turn-Taking / Backchannel / Barge-in / Prefetch)"]
        R3["kv_profiles.py (Model Auto-Detection & Calibration)"]
    end

    subgraph Native["Native Backends"]
        N1["duplex.cpp (duplex.dll / libduplex.so) + llama.cpp + mtmd"]
        N2["speech.cpp (Irodori-TTS v5 / Vulkan)"]
    end

    U1 & U2 <-->|"WebSocket (PCM float32 + JSON)"| R1
    R1 <--> R2
    R2 <--> R3
    R2 <-->|"streaming_kv_server (:8080) or In-Process"| N1
    R2 <-->|"HTTP /v1/audio/speech (:7860)"| N2
```

For deeper design documentation, see [Architecture.md](Architecture.md).

---

## Setup

### 1. Prerequisites

1. **Build `duplex.cpp`**
   - Clone and build [pic-jpn/duplex.cpp](https://github.com/pic-jpn/duplex.cpp) as a sibling directory (`../duplex.cpp`). `DuplexKit` automatically discovers `../duplex.cpp/build/duplex.dll` (or `libduplex.so` / `libduplex.dylib`).
   - Alternatively, set `DUPLEX_KV_SHIM_PATH` or pass `--shim-path`.

2. **Place GGUF Models, `llama.cpp`, and `speech.cpp` (Windows defaults)**
   By default, `DuplexKit` looks under `%LOCALAPPDATA%\DuplexKit\` (overridable via `DUPLEX_LLAMA_DIR`, `DUPLEX_MODEL_4B`, `DUPLEX_MMPROJ_4B`, etc.):
   - `%LOCALAPPDATA%\DuplexKit\llama-rocm\` — `llama.cpp` shared libraries (`llama.dll`, `mtmd.dll`, `ggml-*.dll`)
   - `%LOCALAPPDATA%\DuplexKit\models\` — Recommended weights:
     - `gemma-4-E4B-it-Q8_0.gguf` (~7.7 GB, recommended for 16 GB VRAM)
     - `mmproj-gemma-4-E4B-it-BF16.gguf` (~946 MB)
   - `%LOCALAPPDATA%\DuplexKit\speech-cpp\` — [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) `speech.exe` ([`irodori-tts-v5-pdd2`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) + `w384-48k`)

3. **Provide Your Own Reference Voice WAV (Important)**
   - **No reference voice audio is bundled in this repository** to avoid voice rights and licensing issues.
   - Record or generate your own clean 3–10 second mono WAV and place it at `voice/sample_voice.wav`, or upload it directly from the Web UI Setup Screen.
   - Without a reference WAV, TTS falls back to `voice_caption` synthesis (supplying a reference WAV is recommended for consistent speaker identity across clauses).

### 2. Launch the Web UI (Windows)

```powershell
# 1. Native-Audio Streaming KV (Gemma 4 E4B + mmproj)
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV

# 2. Any Text-Only GGUF LLM (TEXT_ONLY + CPU SenseVoice ASR)
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -Model "$env:LOCALAPPDATA\DuplexKit\models\Qwen3-8B-Q4_K_M.gguf"

# 3. Gemma 4 12B (no audio encoder) in TEXT_ONLY + ASR mode
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -StreamingKV -TextOnly -ModelSize 12B
```

Open `http://127.0.0.1:8765` in your browser, configure your persona & voice on the Setup Screen, and proceed to the Full-Duplex Demo Studio.

Lightweight mock mode (no GPU / models required):
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_web_ui.ps1 -Mock
```

---

## Testing & Evaluation

- **Unit & Integration Tests (no model required)**:
  ```powershell
  python scripts/test_kv_adapter.py
  ```
- **6-Scenario Full-Duplex Audio Evaluation**:
  ```powershell
  python scripts/eval_streaming_kv_full.py
  ```
- **Model Profile Calibration**:
  ```powershell
  python scripts/calibrate_kv_profile.py --help
  ```
- **AI-to-AI Autonomous Full-Duplex Demo (1 shared model / `n_seq_max=4`)**:
  ```powershell
  python scripts/record_ai_to_ai_demo.py
  ```

---

## Notes & Caveats

- **VRAM**: `Gemma 4 E4B Q8_0 + BF16 mmproj` + `speech.cpp` uses ~12.5–13.5 GB VRAM (fits comfortably on 16 GB GPUs). Use `Q4_K_M` on 8–12 GB GPUs.
- **Echo Cancellation**: Use a headset or keep browser AEC enabled when using speakers.
- **Windows OpenMP**: Running `streaming_kv_server.py` in its default standalone process avoids OpenMP conflicts; for in-process scripts mixing `numpy`/`torch` with `duplex.dll`, set `KMP_DUPLICATE_LIB_OK=TRUE`.

---

## Related Projects

- **[duplex.cpp](https://github.com/pic-jpn/duplex.cpp)** — Native C/C++ Streaming KV shim
- **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — GGUF inference engine & `mtmd` multimodal audio encoder
- **[speech.cpp](https://github.com/nyosegawa/speech.cpp)** — Fast native TTS server (runs Irodori-TTS v5)
- **[Irodori-TTS](https://github.com/Aratako/Irodori-TTS)** — Japanese zero-shot TTS model (including [`dena-ai/Irodori-TTS-v5-Small-PDD-2step`](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step))
- **[Moshi (Kyutai Labs)](https://github.com/kyutai-labs/moshi)** — Pioneering end-to-end full-duplex spoken dialogue model
- **[Voice Activity Projection (VAP)](https://github.com/ErikEkstedt/VoiceActivityProjection)** — Real-time turn-taking prediction research
