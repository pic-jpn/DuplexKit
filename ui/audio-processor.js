// DuplexKit Full-Duplex AudioWorkletProcessor
// - Captures mic PCM, resamples to 24kHz, emits 80ms (1,920-sample) Float32 frames
// - Receives 24kHz 80ms Float32 frames from server, resamples to AudioContext sampleRate, plays smoothly

class FullDuplexProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    this.targetSampleRate = opts.targetSampleRate || 24000;
    this.frameSamples = opts.frameSamples || 1920; // 80ms @ 24kHz
    this.micMuted = false;
    this.outputGain = 1.0;

    // Input (mic -> 24kHz) resampler state
    this.inRatio = sampleRate / this.targetSampleRate; // >1 when context is 48kHz
    this.inPhase = 0;
    this.inPrevSample = 0;
    this.inFrameBuf = new Float32Array(this.frameSamples);
    this.inFramePos = 0;

    // Output (24kHz -> context sampleRate) ring buffer
    this.outRingSize = Math.ceil(sampleRate * 2.5); // 2.5s capacity
    this.outRing = new Float32Array(this.outRingSize);
    this.outReadPos = 0;
    this.outWritePos = 0;
    this.outAvailable = 0;
    this.maxBufferedSamples = Math.ceil(sampleRate * 1.6); // avoid premature drops during long replies
    this.prebufferSamples = Math.ceil(sampleRate * 0.120); // 120ms (1.5x 80ms frame) anti-jitter cushion
    this.isDraining = false;
    this.outPrevSample = 0;
    this.outPhase = 0;
    this.outLastPlayed = 0;
    this.resumeFadeSamples = Math.max(1, Math.ceil(sampleRate * 0.005)); // 5ms fade-in/fade-out on boundary
    this.resumeFadePos = this.resumeFadeSamples;
    this.underrunCount = 0;

    this.outMeterAcc = 0;
    this.outMeterCount = 0;

    this.port.onmessage = (event) => {
      const data = event.data;
      if (!data) return;
      if (data.type === "pcm_out" && data.samples) {
        this._enqueue24kAudio(data.samples);
      } else if (data.type === "set_mute") {
        this.micMuted = Boolean(data.muted);
      } else if (data.type === "set_gain") {
        this.outputGain = Number(data.gain) || 0;
      } else if (data.type === "clear_playback") {
        // Fade at the actual playback cursor, ahead of any buffered server tail.
        const fadeLen = this.isDraining ? Math.min(this.outAvailable, Math.ceil(sampleRate * 0.060)) : 0;
        for (let i = 0; i < fadeLen; i++) {
          const idx = (this.outReadPos + i) % this.outRingSize;
          this.outRing[idx] *= 0.5 * (1 + Math.cos(Math.PI * i / Math.max(1, fadeLen - 1)));
        }
        this.outWritePos = (this.outReadPos + fadeLen) % this.outRingSize;
        this.outAvailable = fadeLen;
        this.isDraining = fadeLen > 0;
        this.outPhase = 0;
        this.outPrevSample = 0;
      }
    };
  }

  _enqueue24kAudio(samples24k) {
    const srcLen = samples24k.length;
    if (srcLen === 0) return;

    const ratio = this.targetSampleRate / sampleRate; // e.g. 24000 / 48000 = 0.5, 24000 / 44100 = 0.5442...
    const estDstLen = Math.ceil((srcLen - this.outPhase) / ratio) + 1;

    // Drop oldest if buffer exceeds max latency cap
    if (this.outAvailable + estDstLen > this.maxBufferedSamples) {
      const overflow = this.outAvailable + estDstLen - this.maxBufferedSamples;
      const drop = Math.min(overflow, this.outAvailable);
      this.outReadPos = (this.outReadPos + drop) % this.outRingSize;
      this.outAvailable -= drop;
    }

    // Fast exact 1:1 copy when AudioContext runs natively at targetSampleRate (24kHz)
    if (Math.abs(ratio - 1.0) < 1e-6) {
      if (this.outAvailable + srcLen > this.maxBufferedSamples) {
        const overflow = this.outAvailable + srcLen - this.maxBufferedSamples;
        const drop = Math.min(overflow, this.outAvailable);
        this.outReadPos = (this.outReadPos + drop) % this.outRingSize;
        this.outAvailable -= drop;
      }
      for (let i = 0; i < srcLen; i++) {
        if (this.outAvailable < this.outRingSize) {
          this.outRing[this.outWritePos] = samples24k[i];
          this.outWritePos = (this.outWritePos + 1) % this.outRingSize;
          this.outAvailable++;
        }
      }
      this.outPrevSample = samples24k[srcLen - 1];
      return;
    }

    // Continuous-phase linear resampler across 80ms chunk boundaries (no 1-sample hold at seams)
    let phase = this.outPhase;
    while (phase < srcLen) {
      const srcIdx = phase - 1.0;
      const i0 = Math.floor(srcIdx);
      const frac = srcIdx - i0;
      const s0 = i0 < 0 ? this.outPrevSample : samples24k[i0];
      const s1 = samples24k[Math.min(i0 + 1, srcLen - 1)];
      const val = s0 + (s1 - s0) * frac;

      if (this.outAvailable < this.outRingSize) {
        this.outRing[this.outWritePos] = val;
        this.outWritePos = (this.outWritePos + 1) % this.outRingSize;
        this.outAvailable++;
      }
      phase += ratio;
    }
    this.outPhase = phase - srcLen;
    this.outPrevSample = samples24k[srcLen - 1];
  }

  process(inputs, outputs) {
    // 1. Capture microphone input -> resample to 24kHz -> 1920-sample frame
    const input = inputs[0];
    if (input && input.length > 0 && input[0] && input[0].length > 0) {
      const ch0 = input[0];
      const len = ch0.length;

      if (this.micMuted) {
        // Still pace 80ms frames with zeros so full-duplex stream stays alive
        const outCount = len / this.inRatio;
        this.inPhase += outCount;
        while (this.inPhase >= 1.0) {
          this.inPhase -= 1.0;
          this.inFrameBuf[this.inFramePos++] = 0.0;
          if (this.inFramePos >= this.frameSamples) {
            this._emitMicFrame();
          }
        }
      } else {
        // Linear interpolation downsampler from context sampleRate -> 24kHz
        while (this.inPhase < len) {
          const idx0 = Math.floor(this.inPhase);
          const frac = this.inPhase - idx0;
          const s0 = idx0 >= 0 ? ch0[idx0] : this.inPrevSample;
          const s1 = idx0 + 1 < len ? ch0[idx0 + 1] : ch0[len - 1];
          this.inFrameBuf[this.inFramePos++] = s0 + (s1 - s0) * frac;
          if (this.inFramePos >= this.frameSamples) {
            this._emitMicFrame();
          }
          this.inPhase += this.inRatio;
        }
        this.inPhase -= len;
        this.inPrevSample = ch0[len - 1];
      }
    }

    // 2. Play server audio from ring buffer
    const output = outputs[0];
    if (output && output.length > 0) {
      const outCh0 = output[0];
      const len = outCh0.length;
      const gain = this.outputGain;

      for (let i = 0; i < len; i++) {
        let sample = 0.0;
        if (!this.isDraining && this.outAvailable >= this.prebufferSamples) {
          this.isDraining = true;
          this.resumeFadePos = 0;
        }
        if (this.isDraining && this.outAvailable > 0) {
          sample = this.outRing[this.outReadPos] * gain;
          if (this.resumeFadePos < this.resumeFadeSamples) {
            sample *= this.resumeFadePos / this.resumeFadeSamples;
            this.resumeFadePos++;
          } else if (this.outAvailable <= this.resumeFadeSamples) {
            // Smooth fade-out right before buffer underrun to avoid hard-cut clicks
            sample *= (this.outAvailable - 1) / this.resumeFadeSamples;
          }
          this.outReadPos = (this.outReadPos + 1) % this.outRingSize;
          this.outAvailable--;
          if (this.outAvailable === 0) {
            this.isDraining = false;
            this.outPhase = 0;
            this.outPrevSample = 0;
            this.underrunCount++;
            this.port.postMessage({ type: "underrun", count: this.underrunCount });
          }
        } else if (Math.abs(this.outLastPlayed) > 1e-5) {
          // Exponential decay tail if playback paused mid-waveform
          sample = this.outLastPlayed * 0.92;
        }
        this.outLastPlayed = sample;
        outCh0[i] = sample;
        this.outMeterAcc += sample * sample;
        this.outMeterCount++;
      }

      // Mirror mono output to additional channels if present
      for (let ch = 1; ch < output.length; ch++) {
        output[ch].set(outCh0);
      }
    }

    return true;
  }

  _emitMicFrame() {
    let sumSq = 0;
    for (let i = 0; i < this.frameSamples; i++) {
      const v = this.inFrameBuf[i];
      sumSq += v * v;
    }
    const micRms = Math.sqrt(sumSq / this.frameSamples);
    const outRms = this.outMeterCount > 0 ? Math.sqrt(this.outMeterAcc / this.outMeterCount) : 0;
    this.outMeterAcc = 0;
    this.outMeterCount = 0;

    const frameCopy = new Float32Array(this.inFrameBuf);
    this.inFramePos = 0;

    this.port.postMessage(
      {
        type: "pcm_in",
        samples: frameCopy,
        micRms,
        outRms,
        bufferedMs: Math.round((this.outAvailable / sampleRate) * 1000),
      },
      [frameCopy.buffer]
    );
  }
}

registerProcessor("full-duplex-processor", FullDuplexProcessor);
