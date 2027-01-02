// Japanese kana/romaji vowel lip-sync + Web Audio microphone amplitude lip-sync

const KANA_TO_VOWEL = {
  "あ":"a","い":"i","う":"u","え":"e","お":"o",
  "か":"a","き":"i","く":"u","け":"e","こ":"o",
  "さ":"a","し":"i","す":"u","せ":"e","そ":"o",
  "た":"a","ち":"i","つ":"u","て":"e","と":"o",
  "な":"a","に":"i","ぬ":"u","ね":"e","の":"o",
  "は":"a","ひ":"i","ふ":"u","へ":"e","ほ":"o",
  "ま":"a","み":"i","む":"u","め":"e","も":"o",
  "や":"a","ゆ":"u","よ":"o",
  "ら":"a","り":"i","る":"u","れ":"e","ろ":"o",
  "わ":"a","を":"o","ん":"closed",
  "が":"a","ぎ":"i","ぐ":"u","げ":"e","ご":"o",
  "ざ":"a","じ":"i","ず":"u","ぜ":"e","ぞ":"o",
  "だ":"a","ぢ":"i","づ":"u","で":"e","ど":"o",
  "ば":"a","び":"i","ぶ":"u","べ":"e","ぼ":"o",
  "ぱ":"a","ぴ":"i","ぷ":"u","ぺ":"e","ぽ":"o",
  "ぁ":"a","ぃ":"i","ぅ":"u","ぇ":"e","ぉ":"o",
  "ゃ":"a","ゅ":"u","ょ":"o","っ":"closed",
  "ア":"a","イ":"i","ウ":"u","エ":"e","オ":"o",
  "カ":"a","キ":"i","ク":"u","ケ":"e","コ":"o",
  "サ":"a","シ":"i","ス":"u","セ":"e","ソ":"o",
  "タ":"a","チ":"i","ツ":"u","テ":"e","ト":"o",
  "ナ":"a","ニ":"i","ヌ":"u","ネ":"e","ノ":"o",
  "ハ":"a","ヒ":"i","フ":"u","ヘ":"e","ホ":"o",
  "マ":"a","ミ":"i","ム":"u","メ":"e","モ":"o",
  "ヤ":"a","ユ":"u","ヨ":"o",
  "ラ":"a","リ":"i","ル":"u","レ":"e","ロ":"o",
  "ワ":"a","ヲ":"o","ン":"closed",
  "ガ":"a","ギ":"i","グ":"u","ゲ":"e","ゴ":"o",
  "ザ":"a","ジ":"i","ズ":"u","ゼ":"e","ゾ":"o",
  "ダ":"a","ヂ":"i","ヅ":"u","デ":"e","ド":"o",
  "バ":"a","ビ":"i","ブ":"u","ベ":"e","ボ":"o",
  "パ":"a","ピ":"i","プ":"u","ペ":"e","ポ":"o",
  "ァ":"a","ィ":"i","ゥ":"u","ェ":"e","ォ":"o",
  "ャ":"a","ュ":"u","ョ":"o","ッ":"closed",
  "a":"a","i":"i","u":"u","e":"e","o":"o",
  "A":"a","I":"i","U":"u","E":"e","O":"o",
};

export function textToVowelTimeline(text, charDuration = 0.13) {
  const events = [];
  let t = 0;
  let prev = "closed";
  for (const ch of text) {
    if ("、。,.!！?？ \n　".includes(ch)) {
      events.push({ start: t, end: t + charDuration * 1.4, vowel: "closed", peak: 0.0 });
      t += charDuration * 1.4;
      prev = "closed";
      continue;
    }
    if (ch === "ー") {
      events.push({ start: t, end: t + charDuration, vowel: prev, peak: prev === "closed" ? 0.0 : 0.78 });
      t += charDuration;
      continue;
    }
    let v = KANA_TO_VOWEL[ch];
    if (!v) {
      const cycle = ["a", "i", "e", "o", "u"];
      v = cycle[events.length % cycle.length];
    }
    const peak = v === "closed" ? 0.0 : (v === "a" || v === "o" ? 0.78 : v === "e" ? 0.68 : 0.56);
    events.push({ start: t, end: t + charDuration, vowel: v, peak });
    prev = v;
    t += charDuration;
  }
  return { events, totalDuration: t + 0.12 };
}

export function sampleSpeechTimeline(timeline, time) {
  if (!timeline || time >= timeline.totalDuration) {
    return { vowel: "closed", open: 0 };
  }
  for (let i = 0; i < timeline.events.length; i++) {
    const ev = timeline.events[i];
    if (time >= ev.start && time < ev.end) {
      if (ev.vowel === "closed") return { vowel: "closed", open: 0 };
      const p = (time - ev.start) / Math.max(0.001, ev.end - ev.start);
      // Natural syllable mouth envelope: rises smoothly, peaks, softens slightly into next syllable
      const env = 0.30 + 0.70 * Math.sin(p * Math.PI);
      return { vowel: ev.vowel, open: ev.peak * env };
    }
  }
  return { vowel: "closed", open: 0 };
}

export class AudioFileLipSync {
  constructor() {
    this.ctx = null;
    this.analyser = null;
    this.source = null;
    this.buffer = null;
    this.freqData = null;
    this.timeData = null;
    this.active = false;
    this.smoothLevel = 0;
    this.peakTracker = 0.35;
    this.currentVowel = "a";
    this.vowelHoldUntil = 0;
    this.fileName = "";
    this.onEnded = null;
  }

  async loadFile(file) {
    this.stop();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!this.ctx) this.ctx = new AudioCtx();
    const arrayBuf = await file.arrayBuffer();
    this.buffer = await this.ctx.decodeAudioData(arrayBuf.slice(0));
    this.fileName = file.name;
    return { name: file.name, duration: this.buffer.duration };
  }

  async play() {
    if (!this.buffer) throw new Error("WAVファイルが選択されていません");
    this.stop();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!this.ctx) this.ctx = new AudioCtx();
    if (this.ctx.state === "suspended") await this.ctx.resume();

    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 512;
    this.analyser.smoothingTimeConstant = 0.78;
    this.freqData = new Uint8Array(this.analyser.frequencyBinCount);
    this.timeData = new Uint8Array(this.analyser.fftSize);

    this.source = this.ctx.createBufferSource();
    this.source.buffer = this.buffer;
    this.source.connect(this.analyser);
    this.analyser.connect(this.ctx.destination);

    this.active = true;
    this.smoothLevel = 0;
    this.peakTracker = 0.35;
    this.source.onended = () => {
      this.active = false;
      this.smoothLevel = 0;
      if (this.onEnded) this.onEnded();
    };
    this.source.start(0);
  }

  stop() {
    this.active = false;
    this.smoothLevel = 0;
    if (this.source) {
      try {
        this.source.onended = null;
        this.source.stop();
        this.source.disconnect();
      } catch (_) {}
      this.source = null;
    }
    if (this.analyser) {
      try { this.analyser.disconnect(); } catch (_) {}
      this.analyser = null;
    }
  }

  sampleState(sensitivity = 1.0) {
    if (!this.active || !this.analyser) return { vowel: "closed", open: 0 };
    this.analyser.getByteFrequencyData(this.freqData);

    // Focus strictly on core human vowel formant frequencies (~280Hz - 2250Hz)
    // Ignore sub-bass rumble (<280Hz) and crisp sibilants/breath noise (>2500Hz) so mouth doesn't flutter!
    let low = 0, mid = 0, high = 0;
    for (let i = 3; i < 9; i++) low += this.freqData[i];     // 280..850Hz
    for (let i = 9; i < 24; i++) mid += this.freqData[i];    // 850..2250Hz
    for (let i = 24; i < 40; i++) high += this.freqData[i];  // 2250..3750Hz
    low /= 6; mid /= 15; high /= 16;

    // Core voice energy weighted toward vowel fundamentals (low + mid)
    const voiceEnergy = ((low * 0.55 + mid * 0.45) / 255) * sensitivity;
    // Adaptive peak tracker so loud WAVs NEVER clip/saturate at 100% on every syllable!
    this.peakTracker = Math.max(0.28, this.peakTracker * 0.996, voiceEnergy);
    // Smooth temporal envelope
    this.smoothLevel = this.smoothLevel * 0.72 + voiceEnergy * 0.28;

    // Relative dynamic range against the WAV's own loudness peak + soft-knee curve
    // Quiet syllables -> 0.15..0.30 (barely parted), medium -> 0.40..0.55 (half), stressed -> 0.70..0.84!
    const noiseFloor = this.peakTracker * 0.16;
    const rawNorm = (this.smoothLevel - noiseFloor) / Math.max(0.12, this.peakTracker - noiseFloor);
    const clamped = Math.max(0, Math.min(1, rawNorm));
    const open = Math.pow(clamped, 1.35) * 0.84;
    if (open < 0.05) return { vowel: "closed", open: 0 };

    // Latch vowel shape for at least 140ms so the mouth doesn't flicker between vowels
    const now = performance.now();
    if (now >= this.vowelHoldUntil) {
      let nextVowel = "e";
      if (high > mid * 0.85 && open < 0.55) nextVowel = "i";
      else if (low > mid * 1.45 && open < 0.50) nextVowel = "u";
      else if (low > mid * 1.25) nextVowel = "o";
      else if (open > 0.45) nextVowel = "a";
      this.currentVowel = nextVowel;
      this.vowelHoldUntil = now + 140;
    }
    return { vowel: this.currentVowel, open };
  }
}
