(() => {
  const $ = (id) => document.getElementById(id);

  // Header & view elements
  const brandDot = $("brandDot");
  const backendBadge = $("backendBadge");
  const connStatus = $("connStatus");
  const stepChipSetup = $("stepChipSetup");
  const stepChipDemo = $("stepChipDemo");
  const setupView = $("setupView");
  const demoView = $("demoView");
  const savedHint = $("savedHint");
  const btnSaveOnly = $("btnSaveOnly");
  const btnEnterDemo = $("btnEnterDemo");
  const btnBackSetup = $("btnBackSetup");
  const activeProfileSummary = $("activeProfileSummary");

  // Controls
  const btnToggle = $("btnToggle");
  const btnMute = $("btnMute");
  const btnReset = $("btnReset");
  const btnClearRef = $("btnClearRef");
  const btnClearStage = $("btnClearStage");
  const speakerSelect = $("speakerSelect");
  const refWavInput = $("refWavInput");
  const refWavStatus = $("refWavStatus");
  const personaInput = $("personaInput");
  const chkBrowserAec = $("chkBrowserAec");
  const chkServerAec = $("chkServerAec");
  const volumeSlider = $("volumeSlider");
  const volValue = $("volValue");

  // Track 1 (User) & Track 2 (AI) elements
  const userActiveDot = $("userActiveDot");
  const userStateTag = $("userStateTag");
  const micRmsText = $("micRmsText");
  const userWaveCanvas = $("userWaveCanvas");
  const userTextArea = $("userTextArea");

  const aiActiveDot = $("aiActiveDot");
  const aiStateTag = $("aiStateTag");
  const aiRmsText = $("aiRmsText");
  const aiWaveCanvas = $("aiWaveCanvas");
  const aiTextArea = $("aiTextArea");

  // Sync bar pills & telemetry
  const pillAiSpeaking = $("pillAiSpeaking");
  const pillBackchannel = $("pillBackchannel");
  const pillBargeIn = $("pillBargeIn");
  const pillDoubleTalk = $("pillDoubleTalk");
  const pillTool = $("pillTool");

  const statFrame = $("statFrame");
  const statStepMs = $("statStepMs");
  const statBufMs = $("statBufMs");
  const statTtfa = $("statTtfa");
  const eventLog = $("eventLog");

  // App state
  let serverInfo = null;
  let presets = [];
  let uploadedRefWavPath = null;

  let isRunning = false;
  let isMuted = false;
  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let workletNode = null;

  // Streaming text state
  let currentAiLine = null;
  let currentAiIsBackchannel = false;
  let lastAiSpeechFrame = -1;
  let pillTimers = {};

  // Synchronized Dual-Track Waveform State (4 sub-bins per 80ms frame = 20ms/bar, 400 bars = 8.0s)
  const SUB_BINS = 4;
  const MAX_BARS = 400;
  let userBars = [];
  let aiBars = [];
  let pendingAiAmps = [];
  let pendingBargeInMarker = false;
  let lastDoubleTalk = false;
  let lastAiBackchannelFrame = false;
  let waveDirty = true;

  function initWaveBuffers() {
    userBars = new Array(MAX_BARS).fill(null).map(() => ({ amp: 0, doubleTalk: false, bargeIn: false }));
    aiBars = new Array(MAX_BARS).fill(null).map(() => ({ amp: 0, isBackchannel: false, doubleTalk: false, bargeIn: false }));
    pendingAiAmps = [];
    pendingBargeInMarker = false;
    waveDirty = true;
  }

  function extractSubPeaks(samples, nBins) {
    const out = new Array(nBins).fill(0);
    if (!samples || samples.length === 0) return out;
    const step = Math.max(1, Math.floor(samples.length / nBins));
    for (let b = 0; b < nBins; b++) {
      const start = b * step;
      const end = b === nBins - 1 ? samples.length : Math.min(samples.length, start + step);
      let sumSq = 0;
      let peak = 0;
      for (let i = start; i < end; i++) {
        const v = Math.abs(samples[i]);
        sumSq += v * v;
        if (v > peak) peak = v;
      }
      const rms = Math.sqrt(sumSq / Math.max(1, end - start));
      // Blend RMS + peak with gentle gamma curve so quiet speech is still clearly visible
      const raw = Math.min(1, rms * 2.6 + peak * 0.45);
      out[b] = Math.pow(raw, 0.72);
    }
    return out;
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      waveDirty = true;
    }
  }

  function drawWaveform(canvas, bars, mode) {
    resizeCanvas(canvas);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const midY = h * 0.5;
    const maxAmpPx = h * 0.43;

    // Background
    ctx.fillStyle = "#0c1018";
    ctx.fillRect(0, 0, w, h);

    // Subtle 1-second vertical grid lines (50 bars = 1 sec)
    ctx.strokeStyle = "rgba(143, 155, 179, 0.08)";
    ctx.lineWidth = Math.max(1, dpr * 0.75);
    const barPitch = w / MAX_BARS;
    for (let i = 50; i < MAX_BARS; i += 50) {
      const x = Math.round(i * barPitch) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Center baseline
    ctx.strokeStyle = "rgba(143, 155, 179, 0.22)";
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(w, midY);
    ctx.stroke();

    const barW = Math.max(1, barPitch * 0.74);

    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const x = i * barPitch;

      // Highlight simultaneous speech (Double-Talk) background band
      if (b.doubleTalk) {
        ctx.fillStyle = "rgba(245, 166, 35, 0.10)";
        ctx.fillRect(x, 0, Math.ceil(barPitch), h);
      }

      // Draw symmetric waveform bar
      const amp = b.amp || 0;
      if (amp > 0.008) {
        const halfH = Math.max(1.5 * dpr, amp * maxAmpPx);
        if (mode === "user") {
          ctx.fillStyle = amp > 0.55 ? "#7dd3fc" : "#38bdf8";
        } else if (b.isBackchannel) {
          ctx.fillStyle = amp > 0.55 ? "#6ee7b7" : "#34d399";
        } else {
          ctx.fillStyle = amp > 0.55 ? "#a5b4fc" : "#818cf8";
        }
        ctx.fillRect(x, midY - halfH, barW, halfH * 2);
      }

      // Vertical red marker on Barge-in
      if (b.bargeIn) {
        ctx.fillStyle = "rgba(229, 77, 77, 0.9)";
        ctx.fillRect(x, 0, Math.max(2 * dpr, barPitch), h);
      }
    }
  }

  function renderLoop() {
    if (waveDirty) {
      drawWaveform(userWaveCanvas, userBars, "user");
      drawWaveform(aiWaveCanvas, aiBars, "ai");
      waveDirty = false;
    }
    requestAnimationFrame(renderLoop);
  }

  window.addEventListener("resize", () => {
    waveDirty = true;
  });

  function timeNowStr() {
    return new Date().toLocaleTimeString("ja-JP", { hour12: false });
  }

  function logEvent(msg) {
    const line = `[${timeNowStr()}] ${msg}\n`;
    eventLog.textContent += line;
    if (eventLog.textContent.length > 24000) {
      eventLog.textContent = eventLog.textContent.slice(-18000);
    }
    eventLog.scrollTop = eventLog.scrollHeight;
  }

  function setConnStatus(text, cls) {
    connStatus.textContent = text;
    connStatus.className = "badge badge-status" + (cls ? ` ${cls}` : "");
    brandDot.classList.toggle("live", cls === "connected");
  }

  function flashPill(el, activeClass, durationMs = 900) {
    el.classList.add(activeClass);
    const key = el.id;
    if (pillTimers[key]) clearTimeout(pillTimers[key]);
    pillTimers[key] = setTimeout(() => {
      el.classList.remove(activeClass);
    }, durationMs);
  }

  function removePlaceholder(container) {
    const ph = container.querySelector(".track-placeholder");
    if (ph) ph.remove();
  }

  function trimLines(container, maxLines = 40) {
    while (container.children.length > maxLines) {
      container.removeChild(container.firstChild);
    }
  }

  let currentUserLiveLine = null;

  function updateUserLiveLine(text) {
    removePlaceholder(userTextArea);
    if (!currentUserLiveLine) {
      const line = document.createElement("div");
      line.className = "utterance-line utterance-user";

      const meta = document.createElement("span");
      meta.className = "utterance-meta";
      const t = document.createElement("span");
      t.className = "utterance-time mono";
      t.textContent = timeNowStr();
      meta.appendChild(t);

      const tag = document.createElement("span");
      tag.className = "utt-tag";
      tag.textContent = "認識中…";
      meta.appendChild(tag);

      const body = document.createElement("span");
      body.className = "utterance-body";
      body.textContent = text;

      line.appendChild(meta);
      line.appendChild(body);
      userTextArea.appendChild(line);
      currentUserLiveLine = { line, tag, body };
    } else {
      currentUserLiveLine.body.textContent = text;
    }
    userTextArea.scrollTop = userTextArea.scrollHeight;
  }

  function appendUserLine(text, tagText, paralinguistics) {
    if (!tagText && currentUserLiveLine) {
      currentUserLiveLine.body.textContent = text;
      if (currentUserLiveLine.tag && currentUserLiveLine.tag.parentNode) {
        currentUserLiveLine.tag.parentNode.removeChild(currentUserLiveLine.tag);
      }
      if (paralinguistics) {
        const para = document.createElement("span");
        para.className = "utterance-para mono";
        para.textContent = `(${paralinguistics})`;
        currentUserLiveLine.body.appendChild(para);
      }
      currentUserLiveLine = null;
      currentAiLine = null;
      userTextArea.scrollTop = userTextArea.scrollHeight;
      return;
    }
    removePlaceholder(userTextArea);
    currentAiLine = null;

    const line = document.createElement("div");
    line.className = "utterance-line utterance-user";

    const meta = document.createElement("span");
    meta.className = "utterance-meta";
    const t = document.createElement("span");
    t.className = "utterance-time mono";
    t.textContent = timeNowStr();
    meta.appendChild(t);
    if (tagText) {
      const tag = document.createElement("span");
      tag.className = "utt-tag utt-tag-bc";
      tag.textContent = tagText;
      meta.appendChild(tag);
    }

    const body = document.createElement("span");
    body.className = "utterance-body";
    body.textContent = text;
    if (paralinguistics) {
      const para = document.createElement("span");
      para.className = "utterance-para mono";
      para.textContent = `(${paralinguistics})`;
      body.appendChild(para);
    }

    line.appendChild(meta);
    line.appendChild(body);
    userTextArea.appendChild(line);
    trimLines(userTextArea, 25);
    userTextArea.scrollTop = userTextArea.scrollHeight;
  }

  function appendAiSystemNote(text) {
    removePlaceholder(aiTextArea);
    const line = document.createElement("div");
    line.className = "utterance-line utterance-system";
    line.textContent = `[${timeNowStr()}] ${text}`;
    aiTextArea.appendChild(line);
    trimLines(aiTextArea, 50);
    aiTextArea.scrollTop = aiTextArea.scrollHeight;
  }

  function appendAiBackchannel(text) {
    removePlaceholder(aiTextArea);
    const line = document.createElement("div");
    line.className = "utterance-line utterance-bc";

    const meta = document.createElement("span");
    meta.className = "utterance-meta";
    const t = document.createElement("span");
    t.className = "utterance-time mono";
    t.textContent = timeNowStr();
    meta.appendChild(t);

    const tag = document.createElement("span");
    tag.className = "utt-tag utt-tag-bc";
    tag.textContent = "傾聴相槌";
    meta.appendChild(tag);

    const body = document.createElement("span");
    body.className = "utterance-body";
    body.textContent = text;

    line.appendChild(meta);
    line.appendChild(body);
    aiTextArea.appendChild(line);
    trimLines(aiTextArea, 50);
    aiTextArea.scrollTop = aiTextArea.scrollHeight;
  }

  function appendAiTextPiece(piece, isBackchannel, styleDirective, frameIndex) {
    removePlaceholder(aiTextArea);

    const gap = lastAiSpeechFrame >= 0 ? frameIndex - lastAiSpeechFrame : 0;
    if (!currentAiLine || currentAiIsBackchannel !== isBackchannel || gap > 18) {
      const line = document.createElement("div");
      line.className = isBackchannel ? "utterance-line utterance-bc" : "utterance-line utterance-ai";

      const meta = document.createElement("span");
      meta.className = "utterance-meta";
      const t = document.createElement("span");
      t.className = "utterance-time mono";
      t.textContent = timeNowStr();
      meta.appendChild(t);

      if (isBackchannel) {
        const tag = document.createElement("span");
        tag.className = "utt-tag utt-tag-bc";
        tag.textContent = "相槌";
        meta.appendChild(tag);
      } else if (styleDirective && styleDirective.style) {
        const tag = document.createElement("span");
        tag.className = "utt-tag";
        tag.textContent = `${styleDirective.style} (${Number(styleDirective.speaking_rate || 1).toFixed(2)}x)`;
        meta.appendChild(tag);
      }

      const body = document.createElement("span");
      body.className = "utterance-body";
      body.textContent = "";

      line.appendChild(meta);
      line.appendChild(body);
      aiTextArea.appendChild(line);
      trimLines(aiTextArea, 50);

      currentAiLine = line;
      currentAiIsBackchannel = isBackchannel;
    }

    const bodyEl = currentAiLine.querySelector(".utterance-body");
    bodyEl.textContent += piece;
    lastAiSpeechFrame = frameIndex;
    aiTextArea.scrollTop = aiTextArea.scrollHeight;
  }

  function markBargeInOnCurrentAi() {
    if (currentAiLine) {
      const meta = currentAiLine.querySelector(".utterance-meta");
      if (meta && !meta.querySelector(".utt-tag-barge")) {
        const tag = document.createElement("span");
        tag.className = "utt-tag utt-tag-barge";
        tag.textContent = "割り込み中断";
        meta.appendChild(tag);
      }
      currentAiLine = null;
    }
  }

  function updateUserTrackBadge(micRms) {
    if (!isRunning) {
      userActiveDot.classList.remove("active");
      userStateTag.textContent = "待機中";
      userStateTag.className = "track-state-tag";
      return;
    }
    if (isMuted) {
      userActiveDot.classList.remove("active");
      userStateTag.textContent = "ミュート中";
      userStateTag.className = "track-state-tag";
      return;
    }
    const speaking = micRms >= 0.015;
    userActiveDot.classList.toggle("active", speaking);
    userStateTag.textContent = speaking ? "発話検出" : "リスニング中";
    userStateTag.className = speaking ? "track-state-tag live-user" : "track-state-tag";
  }

  function updateAiTrackBadge(speaking, isBc, bargedIn) {
    if (!isRunning) {
      aiActiveDot.className = "track-dot track-dot-ai";
      aiStateTag.textContent = "待機中";
      aiStateTag.className = "track-state-tag";
      return;
    }
    if (bargedIn) {
      aiActiveDot.className = "track-dot track-dot-ai";
      aiStateTag.textContent = "割り込み中断";
      aiStateTag.className = "track-state-tag live-barge";
      return;
    }
    if (isBc) {
      aiActiveDot.className = "track-dot track-dot-ai active-bc";
      aiStateTag.textContent = "相槌中";
      aiStateTag.className = "track-state-tag live-bc";
      return;
    }
    if (speaking) {
      aiActiveDot.className = "track-dot track-dot-ai active";
      aiStateTag.textContent = "発話中";
      aiStateTag.className = "track-state-tag live-ai";
      return;
    }
    aiActiveDot.className = "track-dot track-dot-ai";
    aiStateTag.textContent = "待機中";
    aiStateTag.className = "track-state-tag";
  }

  const STORAGE_KEY = "duplexkit_setup_v1";
  let savedHintTimer = null;

  function saveSetupToStorage(showToast = true) {
    const cfg = {
      speaker_id: speakerSelect.value,
      persona_prompt: personaInput.value,
      ref_wav_path: uploadedRefWavPath || "",
      browser_aec: chkBrowserAec.checked,
      server_aec: chkServerAec.checked,
      volume: Number(volumeSlider.value),
    };
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(cfg));
    } catch {}
    if (showToast) {
      savedHint.textContent = "設定を保存しました ✓";
      if (savedHintTimer) clearTimeout(savedHintTimer);
      savedHintTimer = setTimeout(() => {
        savedHint.textContent = "";
      }, 2200);
    }
    updateActiveProfileSummary();
  }

  function restoreSetupFromStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const cfg = JSON.parse(raw);
      if (cfg.speaker_id && Array.from(speakerSelect.options).some((o) => o.value === cfg.speaker_id)) {
        speakerSelect.value = cfg.speaker_id;
      }
      if (typeof cfg.persona_prompt === "string" && cfg.persona_prompt.trim()) {
        personaInput.value = cfg.persona_prompt;
      }
      if (typeof cfg.ref_wav_path === "string" && cfg.ref_wav_path) {
        uploadedRefWavPath = cfg.ref_wav_path;
        refWavStatus.textContent = `保存済み参照WAV: ${uploadedRefWavPath}`;
      }
      if (typeof cfg.browser_aec === "boolean") chkBrowserAec.checked = cfg.browser_aec;
      if (typeof cfg.server_aec === "boolean") chkServerAec.checked = cfg.server_aec;
      if (typeof cfg.volume === "number" && !Number.isNaN(cfg.volume)) {
        volumeSlider.value = String(cfg.volume);
        volValue.textContent = `${cfg.volume}%`;
      }
    } catch {}
  }

  function updateActiveProfileSummary() {
    const opt = speakerSelect.options[speakerSelect.selectedIndex];
    const spkLabel = opt ? opt.textContent : speakerSelect.value || "-";
    const refLabel = uploadedRefWavPath ? uploadedRefWavPath.split(/[\\/]/).pop() : "プリセット";
    const personaFirst = (personaInput.value || "").trim().split(/\r?\n/)[0].slice(0, 36);
    activeProfileSummary.textContent = `話者: ${spkLabel} / 音声: ${refLabel}${personaFirst ? ` / 「${personaFirst}…」` : ""}`;
  }

  function showView(view) {
    const isDemo = view === "demo";
    setupView.classList.toggle("hidden", isDemo);
    demoView.classList.toggle("hidden", !isDemo);
    stepChipSetup.classList.toggle("active", !isDemo);
    stepChipDemo.classList.toggle("active", isDemo);
    if (isDemo) {
      updateActiveProfileSummary();
      waveDirty = true;
      requestAnimationFrame(() => {
        waveDirty = true;
      });
    }
  }

  btnSaveOnly.addEventListener("click", () => {
    saveSetupToStorage(true);
  });

  btnEnterDemo.addEventListener("click", () => {
    saveSetupToStorage(false);
    showView("demo");
  });

  btnBackSetup.addEventListener("click", () => {
    if (isRunning) {
      stopSession();
    }
    showView("setup");
  });

  // Load initial server config
  async function loadServerInfo() {
    try {
      const res = await fetch("/api/info");
      serverInfo = await res.json();
      presets = serverInfo.presets || [];

      backendBadge.textContent = `LLM: ${serverInfo.llm_backend} / TTS: ${serverInfo.tts_backend}`;
      chkServerAec.checked = Boolean(serverInfo.enable_aec);

      speakerSelect.innerHTML = "";
      presets.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = `${p.label} (${p.id})`;
        speakerSelect.appendChild(opt);
      });

      if (serverInfo.default_speaker_id) {
        speakerSelect.value = serverInfo.default_speaker_id;
      }
      personaInput.value = serverInfo.default_persona || (presets[0] ? presets[0].persona : "");

      if (serverInfo.default_ref_wav_path) {
        uploadedRefWavPath = serverInfo.default_ref_wav_path;
        refWavStatus.textContent = `初期参照WAV: ${uploadedRefWavPath}`;
      }
      restoreSetupFromStorage();
      updateActiveProfileSummary();
      logEvent(`Server info loaded: ${JSON.stringify({ llm: serverInfo.llm_backend, tts: serverInfo.tts_backend, sr: serverInfo.sample_rate })}`);
    } catch (err) {
      setConnStatus("サーバー情報取得失敗", "error");
      logEvent(`Failed to load /api/info: ${err}`);
    }
  }

  speakerSelect.addEventListener("change", () => {
    const found = presets.find((p) => p.id === speakerSelect.value);
    if (found) {
      personaInput.value = found.persona;
    }
  });

  refWavInput.addEventListener("change", async () => {
    const file = refWavInput.files && refWavInput.files[0];
    if (!file) return;
    refWavStatus.textContent = `アップロード中: ${file.name}...`;
    try {
      const fd = new FormData();
      fd.append("file", file, file.name);
      const res = await fetch("/api/upload_ref_wav", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        throw new Error(data.error || "upload failed");
      }
      uploadedRefWavPath = data.path;
      refWavStatus.textContent = `設定済み: ${data.filename} (${Math.round(data.size_bytes / 1024)} KB)`;
      logEvent(`Uploaded reference WAV: ${data.filename} -> ${data.path}`);
    } catch (err) {
      refWavStatus.textContent = `アップロード失敗: ${err.message}`;
      logEvent(`Ref WAV upload error: ${err}`);
    }
  });

  btnClearRef.addEventListener("click", () => {
    uploadedRefWavPath = null;
    refWavInput.value = "";
    refWavStatus.textContent = "未設定（プリセット話者を使用）";
  });

  btnClearStage.addEventListener("click", () => {
    initWaveBuffers();
    userTextArea.innerHTML = `<div class="track-placeholder">${
      isRunning
        ? "音声ストリーム直接入力中 — マイク波形をリアルタイム解析しています。"
        : "表示をクリアしました。"
    }</div>`;
    aiTextArea.innerHTML = '<div class="track-placeholder">表示をクリアしました。</div>';
    currentAiLine = null;
  });

  volumeSlider.addEventListener("input", () => {
    const pct = Number(volumeSlider.value);
    volValue.textContent = `${pct}%`;
    if (workletNode) {
      workletNode.port.postMessage({ type: "set_gain", gain: pct / 100.0 });
    }
  });

  chkServerAec.addEventListener("change", () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ command: "set_aec", enable_aec: chkServerAec.checked }));
    }
  });

  btnMute.addEventListener("click", () => {
    isMuted = !isMuted;
    btnMute.textContent = isMuted ? "マイクミュート: ON" : "マイクミュート: OFF";
    btnMute.classList.toggle("muted-active", isMuted);
    if (workletNode) {
      workletNode.port.postMessage({ type: "set_mute", muted: isMuted });
    }
    updateUserTrackBadge(0);
  });

  btnReset.addEventListener("click", () => {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const payload = {
      command: "reset",
      speaker_id: speakerSelect.value,
      persona_prompt: personaInput.value.trim(),
      ref_wav_path: uploadedRefWavPath || "",
      enable_aec: chkServerAec.checked,
    };
    ws.send(JSON.stringify(payload));
    if (workletNode) {
      workletNode.port.postMessage({ type: "clear_playback" });
    }
    currentAiLine = null;
    appendAiSystemNote("セッションをリセットしました（設定反映中…）");
    logEvent(`Sent reset: speaker=${payload.speaker_id}, ref_wav=${payload.ref_wav_path || "none"}`);
  });

  btnToggle.addEventListener("click", () => {
    if (isRunning) {
      stopSession();
    } else {
      startSession();
    }
  });

  async function startSession() {
    if (isRunning) return;
    isRunning = true;
    btnToggle.disabled = true;
    setConnStatus("接続中...", "connecting");

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: chkBrowserAec.checked,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      const targetSr = (serverInfo && serverInfo.sample_rate) || 24000;
      const frameSamples = (serverInfo && serverInfo.samples_per_frame) || 1920;

      try {
        audioCtx = new AudioContext({ sampleRate: targetSr, latencyHint: "interactive" });
      } catch {
        audioCtx = new AudioContext({ latencyHint: "interactive" });
      }
      if (audioCtx.state === "suspended") {
        await audioCtx.resume();
      }
      await audioCtx.audioWorklet.addModule("/static/audio-processor.js");

      workletNode = new AudioWorkletNode(audioCtx, "full-duplex-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        processorOptions: {
          targetSampleRate: targetSr,
          frameSamples: frameSamples,
        },
      });
      workletNode.port.postMessage({ type: "set_gain", gain: Number(volumeSlider.value) / 100.0 });
      workletNode.port.postMessage({ type: "set_mute", muted: isMuted });

      const micSource = audioCtx.createMediaStreamSource(mediaStream);
      micSource.connect(workletNode);
      workletNode.connect(audioCtx.destination);

      const wsProto = location.protocol === "https:" ? "wss:" : "ws:";
      const wsUrl = `${wsProto}//${location.host}/ws`;
      ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";

      ws.onopen = () => {
        setConnStatus("接続済み (通話中)", "connected");
        btnToggle.textContent = "通話終了";
        btnToggle.classList.remove("btn-primary");
        btnToggle.classList.add("btn-danger");
        btnToggle.disabled = false;
        btnMute.disabled = false;
        btnReset.disabled = false;

        const uPh = userTextArea.querySelector(".track-placeholder");
        if (uPh) {
          uPh.textContent = "音声ストリーム直接入力中 — マイク波形をリアルタイム解析しています。";
        }
        updateUserTrackBadge(0);
        updateAiTrackBadge(false, false, false);

        logEvent(`WebSocket connected (${wsUrl}), AudioContext SR=${audioCtx.sampleRate}Hz`);

        const defaultRef = (serverInfo && serverInfo.default_ref_wav_path) || null;
        const needsReset =
          (uploadedRefWavPath || null) !== defaultRef ||
          (serverInfo && speakerSelect.value !== serverInfo.default_speaker_id) ||
          (serverInfo && personaInput.value.trim() !== serverInfo.default_persona) ||
          (serverInfo && chkServerAec.checked !== Boolean(serverInfo.enable_aec));
        if (needsReset) {
          ws.send(
            JSON.stringify({
              command: "reset",
              speaker_id: speakerSelect.value,
              persona_prompt: personaInput.value.trim(),
              ref_wav_path: uploadedRefWavPath || "",
              enable_aec: chkServerAec.checked,
            })
          );
        }
      };

      ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
          const samples = new Float32Array(event.data);
          // Capture waveform envelope BEFORE transferring buffer to AudioWorklet
          const aiPeaks = extractSubPeaks(samples, SUB_BINS);
          for (let i = 0; i < aiPeaks.length; i++) {
            pendingAiAmps.push(aiPeaks[i]);
          }
          if (pendingAiAmps.length > SUB_BINS * 8) {
            pendingAiAmps = pendingAiAmps.slice(-SUB_BINS * 4);
          }

          if (workletNode) {
            workletNode.port.postMessage({ type: "pcm_out", samples }, [samples.buffer]);
          }
          return;
        }

        try {
          const data = JSON.parse(event.data);
          handleServerJson(data);
        } catch (err) {
          logEvent(`JSON parse error: ${err}`);
        }
      };

      ws.onerror = (err) => {
        logEvent(`WebSocket error: ${err.type || err}`);
        setConnStatus("通信エラー", "error");
      };

      ws.onclose = () => {
        logEvent("WebSocket closed");
        if (isRunning) {
          stopSession();
        }
      };

      workletNode.port.onmessage = (ev) => {
        const msg = ev.data;
        if (!msg || msg.type !== "pcm_in") return;

        micRmsText.textContent = msg.micRms.toFixed(3);
        aiRmsText.textContent = msg.outRms.toFixed(3);
        statBufMs.textContent = String(msg.bufferedMs);
        updateUserTrackBadge(msg.micRms);

        // Advance both waveform timelines in exact 20ms lockstep
        const uPeaks = isMuted ? new Array(SUB_BINS).fill(0) : extractSubPeaks(msg.samples, SUB_BINS);
        const dtNow = lastDoubleTalk || (msg.micRms >= 0.015 && msg.outRms >= 0.012);

        for (let i = 0; i < SUB_BINS; i++) {
          const aiAmp = pendingAiAmps.length > 0
            ? pendingAiAmps.shift()
            : Math.pow(Math.min(1, msg.outRms * 2.6), 0.72);
          const barge = pendingBargeInMarker && i === 0;

          userBars.push({ amp: uPeaks[i], doubleTalk: dtNow, bargeIn: barge });
          aiBars.push({
            amp: aiAmp,
            isBackchannel: lastAiBackchannelFrame,
            doubleTalk: dtNow,
            bargeIn: barge,
          });
        }
        pendingBargeInMarker = false;

        if (userBars.length > MAX_BARS) userBars.splice(0, userBars.length - MAX_BARS);
        if (aiBars.length > MAX_BARS) aiBars.splice(0, aiBars.length - MAX_BARS);
        waveDirty = true;

        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(msg.samples.buffer);
        }
      };
    } catch (err) {
      logEvent(`Start failed: ${err.message || err}`);
      appendAiSystemNote(`開始エラー: ${err.message || err}`);
      stopSession();
      setConnStatus("起動エラー", "error");
    }
  }

  function handleServerJson(data) {
    if (data.event === "session_started") {
      appendAiSystemNote(`セッション開始 (話者: ${data.speaker_id}, LLM: ${data.llm_backend}, TTS: ${data.tts_backend})`);
      logEvent(`session_started: speaker=${data.speaker_id}`);
      return;
    }

    if (data.event === "session_reset") {
      appendAiSystemNote(`設定を反映しました (話者: ${data.speaker_id}, Server AEC: ${data.enable_aec ? "ON" : "OFF"})`);
      logEvent(`session_reset: speaker=${data.speaker_id}`);
      return;
    }

    if (data.event === "aec_updated") {
      logEvent(`Server AEC updated: ${data.enable_aec}`);
      return;
    }

    if (data.event === "error") {
      appendAiSystemNote(`サーバーエラー: ${data.message}`);
      logEvent(`Server error: ${data.message}`);
      return;
    }

    if (data.event === "frame_metadata") {
      statFrame.textContent = String(data.frame_index);
      if (typeof data.server_step_ms === "number") {
        statStepMs.textContent = data.server_step_ms.toFixed(1);
      }

      const aiSpeaking = !data.is_muted && !data.is_backchannel_frame;
      const isBc = Boolean(data.is_backchannel_frame || data.backchannel_triggered);
      lastAiBackchannelFrame = Boolean(data.is_backchannel_frame);
      lastDoubleTalk = Boolean(data.double_talk);

      pillAiSpeaking.classList.toggle("active-ai", aiSpeaking);
      updateAiTrackBadge(aiSpeaking, isBc, Boolean(data.barge_in_triggered));

      if (isBc) {
        flashPill(pillBackchannel, "active-bc", 700);
      }
      if (data.double_talk) {
        flashPill(pillDoubleTalk, "active-dt", 400);
      }
      if (data.barge_in_triggered) {
        pendingBargeInMarker = true;
        pendingAiAmps = [];
        flashPill(pillBargeIn, "active-barge", 1200);
        if (workletNode) {
          workletNode.port.postMessage({ type: "clear_playback" });
        }
        markBargeInOnCurrentAi();
        logEvent(`Barge-in triggered at frame ${data.frame_index}`);
      }
      if (data.backchannel_text) {
        appendAiBackchannel(data.backchannel_text);
        logEvent(`AI Backchannel: "${data.backchannel_text}"`);
      }
      if (data.user_backchannel_text) {
        appendUserLine(data.user_backchannel_text, "聞き手相槌 (AI継続)", null);
        logEvent(`User Backchannel (AI continues): "${data.user_backchannel_text}"`);
      }
      if (data.user_asr_partial) {
        updateUserLiveLine(data.user_asr_partial);
      }
      if (data.recognized_user_text) {
        appendUserLine(data.recognized_user_text, null, data.user_paralinguistics);
        logEvent(`User ASR: "${data.recognized_user_text}"`);
      }
      if (data.dispatched_tool_call) {
        flashPill(pillTool, "active-tool", 1500);
        appendAiSystemNote(`ツール実行: ${data.dispatched_tool_call}`);
        logEvent(`Tool call: ${data.dispatched_tool_call}`);
      }
      if (data.text_piece) {
        appendAiTextPiece(
          data.text_piece,
          Boolean(data.is_backchannel_frame),
          data.ai_style_directive,
          data.frame_index
        );
      }
      if (data.turn_latency) {
        const tl = data.turn_latency;
        const parts = [];
        if (typeof tl.total_ttfa_ms === "number") parts.push(`${Math.round(tl.total_ttfa_ms)}ms`);
        if (typeof tl.probe_ms === "number") parts.push(`Probe ${Math.round(tl.probe_ms)}`);
        if (typeof tl.llm_ttft_ms === "number") parts.push(`LLM ${Math.round(tl.llm_ttft_ms)}`);
        else if (typeof tl.llm_first_clause_ms === "number") parts.push(`LLM ${Math.round(tl.llm_first_clause_ms)}`);
        if (typeof tl.tts_first_clause_ms === "number") parts.push(`TTS ${Math.round(tl.tts_first_clause_ms)}`);
        statTtfa.textContent = parts.join(" / ");
        logEvent(`Turn latency: ${JSON.stringify(tl)}`);
      }
    }
  }

  function stopSession() {
    isRunning = false;

    if (ws) {
      try {
        ws.onclose = null;
        ws.close();
      } catch {}
      ws = null;
    }
    if (workletNode) {
      try {
        workletNode.disconnect();
      } catch {}
      workletNode = null;
    }
    if (audioCtx) {
      try {
        audioCtx.close();
      } catch {}
      audioCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }

    isMuted = false;
    btnMute.textContent = "マイクミュート: OFF";
    btnMute.classList.remove("muted-active");
    btnMute.disabled = true;
    btnReset.disabled = true;

    btnToggle.textContent = "通話開始 (マイク接続)";
    btnToggle.classList.remove("btn-danger");
    btnToggle.classList.add("btn-primary");
    btnToggle.disabled = false;

    micRmsText.textContent = "0.000";
    aiRmsText.textContent = "0.000";
    pillAiSpeaking.classList.remove("active-ai");
    lastDoubleTalk = false;
    lastAiBackchannelFrame = false;
    updateUserTrackBadge(0);
    updateAiTrackBadge(false, false, false);

    setConnStatus("未接続", "");
  }

  initWaveBuffers();
  requestAnimationFrame(renderLoop);
  loadServerInfo();
})();
