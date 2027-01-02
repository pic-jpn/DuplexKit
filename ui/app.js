// DuplexKit Standalone Web UI — OpenAI Realtime API (/v1/realtime) Client
(() => {
  const $ = (id) => document.getElementById(id);
  const STORAGE_KEY = "duplexkit_realtime_ui_v1";

  // Views & Header
  const setupView = $("setupView");
  const demoView = $("demoView");
  const stepChipSetup = $("stepChipSetup");
  const stepChipDemo = $("stepChipDemo");
  const brandDot = $("brandDot");
  const backendBadge = $("backendBadge");
  const connStatusWrap = $("connStatusWrap");
  const connStatus = $("connStatus");

  // Setup controls
  const apiUrlInput = $("apiUrlInput");
  const btnReloadApi = $("btnReloadApi");
  const apiStatusHint = $("apiStatusHint");
  const speakerSelect = $("speakerSelect");
  const refWavInput = $("refWavInput");
  const btnClearRef = $("btnClearRef");
  const refWavStatus = $("refWavStatus");
  const chkBrowserAec = $("chkBrowserAec");
  const chkServerAec = $("chkServerAec");
  const volumeSlider = $("volumeSlider");
  const volValue = $("volValue");
  const personaInput = $("personaInput");
  const savedHint = $("savedHint");
  const btnSaveOnly = $("btnSaveOnly");
  const btnEnterDemo = $("btnEnterDemo");

  // Runtime config editor
  const configEditorContainer = $("configEditorContainer");
  const configSourceHint = $("configSourceHint");
  const configSavedHint = $("configSavedHint");
  const btnApplyConfig = $("btnApplyConfig");
  const btnSaveConfigFile = $("btnSaveConfigFile");

  // Recommended model preset switcher
  const modelPresetSelect = $("modelPresetSelect");
  const modelPresetDesc = $("modelPresetDesc");
  const modelPresetPathHint = $("modelPresetPathHint");
  const modelPresetHint = $("modelPresetHint");
  const btnApplyModelPreset = $("btnApplyModelPreset");
  const btnSaveModelPreset = $("btnSaveModelPreset");

  // Demo toolbar & indicators
  const btnBackSetup = $("btnBackSetup");
  const activeProfileSummary = $("activeProfileSummary");
  const btnToggle = $("btnToggle");
  const btnMute = $("btnMute");
  const btnReset = $("btnReset");
  const btnClearStage = $("btnClearStage");

  const userActiveDot = $("userActiveDot");
  const userStateTag = $("userStateTag");
  const aiActiveDot = $("aiActiveDot");
  const aiStateTag = $("aiStateTag");
  const micRmsText = $("micRmsText");
  const aiRmsText = $("aiRmsText");

  const pillAiSpeaking = $("pillAiSpeaking");
  const pillBackchannel = $("pillBackchannel");
  const pillBargeIn = $("pillBargeIn");
  const pillDoubleTalk = $("pillDoubleTalk");

  const statFrame = $("statFrame");
  const statStepMs = $("statStepMs");
  const statBufMs = $("statBufMs");
  const statTtfa = $("statTtfa");

  const userTextArea = $("userTextArea");
  const userPlaceholder = $("userPlaceholder");
  const aiTextArea = $("aiTextArea");
  const aiPlaceholder = $("aiPlaceholder");

  const thoughtBoardCard = $("thoughtBoardCard");
  const tbModeBadge = $("tbModeBadge");
  const tbEpochTag = $("tbEpochTag");
  const tbModelName = $("tbModelName");
  const tbGenMs = $("tbGenMs");
  const tbIntent = $("tbIntent");
  const tbPlan = $("tbPlan");
  const tbSteer = $("tbSteer");
  const tbSummary = $("tbSummary");

  const eventLog = $("eventLog");

  // State
  let serverInfo = null;
  let presets = [];
  let configItems = [];
  let modelPresets = [];
  let activeModelPreset = "";
  let savedConfig = {
    apiBaseUrl: "http://127.0.0.1:8000",
    speakerId: "spk_bright_assistant",
    persona: "",
    refWavPath: "",
    refWavLabel: "",
    browserAec: true,
    serverAec: false,
    volume: 100,
  };

  let ws = null;
  let audioCtx = null;
  let mediaStream = null;
  let workletNode = null;
  let isRunning = false;
  let isMuted = false;

  let currentAiSpan = null;
  let currentUserPartialEl = null;
  let activeAiIsBackchannel = false;
  let pillTimers = {};

  // Dual-Track Waveform Buffers
  const WAVE_BARS = 140;
  const userWaveHist = new Float32Array(WAVE_BARS);
  const aiWaveHist = new Float32Array(WAVE_BARS);
  const aiWaveIsBc = new Uint8Array(WAVE_BARS);
  let waveAnimId = null;

  function logEvent(msg) {
    const ts = new Date().toLocaleTimeString("en-US", { hour12: false });
    eventLog.textContent += `[${ts}] ${msg}\n`;
    if (eventLog.textContent.length > 16000) {
      eventLog.textContent = eventLog.textContent.slice(-12000);
    }
    eventLog.scrollTop = eventLog.scrollHeight;
  }

  function flashPill(el, key, durationMs = 1100) {
    if (!el) return;
    el.classList.add("active");
    if (pillTimers[key]) clearTimeout(pillTimers[key]);
    pillTimers[key] = setTimeout(() => {
      el.classList.remove("active");
    }, durationMs);
  }

  function f32ToPcm16Base64(f32Arr) {
    const buf = new ArrayBuffer(f32Arr.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < f32Arr.length; i++) {
      const s = Math.max(-1, Math.min(1, f32Arr[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunk = 0x8000;
    for (let i = 0; i < bytes.length; i += chunk) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
    }
    return btoa(binary);
  }

  function pcm16Base64ToF32(b64) {
    const binary = atob(b64);
    const len = binary.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    const samples = len >> 1;
    const out = new Float32Array(samples);
    const view = new DataView(bytes.buffer);
    for (let i = 0; i < samples; i++) {
      out[i] = view.getInt16(i * 2, true) / 32768.0;
    }
    return out;
  }

  function getApiBaseUrl() {
    return (apiUrlInput.value || savedConfig.apiBaseUrl || "http://127.0.0.1:8000").trim().replace(/\/+$/, "");
  }

  function getRealtimeWsUrl() {
    const base = getApiBaseUrl();
    const wsBase = base.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
    return `${wsBase}/v1/realtime`;
  }

  function loadLocalStorage() {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        savedConfig = { ...savedConfig, ...parsed };
      }
    } catch (_) {}
  }

  function persistLocalStorage() {
    savedConfig.apiBaseUrl = getApiBaseUrl();
    savedConfig.speakerId = speakerSelect.value || savedConfig.speakerId;
    savedConfig.persona = personaInput.value;
    savedConfig.browserAec = chkBrowserAec.checked;
    savedConfig.serverAec = chkServerAec.checked;
    savedConfig.volume = Number(volumeSlider.value) || 100;
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(savedConfig));
    } catch (_) {}
    updateProfileSummary();
  }

  function updateProfileSummary() {
    const spk = presets.find((p) => p.id === savedConfig.speakerId);
    const label = spk ? spk.label : savedConfig.speakerId;
    const refTag = savedConfig.refWavLabel ? ` · Ref: ${savedConfig.refWavLabel}` : "";
    activeProfileSummary.textContent = `Voice: ${label}${refTag}`;
  }

  // ------------------------------------------------------------------
  // Runtime Config Editor (GET / POST /v1/duplex/config)
  // ------------------------------------------------------------------
  function renderConfigEditor(items) {
    configItems = items || [];
    if (!configItems.length) {
      configEditorContainer.innerHTML = `<div class="muted">No editable parameters returned by server.</div>`;
      return;
    }

    const groups = new Map();
    for (const item of configItems) {
      const sec = item.section || "General";
      if (!groups.has(sec)) groups.set(sec, []);
      groups.get(sec).push(item);
    }

    configEditorContainer.innerHTML = "";
    const table = document.createElement("table");
    table.className = "cfg-table";
    table.innerHTML = `
      <thead>
        <tr>
          <th class="cfg-col-name">Setting</th>
          <th class="cfg-col-desc">Description</th>
          <th class="cfg-col-val">Value</th>
        </tr>
      </thead>
    `;
    const tbody = document.createElement("tbody");

    for (const [secName, secItems] of groups.entries()) {
      const secTr = document.createElement("tr");
      secTr.className = "cfg-sec-row";
      const secTd = document.createElement("td");
      secTd.colSpan = 3;
      secTd.textContent = secName;
      secTr.appendChild(secTd);
      tbody.appendChild(secTr);

      for (const item of secItems) {
        const tr = document.createElement("tr");
        tr.className = "cfg-item-row";

        const tdName = document.createElement("td");
        tdName.className = "cfg-col-name";
        const lbl = document.createElement("div");
        lbl.className = "cfg-label";
        lbl.textContent = item.label || item.key;
        const keyBadge = document.createElement("code");
        keyBadge.className = "cfg-key";
        keyBadge.textContent = item.key;
        tdName.appendChild(lbl);
        tdName.appendChild(keyBadge);

        const tdDesc = document.createElement("td");
        tdDesc.className = "cfg-col-desc cfg-desc";
        tdDesc.textContent = item.description || "";

        const tdVal = document.createElement("td");
        tdVal.className = "cfg-col-val";
        if (item.type === "boolean") {
          const chk = document.createElement("input");
          chk.type = "checkbox";
          chk.className = "g-switch";
          chk.checked = Boolean(item.value);
          chk.dataset.cfgKey = item.key;
          chk.dataset.cfgType = "boolean";
          tdVal.appendChild(chk);
        } else if (item.type === "select" && Array.isArray(item.options)) {
          const sel = document.createElement("select");
          sel.className = "cfg-select";
          for (const optVal of item.options) {
            const opt = document.createElement("option");
            opt.value = String(optVal);
            opt.textContent = String(optVal);
            sel.appendChild(opt);
          }
          sel.value = String(item.value);
          sel.dataset.cfgKey = item.key;
          sel.dataset.cfgType = "select";
          tdVal.appendChild(sel);
        } else {
          const inp = document.createElement("input");
          inp.type = "number";
          inp.className = "cfg-num-input mono";
          inp.value = String(item.value);
          if (item.min != null) inp.min = String(item.min);
          if (item.max != null) inp.max = String(item.max);
          if (item.step != null) inp.step = String(item.step);
          inp.dataset.cfgKey = item.key;
          inp.dataset.cfgType = item.type || "number";
          tdVal.appendChild(inp);
        }

        tr.appendChild(tdName);
        tr.appendChild(tdDesc);
        tr.appendChild(tdVal);
        tbody.appendChild(tr);
      }
    }

    table.appendChild(tbody);
    configEditorContainer.appendChild(table);
  }

  function collectConfigValues() {
    const values = {};
    const inputs = configEditorContainer.querySelectorAll("[data-cfg-key]");
    for (const el of inputs) {
      const key = el.dataset.cfgKey;
      const typ = el.dataset.cfgType;
      if (typ === "boolean") {
        values[key] = Boolean(el.checked);
      } else if (typ === "select") {
        values[key] = String(el.value);
      } else if (typ === "integer") {
        values[key] = parseInt(el.value, 10);
      } else {
        values[key] = parseFloat(el.value);
      }
    }
    return values;
  }

  function updateModelPresetDetails() {
    if (!modelPresetSelect) return;
    const selId = modelPresetSelect.value;
    const found = modelPresets.find((p) => p.id === selId);
    if (!found) {
      modelPresetDesc.textContent = "Select a recommended LLM preset to apply its model and tuned parameters.";
      modelPresetPathHint.textContent = "";
      return;
    }
    const availTag = found.available ? "Available" : "Model/mmproj file not found";
    const audioMode = found.input_mode === "audio_stream" ? "Streaming Audio KV" : "TextKV (Streaming ASR)";
    const modeLabel = found.mmproj_filename ? `${audioMode} + Vision (${found.mmproj_filename})` : audioMode;
    modelPresetDesc.textContent = `${found.description} (${availTag})`;
    modelPresetPathHint.textContent = `Model: ${found.model_filename} | Mode: ${modeLabel} | Prompt: ${(found.values && found.values["prompts.foreground_system"]) || "prompts/foreground_system.txt"}`;
  }

  function renderModelPresets(list, activeId) {
    modelPresets = list || [];
    activeModelPreset = activeId || "";
    if (!modelPresetSelect) return;
    modelPresetSelect.innerHTML = "";
    if (!modelPresets.length) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No model presets available";
      modelPresetSelect.appendChild(opt);
      updateModelPresetDetails();
      return;
    }
    for (const p of modelPresets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      const suffix = p.available ? "" : " (Not Found)";
      const activeTag = p.id === activeModelPreset ? " [Active]" : "";
      opt.textContent = `${p.label}${activeTag}${suffix}`;
      modelPresetSelect.appendChild(opt);
    }
    if (modelPresets.some((p) => p.id === activeModelPreset)) {
      modelPresetSelect.value = activeModelPreset;
    }
    updateModelPresetDetails();
  }

  async function submitModelPreset(saveToFile) {
    if (!modelPresetSelect || !modelPresetSelect.value) return;
    const base = getApiBaseUrl();
    const presetId = modelPresetSelect.value;
    btnApplyModelPreset.disabled = true;
    btnSaveModelPreset.disabled = true;
    modelPresetHint.textContent = "Switching model & applying preset...";
    try {
      const resp = await fetch(`${base}/v1/duplex/model-preset`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ preset_id: presetId, save_to_file: Boolean(saveToFile) }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);

      renderModelPresets(data.model_presets || modelPresets, data.active_model_preset || presetId);
      renderConfigEditor(data.items || []);

      const thinkTag = serverInfo && serverInfo.thinker_enabled ? " + Thinker(seq2)" : "";
      const modeTag = data.input_mode === "audio_stream" ? " [AudioKV]" : "";
      if (data.active_model) {
        backendBadge.textContent = `${data.active_model}${modeTag}${thinkTag}`;
        if (tbModelName) tbModelName.textContent = data.active_model;
      }
      if (saveToFile && data.saved_path) {
        configSourceHint.textContent = `Source: ${data.saved_path}`;
        modelPresetHint.textContent = data.model_reloaded
          ? "Model reloaded & saved to config.toml"
          : "Preset applied & saved to config.toml";
      } else {
        modelPresetHint.textContent = data.model_reloaded
          ? "Model reloaded & preset applied"
          : "Preset applied";
      }
      setTimeout(() => { modelPresetHint.textContent = ""; }, 4000);
    } catch (err) {
      modelPresetHint.textContent = `Error: ${err.message}`;
    } finally {
      btnApplyModelPreset.disabled = false;
      btnSaveModelPreset.disabled = false;
    }
  }

  async function fetchRuntimeConfig() {
    const base = getApiBaseUrl();
    try {
      const resp = await fetch(`${base}/v1/duplex/config`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      configSourceHint.textContent = `Source: ${data.config_source || "defaults"}`;
      renderModelPresets(data.model_presets || [], data.active_model_preset || "");
      renderConfigEditor(data.items || []);
    } catch (err) {
      configSourceHint.textContent = `Failed to load config: ${err.message}`;
    }
  }

  async function submitRuntimeConfig(saveToFile) {
    const base = getApiBaseUrl();
    const values = collectConfigValues();
    configSavedHint.textContent = saveToFile ? "Saving..." : "Applying...";
    try {
      const resp = await fetch(`${base}/v1/duplex/config`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ values, save_to_file: Boolean(saveToFile) }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      renderConfigEditor(data.items || []);
      if (saveToFile && data.saved_path) {
        configSourceHint.textContent = `Source: ${data.saved_path}`;
        configSavedHint.textContent = "Applied & saved to config.toml";
      } else {
        configSavedHint.textContent = `Applied (${(data.applied || []).length} params)`;
      }
      setTimeout(() => { configSavedHint.textContent = ""; }, 3000);
    } catch (err) {
      configSavedHint.textContent = `Error: ${err.message}`;
    }
  }

  async function fetchApiInfo() {
    const base = getApiBaseUrl();
    apiStatusHint.textContent = `Connecting (${base})...`;
    try {
      const resp = await fetch(`${base}/v1/duplex/info`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      serverInfo = await resp.json();
      presets = serverInfo.presets || [];

      speakerSelect.innerHTML = "";
      for (const p of presets) {
        const opt = document.createElement("option");
        opt.value = p.id;
        opt.textContent = p.label;
        speakerSelect.appendChild(opt);
      }

      const desiredSpk = presets.some((p) => p.id === savedConfig.speakerId)
        ? savedConfig.speakerId
        : (serverInfo.default_speaker_id || (presets[0] && presets[0].id) || "");
      speakerSelect.value = desiredSpk;
      savedConfig.speakerId = desiredSpk;

      if (!savedConfig.persona) {
        const found = presets.find((p) => p.id === desiredSpk);
        savedConfig.persona = (found && found.persona) || serverInfo.default_persona || "";
      }
      personaInput.value = savedConfig.persona;

      if (!savedConfig.refWavPath && serverInfo.default_ref_wav_path) {
        savedConfig.refWavPath = serverInfo.default_ref_wav_path;
        savedConfig.refWavLabel = serverInfo.default_ref_wav_path.split(/[\\/]/).pop();
      }
      refWavStatus.textContent = savedConfig.refWavLabel
        ? `Active: ${savedConfig.refWavLabel}`
        : "None (using preset voice)";

      const thinkTag = serverInfo.thinker_enabled ? " + Thinker(seq2)" : "";
      const modeTag = serverInfo.input_mode === "audio_stream" ? " [AudioKV]" : "";
      backendBadge.textContent = `${serverInfo.model || "TextKV"}${modeTag}${thinkTag}`;
      apiStatusHint.textContent = `Connected (${serverInfo.mode} · ${serverInfo.sample_rate}Hz)`;

      if (serverInfo.thinker_enabled) {
        thoughtBoardCard.classList.remove("hidden");
        tbModelName.textContent = serverInfo.thinker_model || serverInfo.model || "-";
      } else {
        thoughtBoardCard.classList.add("hidden");
      }
      updateProfileSummary();
      await fetchRuntimeConfig();
    } catch (err) {
      apiStatusHint.textContent = `Connection failed: ${err.message}`;
      backendBadge.textContent = "API Offline";
      logEvent(`API info error: ${err.message}`);
    }
  }

  function showView(viewName) {
    if (viewName === "demo") {
      setupView.classList.add("hidden");
      demoView.classList.remove("hidden");
      stepChipSetup.classList.remove("active");
      stepChipDemo.classList.add("active");
      startWaveLoop();
    } else {
      demoView.classList.add("hidden");
      setupView.classList.remove("hidden");
      stepChipDemo.classList.remove("active");
      stepChipSetup.classList.add("active");
      stopWaveLoop();
    }
  }

  // ------------------------------------------------------------------
  // Text Track Rendering
  // ------------------------------------------------------------------
  function appendUserPartial(text) {
    if (!text) return;
    if (userPlaceholder) userPlaceholder.classList.add("hidden");
    if (!currentUserPartialEl) {
      currentUserPartialEl = document.createElement("div");
      currentUserPartialEl.className = "utterance-line utterance-partial";
      userTextArea.appendChild(currentUserPartialEl);
    }
    currentUserPartialEl.textContent = text;
    userTextArea.scrollTop = userTextArea.scrollHeight;
  }

  function commitUserFinal(text) {
    if (!text) return;
    if (userPlaceholder) userPlaceholder.classList.add("hidden");
    if (currentUserPartialEl) {
      currentUserPartialEl.classList.remove("utterance-partial");
      currentUserPartialEl.textContent = text;
      currentUserPartialEl = null;
    } else {
      const el = document.createElement("div");
      el.className = "utterance-line";
      el.textContent = text;
      userTextArea.appendChild(el);
    }
    userTextArea.scrollTop = userTextArea.scrollHeight;
  }

  function appendAiDelta(text) {
    if (!text) return;
    if (aiPlaceholder) aiPlaceholder.classList.add("hidden");
    if (!currentAiSpan) {
      currentAiSpan = document.createElement("div");
      currentAiSpan.className = "utterance-line";
      aiTextArea.appendChild(currentAiSpan);
    }
    currentAiSpan.textContent += text;
    aiTextArea.scrollTop = aiTextArea.scrollHeight;
  }

  function appendAiBackchannel(text) {
    if (!text) return;
    if (aiPlaceholder) aiPlaceholder.classList.add("hidden");
    const chip = document.createElement("span");
    chip.className = "bc-chip";
    chip.textContent = `BC: ${text}`;
    aiTextArea.appendChild(chip);
    aiTextArea.scrollTop = aiTextArea.scrollHeight;
  }

  function renderThoughtBoard(board) {
    if (!board) return;
    thoughtBoardCard.classList.remove("hidden");
    const mode = String(board.board_mode || (board.is_provisional ? "provisional" : "committed")).toUpperCase();
    tbModeBadge.textContent = `MULTI-SEQ PLANNER · ${mode}`;
    tbModeBadge.classList.toggle("replan", mode === "REPLAN");
    tbEpochTag.textContent = `epoch ${board.epoch ?? 0} · rev ${board.revision ?? 0}`;
    tbModelName.textContent = board.model_name || "-";
    tbGenMs.textContent = board.gen_ms != null ? String(board.gen_ms) : "-";
    tbIntent.textContent = board.intent || "Waiting...";
    if (tbPlan) {
      tbPlan.textContent = board.plan && board.plan !== "NONE" ? board.plan : "NONE";
    }
    const steerParts = [];
    if (board.facts && board.facts !== "NONE") steerParts.push(`facts: ${board.facts}`);
    if (board.steer && board.steer !== "NONE") steerParts.push(`steer: ${board.steer}`);
    tbSteer.textContent = steerParts.length > 0 ? steerParts.join(" / ") : "NONE";
    tbSummary.textContent = board.summary || "-";
  }

  // ------------------------------------------------------------------
  // Dual-Track Waveform Rendering
  // ------------------------------------------------------------------
  function pushWaveSample(hist, val) {
    hist.copyWithin(0, 1);
    hist[hist.length - 1] = val;
  }

  function pushAiWaveSample(val, isBc) {
    aiWaveHist.copyWithin(0, 1);
    aiWaveHist[aiWaveHist.length - 1] = val;
    aiWaveIsBc.copyWithin(0, 1);
    aiWaveIsBc[aiWaveIsBc.length - 1] = isBc ? 1 : 0;
  }

  function drawWave(canvas, hist, colorMain, colorAlt = null, altMask = null) {
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const w = Math.floor(rect.width * dpr);
    const h = Math.floor(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const mid = h / 2;
    ctx.strokeStyle = "#dadce0";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, mid);
    ctx.lineTo(w, mid);
    ctx.stroke();

    const barW = w / hist.length;
    for (let i = 0; i < hist.length; i++) {
      const amp = Math.min(1.0, hist[i] * 5.2);
      const barH = Math.max(2.5 * dpr, amp * (h * 0.82));
      ctx.fillStyle = altMask && altMask[i] && colorAlt ? colorAlt : colorMain;
      const bw = Math.max(2 * dpr, barW * 0.68);
      const bx = i * barW + (barW - bw) * 0.5;
      if (ctx.roundRect) {
        ctx.beginPath();
        ctx.roundRect(bx, mid - barH / 2, bw, barH, 2 * dpr);
        ctx.fill();
      } else {
        ctx.fillRect(bx, mid - barH / 2, bw, barH);
      }
    }
  }

  function startWaveLoop() {
    if (waveAnimId) return;
    const userCanvas = $("userWaveCanvas");
    const aiCanvas = $("aiWaveCanvas");
    const tick = () => {
      drawWave(userCanvas, userWaveHist, "#1a73e8");
      drawWave(aiCanvas, aiWaveHist, "#1e8e3e", "#f9ab00", aiWaveIsBc);
      waveAnimId = requestAnimationFrame(tick);
    };
    waveAnimId = requestAnimationFrame(tick);
  }

  function stopWaveLoop() {
    if (waveAnimId) {
      cancelAnimationFrame(waveAnimId);
      waveAnimId = null;
    }
  }

  // ------------------------------------------------------------------
  // OpenAI Realtime API (/v1/realtime) Connection
  // ------------------------------------------------------------------
  function sendRealtimeEvent(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(obj));
    }
  }

  function sendSessionUpdate() {
    sendRealtimeEvent({
      type: "session.update",
      session: {
        instructions: savedConfig.persona,
        voice: savedConfig.speakerId,
        duplex: {
          ref_wav_path: savedConfig.refWavPath || "",
          server_aec: Boolean(savedConfig.serverAec),
        },
      },
    });
  }

  const studio = createStudio(sendRealtimeEvent);

  function handleRealtimeEvent(evt) {
    studio.receive(evt);
    const type = evt.type || "";
    switch (type) {
      case "agent.playback.stop":
        workletNode?.port.postMessage({ type: "clear_playback" });
        currentAiSpan = null;
        break;
      case "session.created":
        logEvent(`session.created (${evt.session && evt.session.model})`);
        sendSessionUpdate();
        break;

      case "session.updated":
        logEvent("session.updated");
        break;

      case "input_audio_buffer.speech_started":
        if (evt.barge_in) {
          if (workletNode) {
            workletNode.port.postMessage({ type: "clear_playback" });
          }
          currentAiSpan = null;
          flashPill(pillBargeIn, "barge", 1400);
          logEvent("barge-in (speech_started)");
        }
        break;

      case "conversation.item.input_audio_transcription.delta":
        appendUserPartial(evt.delta);
        break;

      case "conversation.item.input_audio_transcription.completed":
        commitUserFinal(evt.transcript);
        break;

      case "response.created":
        currentAiSpan = null;
        break;

      case "response.audio.delta":
        if (evt.delta && workletNode) {
          const f32 = pcm16Base64ToF32(evt.delta);
          activeAiIsBackchannel = Boolean(evt.is_backchannel);
          workletNode.port.postMessage({ type: "pcm_out", samples: f32 }, [f32.buffer]);
        }
        break;

      case "response.audio_transcript.delta":
        appendAiDelta(evt.delta);
        break;

      case "response.done":
        currentAiSpan = null;
        break;

      case "duplex.backchannel":
        if (evt.role === "assistant") {
          flashPill(pillBackchannel, "bc", 1300);
          appendAiBackchannel(evt.text);
        } else if (evt.text) {
          logEvent(`user_bc: ${evt.text}`);
        }
        break;

      case "duplex.thought_board":
        renderThoughtBoard(evt.board);
        break;

      case "duplex.telemetry":
        statFrame.textContent = String(evt.frame_index ?? 0);
        if (evt.server_step_ms != null) statStepMs.textContent = String(evt.server_step_ms);
        if (evt.double_talk) flashPill(pillDoubleTalk, "dt", 900);
        if (evt.is_muted) {
          pillAiSpeaking.classList.remove("active");
          aiStateTag.textContent = "Idle";
          aiActiveDot.classList.remove("active");
        } else {
          pillAiSpeaking.classList.add("active");
          aiStateTag.textContent = evt.is_backchannel_frame ? "Backchannel" : "Speaking";
          aiActiveDot.classList.add("active");
        }
        if (evt.turn_latency && evt.turn_latency.total_ttfa_ms != null) {
          statTtfa.textContent = `${Math.round(evt.turn_latency.total_ttfa_ms)}ms`;
        }
        break;

      case "error":
        logEvent(`ERROR: ${(evt.error && evt.error.message) || JSON.stringify(evt)}`);
        break;

      default:
        break;
    }
  }

  async function startCall() {
    if (isRunning) return;
    persistLocalStorage();
    const wsUrl = getRealtimeWsUrl();
    connStatus.textContent = "Connecting...";
    logEvent(`Connecting to ${wsUrl}`);

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: Boolean(savedConfig.browserAec),
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      const spf = (serverInfo && serverInfo.samples_per_frame) || 1920;
      const sr = (serverInfo && serverInfo.sample_rate) || 24000;
      try {
        audioCtx = new AudioContext({ sampleRate: sr });
      } catch (_) {
        audioCtx = new AudioContext();
      }
      await audioCtx.audioWorklet.addModule(`./audio-processor.js?v=${Date.now()}`);
      logEvent(`AudioContext sr=${audioCtx.sampleRate}Hz (target=${sr}Hz)`);

      workletNode = new AudioWorkletNode(audioCtx, "full-duplex-processor", {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [1],
        processorOptions: { targetSampleRate: sr, frameSamples: spf },
      });
      workletNode.port.postMessage({ type: "set_gain", gain: (savedConfig.volume || 100) / 100.0 });
      workletNode.port.postMessage({ type: "set_mute", muted: isMuted });

      const src = audioCtx.createMediaStreamSource(mediaStream);
      src.connect(workletNode);
      workletNode.connect(audioCtx.destination);

      ws = new WebSocket(wsUrl);
      ws.onopen = () => {
        isRunning = true;
        connStatus.textContent = "Connected (Realtime)";
        if (connStatusWrap) connStatusWrap.classList.add("connected");
        brandDot.classList.add("live");
        btnToggle.textContent = "End Call";
        btnToggle.classList.remove("btn-primary");
        btnToggle.classList.add("btn-danger");
        btnMute.disabled = false;
        btnReset.disabled = false;
        logEvent("WebSocket opened");
      };

      ws.onmessage = (ev) => {
        if (typeof ev.data === "string") {
          try {
            handleRealtimeEvent(JSON.parse(ev.data));
          } catch (_) {}
        }
      };

      ws.onclose = () => {
        logEvent("WebSocket closed");
        stopCall();
      };

      ws.onerror = () => {
        logEvent("WebSocket error");
      };

      workletNode.port.onmessage = (ev) => {
        const d = ev.data;
        if (!d) return;
        if (d.type === "underrun") {
          logEvent(`Audio underrun #${d.count} (sr=${audioCtx ? audioCtx.sampleRate : 0}Hz)`);
          return;
        }
        if (d.type !== "pcm_in") return;
        const micRms = d.micRms || 0;
        const outRms = d.outRms || 0;
        studio.volume(outRms);
        micRmsText.textContent = micRms.toFixed(3);
        aiRmsText.textContent = outRms.toFixed(3);
        statBufMs.textContent = String(d.bufferedMs || 0);

        pushWaveSample(userWaveHist, micRms);
        pushAiWaveSample(outRms, activeAiIsBackchannel);

        const speakingNow = micRms > 0.012 && !isMuted;
        userStateTag.textContent = isMuted ? "Muted" : (speakingNow ? "Speaking" : "Idle");
        userActiveDot.classList.toggle("active", speakingNow);

        if (ws && ws.readyState === WebSocket.OPEN && d.samples) {
          sendRealtimeEvent({
            type: "input_audio_buffer.append",
            audio: f32ToPcm16Base64(d.samples),
          });
        }
      };
    } catch (err) {
      logEvent(`Start failed: ${err.message}`);
      stopCall();
    }
  }

  function stopCall() {
    studio.disconnect();
    isRunning = false;
    if (ws) {
      try { ws.close(); } catch (_) {}
      ws = null;
    }
    if (workletNode) {
      try { workletNode.disconnect(); } catch (_) {}
      workletNode = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch (_) {}
      audioCtx = null;
    }
    connStatus.textContent = "Disconnected";
    if (connStatusWrap) connStatusWrap.classList.remove("connected");
    brandDot.classList.remove("live");
    btnToggle.textContent = "Start Call (Mic)";
    btnToggle.classList.remove("btn-danger");
    btnToggle.classList.add("btn-primary");
    btnMute.disabled = true;
    btnReset.disabled = true;
    pillAiSpeaking.classList.remove("active");
  }

  // ------------------------------------------------------------------
  // Event Bindings
  // ------------------------------------------------------------------
  btnReloadApi.addEventListener("click", () => {
    persistLocalStorage();
    fetchApiInfo();
  });

  btnApplyConfig.addEventListener("click", () => submitRuntimeConfig(false));
  btnSaveConfigFile.addEventListener("click", () => submitRuntimeConfig(true));
  if (modelPresetSelect) {
    modelPresetSelect.addEventListener("change", () => updateModelPresetDetails());
  }
  if (btnApplyModelPreset) {
    btnApplyModelPreset.addEventListener("click", () => submitModelPreset(false));
  }
  if (btnSaveModelPreset) {
    btnSaveModelPreset.addEventListener("click", () => submitModelPreset(true));
  }

  speakerSelect.addEventListener("change", () => {
    const found = presets.find((p) => p.id === speakerSelect.value);
    if (found) {
      personaInput.value = found.persona;
    }
  });

  $("btnChooseRef").addEventListener("click", () => refWavInput.click());
  refWavInput.addEventListener("change", async () => {
    const file = refWavInput.files && refWavInput.files[0];
    if (!file) return;
    refWavStatus.textContent = `Uploading: ${file.name}...`;
    const form = new FormData();
    form.append("file", file);
    try {
      const resp = await fetch(`${getApiBaseUrl()}/v1/duplex/voices`, { method: "POST", body: form });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      savedConfig.refWavPath = data.path;
      savedConfig.refWavLabel = data.filename || file.name;
      refWavStatus.textContent = `Active: ${savedConfig.refWavLabel}`;
      persistLocalStorage();
    } catch (err) {
      refWavStatus.textContent = `Upload failed: ${err.message}`;
    }
  });

  btnClearRef.addEventListener("click", () => {
    savedConfig.refWavPath = "";
    savedConfig.refWavLabel = "";
    refWavInput.value = "";
    refWavStatus.textContent = "None (using preset voice)";
    persistLocalStorage();
  });

  volumeSlider.addEventListener("input", () => {
    volValue.textContent = `${volumeSlider.value}%`;
    if (workletNode) {
      workletNode.port.postMessage({ type: "set_gain", gain: Number(volumeSlider.value) / 100.0 });
    }
  });

  btnSaveOnly.addEventListener("click", () => {
    persistLocalStorage();
    savedHint.textContent = "Saved";
    setTimeout(() => { savedHint.textContent = ""; }, 2000);
  });

  btnEnterDemo.addEventListener("click", () => {
    persistLocalStorage();
    showView("demo");
  });

  btnBackSetup.addEventListener("click", () => {
    stopCall();
    showView("setup");
  });

  stepChipSetup.addEventListener("click", () => {
    stopCall();
    showView("setup");
  });

  stepChipDemo.addEventListener("click", () => {
    persistLocalStorage();
    showView("demo");
  });

  btnToggle.addEventListener("click", () => {
    if (isRunning) stopCall();
    else startCall();
  });

  btnMute.addEventListener("click", () => {
    isMuted = !isMuted;
    btnMute.textContent = `Mic Mute: ${isMuted ? "ON" : "OFF"}`;
    if (workletNode) {
      workletNode.port.postMessage({ type: "set_mute", muted: isMuted });
    }
  });

  btnReset.addEventListener("click", () => {
    currentAiSpan = null;
    currentUserPartialEl = null;
    sendSessionUpdate();
    logEvent("Session reset requested (session.update)");
  });

  btnClearStage.addEventListener("click", () => {
    userTextArea.innerHTML = "";
    aiTextArea.innerHTML = "";
    currentAiSpan = null;
    currentUserPartialEl = null;
  });

  // Boot
  (async function init() {
    loadLocalStorage();
    try {
      const r = await fetch("./ui-config.json");
      if (r.ok) {
        const uiCfg = await r.json();
        if (uiCfg.api_base_url && !localStorage.getItem(STORAGE_KEY)) {
          savedConfig.apiBaseUrl = uiCfg.api_base_url;
        }
      }
    } catch (_) {}

    apiUrlInput.value = savedConfig.apiBaseUrl;
    chkBrowserAec.checked = Boolean(savedConfig.browserAec);
    chkServerAec.checked = Boolean(savedConfig.serverAec);
    volumeSlider.value = String(savedConfig.volume || 100);
    volValue.textContent = `${volumeSlider.value}%`;

    await fetchApiInfo();
  })();
})();
