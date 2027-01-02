function createStudio(send) {
  const el = name => document.getElementById("agent" + name);
  const avatar = studioAvatar(el("Stage").querySelector("iframe"), el("State"));
  const dialog = el("Dialog"), zoom = el("Zoom"), panel = el("Panel"), content = el("Content");
  let connected = false, consent, activeCall, currentTurn, dismissedTurn;
  const options = ["Enabled", "VoiceScreen", "Web", "Images", "OpenAI", "Policy", "Size"];
  for (const name of options) {
    const control = el(name);
    const key = "duplex.agent." + name;
    const saved = localStorage.getItem(key);
    if (saved !== null) {
      if (control.tagName === "SELECT") control.value = saved;
      else control.checked = saved === "true";
    }
    control.onchange = () => localStorage.setItem(key, control.tagName === "SELECT" ? control.value : control.checked);
  }

  function configure() {
    send({type:"agent.configure", voice_screen:el("VoiceScreen").checked, size:Number(el("Size").value),
      web:el("Web").checked, images:el("Images").checked,
      openai:el("OpenAI").checked, policy:el("Policy").value});
  }
  el("VoiceScreen").addEventListener("change", () => {
    if (connected) configure();
  });

  function node(tag, text, parent = content) {
    const item = document.createElement(tag);
    item.textContent = text;
    parent.append(item);
    return item;
  }

  function clearPanel() {
    zoom.close();
    zoom.querySelector("img").removeAttribute("src");
    content.replaceChildren();
    panel.hidden = true;
    activeCall = null;
  }

  function show(e, title) {
    if (dismissedTurn === e.turn_id) return false;
    clearPanel();
    currentTurn = e.turn_id;
    el("Title").textContent = title;
    panel.hidden = false;
    content.scrollTop = 0;
    return true;
  }
  el("Close").onclick = () => {
    dismissedTurn = currentTurn;
    send({type:"agent.panel.dismiss", turn_id:currentTurn});
    clearPanel();
  };
  zoom.querySelector("button").onclick = () => zoom.close();
  zoom.onclose = () => zoom.querySelector("img").removeAttribute("src");

  function screenshot(e) {
    if (!show(e, "Screenshot")) return;
    const button = node("button", "");
    button.className = "preview";
    button.title = "Enlarge screenshot";
    const image = node("img", "", button);
    image.alt = "Primary display";
    image.src = e.image;
    button.onclick = () => {
      zoom.querySelector("img").src = image.src;
      zoom.showModal();
    };
    node("small", "Analyzing locally…");
  }

  function dismiss() {
    consent = null;
    dialog.close();
    dialog.querySelector("img").removeAttribute("src");
  }
  dialog.onclose = () => {
    if (consent) send({type:"agent.consent.resolve", ...consent, allow:dialog.returnValue === "yes"});
    consent = null;
    dialog.querySelector("img").removeAttribute("src");
  };

  function tool(e) {
    if (e.state === "running") {
      avatar.motion("think");
      if (!show(e, {web:"Web results", images:"Image sources", analyze:"Screen analysis", ask:"Report"}[e.name])) return;
      activeCall = e.call_id;
      node("h4", e.query);
      node("small", "Working…");
      return;
    }
    avatar.motion("idle");
    if (activeCall !== e.call_id) return;
    activeCall = null;
    content.lastChild.remove();
    if (e.parts) {
      const answer = node("p", "");
      for (const part of e.parts) {
        if (part.text !== undefined) answer.append(part.text);
        else {
          const source = e.rows[part.source];
          const link = node("a", "[" + (part.source + 1) + "]", answer);
          link.title = source.title;
          link.href = source.url;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
        }
      }
    } else if (e.answer) node("p", e.answer);
    if (e.rows?.length === 0) node("p", "No results found.");
    const results = node("div", "");
    for (const [index, item] of (e.rows || []).entries()) {
      const link = node("a", "[" + (index + 1) + "] ", results);
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.append(item.title + " ↗");
      if (item.summary) node("small", item.summary, link);
    }
  }

  function receive(e) {
    switch (e.type) {
      case "session.updated":
        disconnect();
        if (el("Enabled").checked) configure();
        else el("Info").textContent = "Agent off";
        break;
      case "agent.ready":
        connected = true;
        el("ScreenStatus").textContent = e.voice_screen ? "Screen on request · Primary display" : "Screen capture off";
        el("Info").textContent = (!e.thinker ? "Thinker required" : e.vision ? "Local vision" : "No vision model") +
          (e.openai ? " · OpenAI configured" : " · No OpenAI key");
        break;
      case "agent.panel.dismissed":
        dismissedTurn = currentTurn;
        clearPanel();
        dismiss();
        avatar.motion("idle");
        break;
      case "agent.capturing": avatar.motion("think"); break;
      case "agent.screenshot": screenshot(e); break;
      case "agent.report.pending":
        if (currentTurn !== e.turn_id && !show(e, "Report")) break;
        if (panel.hidden) break;
        el("Title").textContent = "Report";
        node("small", "Preparing report…").id = "agentProgress";
        break;
      case "agent.report":
        if (currentTurn !== e.turn_id && !show(e, "Report")) break;
        if (panel.hidden) break;
        el("Progress")?.remove();
        el("Title").textContent = "Report";
        const report = document.createElement("article");
        node("h4", e.title, report);
        node("p", e.text, report);
        content.prepend(report);
        content.scrollTop = 0;
        break;
      case "agent.consent.request":
        consent = {request_id:e.request_id};
        dialog.returnValue = "no";
        dialog.querySelector("img").src = e.image;
        dialog.showModal();
        break;
      case "agent.consent.end":
        if (consent?.request_id === e.request_id) dismiss();
        break;
      case "agent.tool": tool(e); break;
      case "agent.cancelled":
        if (activeCall === e.call_id || currentTurn === e.turn_id) clearPanel();
        break;
      case "agent.emotion": avatar.emotion(e.value); break;
      case "agent.observation":
        if (!panel.hidden && currentTurn === e.turn_id) {
          content.querySelector("small")?.remove();
          node("p", e.text);
        }
        break;
      case "agent.error":
        avatar.motion("idle");
        if (show(e, "Unable to complete request")) node("p", e.message);
        break;
      case "input_audio_buffer.speech_started": avatar.interrupt(); break;
      case "agent.playback.stop": avatar.interrupt("idle"); break;
      case "conversation.item.input_audio_transcription.delta": avatar.motion("listen"); break;
      case "conversation.item.input_audio_transcription.completed": avatar.motion("think"); break;
      case "response.done": avatar.motion("idle"); break;
    }
  }
  function disconnect() {
    connected = false;
    dismissedTurn = currentTurn = null;
    clearPanel();
    el("ScreenStatus").textContent = "";
    dismiss();
    avatar.interrupt("idle");
    el("Info").textContent = "Ready to connect";
  }
  return {receive, disconnect, volume:avatar.volume};
}
