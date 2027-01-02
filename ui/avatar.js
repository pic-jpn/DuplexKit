function studioAvatar(frame, label) {
  let current, vowel, timer;
  const post = (action, payload) => frame.contentWindow.postMessage(
    { type: "live2d:command", action, payload }, location.origin);
  function motion(name) {
    if (current === name) return;
    current = name;
    label.textContent = {idle:"Idle", listen:"Listening", think:"Thinking", talk_sway:"Speaking"}[name];
    post("playMotion", name);
  }
  function mouth(value) {
    if (value !== vowel) post("setVowel", value);
    vowel = value;
  }
  function interrupt(name = "listen") {
    clearTimeout(timer);
    mouth("closed");
    motion(name);
    post("setExpression", "normal");
  }
  function volume(rms) {
    mouth(rms > .075 ? "a" : rms > .02 ? "o" : rms > .005 ? "i" : "closed");
    if (rms > .005) {
      motion("talk_sway");
      clearTimeout(timer);
      timer = setTimeout(() => interrupt("idle"), 650);
    }
  }
  return { volume, interrupt, motion, emotion: value => post("setExpression", value) };
}
