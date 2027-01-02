// WebGL 24x24 Mesh Live2D-style Rig (Premultiplied Alpha, Hand-Anchored Body,
// Organic Cat-Ear Mesh Deformer, Clipped Eye Gaze Tracking, 3-Step Exclusive Blink,
// Spring Hair Physics, Head-Pat Reaction, and 8 Subtle Motions)

import { evaluateMotion } from "./motions.js";
import { textToVowelTimeline, sampleSpeechTimeline, AudioFileLipSync } from "./lipSync.js";

const VERT_SHADER = `
attribute vec2 a_uv;
varying vec2 v_uv;

uniform vec2 u_canvasSize;
uniform vec2 u_pivot;
uniform vec2 u_translate;
uniform float u_rotate;
uniform vec2 u_scale;
uniform vec2 u_perspective;   // (headX, headY) pseudo-3D tilt
uniform float u_breath;
uniform float u_layerType;    // 0:back_hair, 1:body, 2:face, 3:iris, 4:front_hair, 5:mouth
uniform float u_hairSway;
uniform float u_bodyLean;
uniform float u_earL;
uniform float u_earR;
uniform vec2 u_eyeShift;
uniform float u_mouthScaleY;

void main() {
  v_uv = a_uv;
  vec2 pos = a_uv * u_canvasSize;

  if (u_layerType == 1.0) {
    // BODY: Hands along bottom edge (y >= 1000) stay firmly anchored on the desk!
    float anchor = smoothstep(1055.0, 470.0, pos.y);
    float chestZone = smoothstep(820.0, 560.0, pos.y) * smoothstep(390.0, 520.0, pos.y);

    // Subtle breathing expansion at chest + shoulders
    pos.y -= u_breath * 4.5 * anchor;
    pos.x += (pos.x - 432.0) * u_breath * 0.010 * chestZone;

    // Gentle upper-body sway & lean pivoted above the anchored hands
    float leanRad = u_bodyLean * 0.0174533 * anchor;
    vec2 p = pos - vec2(432.0, 1020.0);
    float c = cos(leanRad), s = sin(leanRad);
    pos = vec2(p.x * c - p.y * s, p.x * s + p.y * c) + vec2(432.0, 1020.0);

    // Parallax & motion translation weighted by anchor
    pos += u_translate * anchor;
  } else {
    // HEAD / HAIR / FACE / IRIS layers
    // 1. Apply eye iris shift in local space before head rotation
    if (u_layerType == 3.0) {
      pos += u_eyeShift;
    }

    // 2. Organic cat-ear mesh deformer inside back_hair (strictly isolated to ear triangles so crown NEVER lifts!)
    if (u_layerType == 0.0) {
      // Left cat ear: strictly x < 334, above diagonal root from (265,218) to (334,152)
      float rootYL = 218.0 - (pos.x - 265.0) * 0.95;
      float wL = smoothstep(334.0, 296.0, pos.x) * smoothstep(rootYL, rootYL - 48.0, pos.y);
      float angL = -u_earL * 0.16 * wL;
      vec2 rL = pos - vec2(305.0, 185.0);
      pos = vec2(rL.x * cos(angL) - rL.y * sin(angL), rL.x * sin(angL) + rL.y * cos(angL)) + vec2(305.0, 185.0);
      pos.y -= u_earL * 4.5 * wL;

      // Right cat ear: strictly x > 444, above diagonal root from (444,140) to (535,205)
      float rootYR = 140.0 + (pos.x - 444.0) * 0.72;
      float wR = smoothstep(444.0, 482.0, pos.x) * smoothstep(rootYR, rootYR - 48.0, pos.y);
      float angR = u_earR * 0.16 * wR;
      vec2 rR = pos - vec2(480.0, 168.0);
      pos = vec2(rR.x * cos(angR) - rR.y * sin(angR), rR.x * sin(angR) + rR.y * cos(angR)) + vec2(480.0, 168.0);
      pos.y -= u_earR * 4.5 * wR;

      // Subtle lower back-hair / side-bun spring sway
      float lowerHair = smoothstep(240.0, 440.0, pos.y);
      pos.x += u_hairSway * 5.5 * lowerHair;
    }

    // 3. Front-hair spring sway (rooted at crown y=165, tips at y=460 sway gently)
    if (u_layerType == 4.0) {
      float tipWeight = smoothstep(170.0, 450.0, pos.y);
      pos.x += u_hairSway * 9.0 * tipWeight;
      pos.y += abs(u_hairSway) * 1.4 * tipWeight;
    }

    // 4. Pivot-centered pseudo-3D foreshortening + scale + rotation
    vec2 rel = pos - u_pivot;
    rel *= u_scale;

    // Subtle 3D yaw/pitch shear & squash
    float yaw = u_perspective.x;
    float pitch = u_perspective.y;
    rel.x *= (1.0 - abs(yaw) * 0.035);
    rel.y *= (1.0 - abs(pitch) * 0.030);
    rel.y += rel.x * yaw * 0.015;
    rel.x -= rel.y * yaw * 0.025;

    float c = cos(u_rotate), s = sin(u_rotate);
    vec2 rot = vec2(rel.x * c - rel.y * s, rel.x * s + rel.y * c);
    pos = u_pivot + rot + u_translate;

    // Subtle breath lift coupled identically with neck top on body
    pos.y -= u_breath * 4.5;
  }

  vec2 clip = (pos / u_canvasSize) * 2.0 - 1.0;
  clip.y = -clip.y;
  gl_Position = vec4(clip, 0.0, 1.0);
}
`;

const FRAG_SHADER = `
precision mediump float;
varying vec2 v_uv;

uniform sampler2D u_tex;
uniform sampler2D u_mask;
uniform float u_useMask;
uniform float u_opacity;
uniform vec2 u_maskOffset;
uniform float u_mouthScaleX;
uniform float u_mouthScaleY;
uniform float u_isMouth;

void main() {
  vec2 uv = v_uv;
  if (u_isMouth > 0.5) {
    // Anchor at the exact UPPER LIP of the closed mouth (428.5, 417.5) along the -10.2 deg face axis!
    // Upper lip (local.y <= 0) stays completely fixed; mouth opens strictly DOWNWARD (local.y > 0).
    vec2 size = vec2(864.0, 1152.0);
    vec2 anchorPx = vec2(428.5, 417.5);
    vec2 px = uv * size - anchorPx;

    float ca = 0.984196;  // cos(-10.2 deg)
    float sa = -0.177085; // sin(-10.2 deg)
    vec2 local = vec2(px.x * ca + px.y * sa, -px.x * sa + px.y * ca);

    float sx = max(0.45, u_mouthScaleX);
    float sy = max(0.14, u_mouthScaleY);
    float scaledY = local.y > 0.0 ? (local.y / sy) : local.y;
    vec2 scaledLocal = vec2(local.x / sx, scaledY);

    if (abs(scaledLocal.x) > 38.0 || scaledLocal.y < -14.0 || scaledLocal.y > 34.0) {
      gl_FragColor = vec4(0.0);
      return;
    }

    vec2 backPx = vec2(scaledLocal.x * ca - scaledLocal.y * sa, scaledLocal.x * sa + scaledLocal.y * ca);
    uv = (anchorPx + backPx) / size;
  }
  vec4 color = texture2D(u_tex, uv);
  if (u_useMask > 0.5) {
    vec4 m = texture2D(u_mask, v_uv + u_maskOffset);
    color *= m.a;
  }
  gl_FragColor = color * u_opacity;
}
`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    throw new Error("Shader error: " + gl.getShaderInfoLog(sh));
  }
  return sh;
}

function createMesh(gl, cols = 24, rows = 24) {
  const verts = [];
  const indices = [];
  for (let r = 0; r <= rows; r++) {
    for (let c = 0; c <= cols; c++) {
      verts.push(c / cols, r / rows);
    }
  }
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const i = r * (cols + 1) + c;
      indices.push(i, i + 1, i + cols + 1);
      indices.push(i + 1, i + cols + 2, i + cols + 1);
    }
  }
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);

  const ibo = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(indices), gl.STATIC_DRAW);

  return { vbo, ibo, count: indices.length };
}

export class Live2DRig {
  constructor(canvas, options = {}) {
    this.canvas = canvas;
    this.baseUrl = (options.baseUrl || ".").replace(/\/$/, "");
    this.manifest = null;
    this.textures = {};
    this.hitCanvas = null;
    this.hitCtx = null;

    // Interactive state
    this.mouseTrack = true;
    this.autoBlink = true;
    this.breathScale = 1.0;
    this.motionScale = 1.0;

    // Target & smoothed parameters
    this.pointer = { x: 0, y: 0 };
    this.smooth = {
      headX: 0, headY: 0, headZ: 0,
      eyeX: 0, eyeY: 0,
      bodyX: 0, bodyY: 0, bodyLean: 0,
      earL: 0, earR: 0,
    };

    // Spring physics for hair
    this.hairPos = 0;
    this.hairVel = 0;
    this.prevHeadX = 0;

    // Expressions & motions
    this.expression = "normal";
    this.activeMotion = "idle";
    this.motionTime = 0;
    this.onMotionChange = options.onMotionChange || null;

    // Blink state (0=open, 0.5=half, 1=closed)
    this.blinkPhase = 0;
    this.blinkTimer = 2.8;
    this.blinkProgress = -1;

    // Irregular cat-ear twitch state (for idle & sleep)
    this.earTwitchTimer = 2.2 + Math.random() * 3.5;
    this.earTwitch = null; // { side: 'L'|'R'|'both', double: bool, t: 0, dur: number, amp: number }

    // Lip-sync state (continuous 60fps mouthOpen 0..1 + WAV audio file lip-sync!)
    this.manualVowel = "closed";
    this.autoTalk = false;
    this.speechTimeline = null;
    this.speechTime = 0;
    this.audioLip = new AudioFileLipSync();
    this.mouthOpen = 0;
    this.lastOpenVowel = "a";

    // Head-patting reaction
    this.patEnergy = 0;
    this.patActive = false;
    this.particles = [];
    this.overlayCanvas = options.overlayCanvas || null;
    this.overlayCtx = this.overlayCanvas ? this.overlayCanvas.getContext("2d") : null;

    this.rafId = null;
    this.lastTime = 0;
    this.elapsed = 0;
  }

  async init() {
    const res = await fetch(`${this.baseUrl}/assets/parts/manifest.json`);
    this.manifest = await res.json();
    const { width, height } = this.manifest.canvas;
    this.canvas.width = width;
    this.canvas.height = height;
    if (this.overlayCanvas) {
      this.overlayCanvas.width = width;
      this.overlayCanvas.height = height;
    }

    const gl = this.canvas.getContext("webgl", {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
      preserveDrawingBuffer: true,
    });
    if (!gl) throw new Error("WebGL is not supported");
    this.gl = gl;

    const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SHADER);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error("Program link error: " + gl.getProgramInfoLog(prog));
    }
    this.prog = prog;
    gl.useProgram(prog);

    this.loc = {
      a_uv: gl.getAttribLocation(prog, "a_uv"),
      u_canvasSize: gl.getUniformLocation(prog, "u_canvasSize"),
      u_pivot: gl.getUniformLocation(prog, "u_pivot"),
      u_translate: gl.getUniformLocation(prog, "u_translate"),
      u_rotate: gl.getUniformLocation(prog, "u_rotate"),
      u_scale: gl.getUniformLocation(prog, "u_scale"),
      u_perspective: gl.getUniformLocation(prog, "u_perspective"),
      u_breath: gl.getUniformLocation(prog, "u_breath"),
      u_layerType: gl.getUniformLocation(prog, "u_layerType"),
      u_hairSway: gl.getUniformLocation(prog, "u_hairSway"),
      u_bodyLean: gl.getUniformLocation(prog, "u_bodyLean"),
      u_earL: gl.getUniformLocation(prog, "u_earL"),
      u_earR: gl.getUniformLocation(prog, "u_earR"),
      u_eyeShift: gl.getUniformLocation(prog, "u_eyeShift"),
      u_mouthScaleX: gl.getUniformLocation(prog, "u_mouthScaleX"),
      u_mouthScaleY: gl.getUniformLocation(prog, "u_mouthScaleY"),
      u_isMouth: gl.getUniformLocation(prog, "u_isMouth"),
      u_tex: gl.getUniformLocation(prog, "u_tex"),
      u_mask: gl.getUniformLocation(prog, "u_mask"),
      u_useMask: gl.getUniformLocation(prog, "u_useMask"),
      u_opacity: gl.getUniformLocation(prog, "u_opacity"),
      u_maskOffset: gl.getUniformLocation(prog, "u_maskOffset"),
    };

    this.mesh = createMesh(gl, 24, 24);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    // Load all layer textures in parallel
    await Promise.all(
      this.manifest.layers.map((layer) => this._loadTexture(layer.id, `${this.baseUrl}/${layer.src}`))
    );

    this._setupPointerEvents();
    this.lastTime = performance.now();
    this._loop(this.lastTime);
  }

  _loadTexture(id, url) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        const gl = this.gl;
        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
        this.textures[id] = tex;
        resolve();
      };
      img.onerror = () => reject(new Error(`Failed to load texture: ${url}`));
      img.src = url;
    });
  }

  _setupPointerEvents() {
    let lastPatX = null;
    window.addEventListener("pointermove", (e) => {
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const nx = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const ny = -(((e.clientY - rect.top) / rect.height) * 2 - 1);
      this.pointer.x = Math.max(-1.2, Math.min(1.2, nx));
      this.pointer.y = Math.max(-1.2, Math.min(1.2, ny));

      // Head pat detection (top of head / ears area in canvas coordinates)
      const cx = ((e.clientX - rect.left) / rect.width) * this.manifest.canvas.width;
      const cy = ((e.clientY - rect.top) / rect.height) * this.manifest.canvas.height;
      if (cx > 260 && cx < 570 && cy > 90 && cy < 270) {
        if (lastPatX !== null) {
          const speed = Math.abs(cx - lastPatX);
          if (speed > 2.5 && speed < 80) {
            this.patEnergy = Math.min(1.5, this.patEnergy + speed * 0.012);
            if (this.patEnergy > 0.45 && Math.random() < 0.22) {
              this.particles.push({
                x: cx + (Math.random() - 0.5) * 30,
                y: cy + (Math.random() - 0.5) * 15,
                vy: -35 - Math.random() * 25,
                vx: (Math.random() - 0.5) * 22,
                life: 1.0,
                kind: Math.random() < 0.55 ? "heart" : "sparkle",
                size: 11 + Math.random() * 7,
              });
            }
          }
        }
        lastPatX = cx;
      } else {
        lastPatX = null;
      }
    });

    window.addEventListener("pointerleave", () => {
      this.pointer.x = 0;
      this.pointer.y = 0;
    });
  }

  // Public API
  setExpression(expr) {
    this.expression = expr;
  }

  playMotion(motionId) {
    this.activeMotion = motionId || "idle";
    this.motionTime = 0;
    if (this.onMotionChange) this.onMotionChange(this.activeMotion);
  }

  triggerBlink() {
    this.blinkProgress = 0;
  }

  setVowel(vowel) {
    this.manualVowel = vowel || "closed";
  }

  speakText(text) {
    this.speechTimeline = textToVowelTimeline(text);
    this.speechTime = 0;
  }

  async loadAudioFile(file) {
    return this.audioLip.loadFile(file);
  }

  async playAudio() {
    await this.audioLip.play();
  }

  stopAudio() {
    this.audioLip.stop();
  }

  // Click-through alpha hit test for Electron/Tauri transparent windows
  isPointOpaque(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const x = Math.floor(((clientX - rect.left) / rect.width) * this.canvas.width);
    const y = Math.floor((1 - (clientY - rect.top) / rect.height) * this.canvas.height);
    if (x < 0 || y < 0 || x >= this.canvas.width || y >= this.canvas.height) return false;
    const px = new Uint8Array(4);
    this.gl.readPixels(x, y, 1, 1, this.gl.RGBA, this.gl.UNSIGNED_BYTE, px);
    return px[3] > 20;
  }

  _loop(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - this.lastTime) / 1000));
    this.lastTime = now;
    this.elapsed += dt;
    this.motionTime += dt;

    this._update(dt);
    this._render();
    this._renderOverlay(dt);

    this.rafId = requestAnimationFrame((t) => this._loop(t));
  }

  _update(dt) {
    const t = this.elapsed;

    // 1. Evaluate active motion
    const m = evaluateMotion(this.activeMotion, t, this.motionTime);
    if (m.done) {
      this.activeMotion = "idle";
      this.motionTime = 0;
      if (this.onMotionChange) this.onMotionChange("idle");
    }

    // 2. Head-pat decay & reaction
    this.patEnergy = Math.max(0, this.patEnergy - dt * 0.55);
    this.patActive = this.patEnergy > 0.35;

    // 3. Target parameters (subtle mouse tracking + motion + gentle idle micro-life)
    const trackMul = this.mouseTrack ? 1.0 : 0.0;
    const ms = this.motionScale;
    const idleHeadZ = Math.sin(t * 0.7) * 0.8;
    const idleBodyX = Math.sin(t * 0.55) * 1.4;

    let targetHeadX = this.pointer.x * 0.42 * trackMul + m.headX * ms;
    let targetHeadY = this.pointer.y * 0.36 * trackMul + m.headY * ms;
    let targetHeadZ = (-this.pointer.x * 3.2 * trackMul) + (m.headZ + idleHeadZ) * ms;
    let targetEyeX  = this.pointer.x * 0.72 * trackMul + m.eyeX * ms;
    let targetEyeY  = this.pointer.y * 0.55 * trackMul + m.eyeY * ms;
    let targetBodyX = (this.pointer.x * 4.0 * trackMul) + (m.bodyX + idleBodyX) * ms;
    let targetBodyY = m.bodyY * ms;
    let targetBodyLean = (this.pointer.x * 1.1 * trackMul) + m.bodyLean * ms;
    let targetEarL = m.earL * ms;
    let targetEarR = m.earR * ms;

    // Irregular cat-ear twitch during idle & sleep
    const allowIdleTwitch = this.activeMotion === "idle" || this.activeMotion === "sleep";
    if (allowIdleTwitch && !this.patActive) {
      if (this.earTwitch) {
        this.earTwitch.t += dt;
        const p = this.earTwitch.t / this.earTwitch.dur;
        if (p >= 1) {
          this.earTwitch = null;
        } else {
          let pulse = 0;
          if (this.earTwitch.double) {
            // Two quick consecutive flicks ("ぴくぴく")
            if (p < 0.45) pulse = Math.pow(Math.sin((p / 0.45) * Math.PI), 1.3);
            else if (p > 0.52) pulse = Math.pow(Math.sin(((p - 0.52) / 0.48) * Math.PI), 1.3) * 0.85;
          } else {
            // Single crisp flick ("ぴくっ")
            pulse = Math.pow(Math.sin(p * Math.PI), 1.35);
          }
          const delta = pulse * this.earTwitch.amp * ms;
          if (this.earTwitch.side === "L" || this.earTwitch.side === "both") targetEarL += delta;
          if (this.earTwitch.side === "R" || this.earTwitch.side === "both") targetEarR += delta;
        }
      } else {
        this.earTwitchTimer -= dt;
        if (this.earTwitchTimer <= 0) {
          const r = Math.random();
          const side = r < 0.43 ? "L" : r < 0.86 ? "R" : "both";
          const isDouble = Math.random() < 0.28;
          const isSleep = this.activeMotion === "sleep";
          this.earTwitch = {
            side,
            double: isDouble,
            t: 0,
            dur: isDouble ? 0.46 : 0.26,
            amp: (isSleep ? 0.55 : 0.82) * (0.85 + Math.random() * 0.3),
          };
          this.earTwitchTimer = isSleep
            ? (4.5 + Math.random() * 6.5)
            : (2.8 + Math.random() * 5.2);
        }
      }
    } else {
      this.earTwitch = null;
    }

    if (this.patActive) {
      targetHeadZ += Math.sin(t * 6.0) * 2.2;
      targetHeadY -= 0.08;
      targetEarL += 0.35 + Math.sin(t * 9.0) * 0.25;
      targetEarR += 0.35 - Math.sin(t * 9.0) * 0.25;
    }

    // Smooth interpolation (eyes lead head slightly; ears snap crisply when twitching!)
    const lerp = (a, b, k) => a + (b - a) * Math.min(1, k * dt);
    const earRate = this.earTwitch ? 22.0 : 10.0;
    this.smooth.eyeX = lerp(this.smooth.eyeX, targetEyeX, 14.0);
    this.smooth.eyeY = lerp(this.smooth.eyeY, targetEyeY, 14.0);
    this.smooth.headX = lerp(this.smooth.headX, targetHeadX, 7.5);
    this.smooth.headY = lerp(this.smooth.headY, targetHeadY, 7.5);
    this.smooth.headZ = lerp(this.smooth.headZ, targetHeadZ, 7.0);
    this.smooth.bodyX = lerp(this.smooth.bodyX, targetBodyX, 6.0);
    this.smooth.bodyY = lerp(this.smooth.bodyY, targetBodyY, 6.5);
    this.smooth.bodyLean = lerp(this.smooth.bodyLean, targetBodyLean, 6.0);
    this.smooth.earL = lerp(this.smooth.earL, targetEarL, earRate);
    this.smooth.earR = lerp(this.smooth.earR, targetEarR, earRate);

    // 4. Spring physics for hair sway
    const headVelX = (this.smooth.headX - this.prevHeadX) / dt;
    this.prevHeadX = this.smooth.headX;
    const wind = Math.sin(t * 1.45) * 0.16;
    const force = -headVelX * 0.45 - this.smooth.headZ * 0.03 + wind;
    const stiffness = 36.0;
    const damping = 5.6;
    const acc = stiffness * (force - this.hairPos) - damping * this.hairVel;
    this.hairVel += acc * dt;
    this.hairPos = Math.max(-1.6, Math.min(1.6, this.hairPos + this.hairVel * dt));

    // 5. Crisp exclusive auto-blink (open -> closed -> open)
    if (m.forceBlink !== null) {
      this.blinkPhase = m.forceBlink;
    } else if (this.blinkProgress >= 0) {
      this.blinkProgress += dt;
      if (this.blinkProgress < 0.11) this.blinkPhase = 1.0;
      else {
        this.blinkPhase = 0;
        this.blinkProgress = -1;
      }
    } else {
      this.blinkPhase = 0;
      if (this.autoBlink) {
        this.blinkTimer -= dt;
        if (this.blinkTimer <= 0) {
          this.blinkProgress = 0;
          this.blinkTimer = 2.6 + Math.random() * 3.2;
        }
      }
    }

    // 6. Active expression & continuous 60fps lip-sync (smooth open 0..1 + vowel shape)
    this._currentExpr = this.patActive ? "smile" : (m.expression || this.expression);

    let targetVowel = "closed";
    let targetOpen = 0.0;
    if (m.mouthVowel) {
      targetVowel = m.mouthVowel;
      targetOpen = 0.65;
    } else if (this.speechTimeline) {
      this.speechTime += dt;
      if (this.speechTime >= this.speechTimeline.totalDuration) {
        this.speechTimeline = null;
      } else {
        const s = sampleSpeechTimeline(this.speechTimeline, this.speechTime);
        targetVowel = s.vowel;
        targetOpen = s.open;
      }
    } else if (this.audioLip.active) {
      const s = this.audioLip.sampleState(1.0);
      targetVowel = s.vowel;
      targetOpen = s.open;
    } else if (this.autoTalk) {
      // Subtle, polite conversational syllable wave (modest opening!)
      const phrase = ["a", "e", "i", "o", "u", "a", "i", "e", "o", "a"];
      const rate = 4.6;
      const phase = t * rate;
      const idx = Math.floor(phase) % phrase.length;
      const frac = phase - Math.floor(phase);
      const pauseEnv = Math.sin(t * 1.15) > -0.72 ? 1.0 : 0.0;
      const sylWave = Math.pow(Math.sin(frac * Math.PI), 0.85);
      targetVowel = phrase[idx];
      targetOpen = pauseEnv * (0.12 + 0.66 * sylWave);
    } else {
      targetVowel = this.manualVowel;
      targetOpen = targetVowel === "closed" ? 0.0 : 0.82;
    }

    if (targetVowel !== "closed") {
      this.lastOpenVowel = targetVowel;
    }
    // Smooth calm attack / release envelope at 60fps so mouth glides naturally without frantic jitter!
    const mouthRate = this.audioLip.active
      ? (targetOpen > this.mouthOpen ? 10.5 : 6.5)
      : (targetOpen > this.mouthOpen ? 16.0 : 10.0);
    this.mouthOpen += (targetOpen - this.mouthOpen) * Math.min(1, mouthRate * dt);
    if (this.mouthOpen < 0.01 && targetOpen === 0) this.mouthOpen = 0;
    this._currentVowel = this.lastOpenVowel;
  }

  _drawLayer(id, opts) {
    const gl = this.gl;
    const tex = this.textures[id];
    if (!tex) return;

    const { width, height } = this.manifest.canvas;
    gl.uniform2f(this.loc.u_canvasSize, width, height);
    gl.uniform2f(this.loc.u_pivot, opts.pivotX, opts.pivotY);
    gl.uniform2f(this.loc.u_translate, opts.tx || 0, opts.ty || 0);
    gl.uniform1f(this.loc.u_rotate, opts.rot || 0);
    gl.uniform2f(this.loc.u_scale, opts.sx || 1, opts.sy || 1);
    gl.uniform2f(this.loc.u_perspective, opts.perspX || 0, opts.perspY || 0);
    gl.uniform1f(this.loc.u_breath, opts.breath || 0);
    gl.uniform1f(this.loc.u_layerType, opts.layerType ?? 2);
    gl.uniform1f(this.loc.u_hairSway, opts.hairSway || 0);
    gl.uniform1f(this.loc.u_bodyLean, opts.bodyLean || 0);
    gl.uniform1f(this.loc.u_earL, opts.earL || 0);
    gl.uniform1f(this.loc.u_earR, opts.earR || 0);
    gl.uniform2f(this.loc.u_eyeShift, opts.eyeShiftX || 0, opts.eyeShiftY || 0);
    gl.uniform1f(this.loc.u_mouthScaleX, opts.mouthScaleX ?? 1.0);
    gl.uniform1f(this.loc.u_mouthScaleY, opts.mouthScaleY ?? 1.0);
    gl.uniform1f(this.loc.u_isMouth, opts.layerType === 5 ? 1.0 : 0.0);
    gl.uniform1f(this.loc.u_opacity, opts.opacity ?? 1.0);

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.uniform1i(this.loc.u_tex, 0);

    if (opts.maskId && this.textures[opts.maskId]) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[opts.maskId]);
      gl.uniform1i(this.loc.u_mask, 1);
      gl.uniform1f(this.loc.u_useMask, 1.0);
      gl.uniform2f(this.loc.u_maskOffset, opts.maskOffX || 0, opts.maskOffY || 0);
    } else {
      gl.uniform1f(this.loc.u_useMask, 0.0);
      gl.uniform2f(this.loc.u_maskOffset, 0, 0);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, this.mesh.vbo);
    gl.enableVertexAttribArray(this.loc.a_uv);
    gl.vertexAttribPointer(this.loc.a_uv, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.mesh.ibo);
    gl.drawElements(gl.TRIANGLES, this.mesh.count, gl.UNSIGNED_SHORT, 0);
  }

  _render() {
    const gl = this.gl;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);

    const p = this.manifest.pivots;
    const s = this.smooth;
    const breath = Math.sin(this.elapsed * 1.65) * 0.5 + 0.5;
    const bVal = breath * this.breathScale;

    // Exact parent-child kinematics: compute where the neck pivot (432, 465) moves on the body
    const bodyTx = s.bodyX + s.headX * 2.0;
    const bodyTy = s.bodyY - s.headY * 1.2;
    const leanRad = (s.bodyLean * Math.PI) / 180;
    const neckArmY = 1020 - p.neck.y; // 555px above hand-anchor pivot (432, 1020)
    const neckLeanDx = neckArmY * Math.sin(leanRad);
    const neckLeanDy = neckArmY * (1 - Math.cos(leanRad));

    // Head inherits the exact neck joint position + body lean rotation
    const headBaseTx = bodyTx + neckLeanDx;
    const headBaseTy = bodyTy + neckLeanDy;
    const headRot = ((s.bodyLean + s.headZ) * Math.PI) / 180;

    // 1. Back hair + cat ears (rear parallax + organic ear deformer)
    this._drawLayer("back_hair", {
      layerType: 0,
      pivotX: p.neck.x,
      pivotY: p.neck.y,
      tx: headBaseTx - s.headX * 4.5,
      ty: headBaseTy + s.headY * 2.2,
      rot: headRot * 0.98,
      perspX: s.headX,
      perspY: s.headY,
      breath: bVal,
      hairSway: this.hairPos,
      earL: s.earL,
      earR: s.earR,
    });

    // 2. Body (hands anchored at desk edge!)
    this._drawLayer("body", {
      layerType: 1,
      pivotX: p.chest.x,
      pivotY: p.chest.y,
      tx: bodyTx,
      ty: bodyTy,
      breath: bVal,
      bodyLean: s.bodyLean,
    });

    // 3. Base head (頭.png) + clean expression overlay (顔_*.png) — no iris cutting or sclera masking!
    const headCommon = {
      layerType: 2,
      pivotX: p.neck.x,
      pivotY: p.neck.y,
      tx: headBaseTx + s.headX * 3.2,
      ty: headBaseTy - s.headY * 3.0,
      rot: headRot,
      perspX: s.headX,
      perspY: s.headY,
      breath: bVal,
    };

    this._drawLayer("head_base", headCommon);

    const expr = this._currentExpr === "troubled" ? "shy" : this._currentExpr;
    const hasClosedEyesExpr = expr === "smile" || expr === "closed";
    const mo = this.mouthOpen;
    const lipActive = mo > 0.04;

    // Overlay the active expression:
    // - When lip-sync is active, use *_nomouth (or expr_closed_eyes on blink) so the original mouth NEVER doubles!
    // - When blinking without lip-sync, swap ONLY the eyes while keeping the exact expression mouth & blush!
    if (!hasClosedEyesExpr && this.blinkPhase >= 0.45) {
      this._drawLayer("expr_closed_eyes", headCommon);
      if (!lipActive) {
        this._drawLayer(`expr_${expr}_mouth`, headCommon);
      }
    } else {
      this._drawLayer(lipActive ? `expr_${expr}_nomouth` : `expr_${expr}`, headCommon);
    }

    // 4. Continuous per-pixel analog 60fps mouth opening (width strictly <= closed-mouth baseline!)
    if (lipActive) {
      const vowelId = `mouth_${this._currentVowel || "a"}`;
      const norm = Math.min(1, (mo - 0.04) / 0.80);
      const scaleX = 0.80 + norm * 0.18; // max 0.98x of already-trimmed <=39px mouth width!
      const scaleY = 0.16 + norm * 0.72;
      this._drawLayer(vowelId, {
        ...headCommon,
        layerType: 5,
        mouthScaleX: scaleX,
        mouthScaleY: scaleY,
        opacity: 1.0,
      });
    }

    // 5. Front hair (foremost parallax + spring sway)
    this._drawLayer("front_hair", {
      layerType: 4,
      pivotX: p.neck.x,
      pivotY: p.neck.y,
      tx: headBaseTx + s.headX * 6.2,
      ty: headBaseTy - s.headY * 4.2,
      rot: headRot * 1.02,
      perspX: s.headX,
      perspY: s.headY,
      breath: bVal,
      hairSway: this.hairPos,
    });
  }

  _renderOverlay(dt) {
    if (!this.overlayCtx) return;
    const ctx = this.overlayCtx;
    ctx.clearRect(0, 0, this.overlayCanvas.width, this.overlayCanvas.height);

    for (let i = this.particles.length - 1; i >= 0; i--) {
      const pt = this.particles[i];
      pt.x += pt.vx * dt;
      pt.y += pt.vy * dt;
      pt.life -= dt * 0.95;
      if (pt.life <= 0) {
        this.particles.splice(i, 1);
        continue;
      }
      ctx.save();
      ctx.globalAlpha = Math.max(0, pt.life);
      ctx.translate(pt.x, pt.y);
      if (pt.kind === "heart") {
        ctx.fillStyle = "#ff7eb6";
        const r = pt.size * 0.5;
        ctx.beginPath();
        ctx.moveTo(0, r * 0.6);
        ctx.bezierCurveTo(-r, -r * 0.4, -r * 1.4, r * 0.9, 0, r * 1.7);
        ctx.bezierCurveTo(r * 1.4, r * 0.9, r, -r * 0.4, 0, r * 0.6);
        ctx.fill();
      } else {
        ctx.fillStyle = "#ffd666";
        const r = pt.size * 0.65;
        ctx.beginPath();
        for (let k = 0; k < 8; k++) {
          const ang = (k * Math.PI) / 4;
          const rad = k % 2 === 0 ? r : r * 0.3;
          const x = Math.cos(ang) * rad;
          const y = Math.sin(ang) * rad;
          if (k === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.fill();
      }
      ctx.restore();
    }
  }
}
