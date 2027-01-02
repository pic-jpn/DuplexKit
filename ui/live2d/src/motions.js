// Subtle, refined motion choreography matching the 8 motion samples in 改変案/モーションサンプル.
// All motions keep both hands anchored on the desk edge while moving torso, head, eyes, and cat ears gently.

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function easeInOutSine(t) {
  const x = clamp(t, 0, 1);
  return -(Math.cos(Math.PI * x) - 1) / 2;
}

function easeOutCubic(t) {
  const x = clamp(t, 0, 1);
  return 1 - Math.pow(1 - x, 3);
}

function bell(t, peak = 0.5) {
  const x = clamp(t, 0, 1);
  if (x <= peak) return easeInOutSine(x / Math.max(0.001, peak));
  return easeInOutSine((1 - x) / Math.max(0.001, 1 - peak));
}

export const MOTION_LIST = [
  { id: "idle",      label: "通常待機",             loop: true,  duration: 0 },
  { id: "listen",    label: "① 聞き耳を立てる",     loop: true,  duration: 0 },
  { id: "think",     label: "② 処理中・検索中",     loop: true,  duration: 0 },
  { id: "idea",      label: "③ ひらめき・回答開始", loop: false, duration: 1.8 },
  { id: "talk_sway", label: "④ 発話中の体揺れ",     loop: true,  duration: 0 },
  { id: "bow",       label: "⑤ 承知しました（会釈）", loop: false, duration: 2.2 },
  { id: "apologize", label: "⑥ 困り顔・お詫び",     loop: false, duration: 2.6 },
  { id: "alert",     label: "⑦ ちょっとした驚き",   loop: false, duration: 1.7 },
  { id: "sleep",     label: "⑨ 放置待機（スリープ）", loop: true,  duration: 0 },
];

export function evaluateMotion(motionId, t, motionTime) {
  // Default zero pose offset
  const out = {
    headX: 0,       // -1..1 (yaw left/right)
    headY: 0,       // -1..1 (pitch down/up)
    headZ: 0,       // degrees (roll tilt)
    bodyX: 0,       // px horizontal sway
    bodyY: 0,       // px vertical shift (positive = down)
    bodyLean: 0,    // degrees upper-body tilt
    eyeX: 0,        // -1..1 gaze offset
    eyeY: 0,        // -1..1 gaze offset
    earL: 0,        // -1..1 (droop .. perk)
    earR: 0,        // -1..1 (droop .. perk)
    expression: null,
    forceBlink: null, // null | 0 | 0.5 | 1
    mouthVowel: null,
    done: false,
  };

  switch (motionId) {
    case "listen": {
      // ① 聞き耳を立てる: subtle right head tilt, attentive slight lean forward, gentle ear twitch
      const settle = easeOutCubic(Math.min(1, motionTime / 0.5));
      const pulse = Math.sin(t * 1.4);
      const earTwitch = Math.pow(Math.max(0, Math.sin(t * 2.1 + 0.4)), 6) * 0.45;
      out.headZ = (5.5 + pulse * 1.0) * settle;
      out.headY = (-0.12 + Math.sin(t * 1.1) * 0.05) * settle;
      out.headX = (0.14 + Math.sin(t * 0.8) * 0.06) * settle;
      out.bodyY = (4.0 + Math.sin(t * 1.4) * 1.5) * settle;
      out.bodyLean = 1.4 * settle;
      out.earL = (0.25 + earTwitch) * settle;
      out.earR = (0.35 + earTwitch * 0.7) * settle;
      break;
    }

    case "think": {
      // ② 処理中・検索中: gentle thoughtful side-to-side sway & upward-left gaze
      const settle = easeOutCubic(Math.min(1, motionTime / 0.55));
      const sway = Math.sin(t * 1.15);
      out.headZ = (-3.2 + sway * 2.4) * settle;
      out.headX = (-0.22 + sway * 0.14) * settle;
      out.headY = (0.16 + Math.cos(t * 0.9) * 0.06) * settle;
      out.eyeX = (-0.42 + Math.sin(t * 0.75) * 0.15) * settle;
      out.eyeY = (0.35 + Math.cos(t * 0.85) * 0.08) * settle;
      out.bodyX = sway * 3.5 * settle;
      out.bodyLean = sway * 1.2 * settle;
      out.earL = (-0.1 + sway * 0.12) * settle;
      out.earR = (-0.05 - sway * 0.12) * settle;
      break;
    }

    case "idea": {
      // ③ ひらめき・回答開始: quick gentle upward lift, ears perk up, brief "あ" mouth
      const dur = 1.8;
      const p = motionTime / dur;
      if (p >= 1) {
        out.done = true;
        return out;
      }
      const lift = bell(p, 0.28);
      const nod = p > 0.45 ? Math.sin(((p - 0.45) / 0.55) * Math.PI) : 0;
      out.bodyY = -7.5 * lift + 2.5 * nod;
      out.headY = 0.28 * lift - 0.10 * nod;
      out.headZ = -2.2 * lift;
      out.earL = 0.75 * lift;
      out.earR = 0.85 * lift;
      if (p > 0.12 && p < 0.62) {
        out.mouthVowel = "a";
      }
      if (p > 0.15 && p < 0.75) {
        out.expression = "normal";
      }
      break;
    }

    case "talk_sway": {
      // ④ 発話中の体揺れ: very gentle conversational figure-8 sway + soft head nods
      const settle = easeOutCubic(Math.min(1, motionTime / 0.45));
      const s1 = Math.sin(t * 1.8);
      const s2 = Math.sin(t * 3.6);
      out.bodyX = s1 * 4.5 * settle;
      out.bodyY = (Math.abs(s1) * 2.5 + s2 * 1.0) * settle;
      out.bodyLean = s1 * 1.6 * settle;
      out.headZ = s1 * 2.6 * settle;
      out.headY = (s2 * 0.08) * settle;
      out.headX = Math.cos(t * 1.2) * 0.12 * settle;
      out.earL = s2 * 0.15 * settle;
      out.earR = -s2 * 0.15 * settle;
      break;
    }

    case "bow": {
      // ⑤ 承知しました（丁寧な会釈）: polite smooth downward bow with eyes gently closed
      const dur = 2.2;
      const p = motionTime / dur;
      if (p >= 1) {
        out.done = true;
        return out;
      }
      const dip = bell(p, 0.42);
      out.bodyY = 18.0 * dip;
      out.headY = -0.68 * dip;
      out.headZ = 1.8 * dip;
      out.earL = -0.25 * dip;
      out.earR = -0.25 * dip;
      if (p > 0.14 && p < 0.78) {
        out.forceBlink = 1;
      } else if ((p >= 0.08 && p <= 0.14) || (p >= 0.78 && p <= 0.86)) {
        out.forceBlink = 0.5;
      }
      break;
    }

    case "apologize": {
      // ⑥ 困り顔・お詫び: gentle tilt, slight dip, troubled expression, drooped ears
      const dur = 2.6;
      const p = motionTime / dur;
      if (p >= 1) {
        out.done = true;
        return out;
      }
      const dip = bell(p, 0.35);
      const wobble = Math.sin(p * Math.PI * 3) * 0.8 * dip;
      out.bodyY = 8.5 * dip;
      out.headY = -0.32 * dip;
      out.headZ = (-5.0 + wobble) * dip;
      out.bodyLean = -1.6 * dip;
      out.earL = -0.65 * dip;
      out.earR = -0.65 * dip;
      if (p > 0.08 && p < 0.88) {
        out.expression = "troubled";
        out.forceBlink = 0;
      }
      break;
    }

    case "alert": {
      // ⑦ ちょっとした驚き・注意喚起: crisp subtle jolt upward, surprised face, perked ears
      const dur = 1.7;
      const p = motionTime / dur;
      if (p >= 1) {
        out.done = true;
        return out;
      }
      const jolt = bell(p, 0.18);
      out.bodyY = -9.0 * jolt;
      out.headY = 0.24 * jolt;
      out.headZ = 2.0 * jolt;
      out.earL = 0.9 * jolt;
      out.earR = 0.95 * jolt;
      if (p > 0.05 && p < 0.72) {
        out.expression = "surprised";
        out.forceBlink = 0;
      }
      break;
    }

    case "sleep": {
      // ⑨ 放置待機（スリープ）: slow deep breathing, eyes gently closed, soft downward nod
      const settle = easeOutCubic(Math.min(1, motionTime / 0.8));
      const slow = Math.sin(t * 0.75);
      out.bodyY = (6.5 + slow * 3.0) * settle;
      out.headY = (-0.28 + slow * 0.10) * settle;
      out.headZ = (3.8 + Math.sin(t * 0.45) * 1.8) * settle;
      out.bodyLean = (1.1 + Math.sin(t * 0.45) * 0.7) * settle;
      out.earL = (-0.45 + slow * 0.08) * settle;
      out.earR = (-0.45 + slow * 0.08) * settle;
      if (motionTime < 0.35) {
        out.forceBlink = 0.5;
      } else {
        out.forceBlink = 1;
      }
      break;
    }

    default:
      break;
  }

  return out;
}
