import type { AgentObservation } from '../types';

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Bio-inspired 15-DoF 5-Finger Human-Like Hand Synergy Controller
 * (Opposable Thumb 3-DoF + Index/Middle/Ring/Pinky 4x3-DoF = 15 actuators = 71.4% of 21-DoF robot).
 * Maps compact low-dimensional motor synergy channels into all 15 finger joint torques with minimal FLOPs.
 */
export function computeHandSynergyTorques(
  obs: AgentObservation,
  closure: number,      // 0 = wide open human hand, 1 = firm spherical enveloping grab
  stiffnessScale: number, // 0.5 (soft compliant) .. 1.8 (firm grasp)
  synergyResidual = 0,
  thumbBias = 0,        // -0.5 .. +0.5 independent opposable thumb abduction/curl bias
  fingerWrapBias = 0    // -0.5 .. +0.5 distal PIP/DIP wrap bias around front of ball
): { handTorques: Float64Array; closure: number } {
  const c = clamp(closure, 0, 1.15);
  const k = clamp(stiffnessScale, 0.45, 1.8);
  const tb = clamp(thumbBias, -0.5, 0.5);
  const wb = clamp(fingerWrapBias, -0.5, 0.5);
  const out = new Float64Array(15);

  let qTarget: number[];

  if (obs.scenario === 'slosh_cup') {
    const g = clamp(0.45 + 0.45 * c, 0.2, 1.0);
    qTarget = [
      0.10, -0.22 - 0.18 * g, -0.40 - 0.25 * g,              // Thumb
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g,     // Index
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g,     // Middle
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g,     // Ring
      0.20 + 0.18 * g, 0.34 + 0.20 * g, 0.28 + 0.16 * g      // Pinky
    ];
  } else if (obs.scenario === 'curling') {
    const push = clamp(c, 0, 1);
    qTarget = [
      0.08, 0.32 - 0.25 * push, 0.25 - 0.20 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push,
      0.35 - 0.32 * push, 0.38 - 0.28 * push, 0.25 - 0.20 * push
    ];
  } else {
    // Human 5-Finger Spherical Enveloping Grab (shared identically by Baseball & Bin Sorting!):
    //  c = 0 -> wide open human catching hand (thumb abducted wide, 4 top fingers flared open)
    //  c = 1 -> anatomical spherical power wrap: 4 top fingers curl down & around front (+X),
    //           opposable thumb adducts & wraps diagonally upward across the lower-front quadrant!
    const cThumb = clamp(c + tb * 0.30, 0, 1.15);
    const mcp = -0.44 + 0.64 * c;
    const pip = -0.14 + (1.08 + wb * 0.25) * c;
    const dip = -0.06 + (1.00 + wb * 0.25) * c;

    // Thumb abduction swings from wide open (-0.30) to strong palm opposition (+0.18 + tb*0.35)
    const thumbAbd = -0.30 + (0.46 + tb * 0.35) * cThumb;
    const thumbMcp = -0.44 + 0.72 * cThumb;
    const thumbPip = -0.14 + (1.14 + wb * 0.22) * cThumb;

    qTarget = [
      thumbAbd, thumbMcp, thumbPip,                        // Opposable Human Thumb (lower-radial -> across palm)
      mcp * 1.02, pip * 1.02, dip * 1.00,                  // Index (radial top)
      mcp * 0.98, pip * 1.00, dip * 0.98,                  // Middle (center-top, longest)
      mcp * 1.00, pip * 1.02, dip * 1.00,                  // Ring (center-ulnar)
      mcp * 1.06, pip * 1.08, dip * 1.04                   // Pinky (ulnar cup edge)
    ];
  }

  const isGripTask = obs.scenario === 'baseball' || obs.scenario === 'bin_sorting';
  const kpHand = (isGripTask ? 4.4 : 2.6) * k;
  const kdHand = (isGripTask ? 0.30 : 0.26) * Math.sqrt(k);
  const tLim = isGripTask ? 4.2 : 2.5;
  for (let i = 0; i < 15; i++) {
    const err = qTarget[i] - (obs.handQ[i] ?? 0);
    out[i] = clamp((obs.handQfrcBias[i] ?? 0) + kpHand * err - kdHand * (obs.handQd[i] ?? 0) + synergyResidual * 0.05, -tLim, tLim);
  }

  return { handTorques: out, closure: c };
}
