import type { AgentObservation } from '../types';

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

/**
 * Bio-inspired 12-DoF Dexterous Hand Synergy Controller (Thumb 3-DoF + Index/Middle/Ring 3x3-DoF = 12 actuators).
 * Maps compact 2-channel motor synergy (graspClosure, compliance/stiffness) into all 12 finger joint torques.
 */
export function computeHandSynergyTorques(
  obs: AgentObservation,
  closure: number,      // 0 = wide open, 1 = firm closed grasp
  stiffnessScale: number, // 0.6 (soft compliant) .. 1.6 (firm heavy-payload grasp)
  synergyResidual = 0
): { handTorques: Float64Array; closure: number } {
  const c = clamp(closure, 0, 1.15);
  const k = clamp(stiffnessScale, 0.45, 1.8);
  const out = new Float64Array(12);

  let qTarget: number[];

  if (obs.scenario === 'slosh_cup') {
    // Power cylindrical grasp wrapping around the transparent cup wall
    const g = clamp(0.45 + 0.45 * c, 0.2, 1.0);
    qTarget = [
      0.10, -0.22 - 0.18 * g, -0.40 - 0.25 * g,              // Thumb (opposing +Y)
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g,     // Index (-Y upper)
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g,     // Middle (-Y center)
      0.22 + 0.20 * g, 0.38 + 0.22 * g, 0.30 + 0.18 * g      // Ring (-Y lower)
    ];
  } else if (obs.scenario === 'curling') {
    // Precision 4-finger push/flick posture -> extends fingers gracefully at strike release
    const push = clamp(c, 0, 1);
    qTarget = [
      0.08, 0.32 - 0.25 * push, 0.25 - 0.20 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push,
      0.38 - 0.35 * push, 0.42 - 0.32 * push, 0.28 - 0.22 * push
    ];
  } else {
    // Baseball Catch: wide open palm pre-shaping (c=0) -> rapid compliant wrap-around grasp (c=1) at contact!
    const open = -0.26;
    const closeMcp = 0.88;
    const closePip = 0.95;
    const closeDip = 0.72;
    const mcp = open + (closeMcp - open) * c;
    const pip = -0.10 + (closePip + 0.10) * c;
    const dip = -0.05 + (closeDip + 0.05) * c;
    qTarget = [
      -0.15 + 0.38 * c, -0.20 + 0.98 * c, -0.10 + 0.85 * c, // Opposable thumb
      mcp, pip, dip,                                         // Index
      mcp * 1.04, pip * 1.04, dip,                           // Middle
      mcp * 0.96, pip * 0.96, dip                            // Ring
    ];
  }

  const kpHand = 2.6 * k;
  const kdHand = 0.26 * Math.sqrt(k);
  for (let i = 0; i < 12; i++) {
    const err = qTarget[i] - obs.handQ[i];
    out[i] = clamp(obs.handQfrcBias[i] + kpHand * err - kdHand * obs.handQd[i] + synergyResidual * 0.05, -2.5, 2.5);
  }

  return { handTorques: out, closure: c };
}
