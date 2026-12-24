import type { DisturbanceParams, ScenarioId } from '../types';

export interface MjcfBuildOptions {
  scenario: ScenarioId;
  disturbance: DisturbanceParams;
  /** Optional variable Red distractor count for Task 2 high-density clutter scaling (default: 2). */
  numRedBalls?: number;
  /** Optional solid-walled Auxiliary Staging Bin C adjacent to Bin A for interactive decluttering (default: false). */
  includeAuxBinC?: boolean;
}

/**
 * Generates the 12-DoF 4-Finger Dexterous Robotic Hand XML attached to wrist_3_link.
 * In humanoid/cobot robotics, the hand accounts for the majority of actuators (12 of 18 DoFs = 66.7%).
 *
 * Fingers (each 3 actuated revolute joints -> 12 total hand actuators):
 *   1) Thumb  (opposable): thumb_abd, thumb_mcp, thumb_pip
 *   2) Index  (left-upper): index_mcp, index_pip, index_dip
 *   3) Middle (center):     middle_mcp, middle_pip, middle_dip
 *   4) Ring   (right-lower): ring_mcp, ring_pip, ring_dip
 */
function buildDexterousHandXml(scenario: ScenarioId): string {
  // Orient palm naturally per scenario:
  // - baseball/curling: palm faces +X (fingers extend forward/outward to catch ball or strike puck)
  // - slosh_cup: palm wraps around cup centered at +X=0.04, +Z=0.055 (fingers curl around cup wall!)
  if (scenario === 'slosh_cup') {
    return `
      <!-- 12-DoF 4-Finger Dexterous Robotic Hand grasping the transparent cup -->
      <body name="hand_palm" pos="0.01 0 0.035">
        <geom name="palm_chassis" type="box" pos="-0.022 0 0.015" size="0.014 0.044 0.036" rgba="0.16 0.21 0.30 1" mass="0.14" contype="0" conaffinity="0"/>
        <geom name="palm_pad" type="box" pos="-0.008 0 0.015" size="0.005 0.038 0.030" rgba="0.22 0.72 0.96 0.92" mass="0.02" contype="0" conaffinity="0"/>

        <!-- Finger 1: Opposable Thumb (3 DoF) wrapping +Y side of cup -->
        <body name="thumb_base" pos="-0.008 0.046 0.006">
          <joint name="thumb_abd" class="hand_joint" type="hinge" axis="1 0 0" range="-0.7 0.7"/>
          <geom name="thumb_knuckle" type="sphere" size="0.010" rgba="0.96 0.45 0.14 1" mass="0.01" contype="0" conaffinity="0"/>
          <body name="thumb_prox" pos="0.012 0.006 0">
            <joint name="thumb_mcp" class="hand_joint" type="hinge" axis="0 0 1" range="-1.3 1.3"/>
            <geom name="thumb_seg1" type="capsule" fromto="0 0 0 0.040 0.008 0" size="0.0085" rgba="0.82 0.87 0.93 1" mass="0.018" contype="0" conaffinity="0"/>
            <body name="thumb_dist" pos="0.040 0.008 0">
              <joint name="thumb_pip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
              <geom name="thumb_seg2" type="capsule" fromto="0 0 0 0.034 -0.018 0" size="0.0075" rgba="0.22 0.72 0.96 1" mass="0.014" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>

        <!-- Finger 2: Index Finger (3 DoF) wrapping -Y upper side of cup -->
        <body name="index_prox" pos="-0.008 -0.044 0.038">
          <joint name="index_mcp" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
          <geom name="index_seg1" type="capsule" fromto="0 0 0 0.044 -0.008 0" size="0.008" rgba="0.82 0.87 0.93 1" mass="0.016" contype="0" conaffinity="0"/>
          <body name="index_mid" pos="0.044 -0.008 0">
            <joint name="index_pip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
            <geom name="index_seg2" type="capsule" fromto="0 0 0 0.036 0.016 0" size="0.0072" rgba="0.72 0.78 0.86 1" mass="0.012" contype="0" conaffinity="0"/>
            <body name="index_dist" pos="0.036 0.016 0">
              <joint name="index_dip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.2 1.2"/>
              <geom name="index_seg3" type="capsule" fromto="0 0 0 0.026 0.020 0" size="0.0065" rgba="0.22 0.72 0.96 1" mass="0.009" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>

        <!-- Finger 3: Middle Finger (3 DoF) wrapping -Y middle side of cup -->
        <body name="middle_prox" pos="-0.008 -0.046 0.014">
          <joint name="middle_mcp" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
          <geom name="middle_seg1" type="capsule" fromto="0 0 0 0.046 -0.008 0" size="0.0082" rgba="0.82 0.87 0.93 1" mass="0.017" contype="0" conaffinity="0"/>
          <body name="middle_mid" pos="0.046 -0.008 0">
            <joint name="middle_pip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
            <geom name="middle_seg2" type="capsule" fromto="0 0 0 0.038 0.016 0" size="0.0074" rgba="0.72 0.78 0.86 1" mass="0.013" contype="0" conaffinity="0"/>
            <body name="middle_dist" pos="0.038 0.016 0">
              <joint name="middle_dip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.2 1.2"/>
              <geom name="middle_seg3" type="capsule" fromto="0 0 0 0.026 0.020 0" size="0.0065" rgba="0.22 0.72 0.96 1" mass="0.009" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>

        <!-- Finger 4: Ring Finger (3 DoF) wrapping -Y lower side of cup -->
        <body name="ring_prox" pos="-0.008 -0.044 -0.010">
          <joint name="ring_mcp" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
          <geom name="ring_seg1" type="capsule" fromto="0 0 0 0.042 -0.008 0" size="0.0078" rgba="0.82 0.87 0.93 1" mass="0.015" contype="0" conaffinity="0"/>
          <body name="ring_mid" pos="0.042 -0.008 0">
            <joint name="ring_pip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
            <geom name="ring_seg2" type="capsule" fromto="0 0 0 0.034 0.016 0" size="0.0070" rgba="0.72 0.78 0.86 1" mass="0.011" contype="0" conaffinity="0"/>
            <body name="ring_dist" pos="0.034 0.016 0">
              <joint name="ring_dip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.2 1.2"/>
              <geom name="ring_seg3" type="capsule" fromto="0 0 0 0.024 0.018 0" size="0.0062" rgba="0.22 0.72 0.96 1" mass="0.008" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>

        <!-- Finger 5: Pinky Finger (3 DoF) wrapping -Y bottom side of cup -->
        <body name="pinky_prox" pos="-0.008 -0.042 -0.032">
          <joint name="pinky_mcp" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
          <geom name="pinky_seg1" type="capsule" fromto="0 0 0 0.036 -0.006 0" size="0.0070" rgba="0.82 0.87 0.93 1" mass="0.012" contype="0" conaffinity="0"/>
          <body name="pinky_mid" pos="0.036 -0.006 0">
            <joint name="pinky_pip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.4 1.4"/>
            <geom name="pinky_seg2" type="capsule" fromto="0 0 0 0.028 0.014 0" size="0.0064" rgba="0.72 0.78 0.86 1" mass="0.009" contype="0" conaffinity="0"/>
            <body name="pinky_dist" pos="0.028 0.014 0">
              <joint name="pinky_dip" class="hand_joint" type="hinge" axis="0 0 1" range="-1.2 1.2"/>
              <geom name="pinky_seg3" type="capsule" fromto="0 0 0 0.020 0.015 0" size="0.0058" rgba="0.22 0.72 0.96 1" mass="0.007" contype="0" conaffinity="0"/>
            </body>
          </body>
        </body>
      </body>`;
  }

  // Baseball, Bin Sorting & Curling: 15-DoF 5-Finger HUMAN-LIKE Anthropomorphic Hand (Total 21-DoF: Arm 6 + Hand 15 = 71.4% Hand!)
  // Anatomical layout: 4 fingers aligned along top knuckle arch (Index, Middle, Ring, Pinky) + 1 lower-radial opposable Thumb.
  // REAL MuJoCo contact physics on palm + all 5 fingers (contype="2" conaffinity="0" -> collides with balls contype="1" conaffinity="3").
  const realHandCollision = scenario === 'baseball' || scenario === 'bin_sorting';
  const handContact = realHandCollision
    ? 'contype="2" conaffinity="0" friction="2.2 0.04 0.008" solmix="20" solref="0.011 1.35" solimp="0.90 0.97 0.002"'
    : 'contype="0" conaffinity="0"';

  const fingerContact = realHandCollision
    ? 'contype="2" conaffinity="0" friction="2.3 0.04 0.008" solmix="16" solref="0.010 1.30" solimp="0.90 0.97 0.002"'
    : 'contype="0" conaffinity="0"';

  const eeSiteInPalm = realHandCollision
    ? '<site name="ee_site" pos="0.065 0 0" size="0.007" rgba="0.1 0.95 0.55 0.45"/>'
    : '';

  return `
      <!-- 15-DoF 5-Finger Human-Like Anthropomorphic Hand (15 of 21 actuators = 71.4%) — Pure Arm+Hand, ZERO paddle disc -->
      <body name="hand_palm" pos="0.018 0 0">
        <geom name="palm_chassis" type="box" pos="0.008 0 0" size="0.010 0.048 0.046" rgba="0.16 0.22 0.32 1" mass="0.08" ${handContact}/>
        <geom name="palm_sensor_pad" type="box" pos="0.022 0 0" size="0.006 0.044 0.042" rgba="0.20 0.72 0.96 0.95" mass="0.025" ${handContact}/>
        <!-- Natural anatomical human palm pads: thenar eminence (+Y/-Z thumb base) & hypothenar heel (-Y/-Z pinky base) -->
        <geom name="palm_thenar" type="capsule" fromto="0.029 0.036 -0.032 0.032 0.040 0.002" size="0.010" rgba="0.18 0.56 0.78 0.95" mass="0.012" ${handContact}/>
        <geom name="palm_hypothenar" type="capsule" fromto="0.029 -0.038 -0.032 0.032 -0.042 0.012" size="0.010" rgba="0.18 0.56 0.78 0.95" mass="0.012" ${handContact}/>
        ${eeSiteInPalm}

        <!-- Finger 1: Opposable Human Thumb (3 DoF) on lower-radial (+Y/-Z) thenar corner, curling diagonally across palm -->
        <body name="thumb_base" pos="0.024 0.026 -0.044" euler="0.48 0 0">
          <joint name="thumb_abd" class="hand_joint" type="hinge" axis="1 0 0" range="-0.85 0.85"/>
          <geom name="thumb_knuckle" type="sphere" size="0.0115" rgba="0.96 0.45 0.14 1" mass="0.006" contype="0" conaffinity="0"/>
          <body name="thumb_prox" pos="0 0 0">
            <joint name="thumb_mcp" class="hand_joint" type="hinge" axis="0 -1 0" range="-0.75 1.35"/>
            <geom name="thumb_seg1" type="capsule" fromto="0 0 0 0.052 0 0" size="0.0115" rgba="0.82 0.87 0.93 1" mass="0.011" ${fingerContact}/>
            <body name="thumb_dist" pos="0.052 0 0">
              <joint name="thumb_pip" class="hand_joint" type="hinge" axis="0 -1 0" range="-0.45 1.65"/>
              <geom name="thumb_seg2" type="capsule" fromto="0 0 0 0.044 0 0" size="0.0108" rgba="0.96 0.48 0.14 1" mass="0.010" ${fingerContact}/>
              <geom name="thumb_tip"  type="capsule" fromto="0.044 0 0 0.056 0 0.018" size="0.0096" rgba="0.96 0.48 0.14 1" mass="0.006" ${fingerContact}/>
            </body>
          </body>
        </body>

        <!-- Finger 2: Index Finger (3 DoF) — top knuckle row, radial side (+Y) -->
        <body name="index_prox" pos="0.024 0.036 0.043" euler="-0.18 0 0">
          <joint name="index_mcp" class="hand_joint" type="hinge" axis="0 1 0" range="-0.75 1.35"/>
          <geom name="index_seg1" type="capsule" fromto="0 0 0 0.052 0 0" size="0.0090" rgba="0.82 0.87 0.93 1" mass="0.009" ${fingerContact}/>
          <body name="index_mid" pos="0.052 0 0">
            <joint name="index_pip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.55"/>
            <geom name="index_seg2" type="capsule" fromto="0 0 0 0.040 0 0" size="0.0085" rgba="0.72 0.78 0.86 1" mass="0.007" ${fingerContact}/>
            <body name="index_dist" pos="0.040 0 0">
              <joint name="index_dip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.50"/>
              <geom name="index_seg3" type="capsule" fromto="0 0 0 0.030 0 0" size="0.0080" rgba="0.20 0.72 0.96 1" mass="0.005" ${fingerContact}/>
            </body>
          </body>
        </body>

        <!-- Finger 3: Middle Finger (3 DoF) — top knuckle row, center-radial (longest) -->
        <body name="middle_prox" pos="0.024 0.012 0.047" euler="-0.04 0 0">
          <joint name="middle_mcp" class="hand_joint" type="hinge" axis="0 1 0" range="-0.75 1.35"/>
          <geom name="middle_seg1" type="capsule" fromto="0 0 0 0.056 0 0" size="0.0094" rgba="0.82 0.87 0.93 1" mass="0.010" ${fingerContact}/>
          <body name="middle_mid" pos="0.056 0 0">
            <joint name="middle_pip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.55"/>
            <geom name="middle_seg2" type="capsule" fromto="0 0 0 0.043 0 0" size="0.0088" rgba="0.72 0.78 0.86 1" mass="0.007" ${fingerContact}/>
            <body name="middle_dist" pos="0.043 0 0">
              <joint name="middle_dip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.50"/>
              <geom name="middle_seg3" type="capsule" fromto="0 0 0 0.031 0 0" size="0.0082" rgba="0.20 0.72 0.96 1" mass="0.005" ${fingerContact}/>
            </body>
          </body>
        </body>

        <!-- Finger 4: Ring Finger (3 DoF) — top knuckle row, center-ulnar -->
        <body name="ring_prox" pos="0.024 -0.013 0.046" euler="0.06 0 0">
          <joint name="ring_mcp" class="hand_joint" type="hinge" axis="0 1 0" range="-0.75 1.35"/>
          <geom name="ring_seg1" type="capsule" fromto="0 0 0 0.054 0 0" size="0.0090" rgba="0.82 0.87 0.93 1" mass="0.009" ${fingerContact}/>
          <body name="ring_mid" pos="0.054 0 0">
            <joint name="ring_pip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.55"/>
            <geom name="ring_seg2" type="capsule" fromto="0 0 0 0.041 0 0" size="0.0085" rgba="0.72 0.78 0.86 1" mass="0.007" ${fingerContact}/>
            <body name="ring_dist" pos="0.041 0 0">
              <joint name="ring_dip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.50"/>
              <geom name="ring_seg3" type="capsule" fromto="0 0 0 0.030 0 0" size="0.0080" rgba="0.20 0.72 0.96 1" mass="0.005" ${fingerContact}/>
            </body>
          </body>
        </body>

        <!-- Finger 5: Pinky Finger (3 DoF) — top knuckle row, ulnar edge (-Y) -->
        <body name="pinky_prox" pos="0.024 -0.037 0.041" euler="0.24 0 0">
          <joint name="pinky_mcp" class="hand_joint" type="hinge" axis="0 1 0" range="-0.75 1.35"/>
          <geom name="pinky_seg1" type="capsule" fromto="0 0 0 0.048 0 0" size="0.0082" rgba="0.82 0.87 0.93 1" mass="0.008" ${fingerContact}/>
          <body name="pinky_mid" pos="0.048 0 0">
            <joint name="pinky_pip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.55"/>
            <geom name="pinky_seg2" type="capsule" fromto="0 0 0 0.036 0 0" size="0.0078" rgba="0.72 0.78 0.86 1" mass="0.006" ${fingerContact}/>
            <body name="pinky_dist" pos="0.036 0 0">
              <joint name="pinky_dip" class="hand_joint" type="hinge" axis="0 1 0" range="-0.45 1.50"/>
              <geom name="pinky_seg3" type="capsule" fromto="0 0 0 0.027 0 0" size="0.0074" rgba="0.20 0.72 0.96 1" mass="0.004" ${fingerContact}/>
            </body>
          </body>
        </body>
      </body>`;
}

/**
 * Generates a self-contained MuJoCo MJCF XML for an 18-DoF Robotic Arm + Dexterous Hand:
 *   - 6-DoF UR5e-class cobot arm (6 actuators)
 *   - 12-DoF 4-finger dexterous robotic hand (12 actuators — 66.7% of total actuators!)
 * Uses only primitive geometries (capsules, cylinders, spheres, boxes) — zero external STL dependencies.
 */
export function buildScenarioMjcf(opts: MjcfBuildOptions): string {
  const { scenario, disturbance } = opts;

  const basePayloadKg = 0.45;
  const truePayloadKg =
    scenario === 'slosh_cup'
      ? Math.max(0.2, basePayloadKg * disturbance.payloadMultiplier)
      : 0.1;

  const sloshBobMass = Math.max(0.08, truePayloadKg * 0.35);
  const rigidCupMass = Math.max(0.15, truePayloadKg * 0.65);
  const sloshDamp = Math.max(0.008, disturbance.sloshDamping * 0.06);

  const handXml = buildDexterousHandXml(scenario);
  let endEffectorXml = '';
  let worldObjectsXml = '';

  if (scenario === 'baseball') {
    const ballDampRatio = Math.max(0.35, 1.15 - disturbance.ballRestitution * 0.72);
    // Pure 6-DoF Arm + 12-DoF 4-Finger Dexterous Hand — NO paddle disc!
    endEffectorXml = `
      ${handXml}`;

    worldObjectsXml = `
      <!-- Baseball launcher pedestal -->
      <body name="launcher" pos="2.55 0 0.78">
        <geom name="launcher_stand" type="cylinder" pos="0 0 -0.39" size="0.06 0.39" rgba="0.22 0.26 0.32 1" contype="0" conaffinity="0"/>
        <geom name="launcher_barrel" type="cylinder" pos="-0.08 0 0.10" euler="0 1.5708 0" size="0.055 0.14" rgba="0.34 0.42 0.52 1" contype="0" conaffinity="0"/>
      </body>
      <!-- Catch zone floor indicator -->
      <geom name="catch_zone_pad" type="cylinder" pos="0.58 0 0.003" size="0.38 0.003" rgba="0.12 0.35 0.52 0.55" contype="0" conaffinity="0"/>
      <!-- Flying Baseball (collides physically with floor [bit 0] AND 5-finger hand [bit 1]) -->
      <body name="baseball" pos="2.42 0 0.88">
        <joint name="baseball_free" type="free" armature="0" damping="0"/>
        <geom name="baseball_geom" type="sphere" size="0.039" mass="0.145"
              rgba="0.98 0.55 0.15 1"
              solmix="1.0" solref="0.012 ${ballDampRatio.toFixed(3)}" solimp="0.90 0.96 0.002"
              friction="1.25 0.02 0.003" contype="1" conaffinity="3"/>
      </body>`;
  } else if (scenario === 'bin_sorting') {
    // Task 2: Color-Selective Red/Blue Ball Bin Pick-and-Place using the EXACT SAME 21-DoF Human 5-Finger Hand!
    // Source Bin A (pos 0.56, -0.22, floor z=0.24) holds 1 target BLUE ball + 2 distractor RED balls.
    // Target Bin B (pos 0.56, +0.24, floor z=0.24) receives the picked BLUE ball. ZERO weld/magnet cheat!
    endEffectorXml = `
      ${handXml}`;

    const numRed = Math.max(2, Math.min(10, Math.round(opts.numRedBalls ?? 2)));
    const hasBinC = Boolean(opts.includeAuxBinC);
    const tableCenterX = hasBinC ? 0.48 : 0.56;
    const tableCenterY = hasBinC ? -0.14 : 0.01;
    const tableHalfX = hasBinC ? 0.30 : 0.24;
    const tableHalfY = hasBinC ? 0.58 : 0.44;

    const auxBinCXml = hasBinC
      ? `
      <!-- Auxiliary Staging/Clearing Bin C (Ergonomic Semi-Circular UR5e Reach Arc, r=0.632 m) centered at (0.36, -0.52, z_floor=0.24) — REAL solid plastic walls/floor! -->
      <body name="bin_aux" pos="0.36 -0.52 0.24">
        <geom name="bin_c_floor" type="box" pos="0 0 0.0" size="0.13 0.13 0.006" rgba="0.32 0.26 0.16 1" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_c_wall_px" type="box" pos="0.13 0 0.026" size="0.006 0.13 0.026" rgba="0.86 0.60 0.16 0.94" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_c_wall_nx" type="box" pos="-0.13 0 0.026" size="0.006 0.13 0.026" rgba="0.86 0.60 0.16 0.94" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_c_wall_py" type="box" pos="0 0.13 0.026" size="0.13 0.006 0.026" rgba="0.86 0.60 0.16 0.94" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_c_wall_ny" type="box" pos="0 -0.13 0.026" size="0.13 0.006 0.026" rgba="0.86 0.60 0.16 0.94" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
      </body>`
      : '';

    const redBallsXml = Array.from({ length: numRed }, (_, idx) => {
      const n = idx + 1;
      const gx = 0.48 + (idx % 4) * 0.05;
      const gy = -0.30 + Math.floor(idx / 4) * 0.08;
      return `
      <!-- Distractor RED Ball #${n} -->
      <body name="red_ball_${n}" pos="${gx.toFixed(3)} ${gy.toFixed(3)} 0.284">
        <joint name="red_ball_${n}_free" type="free" armature="0" damping="0.002"/>
        <geom name="red_ball_${n}_geom" type="sphere" size="0.037" mass="0.11"
              rgba="0.94 0.24 0.24 1"
              solmix="1.0" solref="0.010 1.20" solimp="0.90 0.97 0.002"
              friction="1.2 0.02 0.004" contype="1" conaffinity="3"/>
      </body>`;
    }).join('\n');

    worldObjectsXml = `
      <!-- Sorting Table Pedestal (REAL solid collision with balls [bit 0] AND 5-finger hand [bit 1], smooth plastic μ=0.18) -->
      <body name="sort_table" pos="${tableCenterX.toFixed(2)} ${tableCenterY.toFixed(2)} 0.11">
        <geom name="sort_table_top" type="box" pos="0 0 0.115" size="${tableHalfX.toFixed(2)} ${tableHalfY.toFixed(2)} 0.015" rgba="0.14 0.18 0.25 1" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="sort_table_leg" type="box" pos="0 0 0.0" size="0.18 ${(tableHalfY - 0.08).toFixed(2)} 0.10" rgba="0.10 0.13 0.19 1" contype="0" conaffinity="0"/>
      </body>

      <!-- Source Bin A (Left: Mixed Red & Blue Balls) centered at (0.56, -0.22, z_floor=0.24) — REAL solid plastic walls/floor! -->
      <body name="bin_source" pos="0.56 -0.22 0.24">
        <geom name="bin_a_floor" type="box" pos="0 0 0.0" size="0.15 0.15 0.006" rgba="0.22 0.27 0.36 1" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_a_wall_px" type="box" pos="0.15 0 0.026" size="0.006 0.15 0.026" rgba="0.34 0.42 0.54 0.92" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_a_wall_nx" type="box" pos="-0.15 0 0.026" size="0.006 0.15 0.026" rgba="0.34 0.42 0.54 0.92" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_a_wall_py" type="box" pos="0 0.15 0.026" size="0.15 0.006 0.026" rgba="0.34 0.42 0.54 0.92" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_a_wall_ny" type="box" pos="0 -0.15 0.026" size="0.15 0.006 0.026" rgba="0.34 0.42 0.54 0.92" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
      </body>

      <!-- Target Bin B (Right: Blue Collection Box) centered at (0.56, +0.24, z_floor=0.24) — REAL solid plastic walls/floor! -->
      <body name="bin_target" pos="0.56 0.24 0.24">
        <geom name="bin_b_floor" type="box" pos="0 0 0.0" size="0.15 0.15 0.006" rgba="0.10 0.28 0.46 1" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_b_wall_px" type="box" pos="0.15 0 0.030" size="0.006 0.15 0.030" rgba="0.14 0.58 0.96 0.95" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_b_wall_nx" type="box" pos="-0.15 0 0.030" size="0.006 0.15 0.030" rgba="0.14 0.58 0.96 0.95" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_b_wall_py" type="box" pos="0 0.15 0.030" size="0.15 0.006 0.030" rgba="0.14 0.58 0.96 0.95" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
        <geom name="bin_b_wall_ny" type="box" pos="0 -0.15 0.030" size="0.15 0.006 0.030" rgba="0.14 0.58 0.96 0.95" contype="1" conaffinity="3" priority="1" friction="0.18 0.005 0.001" solref="0.008 1.25"/>
      </body>
      ${auxBinCXml}

      <!-- Target BLUE Ball (collides physically with bins, other balls, AND 5-finger human hand!) -->
      <body name="blue_ball" pos="0.56 -0.22 0.284">
        <joint name="blue_ball_free" type="free" armature="0" damping="0.002"/>
        <geom name="blue_ball_geom" type="sphere" size="0.037" mass="0.11"
              rgba="0.12 0.58 0.98 1"
              solmix="1.0" solref="0.010 1.20" solimp="0.90 0.97 0.002"
              friction="1.5 0.03 0.005" contype="1" conaffinity="3"/>
      </body>

      ${redBallsXml}`;
  } else if (scenario === 'slosh_cup') {
    endEffectorXml = `
      ${handXml}
      <body name="ee_tool" pos="0.04 0 0">
        <!-- Transparent cup grasped by the 12-DoF 4-finger dexterous hand -->
        <geom name="cup_base" type="cylinder" pos="0.04 0 0.0" size="0.054 0.008" rgba="0.72 0.84 0.96 0.65" mass="${rigidCupMass.toFixed(4)}" contype="0" conaffinity="0"/>
        <geom name="cup_wall" type="cylinder" pos="0.04 0 0.062" size="0.054 0.058" rgba="0.78 0.90 1.0 0.24" mass="0.04" contype="0" conaffinity="0"/>
        <site name="ee_site" pos="0.04 0 0.055" size="0.01" rgba="0.1 0.95 0.55 1"/>

        <!-- 2-DoF Spherical/Gimbal Equivalent Pendulum for Liquid Sloshing -->
        <body name="slosh_gimbal_x" pos="0.04 0 0.095">
          <joint name="slosh_x" type="hinge" axis="1 0 0" range="-0.95 0.95" armature="0" damping="${sloshDamp.toFixed(4)}" stiffness="0.0"/>
          <inertial pos="0 0 0" mass="0.005" diaginertia="1e-5 1e-5 1e-5"/>
          <body name="slosh_pendulum" pos="0 0 0">
            <joint name="slosh_y" type="hinge" axis="0 1 0" range="-0.95 0.95" armature="0" damping="${sloshDamp.toFixed(4)}" stiffness="0.0"/>
            <geom name="slosh_rod" type="capsule" fromto="0 0 0 0 0 -0.062" size="0.005" rgba="0.2 0.85 0.98 0.7" mass="0.005" contype="0" conaffinity="0"/>
            <geom name="slosh_bob" type="sphere" pos="0 0 -0.062" size="0.022" rgba="0.08 0.82 0.98 0.95" mass="${sloshBobMass.toFixed(4)}" contype="0" conaffinity="0"/>
            <site name="slosh_surface_site" pos="0 0 -0.032" size="0.008" rgba="0.1 0.95 1 1"/>
          </body>
        </body>
      </body>`;

    worldObjectsXml = `
      <!-- Transport Waypoint Pads (Start & Goal stations) -->
      <body name="station_start" pos="0.54 -0.34 0.22">
        <geom name="station_start_col" type="cylinder" size="0.08 0.22" rgba="0.18 0.25 0.34 1" contype="0" conaffinity="0"/>
        <geom name="station_start_top" type="cylinder" pos="0 0 0.222" size="0.082 0.005" rgba="0.22 0.65 0.95 0.9" contype="0" conaffinity="0"/>
      </body>
      <body name="station_goal" pos="0.54 0.34 0.22">
        <geom name="station_goal_col" type="cylinder" size="0.08 0.22" rgba="0.18 0.25 0.34 1" contype="0" conaffinity="0"/>
        <geom name="station_goal_top" type="cylinder" pos="0 0 0.222" size="0.082 0.005" rgba="0.12 0.85 0.52 0.9" contype="0" conaffinity="0"/>
      </body>`;
  } else {
    // Scenario 3: Unknown-Friction Robot Curling (Finger-assisted impulse push)
    const targetX = 0.62 + disturbance.targetDistance;
    endEffectorXml = `
      ${handXml}
      <body name="ee_tool" pos="0.05 0 0">
        <site name="ee_site" pos="0.045 0 0" size="0.012" rgba="0.1 0.95 0.55 1"/>
      </body>`;

    const surfRgba =
      disturbance.frictionMu < 0.16
        ? '0.16 0.36 0.48 1'
        : disturbance.frictionMu < 0.38
          ? '0.28 0.24 0.20 1'
          : '0.16 0.17 0.20 1';

    worldObjectsXml = `
      <!-- Curling Table -->
      <body name="curling_table" pos="1.45 0 0.15">
        <geom name="table_deck" type="box" pos="0 0 0.13" size="1.05 0.36 0.02" rgba="${surfRgba}" contype="0" conaffinity="0"/>
        <geom name="table_leg_1" type="cylinder" pos="-0.95 -0.28 0" size="0.03 0.15" rgba="0.16 0.2 0.26 1" contype="0" conaffinity="0"/>
        <geom name="table_leg_2" type="cylinder" pos="-0.95  0.28 0" size="0.03 0.15" rgba="0.16 0.2 0.26 1" contype="0" conaffinity="0"/>
        <geom name="table_leg_3" type="cylinder" pos=" 0.95 -0.28 0" size="0.03 0.15" rgba="0.16 0.2 0.26 1" contype="0" conaffinity="0"/>
        <geom name="table_leg_4" type="cylinder" pos=" 0.95  0.28 0" size="0.03 0.15" rgba="0.16 0.2 0.26 1" contype="0" conaffinity="0"/>
        <geom name="table_rail_l" type="box" pos="0 0.365 0.155" size="1.05 0.015 0.02" rgba="0.32 0.38 0.48 1" contype="0" conaffinity="0"/>
        <geom name="table_rail_r" type="box" pos="0 -0.365 0.155" size="1.05 0.015 0.02" rgba="0.32 0.38 0.48 1" contype="0" conaffinity="0"/>
      </body>
      <!-- Target Bullseye Rings -->
      <geom name="target_ring_outer" type="cylinder" pos="${targetX.toFixed(3)} 0 0.302" size="0.20 0.002" rgba="0.14 0.45 0.85 0.85" contype="0" conaffinity="0"/>
      <geom name="target_ring_mid" type="cylinder" pos="${targetX.toFixed(3)} 0 0.303" size="0.12 0.002" rgba="0.92 0.94 0.97 0.92" contype="0" conaffinity="0"/>
      <geom name="target_ring_center" type="cylinder" pos="${targetX.toFixed(3)} 0 0.304" size="0.05 0.002" rgba="0.94 0.25 0.25 0.98" contype="0" conaffinity="0"/>
      <!-- Sliding Curling Puck -->
      <body name="curling_puck" pos="0.62 0 0.322">
        <joint name="puck_x" type="slide" axis="1 0 0" armature="0" damping="0"/>
        <joint name="puck_y" type="slide" axis="0 1 0" armature="0" damping="0"/>
        <geom name="puck_body" type="cylinder" size="0.048 0.020" mass="0.35" rgba="0.95 0.72 0.12 1" contype="0" conaffinity="0"/>
        <geom name="puck_handle" type="cylinder" pos="0 0 0.024" size="0.018 0.008" mass="0.02" rgba="0.16 0.22 0.30 1" contype="0" conaffinity="0"/>
      </body>`;
  }

  return `
<mujoco model="digital_dna_ur5e_18dof_${scenario}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>

  <default>
    <geom condim="3" friction="0.6 0.005 0.0001"/>
    <default class="arm_joint">
      <joint armature="0.08" damping="0.45"/>
    </default>
    <default class="hand_joint">
      <joint armature="0.006" damping="0.10"/>
    </default>
  </default>

  <worldbody>
    <light pos="1.5 -1.5 3.5" dir="-0.3 0.3 -1" diffuse="0.9 0.9 0.95"/>
    <geom name="floor" type="plane" size="5 5 0.05" rgba="0.08 0.10 0.14 1" contype="1" conaffinity="1"/>

    <!-- 6-DoF UR5e-class Cobot Arm + 12-DoF 4-Finger Dexterous Hand = 18 Actuated DoFs -->
    <body name="base_pedestal" pos="0 0 0">
      <geom name="base_mount" type="cylinder" pos="0 0 0.08" size="0.095 0.08" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0"/>

      <body name="shoulder_link" pos="0 0 0.1625">
        <joint name="shoulder_pan" class="arm_joint" type="hinge" axis="0 0 1" range="-3.1416 3.1416"/>
        <geom name="shoulder_cyl" type="cylinder" size="0.068 0.065" rgba="0.22 0.27 0.35 1" mass="3.7" contype="0" conaffinity="0"/>
        <geom name="shoulder_ring" type="cylinder" pos="0 0 0.062" size="0.071 0.008" rgba="0.22 0.68 0.96 1" mass="0.05" contype="0" conaffinity="0"/>

        <body name="upper_arm_link" pos="0 0.105 0">
          <joint name="shoulder_lift" class="arm_joint" type="hinge" axis="0 1 0" range="-3.1416 3.1416"/>
          <geom name="upper_arm_joint" type="cylinder" euler="1.5708 0 0" size="0.062 0.055" rgba="0.20 0.25 0.32 1" mass="1.0" contype="0" conaffinity="0"/>
          <geom name="upper_arm_tube" type="capsule" fromto="0 0 0 0 0 0.425" size="0.044" rgba="0.76 0.81 0.88 1" mass="3.39" contype="0" conaffinity="0"/>

          <body name="forearm_link" pos="0 -0.092 0.425">
            <joint name="elbow" class="arm_joint" type="hinge" axis="0 1 0" range="-2.95 2.95"/>
            <geom name="elbow_joint" type="cylinder" euler="1.5708 0 0" size="0.052 0.048" rgba="0.20 0.25 0.32 1" mass="0.6" contype="0" conaffinity="0"/>
            <geom name="forearm_tube" type="capsule" fromto="0 0 0 0 0 0.392" size="0.036" rgba="0.76 0.81 0.88 1" mass="1.67" contype="0" conaffinity="0"/>

            <body name="wrist_1_link" pos="0 0.088 0.392">
              <joint name="wrist_1" class="arm_joint" type="hinge" axis="0 1 0" range="-3.1416 3.1416"/>
              <geom name="wrist_1_cyl" type="cylinder" euler="1.5708 0 0" size="0.040 0.042" rgba="0.24 0.30 0.38 1" mass="1.21" contype="0" conaffinity="0"/>
              <geom name="wrist_1_ring" type="cylinder" pos="0 0 0.042" size="0.041 0.006" rgba="0.22 0.68 0.96 1" mass="0.02" contype="0" conaffinity="0"/>

              <body name="wrist_2_link" pos="0 0 0.095">
                <joint name="wrist_2" class="arm_joint" type="hinge" axis="0 0 1" range="-3.1416 3.1416"/>
                <geom name="wrist_2_cyl" type="cylinder" size="0.038 0.042" rgba="0.24 0.30 0.38 1" mass="1.21" contype="0" conaffinity="0"/>

                <body name="wrist_3_link" pos="0 0 0.092">
                  <joint name="wrist_3" class="arm_joint" type="hinge" axis="1 0 0" range="-3.1416 3.1416"/>
                  <geom name="wrist_3_cyl" type="cylinder" euler="0 1.5708 0" size="0.035 0.032" rgba="0.30 0.36 0.46 1" mass="0.22" contype="0" conaffinity="0"/>
                  ${endEffectorXml}
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    ${worldObjectsXml}
  </worldbody>

  <actuator>
    <!-- 6 Arm Actuators -->
    <motor name="m_shoulder_pan"  joint="shoulder_pan"  ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_shoulder_lift" joint="shoulder_lift" ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_elbow"         joint="elbow"         ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_wrist_1"       joint="wrist_1"       ctrllimited="true" ctrlrange="-28 28"/>
    <motor name="m_wrist_2"       joint="wrist_2"       ctrllimited="true" ctrlrange="-28 28"/>
    <motor name="m_wrist_3"       joint="wrist_3"       ctrllimited="true" ctrlrange="-28 28"/>

    <!-- 15 Human-Like 5-Finger Dexterous Robotic Hand Actuators (5 Fingers x 3 Joints = 71.4% of 21 actuators) -->
    <motor name="m_thumb_abd"  joint="thumb_abd"  ctrllimited="true" ctrlrange="-4.5 4.5"/>
    <motor name="m_thumb_mcp"  joint="thumb_mcp"  ctrllimited="true" ctrlrange="-4.5 4.5"/>
    <motor name="m_thumb_pip"  joint="thumb_pip"  ctrllimited="true" ctrlrange="-3.5 3.5"/>
    <motor name="m_index_mcp"  joint="index_mcp"  ctrllimited="true" ctrlrange="-4.5 4.5"/>
    <motor name="m_index_pip"  joint="index_pip"  ctrllimited="true" ctrlrange="-3.5 3.5"/>
    <motor name="m_index_dip"  joint="index_dip"  ctrllimited="true" ctrlrange="-2.8 2.8"/>
    <motor name="m_middle_mcp" joint="middle_mcp" ctrllimited="true" ctrlrange="-4.5 4.5"/>
    <motor name="m_middle_pip" joint="middle_pip" ctrllimited="true" ctrlrange="-3.5 3.5"/>
    <motor name="m_middle_dip" joint="middle_dip" ctrllimited="true" ctrlrange="-2.8 2.8"/>
    <motor name="m_ring_mcp"   joint="ring_mcp"   ctrllimited="true" ctrlrange="-4.5 4.5"/>
    <motor name="m_ring_pip"   joint="ring_pip"   ctrllimited="true" ctrlrange="-3.5 3.5"/>
    <motor name="m_ring_dip"   joint="ring_dip"   ctrllimited="true" ctrlrange="-2.8 2.8"/>
    <motor name="m_pinky_mcp"  joint="pinky_mcp"  ctrllimited="true" ctrlrange="-4.0 4.0"/>
    <motor name="m_pinky_pip"  joint="pinky_pip"  ctrllimited="true" ctrlrange="-3.2 3.2"/>
    <motor name="m_pinky_dip"  joint="pinky_dip"  ctrllimited="true" ctrlrange="-2.5 2.5"/>
  </actuator>
</mujoco>`.trim();
}
