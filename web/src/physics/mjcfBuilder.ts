import type { DisturbanceParams, ScenarioId } from '../types';

export interface MjcfBuildOptions {
  scenario: ScenarioId;
  disturbance: DisturbanceParams;
}

/**
 * Generates a self-contained MuJoCo MJCF XML for a 6-DoF UR5e-class cobot arm
 * using only primitive geometries (capsules, cylinders, spheres, boxes) — zero external STL dependencies.
 */
export function buildScenarioMjcf(opts: MjcfBuildOptions): string {
  const { scenario, disturbance } = opts;

  const basePayloadKg = 0.45;
  const truePayloadKg =
    scenario === 'slosh_cup'
      ? Math.max(0.2, basePayloadKg * disturbance.payloadMultiplier)
      : 0.1;

  // Equivalent mechanical pendulum mass (~35% of liquid participates in first slosh mode)
  const sloshBobMass = Math.max(0.08, truePayloadKg * 0.35);
  const rigidCupMass = Math.max(0.15, truePayloadKg * 0.65);
  const sloshDamp = Math.max(0.008, disturbance.sloshDamping * 0.06);

  let endEffectorXml = '';
  let worldObjectsXml = '';

  if (scenario === 'baseball') {
    const solrefStiff = Math.max(0.004, 0.015 * (1.1 - disturbance.ballRestitution * 0.7));
    endEffectorXml = `
      <body name="ee_tool" pos="0.03 0 0">
        <geom name="ee_hub" type="cylinder" size="0.04 0.018" euler="0 1.5708 0" rgba="0.2 0.25 0.33 1" mass="0.18" contype="0" conaffinity="0"/>
        <geom name="ee_paddle" type="cylinder" pos="0.025 0 0" size="0.115 0.016" euler="0 1.5708 0"
              rgba="0.18 0.72 0.96 0.92" mass="0.22"
              solref="${solrefStiff.toFixed(4)} 0.22" solimp="0.92 0.96 0.001"
              contype="1" conaffinity="1"/>
        <geom name="ee_paddle_rim" type="cylinder" pos="0.028 0 0" size="0.045 0.017" euler="0 1.5708 0"
              rgba="0.98 0.45 0.12 0.95" mass="0.02" contype="0" conaffinity="0"/>
        <site name="ee_site" pos="0.035 0 0" size="0.012" rgba="0.1 0.95 0.55 1"/>
      </body>`;

    worldObjectsXml = `
      <!-- Baseball launcher pedestal -->
      <body name="launcher" pos="2.55 0 0.78">
        <geom name="launcher_stand" type="cylinder" pos="0 0 -0.39" size="0.06 0.39" rgba="0.22 0.26 0.32 1" contype="0" conaffinity="0"/>
        <geom name="launcher_barrel" type="cylinder" pos="-0.08 0 0.10" euler="0 1.5708 0" size="0.055 0.14" rgba="0.34 0.42 0.52 1" contype="0" conaffinity="0"/>
      </body>
      <!-- Catch zone floor indicator -->
      <geom name="catch_zone_pad" type="cylinder" pos="0.56 0 0.003" size="0.38 0.003" rgba="0.12 0.35 0.52 0.55" contype="0" conaffinity="0"/>
      <!-- Flying Baseball -->
      <body name="baseball" pos="2.42 0 0.88">
        <joint name="baseball_free" type="free" armature="0" damping="0"/>
        <geom name="baseball_geom" type="sphere" size="0.039" mass="0.145"
              rgba="0.98 0.55 0.15 1"
              solref="${solrefStiff.toFixed(4)} 0.20" solimp="0.92 0.97 0.001"
              friction="0.45 0.01 0.001" contype="1" conaffinity="1"/>
      </body>`;
  } else if (scenario === 'slosh_cup') {
    // 2-DoF Equivalent Mechanical Pendulum inside a transparent cup — zero fluid particles!
    endEffectorXml = `
      <body name="ee_tool" pos="0.04 0 0">
        <geom name="cup_mount" type="cylinder" pos="0 0 -0.02" size="0.042 0.015" rgba="0.24 0.28 0.36 1" mass="0.12" contype="0" conaffinity="0"/>
        <!-- Transparent cup outer visual (non-colliding) carrying rigid portion of unknown payload mass -->
        <geom name="cup_base" type="cylinder" pos="0.04 0 0.0" size="0.056 0.008" rgba="0.72 0.84 0.96 0.65" mass="${rigidCupMass.toFixed(4)}" contype="0" conaffinity="0"/>
        <geom name="cup_wall" type="cylinder" pos="0.04 0 0.062" size="0.056 0.058" rgba="0.78 0.90 1.0 0.24" mass="0.04" contype="0" conaffinity="0"/>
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
    // Scenario 3: Unknown-Friction Robot Curling
    const targetX = 0.62 + disturbance.targetDistance;
    endEffectorXml = `
      <body name="ee_tool" pos="0.03 0 0">
        <geom name="ee_striker_arm" type="cylinder" pos="0.02 0 0" euler="0 1.5708 0" size="0.028 0.03" rgba="0.24 0.28 0.36 1" mass="0.15" contype="0" conaffinity="0"/>
        <geom name="ee_striker" type="box" pos="0.055 0 0" size="0.018 0.055 0.026"
              rgba="0.96 0.45 0.14 0.95" mass="0.28" contype="0" conaffinity="0"/>
        <site name="ee_site" pos="0.068 0 0" size="0.012" rgba="0.1 0.95 0.55 1"/>
      </body>`;

    // Surface tint changes subtly with friction regime (Ice -> cyan tint, Wood -> warm slate, Rubber -> dark charcoal)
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
      <!-- Sliding Curling Puck (planar 2-DoF slide for exact Coulomb friction control) -->
      <body name="curling_puck" pos="0.62 0 0.322">
        <joint name="puck_x" type="slide" axis="1 0 0" armature="0" damping="0"/>
        <joint name="puck_y" type="slide" axis="0 1 0" armature="0" damping="0"/>
        <geom name="puck_body" type="cylinder" size="0.048 0.020" mass="0.35" rgba="0.95 0.72 0.12 1" contype="0" conaffinity="0"/>
        <geom name="puck_handle" type="cylinder" pos="0 0 0.024" size="0.018 0.008" mass="0.02" rgba="0.16 0.22 0.30 1" contype="0" conaffinity="0"/>
      </body>`;
  }

  return `
<mujoco model="digital_dna_ur5e_${scenario}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="RK4"/>

  <default>
    <geom condim="3" friction="0.6 0.005 0.0001"/>
    <default class="arm_joint">
      <joint armature="0.08" damping="0.45"/>
    </default>
  </default>

  <worldbody>
    <light pos="1.5 -1.5 3.5" dir="-0.3 0.3 -1" diffuse="0.9 0.9 0.95"/>
    <geom name="floor" type="plane" size="5 5 0.05" rgba="0.08 0.10 0.14 1" contype="1" conaffinity="1"/>

    <!-- 6-DoF UR5e-class Cobot Arm (Primitive Capsules & Cylinders only) -->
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
    <motor name="m_shoulder_pan"  joint="shoulder_pan"  ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_shoulder_lift" joint="shoulder_lift" ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_elbow"         joint="elbow"         ctrllimited="true" ctrlrange="-150 150"/>
    <motor name="m_wrist_1"       joint="wrist_1"       ctrllimited="true" ctrlrange="-28 28"/>
    <motor name="m_wrist_2"       joint="wrist_2"       ctrllimited="true" ctrlrange="-28 28"/>
    <motor name="m_wrist_3"       joint="wrist_3"       ctrllimited="true" ctrlrange="-28 28"/>
  </actuator>
</mujoco>`.trim();
}
