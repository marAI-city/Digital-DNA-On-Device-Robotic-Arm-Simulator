import type { MainModule, MjData, MjModel } from 'mujoco-js';

let cachedMujocoPromise: Promise<MainModule> | null = null;
let vfsMounted = false;

/**
 * Loads MuJoCo WASM reliably in:
 *  - Vite dev server
 *  - Vite production build & GitHub Pages subpath (`base: './'`)
 *  - Node.js / Vitest headless verification
 */
export async function loadMujocoRuntime(): Promise<MainModule> {
  if (cachedMujocoPromise) return cachedMujocoPromise;

  cachedMujocoPromise = (async () => {
    let loader: () => Promise<MainModule>;

    if (typeof window === 'undefined') {
      // Node.js / Vitest environment (dynamic string prevents Vite/Rollup duplicating the 11MB WASM bundle)
      const pkg = 'mujoco-js';
      const mod = await import(/* @vite-ignore */ pkg);
      loader = mod.default as unknown as () => Promise<MainModule>;
    } else {
      // Browser environment: resolve relative to page base URL so GitHub Pages subpath never 404s
      const assetUrl = new URL('./mujoco/mujoco_wasm.js', window.location.href).href;
      const mod = await import(/* @vite-ignore */ assetUrl);
      loader = mod.default as () => Promise<MainModule>;
    }

    const mj = await loader();
    if (!vfsMounted) {
      try {
        mj.FS.mkdir('/working');
      } catch {
        // already exists
      }
      try {
        mj.FS.mount(mj.MEMFS, { root: '.' }, '/working');
      } catch {
        // already mounted
      }
      vfsMounted = true;
    }
    return mj;
  })();

  return cachedMujocoPromise;
}

export interface GeomDescriptor {
  id: number;
  name: string;
  type: number;
  size: [number, number, number];
  rgba: [number, number, number, number];
}

export interface PhysicsMetricsState {
  mechanicalEnergyJ: number;
  armEnergyJ: number;
  handEnergyJ: number;
  jerkIntegral: number;
  peakImpactN: number;
  currentImpactN: number;
  stepCount: number;
  simTime: number;
}

/**
 * High-frequency (500 Hz) MuJoCo WASM physics engine wrapper for the 18-DoF Arm (6) + Dexterous Hand (12),
 * with separated arm/hand mechanical energy integration, jerk tracking, contact logging, and exact geometric Jacobian.
 */
export class MujocoEngine {
  public mj!: MainModule;
  public model: MjModel | null = null;
  public data: MjData | null = null;

  public readonly dt = 0.002; // 500 Hz
  public readonly armDofCount = 6;
  public readonly handDofCount = 12;
  public readonly totalActuatedDofs = 18;
  public eeSiteId = -1;

  private prevQacc = new Float64Array(18);
  private contactForceBuf = new Float64Array(6);

  public metrics: PhysicsMetricsState = {
    mechanicalEnergyJ: 0,
    armEnergyJ: 0,
    handEnergyJ: 0,
    jerkIntegral: 0,
    peakImpactN: 0,
    currentImpactN: 0,
    stepCount: 0,
    simTime: 0
  };

  async init(): Promise<void> {
    this.mj = await loadMujocoRuntime();
  }

  loadXml(xml: string, filename = 'scene.xml'): void {
    this.disposeModel();
    const path = `/working/${filename}`;
    this.mj.FS.writeFile(path, xml);
    const model = this.mj.MjModel.loadFromXML(path);
    if (!model) {
      throw new Error(`MuJoCo failed to compile MJCF XML (${filename})`);
    }
    const data = new this.mj.MjData(model);
    this.model = model;
    this.data = data;

    this.eeSiteId = this.getSiteId('ee_site');
    this.resetMetrics();
    this.mj.mj_forward(model, data);
  }

  disposeModel(): void {
    if (this.data) {
      this.data.delete();
      this.data = null;
    }
    if (this.model) {
      this.model.delete();
      this.model = null;
    }
  }

  resetData(): void {
    if (!this.model || !this.data) return;
    this.mj.mj_resetData(this.model, this.data);
    this.resetMetrics();
  }

  resetMetrics(): void {
    this.prevQacc.fill(0);
    this.metrics = {
      mechanicalEnergyJ: 0,
      armEnergyJ: 0,
      handEnergyJ: 0,
      jerkIntegral: 0,
      peakImpactN: 0,
      currentImpactN: 0,
      stepCount: 0,
      simTime: 0
    };
  }

  forward(): void {
    if (!this.model || !this.data) return;
    this.mj.mj_forward(this.model, this.data);
  }

  setArmQpos(q: readonly number[]): void {
    if (!this.data) return;
    for (let i = 0; i < Math.min(6, q.length); i++) {
      this.data.qpos[i] = q[i];
      this.data.qvel[i] = 0;
    }
  }

  setHandQpos(q: readonly number[]): void {
    if (!this.data) return;
    for (let i = 0; i < Math.min(12, q.length); i++) {
      this.data.qpos[6 + i] = q[i];
      this.data.qvel[6 + i] = 0;
    }
  }

  setArmTorques(torques: Float64Array | readonly number[]): void {
    if (!this.data) return;
    const limits = [150, 150, 150, 28, 28, 28];
    for (let i = 0; i < 6; i++) {
      const t = torques[i] ?? 0;
      const lim = limits[i];
      this.data.ctrl[i] = Math.max(-lim, Math.min(lim, Number.isFinite(t) ? t : 0));
    }
  }

  setHandTorques(torques: Float64Array | readonly number[]): void {
    if (!this.data) return;
    const limits = [3.5, 3.5, 2.5, 3.5, 2.5, 2.0, 3.5, 2.5, 2.0, 3.5, 2.5, 2.0];
    for (let i = 0; i < 12; i++) {
      const t = torques[i] ?? 0;
      const lim = limits[i];
      this.data.ctrl[6 + i] = Math.max(-lim, Math.min(lim, Number.isFinite(t) ? t : 0));
    }
  }

  clearExternalForces(): void {
    if (!this.data) return;
    this.data.xfrc_applied.fill(0);
  }

  addBodyWorldForce(bodyId: number, fx: number, fy: number, fz: number): void {
    if (!this.data || bodyId < 0) return;
    const idx = bodyId * 6;
    this.data.xfrc_applied[idx] += fx;
    this.data.xfrc_applied[idx + 1] += fy;
    this.data.xfrc_applied[idx + 2] += fz;
  }

  step(): void {
    if (!this.model || !this.data) return;
    this.mj.mj_step(this.model, this.data);

    // 1. Mechanical energy integration across all 18 DoFs (6 Arm + 12 Dexterous Hand)
    let armPower = 0;
    let handPower = 0;
    let jerkSq = 0;
    for (let i = 0; i < 18; i++) {
      const tau = this.data.qfrc_actuator[i];
      const qd = this.data.qvel[i];
      const p = Math.abs(tau * qd);
      if (i < 6) armPower += p;
      else handPower += p;

      const qa = this.data.qacc[i];
      if (this.metrics.stepCount > 0) {
        const j = (qa - this.prevQacc[i]) / this.dt;
        jerkSq += (i < 6 ? 1.0 : 0.08) * j * j;
      }
      this.prevQacc[i] = qa;
    }
    this.metrics.armEnergyJ += armPower * this.dt;
    this.metrics.handEnergyJ += handPower * this.dt;
    this.metrics.mechanicalEnergyJ = this.metrics.armEnergyJ + this.metrics.handEnergyJ;
    this.metrics.jerkIntegral += jerkSq * this.dt;

    // 2. Contact / impact force logging (ignore floor contacts unless needed; capture max contact norm)
    let maxContactForce = 0;
    const ncon = this.data.ncon;
    if (ncon > 0) {
      for (let c = 0; c < ncon; c++) {
        this.contactForceBuf.fill(0);
        try {
          this.mj.mj_contactForce(this.model, this.data, c, this.contactForceBuf);
          const fn = Math.hypot(
            this.contactForceBuf[0],
            this.contactForceBuf[1],
            this.contactForceBuf[2]
          );
          if (fn > maxContactForce) maxContactForce = fn;
        } catch {
          // ignore if contact index unavailable
        }
      }
    }
    this.metrics.currentImpactN = maxContactForce;
    if (maxContactForce > this.metrics.peakImpactN) {
      this.metrics.peakImpactN = maxContactForce;
    }

    this.metrics.stepCount += 1;
    this.metrics.simTime = this.data.time;
  }

  getBodyId(name: string): number {
    if (!this.model) return -1;
    return this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_BODY.value, name);
  }

  getJointId(name: string): number {
    if (!this.model) return -1;
    return this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_JOINT.value, name);
  }

  getSiteId(name: string): number {
    if (!this.model) return -1;
    return this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_SITE.value, name);
  }

  getGeomId(name: string): number {
    if (!this.model) return -1;
    return this.mj.mj_name2id(this.model, this.mj.mjtObj.mjOBJ_GEOM.value, name);
  }

  getJointQposAdr(jointName: string): number {
    if (!this.model) return -1;
    const id = this.getJointId(jointName);
    return id >= 0 ? this.model.jnt_qposadr[id] : -1;
  }

  getJointDofAdr(jointName: string): number {
    if (!this.model) return -1;
    const id = this.getJointId(jointName);
    return id >= 0 ? this.model.jnt_dofadr[id] : -1;
  }

  getEndEffectorPos(): [number, number, number] {
    if (!this.data || this.eeSiteId < 0) return [0, 0, 0];
    const o = this.eeSiteId * 3;
    return [this.data.site_xpos[o], this.data.site_xpos[o + 1], this.data.site_xpos[o + 2]];
  }

  getEndEffectorMat(): Float64Array {
    if (!this.data || this.eeSiteId < 0) return new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
    const o = this.eeSiteId * 9;
    return this.data.site_xmat.slice(o, o + 9);
  }

  /**
   * Computes exact 3x6 translational and 3x6 rotational geometric Jacobian for the 6 revolute arm joints
   * directly from MuJoCo's world-frame joint anchors (`xanchor`), axes (`xaxis`), and `site_xpos`:
   *   J_p[:, i] = axis_i x (p_ee - anchor_i),  J_r[:, i] = axis_i
   * Avoids Emscripten typed-array copy-in limitations and runs in < 0.001 ms.
   */
  getEndEffectorJacobian(): {
    jacP: Float64Array;
    jacR: Float64Array;
    eeVel: [number, number, number];
  } {
    const jacP = new Float64Array(18);
    const jacR = new Float64Array(18);
    const eeVel: [number, number, number] = [0, 0, 0];
    if (!this.model || !this.data || this.eeSiteId < 0) {
      return { jacP, jacR, eeVel };
    }

    const sOff = this.eeSiteId * 3;
    const ex = this.data.site_xpos[sOff];
    const ey = this.data.site_xpos[sOff + 1];
    const ez = this.data.site_xpos[sOff + 2];
    const xanchor = this.data.xanchor;
    const xaxis = this.data.xaxis;
    const qvel = this.data.qvel;

    for (let col = 0; col < 6; col++) {
      const o = col * 3;
      const ax = xaxis[o];
      const ay = xaxis[o + 1];
      const az = xaxis[o + 2];

      const rx = ex - xanchor[o];
      const ry = ey - xanchor[o + 1];
      const rz = ez - xanchor[o + 2];

      // axis x (p_ee - anchor)
      const jx = ay * rz - az * ry;
      const jy = az * rx - ax * rz;
      const jz = ax * ry - ay * rx;

      jacP[col] = jx;
      jacP[6 + col] = jy;
      jacP[12 + col] = jz;

      jacR[col] = ax;
      jacR[6 + col] = ay;
      jacR[12 + col] = az;

      const qd = qvel[col];
      eeVel[0] += jx * qd;
      eeVel[1] += jy * qd;
      eeVel[2] += jz * qd;
    }

    return { jacP, jacR, eeVel };
  }

  getGeomDescriptors(): GeomDescriptor[] {
    if (!this.model) return [];
    const list: GeomDescriptor[] = [];
    for (let i = 0; i < this.model.ngeom; i++) {
      const name = this.mj.mj_id2name(this.model, this.mj.mjtObj.mjOBJ_GEOM.value, i) || `geom_${i}`;
      list.push({
        id: i,
        name,
        type: this.model.geom_type[i],
        size: [
          this.model.geom_size[i * 3],
          this.model.geom_size[i * 3 + 1],
          this.model.geom_size[i * 3 + 2]
        ],
        rgba: [
          this.model.geom_rgba[i * 4],
          this.model.geom_rgba[i * 4 + 1],
          this.model.geom_rgba[i * 4 + 2],
          this.model.geom_rgba[i * 4 + 3]
        ]
      });
    }
    return list;
  }

  getArmState(): { q: Float64Array; qd: Float64Array; qfrcBias: Float64Array } {
    const q = new Float64Array(6);
    const qd = new Float64Array(6);
    const qfrcBias = new Float64Array(6);
    if (!this.data) return { q, qd, qfrcBias };
    for (let i = 0; i < 6; i++) {
      q[i] = this.data.qpos[i];
      qd[i] = this.data.qvel[i];
      qfrcBias[i] = this.data.qfrc_bias[i];
    }
    return { q, qd, qfrcBias };
  }

  getHandState(): { handQ: Float64Array; handQd: Float64Array; handQfrcBias: Float64Array } {
    const handQ = new Float64Array(12);
    const handQd = new Float64Array(12);
    const handQfrcBias = new Float64Array(12);
    if (!this.data) return { handQ, handQd, handQfrcBias };
    for (let i = 0; i < 12; i++) {
      handQ[i] = this.data.qpos[6 + i];
      handQd[i] = this.data.qvel[6 + i];
      handQfrcBias[i] = this.data.qfrc_bias[6 + i];
    }
    return { handQ, handQd, handQfrcBias };
  }
}
