import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { MujocoEngine } from '../physics/mujocoEngine';
import type { RenderTelemetryOverlay, ScenarioId } from '../types';

export type CameraPreset = 'overview' | 'closeup' | 'side';

// MuJoCo mjtGeom enum numeric values
const MJGEOM_PLANE = 0;
const MJGEOM_SPHERE = 2;
const MJGEOM_CAPSULE = 3;
const MJGEOM_CYLINDER = 5;
const MJGEOM_BOX = 6;

/**
 * Three.js 3D renderer synced directly to MuJoCo WASM geom transforms (Z-up unified frame).
 * Renders:
 *  - All MuJoCo arm capsules, joints, tools, balls, pucks, tables
 *  - Dashed grey predicted trajectory vs. solid orange actual trajectory
 *  - Transparent cup with live tilted cyan liquid-surface disc (red flash on spill)
 *  - Contact / impact highlight rings
 */
export class SceneRenderer {
  public readonly scene: THREE.Scene;
  public readonly camera: THREE.PerspectiveCamera;
  public readonly renderer: THREE.WebGLRenderer;
  public readonly controls: OrbitControls;

  private container: HTMLElement;
  private geomMeshes: Map<number, THREE.Mesh> = new Map();
  private geomGroup: THREE.Group;

  // Dynamic overlays
  private predictedLine: THREE.Line;
  private actualLine: THREE.Line;
  private impactRing: THREE.Mesh;
  private liquidDisc: THREE.Mesh;
  private liquidMat: THREE.MeshStandardMaterial;
  private targetMarker: THREE.Mesh;

  private activeCameraPreset: CameraPreset = 'overview';
  private activeScenario: ScenarioId = 'baseball';
  private readonly isLight: boolean;
  private resizeObserver: ResizeObserver;

  private tmpMat4 = new THREE.Matrix4();
  private tmpPos = new THREE.Vector3();
  private tmpQuat = new THREE.Quaternion();
  private tmpScale = new THREE.Vector3(1, 1, 1);

  constructor(container: HTMLElement) {
    this.container = container;
    const isLight = typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('theme') === 'light';
    this.isLight = isLight;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(isLight ? '#f4f7fb' : '#090e18');
    this.scene.fog = new THREE.Fog(isLight ? '#f4f7fb' : '#090e18', 7.0, 18);

    const w = Math.max(320, container.clientWidth);
    const h = Math.max(240, container.clientHeight);
    this.camera = new THREE.PerspectiveCamera(44, w / h, 0.05, 40);
    this.camera.up.set(0, 0, 1); // Unified Z-up frame matching MuJoCo!

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.495;

    // Engineering studio lighting
    const hemi = new THREE.HemisphereLight(isLight ? '#ffffff' : '#c8e4ff', isLight ? '#cbd5e1' : '#1b2434', isLight ? 1.15 : 0.85);
    hemi.position.set(0, 0, 5);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight('#ffffff', isLight ? 1.45 : 1.35);
    keyLight.position.set(2.2, -2.4, 3.8);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 12;
    keyLight.shadow.camera.left = -2.5;
    keyLight.shadow.camera.right = 3.2;
    keyLight.shadow.camera.top = 2.5;
    keyLight.shadow.camera.bottom = -2.5;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(isLight ? '#64748b' : '#38bdf8', isLight ? 0.45 : 0.55);
    rimLight.position.set(-2.5, 2.2, 2.0);
    this.scene.add(rimLight);

    // Subtle workstation floor grid (Z-up -> rotate GridHelper from XZ to XY)
    const grid = new THREE.GridHelper(6, 30, isLight ? '#94a3b8' : '#1e3a5f', isLight ? '#dbe3ee' : '#132033');
    grid.rotation.x = Math.PI / 2;
    grid.position.set(0.8, 0, 0.002);
    this.scene.add(grid);

    this.geomGroup = new THREE.Group();
    this.scene.add(this.geomGroup);

    // Dashed grey predicted trajectory line
    const predGeo = new THREE.BufferGeometry();
    const predMat = new THREE.LineDashedMaterial({
      color: '#94a3b8',
      dashSize: 0.06,
      gapSize: 0.04,
      transparent: true,
      opacity: 0.85
    });
    this.predictedLine = new THREE.Line(predGeo, predMat);
    this.scene.add(this.predictedLine);

    // Solid orange actual trajectory line
    const actGeo = new THREE.BufferGeometry();
    const actMat = new THREE.LineBasicMaterial({ color: '#f97316', linewidth: 2 });
    this.actualLine = new THREE.Line(actGeo, actMat);
    this.scene.add(this.actualLine);

    // Contact / impact highlight ring
    const ringGeo = new THREE.RingGeometry(0.055, 0.095, 32);
    const ringMat = new THREE.MeshBasicMaterial({
      color: '#f97316',
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0
    });
    this.impactRing = new THREE.Mesh(ringGeo, ringMat);
    this.impactRing.visible = false;
    this.scene.add(this.impactRing);

    // Live tilted cyan liquid-surface disc inside transparent cup (Scenario 2)
    const discGeo = new THREE.CylinderGeometry(0.049, 0.049, 0.01, 28);
    discGeo.rotateX(Math.PI / 2); // Align cylinder axis to +Z
    this.liquidMat = new THREE.MeshStandardMaterial({
      color: '#22d3ee',
      emissive: '#0891b2',
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.82,
      roughness: 0.15,
      metalness: 0.1
    });
    this.liquidDisc = new THREE.Mesh(discGeo, this.liquidMat);
    this.liquidDisc.visible = false;
    this.scene.add(this.liquidDisc);

    // Subtle glowing desired-EE indicator sphere
    const markerGeo = new THREE.SphereGeometry(0.018, 16, 16);
    const markerMat = new THREE.MeshBasicMaterial({
      color: '#10b981',
      transparent: true,
      opacity: 0.65
    });
    this.targetMarker = new THREE.Mesh(markerGeo, markerMat);
    this.scene.add(this.targetMarker);

    this.setCameraPreset('overview', 'baseball');

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(this.container);
  }

  handleResize(): void {
    const w = Math.max(320, this.container.clientWidth);
    const h = Math.max(240, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraPreset(preset: CameraPreset, scenario?: ScenarioId): void {
    this.activeCameraPreset = preset;
    if (scenario) this.activeScenario = scenario;

    if (preset === 'overview') {
      if (this.activeScenario === 'curling') {
        this.camera.position.set(1.15, -1.75, 1.35);
        this.controls.target.set(1.15, 0.0, 0.35);
      } else if (this.activeScenario === 'bin_sorting') {
        this.camera.position.set(1.48, -0.92, 1.02);
        this.controls.target.set(0.50, -0.10, 0.30);
      } else if (this.activeScenario === 'slosh_cup') {
        this.camera.position.set(1.45, -1.15, 1.05);
        this.controls.target.set(0.45, 0.0, 0.48);
      } else {
        this.camera.position.set(1.55, -1.95, 1.32);
        this.controls.target.set(0.95, 0.0, 0.58);
      }
    } else if (preset === 'closeup') {
      if (this.activeScenario === 'bin_sorting') {
        this.camera.position.set(1.18, -0.58, 0.78);
        this.controls.target.set(0.56, 0.01, 0.34);
      } else if (this.activeScenario === 'slosh_cup') {
        this.camera.position.set(1.05, -0.58, 0.72);
        this.controls.target.set(0.54, 0.0, 0.52);
      } else if (this.activeScenario === 'curling') {
        this.camera.position.set(1.1, -0.78, 0.62);
        this.controls.target.set(0.65, 0.0, 0.34);
      } else {
        this.camera.position.set(1.22, -0.88, 0.90);
        this.controls.target.set(0.58, 0.14, 0.70);
      }
    } else {
      // side view
      this.camera.position.set(1.05, -2.55, 0.78);
      this.controls.target.set(1.05, 0.0, 0.52);
    }
    this.controls.update();
  }

  rebuildFromEngine(engine: MujocoEngine, scenario: ScenarioId): void {
    this.activeScenario = scenario;
    for (const mesh of this.geomMeshes.values()) {
      mesh.geometry.dispose();
      (mesh.material as THREE.Material).dispose();
      this.geomGroup.remove(mesh);
    }
    this.geomMeshes.clear();

    const descs = engine.getGeomDescriptors();
    for (const d of descs) {
      let geometry: THREE.BufferGeometry;
      if (d.type === MJGEOM_PLANE) {
        geometry = new THREE.PlaneGeometry(12, 12);
      } else if (d.type === MJGEOM_SPHERE) {
        geometry = new THREE.SphereGeometry(d.size[0], 24, 18);
      } else if (d.type === MJGEOM_CAPSULE) {
        // MuJoCo capsule: size[0]=radius, size[1]=half-length of cylinder segment, along +Z
        geometry = new THREE.CapsuleGeometry(d.size[0], d.size[1] * 2, 10, 20);
        geometry.rotateX(Math.PI / 2);
      } else if (d.type === MJGEOM_CYLINDER) {
        // MuJoCo cylinder: size[0]=radius, size[1]=half-height, along +Z
        geometry = new THREE.CylinderGeometry(d.size[0], d.size[0], d.size[1] * 2, 26);
        geometry.rotateX(Math.PI / 2);
      } else if (d.type === MJGEOM_BOX) {
        geometry = new THREE.BoxGeometry(d.size[0] * 2, d.size[1] * 2, d.size[2] * 2);
      } else {
        geometry = new THREE.SphereGeometry(Math.max(0.02, d.size[0]), 16, 12);
      }

      const isTransparent = d.rgba[3] < 0.96 || d.name === 'cup_wall';
      const isCupWall = d.name === 'cup_wall';

      const color = this.isLight && d.type === MJGEOM_PLANE
        ? new THREE.Color('#eef2f7')
        : new THREE.Color(d.rgba[0], d.rgba[1], d.rgba[2]);
      const material = new THREE.MeshStandardMaterial({
        color,
        roughness: isCupWall ? 0.1 : d.type === MJGEOM_PLANE ? 0.92 : 0.36,
        metalness: isCupWall ? 0.05 : d.name.includes('tube') || d.name.includes('cyl') ? 0.48 : 0.15,
        transparent: isTransparent,
        opacity: isCupWall ? 0.24 : d.rgba[3],
        depthWrite: !isCupWall
      });

      const mesh = new THREE.Mesh(geometry, material);
      mesh.castShadow = d.type !== MJGEOM_PLANE && !isCupWall;
      mesh.receiveShadow = true;
      mesh.name = d.name;
      this.geomGroup.add(mesh);
      this.geomMeshes.set(d.id, mesh);
    }

    this.liquidDisc.visible = scenario === 'slosh_cup';
    this.setCameraPreset(this.activeCameraPreset, scenario);
  }

  private updateLinePoints(line: THREE.Line, pts: [number, number, number][], computeDash = false): void {
    if (pts.length < 2) {
      line.visible = false;
      return;
    }
    line.visible = true;
    const flat = new Float32Array(pts.length * 3);
    for (let i = 0; i < pts.length; i++) {
      flat[i * 3] = pts[i][0];
      flat[i * 3 + 1] = pts[i][1];
      flat[i * 3 + 2] = pts[i][2];
    }
    line.geometry.dispose();
    line.geometry = new THREE.BufferGeometry();
    line.geometry.setAttribute('position', new THREE.BufferAttribute(flat, 3));
    if (computeDash) {
      line.computeLineDistances();
    }
  }

  syncAndRender(engine: MujocoEngine, overlay: RenderTelemetryOverlay): void {
    if (engine.data && engine.model) {
      const xpos = engine.data.geom_xpos;
      const xmat = engine.data.geom_xmat;

      for (const [id, mesh] of this.geomMeshes.entries()) {
        const pOff = id * 3;
        const mOff = id * 9;
        this.tmpPos.set(xpos[pOff], xpos[pOff + 1], xpos[pOff + 2]);

        // MuJoCo geom_xmat is row-major 3x3 rotation matrix
        this.tmpMat4.set(
          xmat[mOff + 0], xmat[mOff + 1], xmat[mOff + 2], 0,
          xmat[mOff + 3], xmat[mOff + 4], xmat[mOff + 5], 0,
          xmat[mOff + 6], xmat[mOff + 7], xmat[mOff + 8], 0,
          0, 0, 0, 1
        );
        this.tmpQuat.setFromRotationMatrix(this.tmpMat4);
        mesh.position.copy(this.tmpPos);
        mesh.quaternion.copy(this.tmpQuat);
        mesh.scale.copy(this.tmpScale);
      }

      // Sync liquid-surface disc in Scenario 2 to cup position + equivalent-pendulum tilt
      if (this.activeScenario === 'slosh_cup') {
        const eePos = engine.getEndEffectorPos();
        const eeMat = engine.getEndEffectorMat();
        this.liquidDisc.visible = true;
        this.liquidDisc.position.set(eePos[0], eePos[1], eePos[2] + 0.01);

        this.tmpMat4.set(
          eeMat[0], eeMat[1], eeMat[2], 0,
          eeMat[3], eeMat[4], eeMat[5], 0,
          eeMat[6], eeMat[7], eeMat[8], 0,
          0, 0, 0, 1
        );
        const cupQuat = new THREE.Quaternion().setFromRotationMatrix(this.tmpMat4);
        const sloshEuler = new THREE.Euler(overlay.sloshAngles[0] * 1.15, overlay.sloshAngles[1] * 1.15, 0, 'XYZ');
        const sloshQuat = new THREE.Quaternion().setFromEuler(sloshEuler);
        this.liquidDisc.quaternion.copy(cupQuat).multiply(sloshQuat);

        if (overlay.sloshSpilling) {
          this.liquidMat.color.set('#ef4444');
          this.liquidMat.emissive.set('#b91c1c');
        } else {
          this.liquidMat.color.set('#22d3ee');
          this.liquidMat.emissive.set('#0891b2');
        }
      } else {
        this.liquidDisc.visible = false;
      }
    }

    // Update trajectories
    this.updateLinePoints(this.predictedLine, overlay.predictedArc, true);
    this.updateLinePoints(this.actualLine, overlay.actualArc, false);

    // Update desired end-effector target marker
    this.targetMarker.position.set(
      overlay.desiredEePos[0],
      overlay.desiredEePos[1],
      overlay.desiredEePos[2]
    );

    // Update contact / impact highlight ring
    if (overlay.impactRingPos && overlay.impactRingIntensity > 0.02) {
      this.impactRing.visible = true;
      this.impactRing.position.set(
        overlay.impactRingPos[0],
        overlay.impactRingPos[1],
        overlay.impactRingPos[2]
      );
      this.impactRing.lookAt(this.camera.position);
      const s = 1.0 + (1.0 - overlay.impactRingIntensity) * 1.5;
      this.impactRing.scale.set(s, s, s);
      (this.impactRing.material as THREE.MeshBasicMaterial).opacity = overlay.impactRingIntensity * 0.9;
    } else {
      this.impactRing.visible = false;
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  dispose(): void {
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.renderer.dispose();
  }
}
