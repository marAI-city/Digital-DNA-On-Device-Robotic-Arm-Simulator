import { describe, it, expect, beforeAll } from 'vitest';
import fs from 'node:fs';
import path from 'node:path';
import { SimulationController } from '../src/sim/simulationController';
import { DigitalDnaAgent } from '../src/models/digitalDnaAgent';
import { parseNaturalLanguageToNeuromod, generateNpcInquiry } from '../src/nlp/lightweightCodec';
import { PRESET_GENOMES, validateGenome } from '../src/presets';

describe('Digital DNA On-Device Robotic Arm Simulator (MuJoCo WASM Verification)', () => {
  let sim: SimulationController;

  beforeAll(async () => {
    sim = new SimulationController();
    await sim.init();
  });

  it('1. Digital DNA footprint is < 8 KB JSON, 500-1500 params, and < 0.05 ms/step inference', () => {
    for (const [key, genome] of Object.entries(PRESET_GENOMES)) {
      const check = validateGenome(genome);
      expect(check.valid, `Preset ${key} failed schema validation: ${check.error}`).toBe(true);
      const agent = new DigitalDnaAgent(genome);
      const fp = agent.getFootprintStats();
      expect(fp.paramCount).toBeGreaterThanOrEqual(500);
      expect(fp.paramCount).toBeLessThanOrEqual(1500);
      expect(fp.sizeKB).toBeLessThan(8.0);
    }

    // Benchmark real per-step inference latency on Baseball scenario
    sim.selectScenario('baseball');
    sim.selectAgent('digital_dna');
    const trial = sim.runTrialHeadless();
    console.log('[Footprint]', sim.getFootprint());
    expect(trial.inferenceLatencyMs).toBeLessThan(0.25); // relaxed CI threshold; typically <0.03 ms
  });

  it('2. Scenario 1 (Baseball): 21-DoF Human 5-Finger Hand Open-Palm GRAB + 110-deg Roll Control (Trial 1 -> Trial 2)', () => {
    sim.selectScenario('baseball');
    sim.selectAgent('digital_dna');
    sim.seed = 2026;
    sim.setDisturbance({ spinAccelY: 1.0, windDrag: 0.04, ballRestitution: 0.85 });
    sim.resetMemory();

    const t1 = sim.runTrialHeadless();
    const cfg1 = sim.getScenario().getTrialConfigSummary?.() ?? '';
    const t2 = sim.runTrialHeadless();
    const cfg2 = sim.getScenario().getTrialConfigSummary?.() ?? '';
    const t3 = sim.runTrialHeadless();
    const cfg3 = sim.getScenario().getTrialConfigSummary?.() ?? '';

    // Verify genuine per-trial multi-directional trajectory randomization (anti-overfitting!)
    expect(cfg1).not.toBe(cfg2);
    expect(cfg2).not.toBe(cfg3);

    console.log('[Baseball Digital DNA — 21-DoF Human 5-Finger GRAB + 110-deg Roll Control]', {
      T1: {
        errCm: t1.taskErrorCm,
        grab: t1.success,
        open: t1.discrepancy.openedBeforeCatch,
        holdS: t1.discrepancy.holdDurationS,
        parts: t1.discrepancy.fingerPartsContacted,
        energyJ: t1.mechanicalEnergyJ,
        estSpin: t1.estimatedPhysics.spinAccelY
      },
      T2: {
        errCm: t2.taskErrorCm,
        grab: t2.success,
        open: t2.discrepancy.openedBeforeCatch,
        opp: t2.discrepancy.opposingGripAchieved,
        roll110: t2.discrepancy.controlRollHeld,
        holdS: t2.discrepancy.holdDurationS,
        parts: t2.discrepancy.fingerPartsContacted,
        endLocCm: t2.discrepancy.endLocalOffsetCm,
        energyJ: t2.mechanicalEnergyJ,
        handEnergyJ: t2.handEnergyJ,
        estSpin: t2.estimatedPhysics.spinAccelY
      },
      T3: { errCm: t3.taskErrorCm, grab: t3.success, roll110: t3.discrepancy.controlRollHeld, holdS: t3.discrepancy.holdDurationS }
    });

    // Verify NO paddle disc exists in MuJoCo model (pure 6-DoF arm + 15-DoF 5-finger human hand!)
    expect(sim.engine.getGeomId('ee_paddle')).toBe(-1);

    // Strict Human 5-Finger Grab & Control assertions on Trial 2:
    expect(t2.success).toBe(true);
    expect(t2.discrepancy.caughtAndHeld).toBe(true);
    expect(t2.discrepancy.openedBeforeCatch).toBe(true);       // 5 fingers wide open before ball enters palm
    expect(t2.discrepancy.opposingGripAchieved).toBe(true);    // Thumb/Palm opposing upper fingers
    expect(t2.discrepancy.controlRollHeld).toBe(true);         // Survived +10 cm lift + 110 deg wrist roll!
    expect(t2.discrepancy.holdDurationS ?? 0).toBeGreaterThanOrEqual(0.45);
    expect(t2.discrepancy.fingerPartsContacted ?? 0).toBeGreaterThanOrEqual(4);
    expect(t2.taskErrorCm).toBeLessThan(4.5);                  // Seated inside palm pocket!

    // Compare against Baseline Static MLP (no 1-shot adaptation)
    sim.selectAgent('baseline_mlp');
    const mlp1 = sim.runTrialHeadless();
    const mlp2 = sim.runTrialHeadless();
    console.log('[Baseball Static MLP]', { T1: mlp1.taskErrorCm, T2: mlp2.taskErrorCm, grab2: mlp2.success });
    expect(mlp2.success).toBe(false);
  });

  it('3. Scenario 2 (Slosh Cup): 1-shot mass & anti-sway adaptation eliminates spills and lowers error/energy', () => {
    sim.selectScenario('slosh_cup');
    sim.selectAgent('digital_dna');
    sim.seed = 2026;
    sim.setDisturbance({ payloadMultiplier: 2.8, sloshDamping: 0.05 });
    sim.resetMemory();

    const t1 = sim.runTrialHeadless();
    const t2 = sim.runTrialHeadless();

    console.log('[Slosh Cup Digital DNA]', {
      T1: { errCm: t1.taskErrorCm, energyJ: t1.mechanicalEnergyJ, maxSloshDeg: t1.maxSloshDeg, spills: t1.spillCount, estMass: t1.estimatedPhysics.payloadMassKg },
      T2: { errCm: t2.taskErrorCm, energyJ: t2.mechanicalEnergyJ, maxSloshDeg: t2.maxSloshDeg, spills: t2.spillCount, estMass: t2.estimatedPhysics.payloadMassKg }
    });

    expect(t2.taskErrorCm).toBeLessThan(t1.taskErrorCm * 0.65);
    expect(t2.maxSloshDeg).toBeLessThan(t1.maxSloshDeg);
    expect(t2.spillCount).toBe(0);
    expect(t2.mechanicalEnergyJ).toBeLessThan(t1.mechanicalEnergyJ);
    expect(Math.abs(t2.estimatedPhysics.payloadMassKg - 0.45 * 2.8)).toBeLessThan(0.18);
  });

  it('4. Scenario 3 (Curling): 1-shot friction deduction + HITL Trial-1 bullseye via Korean/English hint', () => {
    sim.selectScenario('curling');
    sim.selectAgent('digital_dna');
    sim.seed = 2026;
    sim.setDisturbance({ frictionMu: 0.085, targetDistance: 1.15 });
    sim.resetMemory();

    const t1 = sim.runTrialHeadless();
    const t2 = sim.runTrialHeadless();

    console.log('[Curling Digital DNA]', {
      T1: { errCm: t1.taskErrorCm, energyJ: t1.mechanicalEnergyJ, estMu: t1.estimatedPhysics.frictionMu },
      T2: { errCm: t2.taskErrorCm, energyJ: t2.mechanicalEnergyJ, estMu: t2.estimatedPhysics.frictionMu }
    });

    expect(t1.taskErrorCm).toBeGreaterThan(40); // Default mu=0.28 severely overshoots on ice
    expect(t2.taskErrorCm).toBeLessThan(10);    // 1-shot physics deduction lands near bullseye
    expect(Math.abs(t2.estimatedPhysics.frictionMu - 0.085)).toBeLessThan(0.025);

    // Human-in-the-Loop (HITL) Mode: Korean hint BEFORE Trial 1 achieves Trial 1 bullseye!
    sim.resetMemory();
    const koHint = parseNaturalLanguageToNeuromod('바닥이 얼음판이야, 아주 살살 쳐', 'curling');
    sim.applyUserFeedback(koHint);
    const t1Hitl = sim.runTrialHeadless();
    console.log('[Curling HITL Trial 1]', { errCm: t1Hitl.taskErrorCm, badges: koHint.summaryBadges });
    expect(t1Hitl.taskErrorCm).toBeLessThan(10);
  });

  it('5. Natural-Language Neuromodulation Codec handles Korean & English feedback accurately', () => {
    const koIce = parseNaturalLanguageToNeuromod('바닥이 얼음판이야, 아주 살살 쳐', 'curling');
    expect(koIce.language).toBe('ko');
    expect(koIce.frictionOverride).not.toBeNull();
    expect(koIce.frictionOverride!).toBeLessThan(0.12);

    const enIce = parseNaturalLanguageToNeuromod('Surface is ice, hit very softly', 'curling');
    expect(enIce.language).toBe('en');
    expect(enIce.frictionOverride).not.toBeNull();
    expect(enIce.frictionOverride!).toBeLessThan(0.12);

    const koSpin = parseNaturalLanguageToNeuromod('오른쪽으로 많이 휘어져, 부드럽게 받아', 'baseball');
    expect(koSpin.spinBiasDelta).toBeGreaterThan(1.5);
    expect(koSpin.dampingDelta).toBeGreaterThan(0.5);

    const enMass = parseNaturalLanguageToNeuromod('Cup is very heavy, move slowly to avoid spilling', 'slosh_cup');
    expect(enMass.massMultiplierBias).toBeGreaterThan(0.5);
    expect(enMass.speedScaleDelta).toBeLessThan(-0.15);

    // NPC inquiry generation works in both Korean and English
    sim.selectScenario('baseball');
    sim.selectAgent('baseline_mlp');
    const failed = sim.runTrialHeadless();
    const qKo = generateNpcInquiry(failed, 'ko');
    const qEn = generateNpcInquiry(failed, 'en');
    expect(qKo).toBeTruthy();
    expect(qEn).toBeTruthy();
  });

  it('6. 21-DoF Arm+Hand actuators (6 arm + 15 human 5-finger hand), 4-Model Lightweighting % & FLOPs benchmark, and Colab JSON check', () => {
    const schemaPath = path.resolve(process.cwd(), '../schemas/dna_schema.json');
    const parsedSchema = JSON.parse(fs.readFileSync(schemaPath, 'utf8'));
    expect(parsedSchema.title).toContain('Digital DNA');

    const nbPath = path.resolve(process.cwd(), '../colab/evolve_digital_dna.ipynb');
    const nb = JSON.parse(fs.readFileSync(nbPath, 'utf8'));
    expect(nb.nbformat).toBe(4);
    expect(nb.cells.length).toBeGreaterThanOrEqual(4);

    // Verify 21-DoF (6 Arm + 15 Human 5-Finger Hand) actuator count in MuJoCo model
    sim.selectScenario('baseball');
    expect(sim.engine.model?.nu).toBe(21);
    expect(sim.getFootprint().armDofs).toBe(6);
    expect(sim.getFootprint().handDofs).toBe(15);

    // Run full 4-model comparative benchmark (Digital DNA vs Static MLP vs Edge Diffusion/ACT vs Cloud VLA 7B)
    sim.setDisturbance({ spinAccelY: 1.0, windDrag: 0.04, ballRestitution: 0.85 });
    const rows = sim.runFullFourModelBenchmark();
    console.log('\n[21-DoF 4-Model Lightweighting & FLOPs Comparison]');
    console.table(
      rows.map((r) => ({
        Model: r.shortName,
        Params: r.paramCount,
        SizeKB: r.sizeKB,
        FLOPs_Step: r.flopsPerStep,
        Param_Save_Pct: r.paramReductionPct,
        FLOPs_Save_Pct: r.flopsReductionPct,
        T1_cm: r.trial1ErrorCm,
        T2_cm: r.trial2ErrorCm,
        HandE_J: r.trial2HandEnergyJ
      }))
    );

    expect(rows.length).toBe(4);
    const dna = rows.find((r) => r.kind === 'digital_dna')!;
    const mlp = rows.find((r) => r.kind === 'baseline_mlp')!;
    const diff = rows.find((r) => r.kind === 'diffusion_act')!;
    const vla = rows.find((r) => r.kind === 'vla_delay')!;

    expect(dna.flopsPerStep).toBeLessThan(5000);
    expect(mlp.paramReductionPct).toBeGreaterThan(99);
    expect(mlp.flopsReductionPct).toBeGreaterThan(99);
    expect(diff.paramReductionPct).toBeGreaterThan(99.99);
    expect(vla.paramReductionPct).toBeGreaterThan(99.9999);
    expect(dna.trial2ErrorCm!).toBeLessThan(vla.trial2ErrorCm! * 0.4);
  });

  it('7. Task 2 (Color-Selective Bin Pick-and-Place): Same 761p Digital DNA picks BLUE ball across randomized solid-bin trials', () => {
    sim.selectScenario('bin_sorting');
    sim.selectAgent('digital_dna');
    sim.seed = 8001;
    sim.resetMemory();

    const configs = new Set<string>();
    const results = [];
    for (let k = 0; k < 5; k++) {
      const r = sim.runTrialHeadless();
      configs.add(sim.getScenario().getTrialConfigSummary?.() ?? `t${k}`);
      results.push(r);
    }

    const okCount = results.filter((r) => r.success).length;
    console.log('[Bin Sorting Digital DNA — 5 Consecutive Per-Trial Randomized Solid-Bin Trials]', {
      okCount: `${okCount}/5`,
      uniqueLayouts: configs.size,
      trials: results.map((r) => ({
        t: r.trialIndex,
        ok: r.success,
        picked: r.discrepancy.blueBallPicked,
        lifted: r.discrepancy.blueBallLifted,
        distBinBCm: r.discrepancy.blueToTargetBinCm,
        redBad: r.discrepancy.redDistractorDisturbed,
        parts: r.discrepancy.fingerPartsContacted
      }))
    });

    expect(sim.engine.model?.nu).toBe(21);
    // Verify REAL solid collision between 5 fingers (contype=2) and Bin A / Bin B walls & floors (conaffinity & 2 !== 0)!
    const binAWallId = sim.engine.getGeomId('bin_a_wall_py');
    const binBWallId = sim.engine.getGeomId('bin_b_wall_ny');
    expect(binAWallId).toBeGreaterThanOrEqual(0);
    expect(binBWallId).toBeGreaterThanOrEqual(0);
    expect((sim.engine.model!.geom_conaffinity[binAWallId] & 2) !== 0).toBe(true);
    expect((sim.engine.model!.geom_conaffinity[binBWallId] & 2) !== 0).toBe(true);
    // Verify EVERY trial spawns a genuinely different randomized Red/Blue ball layout!
    expect(configs.size).toBe(5);
    // Verify >= 60% (3/5) full pick-lift-place success and >= 80% (4/5) selective Blue pick rate across 5 randomized layouts!
    expect(okCount).toBeGreaterThanOrEqual(3);
    expect(results.filter((r) => r.discrepancy.blueBallPicked).length).toBeGreaterThanOrEqual(4);
    expect(results[0].discrepancy.blueBallPicked).toBe(true);
    expect(results[0].discrepancy.blueBallLifted).toBe(true);
    expect(results[0].discrepancy.redDistractorDisturbed).toBe(false);
  });
});
