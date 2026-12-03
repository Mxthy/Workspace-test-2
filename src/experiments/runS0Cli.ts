import {execSync} from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

import {evaluateSelectorAblation} from '../learning/intrinsicSelector.ts';
import {evaluateMultiSeedSelectorAblation} from '../learning/realSelectorAblation.ts';
import {
  RecurrentWorldModel,
  assessWorldModelDomainSuitability,
  type WorldModelTransition,
} from '../learning/recurrentWorldModel.ts';
import {
  RecurrentS0Policy,
  evaluateS0CurriculumGate,
  evaluateS0PolicyOnSpecs,
  sampleS0EpisodeSpecs,
} from '../learning/s0GoalBabblingLearner.ts';
import {
  RecurrentS1Policy,
  evaluateS1CurriculumGate,
  evaluateS1PolicyOnSpecs,
  sampleS1EpisodeSpecs,
} from '../learning/s1CoordinatedLearner.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  OOD_DOMAIN_CONFIG,
  type DomainRandomizationConfig,
} from '../physics/environmentInterface.ts';
import {RapierUpperBodyEnv} from '../physics/rapierEnvironment.ts';
import {SeededRng, packSensorPacket39D} from '../sim/sensorPipeline.ts';
import {
  DOF_COUNT,
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  VIVI_SENSOR_CHANNELS,
} from '../sim/viviContract.ts';
import {
  verifyDatasetSplitIsolation,
  type BrowserRuntimeBundle,
  type CounterfactualInterventionSummary,
  type CounterfactualInterventionTrial,
  type DatasetSplitManifest,
  type ReloadParityVerification,
  type RunBundleArtifact,
} from './runBundle.ts';

export const VERIFIED_BASE_COMMIT = 'b5a4d4858a1208196d14d8da0ccc42af07b0ee0e';

function sha256(content: string | Buffer): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

function readGitCommit(): string | null {
  try {
    return execSync('git rev-parse HEAD', {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim() || null;
  } catch {
    return null;
  }
}

function collectWorldModelRollouts(
  env: RapierUpperBodyEnv,
  seedStart: number,
  episodesCount: number,
  horizonSteps = 24,
  domainConfigOverride?: Partial<DomainRandomizationConfig>,
): WorldModelTransition[][] {
  const out: WorldModelTransition[][] = [];
  for (let e = 0; e < episodesCount; e++) {
    const rng = new SeededRng(seedStart + e * 97);
    let stepRes = env.reset(seedStart + e, {
      disableVisionRaycasts: true,
      fastReset: !domainConfigOverride,
      domainConfig: domainConfigOverride,
    });
    let prev39 = packSensorPacket39D(stepRes.policySensor);
    const transitions: WorldModelTransition[] = [];
    const isSingle = e % 3 !== 2;
    const singleIdx = Math.floor(e / 3) * 2 + (e % 3);
    const primaryJoint = isSingle ? singleIdx % DOF_COUNT : e % DOF_COUNT;
    const secondaryJoint = (primaryJoint * 5 + 3) % DOF_COUNT;
    const singleSign = Math.floor(singleIdx / DOF_COUNT) % 2 === 0 ? 1 : -1;

    for (let t = 0; t < horizonSteps; t++) {
      const cmd = new Array<number>(DOF_COUNT).fill(0);
      const blk = Math.floor(t / 6);
      if (isSingle) {
        const phaseSign = blk % 2 === 0 ? singleSign : -singleSign;
        cmd[primaryJoint] = phaseSign * rng.uniform(0.35, 0.92);
      } else {
        const activeA = (primaryJoint + blk) % DOF_COUNT;
        cmd[activeA] = rng.uniform(-0.88, 0.88);
        cmd[secondaryJoint] = rng.uniform(-0.65, 0.65);
      }
      stepRes = env.step({commandMode: 'torque_norm', values: cmd});
      const next39 = packSensorPacket39D(stepRes.policySensor);
      transitions.push({
        sensor39: new Float32Array(prev39),
        appliedAction12: new Float32Array(stepRes.actionRecord.appliedActionNorm),
        nextSensor39: new Float32Array(next39),
      });
      prev39 = next39;
    }
    out.push(transitions);
  }
  return out;
}

async function runPairedCounterfactualInterventions(
  envA: RapierUpperBodyEnv,
  envB: RapierUpperBodyEnv,
  wm: RecurrentWorldModel,
): Promise<CounterfactualInterventionSummary> {
  const details: CounterfactualInterventionTrial[] = [];

  for (let j = 0; j < DOF_COUNT; j++) {
    const seed = 88000 + j;
    let resA = envA.reset(seed, {disableVisionRaycasts: true});
    let hA = new Float64Array(wm.hiddenDim);
    const homeTargets = VIVI_JOINTS.map((v) => v.homeRad);

    for (let k = 0; k < 3; k++) {
      const preSensor = packSensorPacket39D(resA.policySensor);
      resA = envA.step({commandMode: 'position_rad', values: homeTargets});
      const wFwd = wm.forwardStep(preSensor, resA.actionRecord.appliedActionNorm, hA);
      hA = wFwd.hNext;
    }

    const clonedState = envA.exportStateSnapshot();
    envB.restoreStateSnapshot(clonedState);
    const hB = new Float64Array(hA);

    const rolloutSteps = 6;
    let sPredA = new Float32Array(packSensorPacket39D(resA.policySensor));
    let sPredB = new Float32Array(sPredA);
    let resB = resA;
    let predA36 = new Float64Array(36);
    let predB36 = new Float64Array(36);

    for (let t = 0; t < rolloutSteps; t++) {
      const cmdA = new Array<number>(DOF_COUNT).fill(0);
      const cmdB = new Array<number>(DOF_COUNT).fill(0);
      cmdA[j] = 0.78;
      cmdB[j] = -0.78;

      resA = envA.step({commandMode: 'torque_norm', values: cmdA});
      resB = envB.step({commandMode: 'torque_norm', values: cmdB});

      const fA = wm.forwardStep(sPredA, resA.actionRecord.appliedActionNorm, hA);
      const fB = wm.forwardStep(sPredB, resB.actionRecord.appliedActionNorm, hB);
      hA = fA.hNext;
      hB.set(fB.hNext);
      predA36 = fA.predNext36;
      predB36 = fB.predNext36;

      const nextA = new Float32Array(sPredA);
      const nextB = new Float32Array(sPredB);
      for (let i = 0; i < 36; i++) {
        nextA[i] = predA36[i];
        nextB[i] = predB36[i];
      }
      sPredA = nextA;
      sPredB = nextB;
    }

    const sRealA = packSensorPacket39D(resA.policySensor);
    const sRealB = packSensorPacket39D(resB.policySensor);

    let physSq = 0;
    let predSq = 0;
    let dot = 0;
    let errSq = 0;
    let persistSq = 0;
    for (let i = 0; i < 30; i++) {
      const dPhys = sRealA[i] - sRealB[i];
      const dPred = predA36[i] - predB36[i];
      physSq += dPhys * dPhys;
      predSq += dPred * dPred;
      dot += dPhys * dPred;
      const err = dPred - dPhys;
      errSq += err * err;
      persistSq += dPhys * dPhys;
    }

    const physL2 = Math.sqrt(physSq);
    const predL2 = Math.sqrt(predSq);
    const cos = physL2 > 1e-8 && predL2 > 1e-8 ? dot / (physL2 * predL2) : 0;

    details.push({
      jointIndex: j,
      jointId: VIVI_JOINTS[j].id,
      seed,
      physicalDeltaL2: physL2,
      predictedDeltaL2: predL2,
      cosineSimilarity: cos,
      predictionMse: errSq / 30,
      persistenceMse: persistSq / 30,
    });
  }

  const n = details.length;
  const meanPredMse = details.reduce((a, d) => a + d.predictionMse, 0) / n;
  const meanPersMse = details.reduce((a, d) => a + d.persistenceMse, 0) / n;

  return {
    trials: n,
    meanPhysicalDeltaL2: details.reduce((a, d) => a + d.physicalDeltaL2, 0) / n,
    meanPredictedDeltaL2: details.reduce((a, d) => a + d.predictedDeltaL2, 0) / n,
    meanCosineSimilarity: details.reduce((a, d) => a + d.cosineSimilarity, 0) / n,
    meanInterventionPredMse: meanPredMse,
    meanPersistenceMse: meanPersMse,
    modelVsPersistenceReductionPct:
      meanPersMse > 1e-9 ? ((meanPersMse - meanPredMse) / meanPersMse) * 100 : 0,
    details,
  };
}

function verifyS0ReloadParity(
  env: RapierUpperBodyEnv,
  policy: RecurrentS0Policy,
): ReloadParityVerification['s0Policy'] {
  const serialized = JSON.parse(JSON.stringify(policy.toJSON()));
  const reloaded = RecurrentS0Policy.fromJSON(serialized);

  const origArrs = [
    policy.wz,
    policy.bz,
    policy.wc,
    policy.bc,
    policy.wa,
    policy.wSkip,
    policy.ba,
    policy.wv,
    policy.bv,
    policy.logStd,
  ];
  const relArrs = [
    reloaded.wz,
    reloaded.bz,
    reloaded.wc,
    reloaded.bc,
    reloaded.wa,
    reloaded.wSkip,
    reloaded.ba,
    reloaded.wv,
    reloaded.bv,
    reloaded.logStd,
  ];
  let weightMaxAbsDiff = 0;
  for (let p = 0; p < origArrs.length; p++) {
    for (let i = 0; i < origArrs[p].length; i++) {
      weightMaxAbsDiff = Math.max(weightMaxAbsDiff, Math.abs(origArrs[p][i] - relArrs[p][i]));
    }
  }

  let actionMaxAbsDiff = 0;
  let hiddenMaxAbsDiff = 0;
  for (let j = 0; j < DOF_COUNT; j++) {
    const step0 = env.reset(77000 + j, {disableVisionRaycasts: true, fastReset: true});
    const goal = VIVI_JOINTS[j].homeRad + (j % 2 === 0 ? 0.25 : -0.25);
    const hA = new Float64Array(policy.hiddenDim);
    const hB = new Float64Array(reloaded.hiddenDim);
    const outA = policy.selectAction(step0.policySensor, j, goal, hA);
    const outB = reloaded.selectAction(step0.policySensor, j, goal, hB);
    actionMaxAbsDiff = Math.max(actionMaxAbsDiff, Math.abs(outA.actionScalar - outB.actionScalar));
    for (let k = 0; k < outA.hNext.length; k++) {
      hiddenMaxAbsDiff = Math.max(hiddenMaxAbsDiff, Math.abs(outA.hNext[k] - outB.hNext[k]));
    }
  }

  return {
    weightMaxAbsDiff,
    actionMaxAbsDiff,
    hiddenMaxAbsDiff,
    verifiedExact: weightMaxAbsDiff === 0 && actionMaxAbsDiff === 0 && hiddenMaxAbsDiff === 0,
  };
}

function verifyWorldModelReloadParity(
  wm: RecurrentWorldModel,
  sampleEpisode: readonly WorldModelTransition[],
): ReloadParityVerification['worldModel'] {
  const serialized = JSON.parse(JSON.stringify(wm.toJSON()));
  const reloaded = RecurrentWorldModel.fromJSON(serialized);

  const origArrs = [wm.wz, wm.bz, wm.wc, wm.bc, wm.wOut, wm.wSkip, wm.bOut, wm.wUnc];
  const relArrs = [
    reloaded.wz,
    reloaded.bz,
    reloaded.wc,
    reloaded.bc,
    reloaded.wOut,
    reloaded.wSkip,
    reloaded.bOut,
    reloaded.wUnc,
  ];
  let weightMaxAbsDiff = Math.abs(wm.bUnc - reloaded.bUnc);
  for (let p = 0; p < origArrs.length; p++) {
    for (let i = 0; i < origArrs[p].length; i++) {
      weightMaxAbsDiff = Math.max(weightMaxAbsDiff, Math.abs(origArrs[p][i] - relArrs[p][i]));
    }
  }

  let hA = new Float64Array(wm.hiddenDim);
  let hB = new Float64Array(reloaded.hiddenDim);
  let predMaxAbsDiff = 0;
  let hiddenMaxAbsDiff = 0;
  let uncertaintyMaxAbsDiff = 0;

  for (let t = 0; t < Math.min(8, sampleEpisode.length); t++) {
    const tr = sampleEpisode[t];
    const f1 = wm.forwardStep(tr.sensor39, tr.appliedAction12, hA);
    const f2 = reloaded.forwardStep(tr.sensor39, tr.appliedAction12, hB);
    hA = f1.hNext;
    hB = f2.hNext;
    for (let i = 0; i < f1.predNext36.length; i++) {
      predMaxAbsDiff = Math.max(predMaxAbsDiff, Math.abs(f1.predNext36[i] - f2.predNext36[i]));
    }
    for (let i = 0; i < f1.hNext.length; i++) {
      hiddenMaxAbsDiff = Math.max(hiddenMaxAbsDiff, Math.abs(f1.hNext[i] - f2.hNext[i]));
    }
    uncertaintyMaxAbsDiff = Math.max(
      uncertaintyMaxAbsDiff,
      Math.abs(f1.logUncertainty - f2.logUncertainty),
    );
  }

  return {
    weightMaxAbsDiff,
    predMaxAbsDiff,
    hiddenMaxAbsDiff,
    uncertaintyMaxAbsDiff,
    verifiedExact:
      weightMaxAbsDiff === 0 &&
      predMaxAbsDiff === 0 &&
      hiddenMaxAbsDiff === 0 &&
      uncertaintyMaxAbsDiff === 0,
  };
}

export interface ExperimentRunOptions {
  runId?: string;
  outDir?: string;
  writePublicBrowserBundle?: boolean;
  quickMode?: boolean;
  policyInitSeed?: number;
  customNominalDomain?: Partial<DomainRandomizationConfig>;
  customOodDomain?: Partial<DomainRandomizationConfig>;
  onLog?: (msg: string) => void;
}

export async function runLabExperimentPipeline(
  options?: ExperimentRunOptions,
): Promise<{
  bundle: RunBundleArtifact;
  browserBundle: BrowserRuntimeBundle;
  outDir: string;
  sha256Map: Record<string, string>;
}> {
  const t0 = performance.now();
  const log = (line: string) => {
    options?.onLog?.(line);
    console.log(line);
  };

  const runId =
    options?.runId ?? `vivi_lab_${new Date().toISOString().replace(/[:.]/g, '-')}`;
  const outDir = path.resolve(options?.outDir ?? 'artifacts/runs/s0_latest');
  const writePublic = options?.writePublicBrowserBundle ?? true;
  const quick = options?.quickMode ?? false;
  const policyInitSeed = options?.policyInitSeed ?? 1337;

  const nominalCfg: DomainRandomizationConfig = {
    ...NOMINAL_DOMAIN_CONFIG,
    ...(options?.customNominalDomain ?? {}),
  };
  const oodCfg: DomainRandomizationConfig = {
    ...OOD_DOMAIN_CONFIG,
    ...(options?.customOodDomain ?? {}),
  };

  const gitCommit = readGitCommit();
  log(
    `[VIVI-EXP] Starting ${runId} (base=${VERIFIED_BASE_COMMIT.slice(0, 8)}, git=${gitCommit ?? 'unavailable'}) on coupled Rapier3D...`,
  );

  const env = new RapierUpperBodyEnv();
  const envB = new RapierUpperBodyEnv();
  await env.init();
  await envB.init();

  // Strictly disjoint dataset split manifest across S0, Calibration, Validation, Holdout, S1, WM, Selector
  const datasetSplits: DatasetSplitManifest = {
    s0TrainSeedBase: 10000,
    s0CalibrationSeedBase: 810000,
    s0ValSeedBase: 850000,
    s0HoldoutSeedBase: 970000,
    s1TrainSeedBase: 210000,
    s1ValSeedBase: 870000,
    s1HoldoutSeedBase: 990000,
    wmTrainSeedBase: 40000,
    wmValSeedBase: 45000,
    wmHoldoutIdSeedBase: 49000,
    wmHoldoutOodSeedBase: 53000,
    selectorSeed: 6060,
    disjointVerified: false,
  };
  const splitVerification = verifyDatasetSplitIsolation(datasetSplits);
  datasetSplits.disjointVerified = splitVerification.disjoint;
  if (!splitVerification.disjoint) {
    throw new Error(`Split collision: ${splitVerification.collisions.join('; ')}`);
  }

  // 1. Reserve Calibration (Split A), Validation (Split B), and Sealed Holdout (Split C)
  const calibrationSpecs = sampleS0EpisodeSpecs(
    datasetSplits.s0CalibrationSeedBase,
    quick ? 1 : 3,
    44,
  );
  const validationSpecs = sampleS0EpisodeSpecs(datasetSplits.s0ValSeedBase, quick ? 1 : 3, 44);
  const sealedHoldoutSpecs = sampleS0EpisodeSpecs(
    datasetSplits.s0HoldoutSeedBase,
    quick ? 2 : 5,
    44,
  );

  // 2. Baselines on Sealed Holdout (Split C)
  const tBase0 = performance.now();
  const homeHold = evaluateS0PolicyOnSpecs(
    env,
    'Home-Hold Baseline',
    sealedHoldoutSpecs,
    {kind: 'home_hold'},
    nominalCfg,
  );
  const maskedRandom = evaluateS0PolicyOnSpecs(
    env,
    'Masked-Random Baseline',
    sealedHoldoutSpecs,
    {kind: 'masked_random', seed: 555},
    nominalCfg,
  );
  const policy = new RecurrentS0Policy(policyInitSeed);
  const untrainedInitial = evaluateS0PolicyOnSpecs(
    env,
    'Untrained Initial S0 Policy',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy},
    nominalCfg,
  );
  const baselinesSec = (performance.now() - tBase0) / 1000;

  // 3. Train RecurrentS0Policy from random weights in coupled Rapier
  let bestWeights = policy.toJSON();
  let bestValScore = -1;
  let bestValErr = Infinity;

  const totalBatches = quick ? 24 : 72;
  const episodesPerJoint = quick ? 2 : 5;
  const horizonSteps = 42;
  const s0Lr = 0.036;

  const tTrain0 = performance.now();
  const trainRes = policy.trainOnEnvironment(env, {
    batches: totalBatches,
    episodesPerJoint,
    seedBase: datasetSplits.s0TrainSeedBase,
    horizonSteps,
    learningRate: s0Lr,
    onProgress: (batch, meanReward, trainSucc) => {
      if (batch % 18 === 0 || batch === totalBatches) {
        const val = evaluateS0PolicyOnSpecs(
          env,
          'S0-Val',
          validationSpecs,
          {kind: 'recurrent_s0', policy},
          nominalCfg,
        );
        const valScore = 0.65 * val.aggregateSuccessRate + 0.35 * val.minPerJointSuccessRate;
        if (
          valScore > bestValScore ||
          (valScore === bestValScore && val.meanErrorNorm < bestValErr)
        ) {
          bestValScore = valScore;
          bestValErr = val.meanErrorNorm;
          bestWeights = policy.toJSON();
        }
        log(
          `[S0 Train] batch=${batch}/${totalBatches} reward=${meanReward.toFixed(2)} trainSucc=${(trainSucc * 100).toFixed(0)}% valSucc=${(val.aggregateSuccessRate * 100).toFixed(1)}% minJ=${(val.minPerJointSuccessRate * 100).toFixed(0)}% valErr=${val.meanErrorNorm.toFixed(3)}`,
        );
      }
    },
  });
  const s0TrainingSec = (performance.now() - tTrain0) / 1000;

  const tEval0 = performance.now();
  const trainedPolicy = RecurrentS0Policy.fromJSON(bestWeights);
  const calibrationReport = evaluateS0PolicyOnSpecs(
    env,
    'S0 Calibration Split A (Selector Seed Only)',
    calibrationSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    nominalCfg,
  );
  const valFinal = evaluateS0PolicyOnSpecs(
    env,
    'S0 Validation (Best Val)',
    validationSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    nominalCfg,
  );
  const holdoutId = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout ID)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    nominalCfg,
  );
  const holdoutOod = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout OOD)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    oodCfg,
  );
  const s0Parity = verifyS0ReloadParity(env, trainedPolicy);
  const curriculumGate = evaluateS0CurriculumGate(holdoutId, [
    homeHold,
    maskedRandom,
    untrainedInitial,
  ]);
  const s0EvalSec = (performance.now() - tEval0) / 1000;

  // 4. Train & Evaluate Real S1 Coordinated Multi-Joint Policy on Coupled Rapier
  log('[VIVI-EXP] Running S1 Coordinated Multi-Joint training & evaluation...');
  const tS10 = performance.now();
  const s1ValSpecs = sampleS1EpisodeSpecs(datasetSplits.s1ValSeedBase, quick ? 2 : 3, 48);
  const s1HoldoutSpecs = sampleS1EpisodeSpecs(datasetSplits.s1HoldoutSeedBase, quick ? 2 : 5, 48);

  const s1HomeHold = evaluateS1PolicyOnSpecs(
    env,
    'S1 Home-Hold Baseline',
    s1HoldoutSpecs,
    {kind: 'home_hold'},
    nominalCfg,
  );
  const s1CoupledRandom = evaluateS1PolicyOnSpecs(
    env,
    'S1 Coupled-Random Baseline',
    s1HoldoutSpecs,
    {kind: 'coupled_random', seed: 991},
    nominalCfg,
  );
  const s1Policy = new RecurrentS1Policy(2401);
  const s1Untrained = evaluateS1PolicyOnSpecs(
    env,
    'S1 Untrained Initial Policy',
    s1HoldoutSpecs,
    {kind: 'recurrent_s1', policy: s1Policy},
    nominalCfg,
  );

  let bestS1Weights = s1Policy.toJSON();
  let bestS1ValScore = -1;
  let bestS1ValErr = Infinity;
  const s1Batches = quick ? 20 : 54;
  const s1TrainRes = s1Policy.trainOnEnvironment(env, {
    batches: s1Batches,
    episodesPerGroup: quick ? 2 : 3,
    seedBase: datasetSplits.s1TrainSeedBase,
    horizonSteps: 48,
    learningRate: 0.024,
    onProgress: (batch, meanReward, trainSucc) => {
      if (batch % 18 === 0 || batch === s1Batches) {
        const val = evaluateS1PolicyOnSpecs(
          env,
          'S1-Val',
          s1ValSpecs,
          {kind: 'recurrent_s1', policy: s1Policy},
          nominalCfg,
        );
        const valScore = 0.65 * val.aggregateSuccessRate + 0.35 * val.minGroupSuccessRate;
        if (
          valScore > bestS1ValScore ||
          (valScore === bestS1ValScore && val.meanActiveErrorNorm < bestS1ValErr)
        ) {
          bestS1ValScore = valScore;
          bestS1ValErr = val.meanActiveErrorNorm;
          bestS1Weights = s1Policy.toJSON();
        }
        log(
          `[S1 Train] batch=${batch}/${s1Batches} reward=${meanReward.toFixed(2)} trainSucc=${(trainSucc * 100).toFixed(0)}% valSucc=${(val.aggregateSuccessRate * 100).toFixed(1)}% valErr=${val.meanActiveErrorNorm.toFixed(3)}`,
        );
      }
    },
  });

  const trainedS1Policy = RecurrentS1Policy.fromJSON(bestS1Weights);
  const s1ValFinal = evaluateS1PolicyOnSpecs(
    env,
    'S1 Validation',
    s1ValSpecs,
    {kind: 'recurrent_s1', policy: trainedS1Policy},
    nominalCfg,
  );
  const s1HoldoutId = evaluateS1PolicyOnSpecs(
    env,
    'Trained S1 Policy (Holdout ID)',
    s1HoldoutSpecs,
    {kind: 'recurrent_s1', policy: trainedS1Policy},
    nominalCfg,
  );
  const s1HoldoutOod = evaluateS1PolicyOnSpecs(
    env,
    'Trained S1 Policy (Holdout OOD)',
    s1HoldoutSpecs,
    {kind: 'recurrent_s1', policy: trainedS1Policy},
    oodCfg,
  );
  const s1Gate = evaluateS1CurriculumGate(s1HoldoutId, [
    s1HomeHold,
    s1CoupledRandom,
    s1Untrained,
  ]);
  const s1TotalSec = (performance.now() - tS10) / 1000;

  if (curriculumGate.s0Passed) {
    curriculumGate.stages.S1 = s1Gate.status;
  }

  // 5. Train & evaluate RecurrentWorldModel on separate Train/Val/Holdout (ID + OOD)
  log('[VIVI-EXP] Collecting coupled rollouts for RecurrentWorldModel...');
  const tWmCol0 = performance.now();
  const wmTrain = collectWorldModelRollouts(
    env,
    datasetSplits.wmTrainSeedBase,
    quick ? 72 : 288,
    24,
    nominalCfg,
  );
  const wmVal = collectWorldModelRollouts(
    env,
    datasetSplits.wmValSeedBase,
    quick ? 12 : 24,
    24,
    nominalCfg,
  );
  const wmHoldout = collectWorldModelRollouts(
    env,
    datasetSplits.wmHoldoutIdSeedBase,
    quick ? 12 : 24,
    24,
    nominalCfg,
  );
  const wmHoldoutOod = collectWorldModelRollouts(
    env,
    datasetSplits.wmHoldoutOodSeedBase,
    quick ? 12 : 24,
    24,
    oodCfg,
  );
  const worldModelCollectSec = (performance.now() - tWmCol0) / 1000;

  const tWmTrain0 = performance.now();
  const wm = new RecurrentWorldModel(2026);
  const wmTrainOut = wm.trainOnEpisodes(wmTrain, wmVal, {
    epochs: quick ? 18 : 42,
    learningRate: 0.016,
  });
  const wmHoldoutMetrics = wm.evaluate(wmHoldout);
  const wmHoldoutOodMetrics = wm.evaluate(wmHoldoutOod);
  const wmSuitability = {
    id: assessWorldModelDomainSuitability(nominalCfg.label, wmHoldoutMetrics),
    ood: assessWorldModelDomainSuitability(oodCfg.label, wmHoldoutOodMetrics),
  };
  const wmParity = verifyWorldModelReloadParity(wm, wmHoldout[0]);
  const worldModelTrainSec = (performance.now() - tWmTrain0) / 1000;

  // 6. Paired Physical Counterfactual Interventions
  const tCf0 = performance.now();
  const counterfactuals = await runPairedCounterfactualInterventions(env, envB, wm);
  const counterfactualsSec = (performance.now() - tCf0) / 1000;

  // 7. Intrinsic Goal Selector Ablation (synthetic unit + Multi-seed 3-arm A/B/C split ablation)
  const selectorAblation = evaluateSelectorAblation(505, 240);
  log('[VIVI-EXP] Running multi-seed 3-arm A/B/C IntrinsicGoalSelector ablation...');
  const tSel0 = performance.now();
  const multiSeedAblation = evaluateMultiSeedSelectorAblation(env, {
    seeds: quick ? [6060, 7070] : [6060, 7070, 8080],
    rounds: quick ? 8 : 20,
    episodesPerRound: quick ? 6 : 12,
    horizonSteps: 42,
    learningRate: 0.034,
    calibrationSeedBase: 810000,
    calibrationEpisodesPerJoint: quick ? 2 : 3,
    evalSeedBase: 930000,
    evalEpisodesPerJoint: quick ? 2 : 3,
  });
  const selectorRealAblation = multiSeedAblation.reports[0];
  const selectorRealAblationSec = (performance.now() - tSel0) / 1000;

  const sourceFiles = [
    'src/sim/viviContract.ts',
    'src/sim/sensorPipeline.ts',
    'src/physics/coupledRapierBody.ts',
    'src/physics/rapierEnvironment.ts',
    'src/learning/s0GoalBabblingLearner.ts',
    'src/learning/s1CoordinatedLearner.ts',
    'src/learning/recurrentWorldModel.ts',
    'src/learning/intrinsicSelector.ts',
    'src/learning/realSelectorAblation.ts',
    'src/learning/predictiveDiagnostics.ts',
    'src/experiments/runBundle.ts',
    'src/experiments/runS0Cli.ts',
  ];
  const sourceHashes: Record<string, string> = {};
  for (const rel of sourceFiles) {
    const buf = await fs.readFile(path.resolve(rel));
    sourceHashes[rel] = sha256(buf);
  }
  const sourceTreeSha256 = sha256(JSON.stringify(sourceHashes));

  const wmJson = wm.toJSON();
  const s0ParamCount =
    bestWeights.wz.length +
    bestWeights.bz.length +
    bestWeights.wc.length +
    bestWeights.bc.length +
    bestWeights.wa.length +
    bestWeights.wSkip.length +
    bestWeights.ba.length +
    bestWeights.wv.length +
    bestWeights.bv.length +
    bestWeights.logStd.length;
  const wmParamCount =
    wmJson.wz.length +
    wmJson.bz.length +
    wmJson.wc.length +
    wmJson.bc.length +
    wmJson.wOut.length +
    (wmJson.wSkip?.length ?? 0) +
    wmJson.bOut.length +
    wmJson.wUnc.length +
    1;

  const totalSec = (performance.now() - t0) / 1000;

  const bundle: RunBundleArtifact = {
    schemaVersion: 'vivi_run_bundle_v2',
    runId,
    timestampIso: new Date().toISOString(),
    gitCommit,
    provenance: {
      verifiedBaseCommit: VERIFIED_BASE_COMMIT,
      gitCommit,
      gitAvailable: gitCommit !== null,
      sourceTreeSha256,
    },
    sourceSha256: sourceHashes,
    physicsBackend: 'rapier3d_coupled_revolute_v2',
    contract: {
      anthropometry: VIVI_ANTHROPOMETRY,
      joints: VIVI_JOINTS,
      sensorChannels: VIVI_SENSOR_CHANNELS,
    },
    seeds: {
      policyInitSeed,
      trainSeedBase: datasetSplits.s0TrainSeedBase,
      calibrationSeedBase: datasetSplits.s0CalibrationSeedBase,
      valSeedBase: datasetSplits.s0ValSeedBase,
      sealedHoldoutSeedBase: datasetSplits.s0HoldoutSeedBase,
      worldModelSeedBase: datasetSplits.wmTrainSeedBase,
      selectorRealAblationSeed: selectorRealAblation.seed,
    },
    datasetSplits,
    timingsSec: {
      totalSec,
      baselinesSec,
      s0TrainingSec,
      s0EvalSec,
      s1TotalSec,
      worldModelCollectSec,
      worldModelTrainSec,
      counterfactualsSec,
      selectorRealAblationSec,
    },
    datasetVolume: {
      s0TrainEpisodes: totalBatches * DOF_COUNT * episodesPerJoint,
      s0TrainSteps: totalBatches * DOF_COUNT * episodesPerJoint * horizonSteps,
      s0CalibrationEpisodes: calibrationSpecs.length,
      s0ValidationEpisodes: validationSpecs.length,
      s0SealedHoldoutEpisodes: sealedHoldoutSpecs.length,
      s1TrainEpisodes: s1Batches * 3 * (quick ? 2 : 3),
      s1ValidationEpisodes: s1ValSpecs.length,
      s1SealedHoldoutEpisodes: s1HoldoutSpecs.length,
      wmTrainEpisodes: wmTrain.length,
      wmTrainSteps: wmTrain.reduce((a, ep) => a + ep.length, 0),
      wmValEpisodes: wmVal.length,
      wmHoldoutIdEpisodes: wmHoldout.length,
      wmHoldoutOodEpisodes: wmHoldoutOod.length,
      selectorRealAblationEpisodesPerArm: selectorRealAblation.totalTrainingEpisodesPerArm,
    },
    optimizerConfig: {
      s0Policy: {
        algorithm: 'Recurrent PPO-Clip + GAE(lambda=0.92, gamma=0.95) + Adam',
        ppoEpochs: 3,
        learningRate: s0Lr,
        gaeLambda: 0.92,
        gamma: 0.95,
        clipRatio: 0.2,
        horizonSteps,
        batches: totalBatches,
        episodesPerJointPerBatch: episodesPerJoint,
        totalEpisodes: totalBatches * DOF_COUNT * episodesPerJoint,
        parameterCount: s0ParamCount,
      },
      worldModel: {
        algorithm: 'Recurrent GRU Residual Dynamics + Heteroscedastic Uncertainty + AdamW',
        epochs: wmTrainOut.epochs,
        batchSize: 12,
        chunkLen: 6,
        learningRate: 0.016,
        hiddenDim: wm.hiddenDim,
        parameterCount: wmParamCount,
      },
    },
    domainConfigs: {
      nominal: nominalCfg,
      ood: oodCfg,
    },
    baselines: {
      homeHold,
      maskedRandom,
      untrainedInitial,
    },
    trainedS0: {
      trainingBatches: trainRes.batches,
      finalTrainSuccessRate: trainRes.finalTrainSuccessRate,
      rewardHistory: trainRes.rewardHistory,
      calibrationReport,
      validationReport: valFinal,
      holdoutReportId: holdoutId,
      holdoutReportOod: holdoutOod,
      curriculumGate,
    },
    s1Coordinated: {
      baselines: {
        homeHold: s1HomeHold,
        coupledRandom: s1CoupledRandom,
        untrainedInitial: s1Untrained,
      },
      trained: {
        trainingBatches: s1TrainRes.batches,
        finalTrainSuccessRate: s1TrainRes.finalTrainSuccessRate,
        rewardHistory: s1TrainRes.rewardHistory,
        validationReport: s1ValFinal,
        holdoutReportId: s1HoldoutId,
        holdoutReportOod: s1HoldoutOod,
        curriculumGate: s1Gate,
      },
      checkpoint: bestS1Weights,
    },
    worldModel: {
      epochs: wmTrainOut.epochs,
      trainLossHistory: wmTrainOut.trainLossHistory,
      valMetrics: wmTrainOut.valMetrics,
      holdoutMetrics: wmHoldoutMetrics,
      holdoutOodMetrics: wmHoldoutOodMetrics,
      suitability: wmSuitability,
      serializationParityMaxDiff: wmParity.predMaxAbsDiff,
      counterfactualInterventions: counterfactuals,
    },
    reloadParity: {
      s0Policy: s0Parity,
      worldModel: wmParity,
    },
    intrinsicSelectorAblation: selectorAblation,
    intrinsicSelectorRealAblation: selectorRealAblation,
    intrinsicSelectorMultiSeedAblation: multiSeedAblation,
    checkpoints: {
      s0Policy: bestWeights,
      worldModel: wmJson,
      s1Policy: bestS1Weights,
    },
  };

  await fs.mkdir(outDir, {recursive: true});

  const reportJson = JSON.stringify(bundle, null, 2);
  const s0Json = JSON.stringify(bestWeights, null, 2);
  const s1Json = JSON.stringify(bestS1Weights, null, 2);
  const wmCheckJson = JSON.stringify(wmJson, null, 2);

  await fs.writeFile(path.join(outDir, 'run_report.json'), reportJson, 'utf8');
  await fs.writeFile(path.join(outDir, 's0_policy_checkpoint.json'), s0Json, 'utf8');
  await fs.writeFile(path.join(outDir, 's1_policy_checkpoint.json'), s1Json, 'utf8');
  await fs.writeFile(path.join(outDir, 'world_model_checkpoint.json'), wmCheckJson, 'utf8');

  const fileHashes: Record<string, string> = {
    ...sourceHashes,
    'run_report.json': sha256(reportJson),
    's0_policy_checkpoint.json': sha256(s0Json),
    's1_policy_checkpoint.json': sha256(s1Json),
    'world_model_checkpoint.json': sha256(wmCheckJson),
  };

  await fs.writeFile(
    path.join(outDir, 'SHA256SUMS.json'),
    JSON.stringify(
      {
        runId,
        gitCommit,
        verifiedBaseCommit: VERIFIED_BASE_COMMIT,
        sha256: fileHashes,
      },
      null,
      2,
    ),
    'utf8',
  );

  // Strictly NO holdout leakage: browser runtime selector gets Split A calibration rates only!
  const browserBundle: BrowserRuntimeBundle = {
    runId,
    timestampIso: bundle.timestampIso,
    bundleSha256: fileHashes['run_report.json'],
    provenance: bundle.provenance,
    curriculumGate,
    holdoutSuccessRate: holdoutId.aggregateSuccessRate,
    minPerJointSuccessRate: holdoutId.minPerJointSuccessRate,
    calibrationPerJointSuccessRates: calibrationReport.perJoint.map((p) => p.successRate),
    calibrationPerJointErrorNorm: calibrationReport.perJoint.map((p) => p.meanErrorNorm),
    perJointSuccessRates: holdoutId.perJoint.map((p) => p.successRate),
    perJointIds: holdoutId.perJoint.map((p) => p.jointId),
    worldModelHoldoutMse: wmHoldoutMetrics.modelMse,
    worldModelHoldoutOodMse: wmHoldoutOodMetrics.modelMse,
    worldModelGainVsPersistencePct: wmHoldoutMetrics.gainVsPersistencePct,
    worldModelSuitability: wmSuitability,
    counterfactualCosine: counterfactuals.meanCosineSimilarity,
    intrinsicSelectorRealGainPp: selectorRealAblation.intrinsicVsUniformSuccessGainPp,
    intrinsicSelectorMultiSeedGainPp: multiSeedAblation.intrinsicVsUniformGainPpMean,
    s1CurriculumGate: s1Gate,
    s1HoldoutSuccessRate: s1HoldoutId.aggregateSuccessRate,
    s0Policy: bestWeights,
    worldModel: wmJson,
    s1Policy: bestS1Weights,
  };

  if (writePublic) {
    await fs.mkdir(path.resolve('public/assets'), {recursive: true});
    await fs.writeFile(
      path.resolve('public/assets/vivi_s0_bundle.json'),
      JSON.stringify(browserBundle),
      'utf8',
    );
  }

  log('\n=== VIVI LAB EXPERIMENT SUMMARY (S0 + S1 + WORLD MODEL + SELECTOR) ===');
  log(
    `Elapsed: ${totalSec.toFixed(2)} s | RunID: ${runId} | BaseCommit: ${VERIFIED_BASE_COMMIT.slice(0, 8)}`,
  );
  log(
    `S0 Baselines (60 holdouts) -> HomeHold: ${(homeHold.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${homeHold.meanErrorNorm.toFixed(3)}, Stab ${homeHold.meanStabilityScore.toFixed(3)}) | Random: ${(maskedRandom.aggregateSuccessRate * 100).toFixed(1)}% | Untrained: ${(untrainedInitial.aggregateSuccessRate * 100).toFixed(1)}%`,
  );
  log(
    `S0 Holdout (ID): ${(holdoutId.aggregateSuccessRate * 100).toFixed(1)}% | Settled: ${(holdoutId.aggregateSettledRate * 100).toFixed(1)}% | MinJ: ${(holdoutId.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutId.meanErrorNorm.toFixed(3)} | SustainedSettle: ${holdoutId.meanSettlingSteps.toFixed(1)} | Stab: ${holdoutId.meanStabilityScore.toFixed(3)}`,
  );
  log(
    `S0 Holdout (OOD): ${(holdoutOod.aggregateSuccessRate * 100).toFixed(1)}% | MinJ: ${(holdoutOod.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutOod.meanErrorNorm.toFixed(3)} | Gate S0: ${curriculumGate.stages.S0}`,
  );
  log(
    `S1 Baselines -> Home: ${(s1HomeHold.aggregateSuccessRate * 100).toFixed(1)}% | Rand: ${(s1CoupledRandom.aggregateSuccessRate * 100).toFixed(1)}% | Untrained: ${(s1Untrained.aggregateSuccessRate * 100).toFixed(1)}%`,
  );
  log(
    `S1 Holdout ID: ${(s1HoldoutId.aggregateSuccessRate * 100).toFixed(1)}% (minGrp ${(s1HoldoutId.minGroupSuccessRate * 100).toFixed(1)}%, MAE ${s1HoldoutId.meanActiveErrorNorm.toFixed(3)}) | OOD: ${(s1HoldoutOod.aggregateSuccessRate * 100).toFixed(1)}% | Gate S1: ${s1Gate.status} (${s1Gate.failures.join('; ') || 'PASS'})`,
  );
  log(
    `WM Holdout ID MSE: ${wmHoldoutMetrics.modelMse.toFixed(5)} (+${wmHoldoutMetrics.gainVsPersistencePct.toFixed(1)}%, UncRatio=${wmHoldoutMetrics.uncertaintyErrorRatio.toFixed(2)}, r=${wmHoldoutMetrics.uncertaintyCorrelation.toFixed(2)}) [${wmSuitability.id.status}] | OOD MSE: ${wmHoldoutOodMetrics.modelMse.toFixed(5)} (UncRatio=${wmHoldoutOodMetrics.uncertaintyErrorRatio.toFixed(2)}) [${wmSuitability.ood.status}]`,
  );
  log(
    `Multi-Seed 3-Arm Selector Ablation (${multiSeedAblation.seeds.length} seeds): Uniform=${(multiSeedAblation.arms.uniform.meanSuccessRate * 100).toFixed(1)}%±${(multiSeedAblation.arms.uniform.ci95SuccessRate * 100).toFixed(1)} | CompOnly=${(multiSeedAblation.arms.competenceWeighted.meanSuccessRate * 100).toFixed(1)}%±${(multiSeedAblation.arms.competenceWeighted.ci95SuccessRate * 100).toFixed(1)} | Intrinsic=${(multiSeedAblation.arms.intrinsic.meanSuccessRate * 100).toFixed(1)}%±${(multiSeedAblation.arms.intrinsic.ci95SuccessRate * 100).toFixed(1)}`,
  );

  env.dispose();
  envB.dispose();
  return {bundle, browserBundle, outDir, sha256Map: fileHashes};
}

const isCliEntry =
  typeof process !== 'undefined' &&
  Array.isArray(process.argv) &&
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;

if (isCliEntry) {
  const args = process.argv.slice(2);
  const quickFlag = args.includes('--quick') || process.env.VIVI_QUICK_MODE === '1';
  const customOutDir = process.env.VIVI_RUN_OUT_DIR?.trim() || undefined;
  const customRunId = process.env.VIVI_RUN_ID?.trim() || undefined;
  const seedEnv = process.env.VIVI_POLICY_INIT_SEED ? Number(process.env.VIVI_POLICY_INIT_SEED) : undefined;
  const writePublicEnv = process.env.VIVI_WRITE_PUBLIC !== '0';
  let customNominalDomain: Partial<DomainRandomizationConfig> | undefined;
  if (process.env.VIVI_WORLD_CFG_JSON) {
    try {
      customNominalDomain = JSON.parse(
        process.env.VIVI_WORLD_CFG_JSON,
      ) as Partial<DomainRandomizationConfig>;
    } catch (e) {
      console.warn('[VIVI-EXP] Ignoring invalid VIVI_WORLD_CFG_JSON:', e);
    }
  }
  runLabExperimentPipeline({
    runId: customRunId,
    outDir: customOutDir,
    quickMode: quickFlag,
    policyInitSeed: Number.isFinite(seedEnv) ? seedEnv : undefined,
    writePublicBrowserBundle: writePublicEnv,
    customNominalDomain,
  }).catch((err) => {
    console.error('[VIVI-EXP] Failed:', err);
    process.exitCode = 1;
  });
}
