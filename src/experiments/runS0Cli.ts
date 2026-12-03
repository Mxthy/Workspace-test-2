import {execSync} from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';

import {evaluateSelectorAblation} from '../learning/intrinsicSelector.ts';
import {evaluateRealPhysicsSelectorAblation} from '../learning/realSelectorAblation.ts';
import {
  RecurrentWorldModel,
  type WorldModelTransition,
} from '../learning/recurrentWorldModel.ts';
import {
  RecurrentS0Policy,
  evaluateS0CurriculumGate,
  evaluateS0PolicyOnSpecs,
  sampleS0EpisodeSpecs,
} from '../learning/s0GoalBabblingLearner.ts';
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
import type {
  BrowserRuntimeBundle,
  CounterfactualInterventionSummary,
  CounterfactualInterventionTrial,
  ReloadParityVerification,
  RunBundleArtifact,
} from './runBundle.ts';

function sha256(content: string | Buffer): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

function readGitCommit(): string | null {
  try {
    return execSync('git rev-parse HEAD', {encoding: 'utf8'}).trim() || null;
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

async function main(): Promise<void> {
  const t0 = performance.now();
  const runId = `vivi_s0_${new Date().toISOString().replace(/[:.]/g, '-')}`;
  const gitCommit = readGitCommit();
  console.log(`[VIVI-EXP] Starting ${runId} (commit ${gitCommit ?? 'unknown'}) on coupled Rapier3D...`);

  const env = new RapierUpperBodyEnv();
  const envB = new RapierUpperBodyEnv();
  await env.init();
  await envB.init();

  // 1. Reserve sealed Holdout & Validation sets BEFORE any training
  const sealedHoldoutSpecs = sampleS0EpisodeSpecs(970000, 5, 44); // 60 episodes (5/joint)
  const validationSpecs = sampleS0EpisodeSpecs(850000, 3, 44); // 36 episodes (3/joint)

  // 2. Baselines on the sealed Holdout set
  const tBase0 = performance.now();
  const homeHold = evaluateS0PolicyOnSpecs(env, 'Home-Hold Baseline', sealedHoldoutSpecs, {
    kind: 'home_hold',
  });
  const maskedRandom = evaluateS0PolicyOnSpecs(env, 'Masked-Random Baseline', sealedHoldoutSpecs, {
    kind: 'masked_random',
    seed: 555,
  });

  const policy = new RecurrentS0Policy(1337);
  const untrainedInitial = evaluateS0PolicyOnSpecs(
    env,
    'Untrained Initial S0 Policy',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy},
  );
  const baselinesSec = (performance.now() - tBase0) / 1000;

  // 3. Train RecurrentS0Policy from random weights in coupled Rapier
  let bestWeights = policy.toJSON();
  let bestValScore = -1;
  let bestValErr = Infinity;

  const totalBatches = 72;
  const episodesPerJoint = 5;
  const horizonSteps = 42;
  const s0Lr = 0.036;

  const tTrain0 = performance.now();
  const trainRes = policy.trainOnEnvironment(env, {
    batches: totalBatches,
    episodesPerJoint,
    seedBase: 10000,
    horizonSteps,
    learningRate: s0Lr,
    onProgress: (batch, meanReward, trainSucc) => {
      if (batch % 18 === 0 || batch === totalBatches) {
        const val = evaluateS0PolicyOnSpecs(env, 'S0-Val', validationSpecs, {
          kind: 'recurrent_s0',
          policy,
        });
        const valScore = 0.65 * val.aggregateSuccessRate + 0.35 * val.minPerJointSuccessRate;
        if (
          valScore > bestValScore ||
          (valScore === bestValScore && val.meanErrorNorm < bestValErr)
        ) {
          bestValScore = valScore;
          bestValErr = val.meanErrorNorm;
          bestWeights = policy.toJSON();
        }
        console.log(
          `[S0 Train] batch=${batch}/${totalBatches} reward=${meanReward.toFixed(2)} trainSucc=${(trainSucc * 100).toFixed(0)}% valSucc=${(val.aggregateSuccessRate * 100).toFixed(1)}% minJ=${(val.minPerJointSuccessRate * 100).toFixed(0)}% valErr=${val.meanErrorNorm.toFixed(3)}`,
        );
      }
    },
  });
  const s0TrainingSec = (performance.now() - tTrain0) / 1000;

  const tEval0 = performance.now();
  const trainedPolicy = RecurrentS0Policy.fromJSON(bestWeights);
  const valFinal = evaluateS0PolicyOnSpecs(env, 'S0 Validation (Best Val)', validationSpecs, {
    kind: 'recurrent_s0',
    policy: trainedPolicy,
  });
  const holdoutId = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout ID)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    NOMINAL_DOMAIN_CONFIG,
  );
  const holdoutOod = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout OOD)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    OOD_DOMAIN_CONFIG,
  );
  const s0Parity = verifyS0ReloadParity(env, trainedPolicy);
  const curriculumGate = evaluateS0CurriculumGate(holdoutId, [
    homeHold,
    maskedRandom,
    untrainedInitial,
  ]);
  const s0EvalSec = (performance.now() - tEval0) / 1000;

  // 4. Train & evaluate RecurrentWorldModel on separate Train/Val/Holdout (ID + OOD)
  console.log('[VIVI-EXP] Collecting coupled rollouts for RecurrentWorldModel...');
  const tWmCol0 = performance.now();
  const wmTrain = collectWorldModelRollouts(env, 40000, 288, 24);
  const wmVal = collectWorldModelRollouts(env, 45000, 24, 24);
  const wmHoldout = collectWorldModelRollouts(env, 49000, 24, 24);
  const wmHoldoutOod = collectWorldModelRollouts(env, 53000, 24, 24, OOD_DOMAIN_CONFIG);
  const worldModelCollectSec = (performance.now() - tWmCol0) / 1000;

  const tWmTrain0 = performance.now();
  const wm = new RecurrentWorldModel(2026);
  const wmTrainOut = wm.trainOnEpisodes(wmTrain, wmVal, {epochs: 42, learningRate: 0.016});
  const wmHoldoutMetrics = wm.evaluate(wmHoldout);
  const wmHoldoutOodMetrics = wm.evaluate(wmHoldoutOod);
  const wmParity = verifyWorldModelReloadParity(wm, wmHoldout[0]);
  const worldModelTrainSec = (performance.now() - tWmTrain0) / 1000;

  // 5. Paired Physical Counterfactual Interventions
  const tCf0 = performance.now();
  const counterfactuals = await runPairedCounterfactualInterventions(env, envB, wm);
  const counterfactualsSec = (performance.now() - tCf0) / 1000;

  // 6. Intrinsic Goal Selector Ablation (both synthetic sanity check AND controlled real-physics ablation)
  const selectorAblation = evaluateSelectorAblation(505, 240);
  console.log('[VIVI-EXP] Running controlled real-physics IntrinsicGoalSelector ablation...');
  const tSel0 = performance.now();
  const selectorRealAblation = evaluateRealPhysicsSelectorAblation(env, {
    seed: 6060,
    policyInitSeed: 1337,
    rounds: 20,
    episodesPerRound: 12,
    horizonSteps: 42,
    learningRate: 0.034,
    evalSeedBase: 910000,
    evalEpisodesPerJoint: 3,
  });
  const selectorRealAblationSec = (performance.now() - tSel0) / 1000;

  const sourceFiles = [
    'src/sim/viviContract.ts',
    'src/sim/sensorPipeline.ts',
    'src/physics/coupledRapierBody.ts',
    'src/physics/rapierEnvironment.ts',
    'src/learning/s0GoalBabblingLearner.ts',
    'src/learning/recurrentWorldModel.ts',
    'src/learning/intrinsicSelector.ts',
    'src/learning/realSelectorAblation.ts',
    'src/experiments/runS0Cli.ts',
  ];
  const sourceHashes: Record<string, string> = {};
  for (const rel of sourceFiles) {
    const buf = await fs.readFile(path.resolve(rel));
    sourceHashes[rel] = sha256(buf);
  }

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
    schemaVersion: 'vivi_run_bundle_v1',
    runId,
    timestampIso: new Date().toISOString(),
    gitCommit,
    sourceSha256: sourceHashes,
    physicsBackend: 'rapier3d_coupled_revolute_v2',
    contract: {
      anthropometry: VIVI_ANTHROPOMETRY,
      joints: VIVI_JOINTS,
      sensorChannels: VIVI_SENSOR_CHANNELS,
    },
    seeds: {
      policyInitSeed: 1337,
      trainSeedBase: 10000,
      valSeedBase: 850000,
      sealedHoldoutSeedBase: 970000,
      worldModelSeedBase: 40000,
      selectorRealAblationSeed: selectorRealAblation.seed,
    },
    timingsSec: {
      totalSec,
      baselinesSec,
      s0TrainingSec,
      s0EvalSec,
      worldModelCollectSec,
      worldModelTrainSec,
      counterfactualsSec,
      selectorRealAblationSec,
    },
    datasetVolume: {
      s0TrainEpisodes: totalBatches * DOF_COUNT * episodesPerJoint,
      s0TrainSteps: totalBatches * DOF_COUNT * episodesPerJoint * horizonSteps,
      s0ValidationEpisodes: validationSpecs.length,
      s0SealedHoldoutEpisodes: sealedHoldoutSpecs.length,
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
      nominal: NOMINAL_DOMAIN_CONFIG,
      ood: OOD_DOMAIN_CONFIG,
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
      validationReport: valFinal,
      holdoutReportId: holdoutId,
      holdoutReportOod: holdoutOod,
      curriculumGate,
    },
    worldModel: {
      epochs: wmTrainOut.epochs,
      trainLossHistory: wmTrainOut.trainLossHistory,
      valMetrics: wmTrainOut.valMetrics,
      holdoutMetrics: wmHoldoutMetrics,
      holdoutOodMetrics: wmHoldoutOodMetrics,
      serializationParityMaxDiff: wmParity.predMaxAbsDiff,
      counterfactualInterventions: counterfactuals,
    },
    reloadParity: {
      s0Policy: s0Parity,
      worldModel: wmParity,
    },
    intrinsicSelectorAblation: selectorAblation,
    intrinsicSelectorRealAblation: selectorRealAblation,
    checkpoints: {
      s0Policy: bestWeights,
      worldModel: wmJson,
    },
  };

  // Write RunBundle + Checkpoints + SHA256SUMS.json
  const outDir = path.resolve('artifacts/runs/s0_latest');
  await fs.mkdir(outDir, {recursive: true});

  const reportJson = JSON.stringify(bundle, null, 2);
  const s0Json = JSON.stringify(bestWeights, null, 2);
  const wmCheckJson = JSON.stringify(wmJson, null, 2);

  await fs.writeFile(path.join(outDir, 'run_report.json'), reportJson, 'utf8');
  await fs.writeFile(path.join(outDir, 's0_policy_checkpoint.json'), s0Json, 'utf8');
  await fs.writeFile(path.join(outDir, 'world_model_checkpoint.json'), wmCheckJson, 'utf8');

  const fileHashes: Record<string, string> = {
    ...sourceHashes,
    'run_report.json': sha256(reportJson),
    's0_policy_checkpoint.json': sha256(s0Json),
    'world_model_checkpoint.json': sha256(wmCheckJson),
  };

  await fs.writeFile(
    path.join(outDir, 'SHA256SUMS.json'),
    JSON.stringify({runId, gitCommit, sha256: fileHashes}, null, 2),
    'utf8',
  );

  // Also emit verified browser runtime bundle under /public/assets/vivi_s0_bundle.json
  const browserBundle: BrowserRuntimeBundle = {
    runId,
    timestampIso: bundle.timestampIso,
    bundleSha256: fileHashes['run_report.json'],
    curriculumGate,
    holdoutSuccessRate: holdoutId.aggregateSuccessRate,
    minPerJointSuccessRate: holdoutId.minPerJointSuccessRate,
    perJointSuccessRates: holdoutId.perJoint.map((p) => p.successRate),
    perJointIds: holdoutId.perJoint.map((p) => p.jointId),
    worldModelHoldoutMse: wmHoldoutMetrics.modelMse,
    worldModelHoldoutOodMse: wmHoldoutOodMetrics.modelMse,
    worldModelGainVsPersistencePct: wmHoldoutMetrics.gainVsPersistencePct,
    counterfactualCosine: counterfactuals.meanCosineSimilarity,
    intrinsicSelectorRealGainPp: selectorRealAblation.intrinsicVsUniformSuccessGainPp,
    s0Policy: bestWeights,
    worldModel: wmJson,
  };
  await fs.mkdir(path.resolve('public/assets'), {recursive: true});
  await fs.writeFile(
    path.resolve('public/assets/vivi_s0_bundle.json'),
    JSON.stringify(browserBundle),
    'utf8',
  );

  console.log('\n=== VIVI S0 & WORLD MODEL EXPERIMENT SUMMARY ===');
  console.log(`Elapsed: ${totalSec.toFixed(2)} s (S0 train ${s0TrainingSec.toFixed(1)} s) | RunID: ${runId} | Commit: ${gitCommit ?? 'N/A'}`);
  console.log(
    `Baselines (60 holdouts) -> HomeHold: ${(homeHold.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${homeHold.meanErrorNorm.toFixed(3)}) | Random: ${(maskedRandom.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${maskedRandom.meanErrorNorm.toFixed(3)}) | Untrained: ${(untrainedInitial.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${untrainedInitial.meanErrorNorm.toFixed(3)})`,
  );
  console.log(
    `Trained S0 Holdout (ID): ${(holdoutId.aggregateSuccessRate * 100).toFixed(1)}% | Min-Joint: ${(holdoutId.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutId.meanErrorNorm.toFixed(3)} | Settling: ${holdoutId.meanSettlingSteps.toFixed(1)} steps | Stability: ${holdoutId.meanStabilityScore.toFixed(3)}`,
  );
  console.log(
    `  Per-Joint (ID): ${holdoutId.perJoint.map((p) => `${p.jointId}:${(p.successRate * 100).toFixed(0)}%(${p.meanErrorNorm.toFixed(2)})`).join(' ')}`,
  );
  console.log(
    `Trained S0 Holdout (OOD): ${(holdoutOod.aggregateSuccessRate * 100).toFixed(1)}% | Min-Joint: ${(holdoutOod.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutOod.meanErrorNorm.toFixed(3)}`,
  );
  console.log(`Curriculum Gate S0: ${curriculumGate.stages.S0} | Failures: ${curriculumGate.failures.join('; ') || 'NONE'}`);
  console.log(
    `Reload Parity -> S0Policy exact=${s0Parity.verifiedExact} (w=${s0Parity.weightMaxAbsDiff}, act=${s0Parity.actionMaxAbsDiff}) | WM exact=${wmParity.verifiedExact} (w=${wmParity.weightMaxAbsDiff}, pred=${wmParity.predMaxAbsDiff})`,
  );
  console.log(
    `WorldModel Holdout ID MSE: ${wmHoldoutMetrics.modelMse.toFixed(5)} | Persist: ${wmHoldoutMetrics.persistenceMse.toFixed(5)} (+${wmHoldoutMetrics.gainVsPersistencePct.toFixed(1)}%) | ConstVel: ${wmHoldoutMetrics.constantVelocityMse.toFixed(5)} (+${wmHoldoutMetrics.gainVsConstVelPct.toFixed(1)}%) | ActionAbl: ${wmHoldoutMetrics.actionAblatedMse.toFixed(5)} (+${wmHoldoutMetrics.actionAblationDegradationPct.toFixed(1)}%) | OOD MSE: ${wmHoldoutOodMetrics.modelMse.toFixed(5)}`,
  );
  console.log(
    `Paired Counterfactuals (12 joints): CosSim=${counterfactuals.meanCosineSimilarity.toFixed(3)}, PredMSE=${counterfactuals.meanInterventionPredMse.toFixed(5)} vs Persist=${counterfactuals.meanPersistenceMse.toFixed(5)}`,
  );
  console.log(
    `Real Selector Ablation (${selectorRealAblation.totalTrainingEpisodesPerArm} eps/arm): Intrinsic=${(selectorRealAblation.intrinsicArm.finalSuccessRate * 100).toFixed(1)}% (minJ ${(selectorRealAblation.intrinsicArm.minPerJointSuccessRate * 100).toFixed(1)}%) vs Uniform=${(selectorRealAblation.uniformArm.finalSuccessRate * 100).toFixed(1)}% (minJ ${(selectorRealAblation.uniformArm.minPerJointSuccessRate * 100).toFixed(1)}%) | FocusWeak=${(selectorRealAblation.intrinsicWeakJointShare * 100).toFixed(1)}% vs ${(selectorRealAblation.uniformWeakJointShare * 100).toFixed(1)}%`,
  );
  console.log(`RunBundle written to artifacts/runs/s0_latest (SHA256: ${fileHashes['run_report.json'].slice(0, 16)}...)`);

  env.dispose();
  envB.dispose();
}

void main();
