import test from 'node:test';
import assert from 'node:assert/strict';

import {RapierUpperBodyEnv} from '../physics/rapierEnvironment.ts';
import {SeededRng, packSensorPacket39D} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS} from '../sim/viviContract.ts';
import {evaluateSelectorAblation, IntrinsicGoalSelector} from './intrinsicSelector.ts';
import {
  RecurrentWorldModel,
  WorldModelActionSelector,
  assessWorldModelDomainSuitability,
  type WorldModelTransition,
} from './recurrentWorldModel.ts';
import {RecurrentS0Policy, evaluateS0PolicyOnSpecs, sampleS0EpisodeSpecs} from './s0GoalBabblingLearner.ts';
import {
  RecurrentS1Policy,
  evaluateS1PolicyOnSpecs,
  sampleS1EpisodeSpecs,
} from './s1CoordinatedLearner.ts';
import {decomposePredictiveSubmodels} from './predictiveDiagnostics.ts';
import {
  evaluateMultiSeedSelectorAblation,
  evaluateRealPhysicsSelectorAblation,
} from './realSelectorAblation.ts';

function collectRealRapierEpisodes(
  env: RapierUpperBodyEnv,
  seedStart: number,
  count: number,
  horizon = 20,
): WorldModelTransition[][] {
  const episodes: WorldModelTransition[][] = [];
  for (let e = 0; e < count; e++) {
    const rng = new SeededRng(seedStart + e * 31);
    let res = env.reset(seedStart + e);
    let prev39 = packSensorPacket39D(res.policySensor);
    const transitions: WorldModelTransition[] = [];

    for (let t = 0; t < horizon; t++) {
      const cmd = new Array<number>(DOF_COUNT).fill(0);
      const j = (e * 3 + Math.floor(t / 5)) % DOF_COUNT;
      cmd[j] = rng.uniform(-0.85, 0.85);
      res = env.step({commandMode: 'torque_norm', values: cmd});
      const next39 = packSensorPacket39D(res.policySensor);
      transitions.push({
        sensor39: new Float32Array(prev39),
        appliedAction12: new Float32Array(res.actionRecord.appliedActionNorm),
        nextSensor39: new Float32Array(next39),
      });
      prev39 = next39;
    }
    episodes.push(transitions);
  }
  return episodes;
}

test('RecurrentWorldModel learns from Train split, beats Persistence & Action-Ablation on Holdout, and serializes bit-exactly', async () => {
  const env = new RapierUpperBodyEnv();
  await env.init();

  const trainEps = collectRealRapierEpisodes(env, 1000, 18, 22);
  const valEps = collectRealRapierEpisodes(env, 3000, 4, 22);
  const holdoutEps = collectRealRapierEpisodes(env, 9000, 6, 22);

  const wm = new RecurrentWorldModel(42);
  wm.trainOnEpisodes(trainEps, valEps, {epochs: 16, learningRate: 0.012});

  const holdout = wm.evaluate(holdoutEps);
  assert.ok(
    holdout.modelMse < holdout.persistenceMse,
    `WorldModel holdout MSE ${holdout.modelMse.toFixed(6)} did not beat Persistence ${holdout.persistenceMse.toFixed(6)}`,
  );
  assert.ok(
    holdout.actionAblatedMse > holdout.modelMse,
    `Action-ablated MSE ${holdout.actionAblatedMse.toFixed(6)} should degrade vs action-conditioned ${holdout.modelMse.toFixed(6)}`,
  );
  assert.ok(Number.isFinite(holdout.uncertaintyErrorRatio) && holdout.uncertaintyErrorRatio > 0);
  assert.ok(Number.isFinite(holdout.uncertaintyCorrelation));

  const badSuitability = assessWorldModelDomainSuitability('ood_probe', {
    ...holdout,
    gainVsPersistencePct: 1.5,
    uncertaintyErrorRatio: 0.01,
  });
  assert.equal(badSuitability.validated, false);
  assert.equal(badSuitability.status, 'failed_ood');

  // Bit-exact JSON export & reload test
  const json = wm.toJSON();
  const reloaded = RecurrentWorldModel.fromJSON(JSON.parse(JSON.stringify(json)));
  const h0 = new Float64Array(wm.hiddenDim);
  const sample = holdoutEps[0][3];
  const f1 = wm.forwardStep(sample.sensor39, sample.appliedAction12, h0);
  const f2 = reloaded.forwardStep(sample.sensor39, sample.appliedAction12, h0);
  let maxDiff = 0;
  for (let i = 0; i < f1.predNext36.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(f1.predNext36[i] - f2.predNext36[i]));
  }
  assert.equal(maxDiff, 0);

  // Decompose predictive submodels (Body vs Physics/Contact vs Self-Model attribution)
  const sub = decomposePredictiveSubmodels(
    wm,
    sample.sensor39,
    Array.from(sample.appliedAction12),
    sample.nextSensor39,
    h0,
    h0,
  );
  assert.ok(sub.decomposition.bodyModelMse >= 0);
  assert.ok(sub.decomposition.physicsContactMse >= 0);
  assert.ok(
    sub.decomposition.selfAttributionShare >= 0 && sub.decomposition.selfAttributionShare <= 1,
  );

  // Verify WorldModelActionSelector produces non-trivial action minimizing predicted cost
  const selector = new WorldModelActionSelector();
  const targetQ = VIVI_JOINTS.map((j, idx) => (idx === 2 ? j.homeRad + 0.55 : j.homeRad));
  const step0 = env.reset(700);
  const mpcChoice = selector.selectAction(wm, h0, step0.policySensor, targetQ);
  assert.ok(
    mpcChoice.predictedBestCost <= mpcChoice.predictedZeroActionCost,
    `MPC cost ${mpcChoice.predictedBestCost} exceeded zero-action cost ${mpcChoice.predictedZeroActionCost}`,
  );
  env.dispose();
});

test('Home-Hold receives low convergence-aware stability and RecurrentS0Policy serializes bit-exactly', async () => {
  const env = new RapierUpperBodyEnv();
  await env.init();

  const specs = sampleS0EpisodeSpecs(41200, 1, 24);
  const homeEval = evaluateS0PolicyOnSpecs(env, 'Home-Hold', specs, {kind: 'home_hold'});
  assert.ok(
    homeEval.meanStabilityScore < 0.2,
    `Idle Home-Hold stability (${homeEval.meanStabilityScore.toFixed(3)}) must reflect non-convergence (<0.2)`,
  );
  assert.ok(homeEval.aggregateSettledRate <= homeEval.aggregateSuccessRate);

  const pol = new RecurrentS0Policy(77);
  const restored = RecurrentS0Policy.fromJSON(JSON.parse(JSON.stringify(pol.toJSON())));
  let weightDiff = 0;
  for (let i = 0; i < pol.wz.length; i++) {
    weightDiff = Math.max(weightDiff, Math.abs(pol.wz[i] - restored.wz[i]));
  }
  assert.equal(weightDiff, 0);

  const stepRes = env.reset(314, {disableVisionRaycasts: true});
  const h0 = new Float64Array(pol.hiddenDim);
  const out1 = pol.selectAction(stepRes.policySensor, 2, VIVI_JOINTS[2].homeRad + 0.3, h0);
  const out2 = restored.selectAction(stepRes.policySensor, 2, VIVI_JOINTS[2].homeRad + 0.3, h0);
  assert.equal(Math.abs(out1.actionScalar - out2.actionScalar), 0);

  const evalReport = evaluateS0PolicyOnSpecs(env, 'Parity-Check', specs, {
    kind: 'recurrent_s0',
    policy: restored,
  });
  assert.equal(evalReport.totalEpisodes, DOF_COUNT);
  assert.ok(Number.isFinite(evalReport.meanSettlingSteps));
  assert.ok(evalReport.meanStabilityScore >= 0 && evalReport.meanStabilityScore <= 1);
  env.dispose();
});

test('IntrinsicGoalSelector 3-arm A/B/C split ablation and S1 coupled multi-joint policy work cleanly', async () => {
  const sel = new IntrinsicGoalSelector();
  sel.seedInitialCompetence(VIVI_JOINTS.map((_, i) => (i === 5 ? 0.1 : 0.95)));
  const stats = sel.getStats();
  assert.ok(stats[5].priorityScore > stats[0].priorityScore);

  const syntheticCheck = evaluateSelectorAblation(505, 240);
  assert.equal(syntheticCheck.methodology, 'synthetic_unit_check_only');
  assert.ok(syntheticCheck.intrinsicWeakJointShare > syntheticCheck.uniformWeakJointShare + 0.15);

  const env = new RapierUpperBodyEnv();
  await env.init();
  const realAblation = evaluateRealPhysicsSelectorAblation(env, {
    seed: 606,
    rounds: 2,
    episodesPerRound: 6,
    horizonSteps: 14,
    calibrationEpisodesPerJoint: 1,
    evalEpisodesPerJoint: 1,
  });
  assert.equal(realAblation.methodology, 'real_coupled_rapier_ppo_3arm_abc_split');
  assert.equal(realAblation.splitManifest.disjointVerified, true);
  assert.equal(realAblation.competenceWeightedArm.armName, 'competence_weighted');
  assert.equal(realAblation.intrinsicArm.armName, 'intrinsic_selector');

  const multiSeed = evaluateMultiSeedSelectorAblation(env, {
    seeds: [606, 707],
    rounds: 2,
    episodesPerRound: 6,
    horizonSteps: 14,
    calibrationEpisodesPerJoint: 1,
    evalEpisodesPerJoint: 1,
  });
  assert.equal(multiSeed.seeds.length, 2);
  assert.ok(Number.isFinite(multiSeed.arms.intrinsic.ci95SuccessRate));

  const s1 = new RecurrentS1Policy(404);
  const s1Res = s1.trainOnEnvironment(env, {
    batches: 3,
    episodesPerGroup: 1,
    seedBase: 220000,
    horizonSteps: 18,
    learningRate: 0.02,
  });
  assert.equal(s1Res.batches, 3);
  const s1Specs = sampleS1EpisodeSpecs(995000, 1, 18);
  const s1Eval = evaluateS1PolicyOnSpecs(env, 'S1-Smoke', s1Specs, {
    kind: 'recurrent_s1',
    policy: s1,
  });
  assert.equal(s1Eval.totalEpisodes, 3);
  assert.equal(s1Eval.perGroup.length, 3);
  env.dispose();
});
