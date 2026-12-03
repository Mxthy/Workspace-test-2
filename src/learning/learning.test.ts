import test from 'node:test';
import assert from 'node:assert/strict';

import {RapierUpperBodyEnv} from '../physics/rapierEnvironment.ts';
import {SeededRng, packSensorPacket39D} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS} from '../sim/viviContract.ts';
import {evaluateSelectorAblation, IntrinsicGoalSelector} from './intrinsicSelector.ts';
import {
  RecurrentWorldModel,
  WorldModelActionSelector,
  type WorldModelTransition,
} from './recurrentWorldModel.ts';
import {RecurrentS0Policy, evaluateS0PolicyOnSpecs, sampleS0EpisodeSpecs} from './s0GoalBabblingLearner.ts';
import {evaluateRealPhysicsSelectorAblation} from './realSelectorAblation.ts';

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

test('RecurrentS0Policy serializes & restores with zero weight or action parity drift', async () => {
  const env = new RapierUpperBodyEnv();
  await env.init();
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
  let hiddenDiff = 0;
  for (let i = 0; i < out1.hNext.length; i++) {
    hiddenDiff = Math.max(hiddenDiff, Math.abs(out1.hNext[i] - out2.hNext[i]));
  }
  assert.equal(hiddenDiff, 0);

  const specs = sampleS0EpisodeSpecs(41200, 1, 12);
  const evalReport = evaluateS0PolicyOnSpecs(env, 'Parity-Check', specs, {
    kind: 'recurrent_s0',
    policy: restored,
  });
  assert.equal(evalReport.totalEpisodes, DOF_COUNT);
  assert.ok(Number.isFinite(evalReport.meanSettlingSteps));
  assert.ok(evalReport.meanStabilityScore >= 0 && evalReport.meanStabilityScore <= 1);
  env.dispose();
});

test('IntrinsicGoalSelector unit check and real-physics Rapier ablation structure work cleanly', async () => {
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
    rounds: 3,
    episodesPerRound: 6,
    horizonSteps: 16,
    evalEpisodesPerJoint: 1,
  });
  assert.equal(realAblation.methodology, 'real_coupled_rapier_ppo_ablation');
  assert.equal(realAblation.totalTrainingEpisodesPerArm, 18);
  assert.equal(realAblation.uniformArm.selectionCountsByJoint.length, DOF_COUNT);
  assert.equal(realAblation.intrinsicArm.selectionCountsByJoint.length, DOF_COUNT);
  env.dispose();
});
