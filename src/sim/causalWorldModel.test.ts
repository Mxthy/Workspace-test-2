import test from 'node:test';
import assert from 'node:assert/strict';

import {CausalWorldModel} from './causalWorldModel.ts';
import {
  DOF_COUNT,
  computeBoundedPdTorque,
  computeEgoVestibular,
  type EgoStateSnapshot,
} from './viviContract.ts';

function runSyntheticClosedLoopSteps(steps: number, touchLeftHand = 0, audioOnset = 0) {
  const model = new CausalWorldModel();
  model.setLearningRate(0.12);

  const qpos = new Array<number>(DOF_COUNT).fill(0);
  const qvel = new Array<number>(DOF_COUNT).fill(0);
  const dt = 0.02;

  let firstWindowMse = 0;
  let lastDiag = null;

  for (let s = 0; s < steps; s++) {
    const t = s * dt;
    const applied = new Array<number>(DOF_COUNT).fill(0);
    for (let j = 0; j < DOF_COUNT; j++) {
      const target = 0.45 * Math.sin(t * 1.8 + j * 0.5);
      const {torque, normalizedApplied} = computeBoundedPdTorque(j, qpos[j], qvel[j], target, 1.0);
      applied[j] = normalizedApplied;
      const accel = torque * 2.4 - qvel[j] * 1.6;
      qvel[j] += accel * dt;
      qpos[j] += qvel[j] * dt;
    }

    const vest = computeEgoVestibular(qpos[0], qpos[1], qvel[0], qvel[1]);
    const snapshot: EgoStateSnapshot = {
      simTimeSec: t,
      stepCount: s,
      workerStepMs: 0.3,
      qpos: [...qpos],
      qvel: [...qvel],
      lastAppliedAction: applied,
      gravityEgo: vest.gravityEgo,
      gyroEgo: vest.gyroEgo,
      touch: [0, 0, touchLeftHand, 0, 0, 0],
      audio: [audioOnset > 0 ? 0.6 : 0, audioOnset > 0 ? 0.8 : 0, audioOnset],
      headPos: {x: 0, y: 1.4, z: -1.35},
      leftHandPos: {x: -0.2, y: 1.1, z: -1.1},
      rightHandPos: {x: 0.2, y: 1.1, z: -1.1},
      orbPos: {x: -0.3, y: 1.15, z: -1.05},
      activeJointIndex: 2,
    };

    const diag = model.step(snapshot, 'babbling', dt);
    if (s === 12) firstWindowMse = diag.esmMse;
    lastDiag = diag;
  }

  return {firstWindowMse, lastDiag: lastDiag!};
}

test('CausalWorldModel learns online transitions and passes counterfactual action sensitivity', () => {
  const {firstWindowMse, lastDiag} = runSyntheticClosedLoopSteps(180);

  assert.ok(
    lastDiag.esmMse < firstWindowMse,
    `Expected online ESM MSE to drop: first=${firstWindowMse}, final=${lastDiag.esmMse}`,
  );
  assert.ok(
    lastDiag.esmGainPct > 10,
    `Expected ESM to outperform persistence (>10%), got ${lastDiag.esmGainPct.toFixed(2)}%`,
  );
  assert.ok(
    lastDiag.causalActionSensitivity > 0.001,
    `Expected non-zero counterfactual action sensitivity, got ${lastDiag.causalActionSensitivity}`,
  );
});

test('Global Workspace prioritizes Tactile-Reflex on high touch and Orient-Audio on audio impulse', () => {
  const tactileRun = runSyntheticClosedLoopSteps(40, 0.72, 0);
  assert.equal(tactileRun.lastDiag.workspace, 'Tactile-Reflex');

  const model = new CausalWorldModel();
  const snap: EgoStateSnapshot = {
    simTimeSec: 0.5,
    stepCount: 25,
    workerStepMs: 0.2,
    qpos: new Array(12).fill(0),
    qvel: new Array(12).fill(0),
    lastAppliedAction: new Array(12).fill(0),
    gravityEgo: [0, -1, 0],
    gyroEgo: [0, 0, 0],
    touch: [0, 0, 0, 0, 0, 0],
    audio: [0.5, 0.85, 0.9],
    headPos: {x: 0, y: 1.4, z: -1.35},
    leftHandPos: {x: -0.2, y: 1.1, z: -1.1},
    rightHandPos: {x: 0.2, y: 1.1, z: -1.1},
    orbPos: {x: -0.3, y: 1.15, z: -1.05},
    activeJointIndex: -1,
  };
  const diag = model.step(snap, 'reach', 0.02);
  assert.equal(diag.workspace, 'Orient-Audio');
});
