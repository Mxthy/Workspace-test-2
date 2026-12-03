import test from 'node:test';
import assert from 'node:assert/strict';

import {
  DOF_COUNT,
  EGO_OBS_DIM,
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  computeBoundedPdTorque,
  computeEgoVestibular,
  computePolicyTargets,
  computeViviKinematics,
  packEgoObservation57D,
  type EgoStateSnapshot,
} from './viviContract.ts';

test('Vivi contract matches DCs_Vivi_n_v01 anthropometry and 12-DoF joint limits', () => {
  assert.equal(VIVI_JOINTS.length, 12);
  assert.equal(VIVI_ANTHROPOMETRY.upperArmLength, 0.1863);
  assert.equal(VIVI_ANTHROPOMETRY.forearmLength, 0.1798);

  const kin = computeViviKinematics({x: 0, y: 0, z: -1.35}, new Array(12).fill(0));
  const leftShoulder = {
    x: -VIVI_ANTHROPOMETRY.shoulderHalfWidth,
    y: VIVI_ANTHROPOMETRY.shoulderY,
    z: -1.35,
  };
  const upperArmDist = Math.hypot(
    kin.leftElbowPos.x - leftShoulder.x,
    kin.leftElbowPos.y - leftShoulder.y,
    kin.leftElbowPos.z - leftShoulder.z,
  );
  const forearmDist = Math.hypot(
    kin.leftHandPos.x - kin.leftElbowPos.x,
    kin.leftHandPos.y - kin.leftElbowPos.y,
    kin.leftHandPos.z - kin.leftElbowPos.z,
  );

  assert.ok(Math.abs(upperArmDist - 0.1863) < 1e-4, `upperArmDist=${upperArmDist}`);
  assert.ok(Math.abs(forearmDist - 0.1798) < 1e-4, `forearmDist=${forearmDist}`);
});

test('Bounded PD torque enforces maxTorque and normalizes last_applied_action to [-1, 1]', () => {
  const resPos = computeBoundedPdTorque(2, -1.0, 0, 1.8, 2.0);
  assert.equal(resPos.torque, VIVI_JOINTS[2].maxTorque);
  assert.equal(resPos.normalizedApplied, 1);

  const resNeg = computeBoundedPdTorque(2, 1.5, 0, -1.4, 2.0);
  assert.equal(resNeg.torque, -VIVI_JOINTS[2].maxTorque);
  assert.equal(resNeg.normalizedApplied, -1);
});

test('Policy targets stay strictly within physical joint limits across all modes', () => {
  const modes = ['babbling', 'reach', 'home', 'rest'] as const;
  for (const mode of modes) {
    for (let t = 0; t < 30; t += 0.7) {
      const {targets} = computePolicyTargets({
        mode,
        simTimeSec: t,
        rigOrigin: {x: 0, y: 0, z: -1.35},
        orbPos: {x: 0.45, y: 1.35, z: -0.9},
        audioCuePos: {x: -0.6, y: 1.5, z: -0.8},
        audioCueEnergy: 0.9,
        touch: [0.6, 0, 0, 0, 0, 0],
      });
      assert.equal(targets.length, DOF_COUNT);
      for (let i = 0; i < DOF_COUNT; i++) {
        assert.ok(
          targets[i] >= VIVI_JOINTS[i].minRad - 1e-6 &&
            targets[i] <= VIVI_JOINTS[i].maxRad + 1e-6,
          `mode=${mode} joint=${VIVI_JOINTS[i].id} target=${targets[i]}`,
        );
      }
    }
  }
});

test('57D ego observation packs cleanly and vestibular gravity remains unit-length', () => {
  const vest = computeEgoVestibular(0.35, -0.25, 0.1, -0.2);
  const gNorm = Math.hypot(...vest.gravityEgo);
  assert.ok(Math.abs(gNorm - 1.0) < 1e-5);

  const snap: EgoStateSnapshot = {
    simTimeSec: 1.0,
    stepCount: 50,
    workerStepMs: 0.4,
    qpos: new Array(12).fill(0.1),
    qvel: new Array(12).fill(-0.2),
    lastAppliedAction: new Array(12).fill(0.5),
    gravityEgo: vest.gravityEgo,
    gyroEgo: vest.gyroEgo,
    touch: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    audio: [-0.25, 0.8, 0.4],
    headPos: {x: 0, y: 1.4, z: -1.35},
    leftHandPos: {x: -0.2, y: 1.1, z: -1.2},
    rightHandPos: {x: 0.2, y: 1.1, z: -1.2},
    orbPos: {x: -0.35, y: 1.15, z: -1.05},
    activeJointIndex: 2,
  };
  const packed = packEgoObservation57D(snap, [0.4, 0.2, 0.7], [0.3, 0.1, 0.95]);
  assert.equal(packed.length, EGO_OBS_DIM);
  assert.ok(Math.abs(packed[0] - 0.1) < 1e-5);
  assert.ok(Math.abs(packed[12] + 0.2) < 1e-5);
  assert.ok(Math.abs(packed[24] - 0.5) < 1e-5);
  assert.ok(Math.abs(packed[56] - 0.95) < 1e-5);
});
