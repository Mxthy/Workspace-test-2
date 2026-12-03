import test from 'node:test';
import assert from 'node:assert/strict';

import {RapierUpperBodyEnv} from './rapierEnvironment.ts';
import {VIVI_JOINTS} from '../sim/viviContract.ts';

test('Coupled Rapier chain propagates shoulder motion to elbow/hand and neck motion to IMU/ego-vision', async () => {
  const env = new RapierUpperBodyEnv();
  await env.init();

  const startRes = env.reset(101);
  const startLeftHandZ = startRes.snapshot.leftHandPos.z;
  const startGyroY = startRes.snapshot.gyroEgo[1];

  // Apply torque to l_shoulder_pitch (joint 2) -> coupled arm + hand must swing forward (+Z) and upward (+Y)
  const startLeftHandY = startRes.snapshot.leftHandPos.y;
  let movedHandZ = startLeftHandZ;
  let movedHandY = startLeftHandY;
  for (let s = 0; s < 20; s++) {
    const torque = new Array(12).fill(0);
    torque[2] = 0.70;
    const mask = new Array(12).fill(false);
    mask[2] = true;
    const res = env.step({
      commandMode: 'torque_norm',
      values: torque,
      activeJointMask: mask,
      holdReferenceRad: VIVI_JOINTS.map((j) => j.homeRad),
    });
    movedHandZ = res.snapshot.leftHandPos.z;
    movedHandY = res.snapshot.leftHandPos.y;
  }
  assert.ok(
    movedHandZ - startLeftHandZ > 0.08 && movedHandY - startLeftHandY > 0.08,
    `Expected coupled shoulder torque to swing hand forward+up: start=(${startLeftHandY.toFixed(3)}, ${startLeftHandZ.toFixed(3)}) end=(${movedHandY.toFixed(3)}, ${movedHandZ.toFixed(3)})`,
  );

  // Apply torque to neck_yaw (joint 0) -> real head gyroEgo[1] and 32D egoVision must register motion
  env.reset(102);
  let maxGyroYaw = Math.abs(startGyroY);
  let visionSum = 0;
  for (let s = 0; s < 12; s++) {
    const torque = new Array(12).fill(0);
    torque[0] = 0.7;
    const mask = new Array(12).fill(false);
    mask[0] = true;
    const res = env.step({
      commandMode: 'torque_norm',
      values: torque,
      activeJointMask: mask,
      holdReferenceRad: VIVI_JOINTS.map((j) => j.homeRad),
    });
    maxGyroYaw = Math.max(maxGyroYaw, Math.abs(res.snapshot.gyroEgo[1]));
    visionSum = res.snapshot.egoVision!.reduce((a, b) => a + b, 0);
  }
  assert.ok(maxGyroYaw > 0.3, `Expected head IMU gyro response, got ${maxGyroYaw}`);
  assert.ok(visionSum > 0.1, `Expected 8x4 head ego-vision depth rays to detect scene/body, got sum=${visionSum}`);
  env.dispose();
});

test('Physical joint limits constrain dynamic bodies and orb collision exerts real reaction on arm', async () => {
  const env = new RapierUpperBodyEnv();
  await env.init();
  const base = env.reset(202);

  // Push l_wrist past maxRad (+0.85) with max torque; Rapier solver must limit rotation
  let maxWrist = 0;
  for (let s = 0; s < 40; s++) {
    const torque = new Array(12).fill(0);
    torque[6] = 1.0;
    const mask = new Array(12).fill(false);
    mask[6] = true;
    const res = env.step({
      commandMode: 'torque_norm',
      values: torque,
      activeJointMask: mask,
      holdReferenceRad: VIVI_JOINTS.map((j) => j.homeRad),
    });
    maxWrist = res.snapshot.qpos[6];
  }
  assert.ok(
    maxWrist <= VIVI_JOINTS[6].maxRad + 0.08,
    `Wrist exceeded physical limit: ${maxWrist.toFixed(3)} > ${VIVI_JOINTS[6].maxRad}`,
  );

  // Drop orb right onto left hand -> must produce BOTH non-zero touchReal[2] AND real joint velocity recoil
  const r2 = env.reset(303, {
    orbPos: {
      x: base.snapshot.leftHandPos.x,
      y: base.snapshot.leftHandPos.y + 0.09,
      z: base.snapshot.leftHandPos.z,
    },
  });
  let maxRealTouch = 0;
  let maxElbowRecoil = 0;
  for (let s = 0; s < 20; s++) {
    const res = env.step({commandMode: 'torque_norm', values: new Array(12).fill(0)});
    maxRealTouch = Math.max(maxRealTouch, res.snapshot.touchReal?.[2] ?? 0);
    maxElbowRecoil = Math.max(maxElbowRecoil, Math.abs(res.snapshot.qvel[5]));
  }
  assert.ok(maxRealTouch > 0.1, `Expected real Rapier contact touch on l_hand, got ${maxRealTouch}`);
  assert.ok(maxElbowRecoil > 0.02, `Expected physical orb collision recoil on elbow qvel, got ${maxElbowRecoil}`);
  assert.equal(r2.diagnosticTruth.hasDiagnosticTouchInjection, false);
  env.dispose();
});

test('Deterministic seeds and cloned counterfactual branches behave identically then diverge on distinct actions', async () => {
  const envA = new RapierUpperBodyEnv();
  const envB = new RapierUpperBodyEnv();
  await envA.init();
  await envB.init();

  envA.reset(777);
  for (let s = 0; s < 5; s++) {
    envA.step({commandMode: 'position_rad', values: VIVI_JOINTS.map((j) => j.homeRad)});
  }

  // Clone exact state from envA into envB
  const snap = envA.exportStateSnapshot();
  envB.restoreStateSnapshot(snap);

  // Step both with identical torque -> WASM f32 precision (<1e-5 rad)
  const actSame = new Array(12).fill(0);
  actSame[2] = 0.65;
  const sameA = envA.step({commandMode: 'torque_norm', values: actSame});
  const sameB = envB.step({commandMode: 'torque_norm', values: actSame});
  const diffSame = Math.abs(sameA.snapshot.qpos[2] - sameB.snapshot.qpos[2]);
  assert.ok(diffSame < 1e-5, `Cloned physics determinism diff=${diffSame}`);

  // Now fork again from same snapshot with opposite torques (+0.8 vs -0.8) -> real divergence
  envA.restoreStateSnapshot(snap);
  envB.restoreStateSnapshot(snap);
  const posAct = new Array(12).fill(0);
  posAct[5] = 0.85;
  const negAct = new Array(12).fill(0);
  negAct[5] = -0.85;
  for (let s = 0; s < 6; s++) {
    envA.step({commandMode: 'torque_norm', values: posAct});
    envB.step({commandMode: 'torque_norm', values: negAct});
  }
  const branchA = envA.step({commandMode: 'torque_norm', values: posAct});
  const branchB = envB.step({commandMode: 'torque_norm', values: negAct});
  assert.ok(
    branchA.snapshot.qpos[5] - branchB.snapshot.qpos[5] > 0.08,
    `Paired counterfactual branches should diverge physically: A=${branchA.snapshot.qpos[5]} B=${branchB.snapshot.qpos[5]}`,
  );

  envA.dispose();
  envB.dispose();
});
