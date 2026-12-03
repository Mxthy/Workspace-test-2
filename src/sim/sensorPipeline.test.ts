import test from 'node:test';
import assert from 'node:assert/strict';

import {
  SensorObservationPipeline,
  WORLD_MODEL_SENSOR_DIM,
  packSensorPacket39D,
  transformWorldPointToHeadEgo,
} from './sensorPipeline.ts';
import {DOF_COUNT, EGO_VISION_DIM, type EgoStateSnapshot} from './viviContract.ts';

function makeSnapshot(stepCount: number, qposVal: number, pulseTouch = 0): EgoStateSnapshot {
  return {
    simTimeSec: stepCount * 0.02,
    stepCount,
    workerStepMs: 0.2,
    qpos: new Array(DOF_COUNT).fill(qposVal),
    qvel: new Array(DOF_COUNT).fill(0.1),
    lastAppliedAction: new Array(DOF_COUNT).fill(0.25),
    gravityEgo: [0, -1, 0],
    gyroEgo: [0, 0.05, 0],
    touch: [pulseTouch, 0, 0.4, 0, 0, 0],
    touchReal: [0, 0, 0.4, 0, 0, 0],
    audio: [-0.3, 0.6, 0.8],
    egoVision: new Array(EGO_VISION_DIM).fill(0.5),
    headPos: {x: 0, y: 1.4, z: -1.35},
    headQuat: [0, 0, 0, 1],
    leftHandPos: {x: -0.25, y: 1.15, z: -1.15},
    rightHandPos: {x: 0.25, y: 1.15, z: -1.15},
    orbPos: {x: 9.9, y: 9.9, z: 9.9},
    activeJointIndex: 0,
    diagnosticTruth: {
      orbWorldPos: {x: 9.9, y: 9.9, z: 9.9},
      rawContactImpulseNm: 3.14,
      touchDiagnosticInjection: [pulseTouch, 0, 0, 0, 0, 0],
      hasDiagnosticTouchInjection: pulseTouch > 0,
      jointLimitViolations: 0,
      coupledPhysicsEngine: 'rapier3d_coupled_revolute_v2',
    },
  };
}

test('SensorObservationPipeline enforces configurable ring-buffer delay and isolates DiagnosticTruth', () => {
  const pipeline = new SensorObservationPipeline(42, {
    qposNoiseStd: 0,
    qvelNoiseStd: 0,
    vestibularNoiseStd: 0,
    touchNoiseStd: 0,
    audioNoiseStd: 0,
    visionNoiseStd: 0,
    delaySteps: 2,
  });

  const out0 = pipeline.observe(makeSnapshot(0, 0.1, 0.99));
  assert.equal(out0.policySensor.stepCount, 0);
  // Delayed by 2 steps once buffer fills
  pipeline.observe(makeSnapshot(1, 0.2, 0.99));
  const out2 = pipeline.observe(makeSnapshot(2, 0.3, 0.99));
  assert.equal(out2.policySensor.stepCount, 0);
  assert.ok(Math.abs(out2.policySensor.qpos[0] - 0.1) < 1e-6);

  // Privileged DiagnosticTruth (orbWorldPos=9.9, touchDiagnosticInjection=0.99) MUST NOT leak into policySensor
  assert.equal(out2.policySensor.touchReal[0], 0);
  assert.equal(out2.policySensor.touchReal[2], 0.4);
  assert.equal((out2.policySensor as unknown as Record<string, unknown>).orbWorldPos, undefined);
  assert.equal(out2.diagnosticTruth?.hasDiagnosticTouchInjection, true);

  const vec39 = packSensorPacket39D(out2.policySensor);
  assert.equal(vec39.length, WORLD_MODEL_SENSOR_DIM);
});

test('transformWorldPointToHeadEgo rotates world vectors into head quaternion local frame', () => {
  const sin45 = Math.sin(Math.PI / 4);
  const cos45 = Math.cos(Math.PI / 4);
  // Head rotated +90 deg around Y (yaw left, facing +X instead of +Z)
  const ego = transformWorldPointToHeadEgo(
    {x: 1.0, y: 1.4, z: -1.35},
    {x: 0, y: 1.4, z: -1.35},
    [0, sin45, 0, cos45],
  );
  assert.ok(Math.abs(ego.x) < 1e-5);
  assert.ok(Math.abs(ego.y) < 1e-5);
  assert.ok(Math.abs(ego.z - 1.0) < 1e-5);
});
