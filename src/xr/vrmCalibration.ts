import {VIVI_ANTHROPOMETRY, type Vec3Tuple} from '../sim/viviContract.ts';

export type VrmCalibrationStatus =
  | 'procedural_verified'
  | 'vrm_calibrated'
  | 'vrm_partial_with_warnings'
  | 'vrm_failed_invalid_hierarchy';

export interface VrmBoneMeasurement {
  present: boolean;
  worldPos?: Vec3Tuple;
}

export interface VrmCalibrationReport {
  status: VrmCalibrationStatus;
  avatarName: string;
  visualSkinOnly: true;
  matchedBones: string[];
  missingBones: string[];
  measuredUpperArmM: number | null;
  measuredForearmM: number | null;
  contractUpperArmM: number;
  contractForearmM: number;
  maxSegmentDeviationPct: number | null;
  warnings: string[];
}

export interface QuestRuntimeAdapterSpec {
  targetDevices: readonly string[];
  sessionApi: string;
  inputMapping: {
    headPoseChannel: string;
    handTrackingChannel: string;
    passthroughGuard: string;
  };
  environmentContract: string;
  deviceVerified: false;
  verificationNote: string;
}

export const QUEST_RUNTIME_ADAPTER_SPEC: QuestRuntimeAdapterSpec = {
  targetDevices: ['Meta Quest 3 (OpenXR WebXR)', 'Android XR (Galaxy XR / XREAL AURA)'],
  sessionApi: 'WebXR immersive-ar + xrblocks.Options (hand tracking + depth)',
  inputMapping: {
    headPoseChannel: 'head_ego IMU + WebXR viewer reference space',
    handTrackingChannel: '25-joint WebXR hand joints -> IPhysicsEnvironment tactile orb & perturbation triggers',
    passthroughGuard: 'Real room passthrough imagery never routed into policy/world-model buffers without explicit local permission',
  },
  environmentContract: 'src/physics/environmentInterface.ts (IPhysicsEnvironment)',
  deviceVerified: false,
  verificationNote:
    'Honesty boundary: Verified in Desktop Chromium + headless software WebGL simulator only. Physical Quest 3 / Android XR device-in-loop calibration & latency tests remain pending.',
};

export const PROCEDURAL_VRM_CALIBRATION_REPORT: VrmCalibrationReport = {
  status: 'procedural_verified',
  avatarName: 'Procedural DCs_Vivi_n_v01 (12-DoF)',
  visualSkinOnly: true,
  matchedBones: [
    'neck',
    'head',
    'leftUpperArm',
    'leftLowerArm',
    'leftHand',
    'rightUpperArm',
    'rightLowerArm',
    'rightHand',
  ],
  missingBones: [],
  measuredUpperArmM: VIVI_ANTHROPOMETRY.upperArmLength,
  measuredForearmM: VIVI_ANTHROPOMETRY.forearmLength,
  contractUpperArmM: VIVI_ANTHROPOMETRY.upperArmLength,
  contractForearmM: VIVI_ANTHROPOMETRY.forearmLength,
  maxSegmentDeviationPct: 0,
  warnings: [],
};

function dist3(a?: Vec3Tuple, b?: Vec3Tuple): number | null {
  if (!a || !b) return null;
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/**
 * Verifies humanoid hierarchy completeness and measures world-space arm segment
 * lengths after pedestal fit scaling, explicitly flagging visualSkinOnly = true.
 */
export function inspectVrmHierarchyCalibration(input: {
  avatarName: string;
  bones: Record<string, VrmBoneMeasurement>;
}): VrmCalibrationReport {
  const required = [
    'neck',
    'head',
    'leftUpperArm',
    'leftLowerArm',
    'leftHand',
    'rightUpperArm',
    'rightLowerArm',
    'rightHand',
  ] as const;

  const matchedBones: string[] = [];
  const missingBones: string[] = [];
  for (const key of required) {
    if (input.bones[key]?.present) matchedBones.push(key);
    else missingBones.push(key);
  }

  const lUpper = dist3(input.bones.leftUpperArm?.worldPos, input.bones.leftLowerArm?.worldPos);
  const rUpper = dist3(input.bones.rightUpperArm?.worldPos, input.bones.rightLowerArm?.worldPos);
  const lFore = dist3(input.bones.leftLowerArm?.worldPos, input.bones.leftHand?.worldPos);
  const rFore = dist3(input.bones.rightLowerArm?.worldPos, input.bones.rightHand?.worldPos);

  const upperSamples = [lUpper, rUpper].filter((v): v is number => v !== null && v > 1e-4);
  const foreSamples = [lFore, rFore].filter((v): v is number => v !== null && v > 1e-4);

  const measuredUpperArmM =
    upperSamples.length > 0
      ? upperSamples.reduce((a, b) => a + b, 0) / upperSamples.length
      : null;
  const measuredForearmM =
    foreSamples.length > 0
      ? foreSamples.reduce((a, b) => a + b, 0) / foreSamples.length
      : null;

  const warnings: string[] = [];
  let maxDeviationPct: number | null = null;
  const devs: number[] = [];
  if (measuredUpperArmM !== null) {
    devs.push(
      (Math.abs(measuredUpperArmM - VIVI_ANTHROPOMETRY.upperArmLength) /
        VIVI_ANTHROPOMETRY.upperArmLength) *
        100,
    );
  }
  if (measuredForearmM !== null) {
    devs.push(
      (Math.abs(measuredForearmM - VIVI_ANTHROPOMETRY.forearmLength) /
        VIVI_ANTHROPOMETRY.forearmLength) *
        100,
    );
  }
  if (devs.length > 0) {
    maxDeviationPct = Math.max(...devs);
    if (maxDeviationPct > 22) {
      warnings.push(
        `Arm segment mismatch (${maxDeviationPct.toFixed(1)}% vs DCs_Vivi_n_v01 contract); Rapier physics remains invariant.`,
      );
    }
  }

  if (missingBones.length > 0) {
    warnings.push(`Missing humanoid bones: ${missingBones.join(', ')}`);
  }

  let status: VrmCalibrationStatus;
  if (matchedBones.length <= 2) {
    status = 'vrm_failed_invalid_hierarchy';
  } else if (missingBones.length > 0 || (maxDeviationPct !== null && maxDeviationPct > 22)) {
    status = 'vrm_partial_with_warnings';
  } else {
    status = 'vrm_calibrated';
  }

  return {
    status,
    avatarName: input.avatarName,
    visualSkinOnly: true,
    matchedBones,
    missingBones,
    measuredUpperArmM,
    measuredForearmM,
    contractUpperArmM: VIVI_ANTHROPOMETRY.upperArmLength,
    contractForearmM: VIVI_ANTHROPOMETRY.forearmLength,
    maxSegmentDeviationPct: maxDeviationPct,
    warnings,
  };
}
