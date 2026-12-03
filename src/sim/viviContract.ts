export type PolicyMode =
  | 'babbling'
  | 'reach'
  | 'home'
  | 'rest'
  | 'learned_s0'
  | 'learned_s1'
  | 'mpc_wm';

export type TouchZoneId =
  | 'head'
  | 'torso'
  | 'l_hand'
  | 'r_hand'
  | 'l_arm'
  | 'r_arm';

export type JointCommandMode = 'position_rad' | 'torque_norm';

export interface Vec3Tuple {
  x: number;
  y: number;
  z: number;
}

export interface JointSpec {
  id: string;
  label: string;
  parentLink: string;
  childLink: string;
  localAxis: [number, number, number];
  minRad: number;
  maxRad: number;
  maxTorque: number;
  kp: number;
  kd: number;
  homeRad: number;
  provisionalMassKg: number;
  segmentLengthM: number;
}

/**
 * Measured upper-body dimensions from DCs_Vivi_n_v01.vrm (Vivi_GoalBabbling_v0.3):
 * upperArm = 0.1863 m, forearm = 0.1798 m.
 * Note: masses, inertias, damping, and actuator limits are explicitly marked
 * provisional engineering assumptions and exposed via DomainRandomizationConfig.
 */
export const VIVI_ANTHROPOMETRY = {
  pedestalHeight: 0.78,
  torsoBaseY: 0.86,
  torsoCenterY: 1.07,
  torsoHeight: 0.42,
  shoulderY: 1.24,
  shoulderHalfWidth: 0.165,
  neckLength: 0.08,
  headRadius: 0.105,
  upperArmLength: 0.1863,
  forearmLength: 0.1798,
  handRadius: 0.042,
  measurementSource: 'DCs_Vivi_n_v01.vrm (arm lengths measured; masses/inertias provisional)',
} as const;

export const TOUCH_ZONES: readonly TouchZoneId[] = [
  'head',
  'torso',
  'l_hand',
  'r_hand',
  'l_arm',
  'r_arm',
] as const;

/**
 * Canonical 12-DoF upper-body articulation contract:
 * 2 Neck + 5 Left Arm + 5 Right Arm in right-handed Y-up (+Z forward).
 */
export const VIVI_JOINTS: readonly JointSpec[] = [
  {
    id: 'neck_yaw',
    label: 'Neck Yaw',
    parentLink: 'torso',
    childLink: 'neck_carrier',
    localAxis: [0, 1, 0],
    minRad: -1.05,
    maxRad: 1.05,
    maxTorque: 0.65,
    kp: 2.2,
    kd: 0.16,
    homeRad: 0.0,
    provisionalMassKg: 0.08,
    segmentLengthM: 0.04,
  },
  {
    id: 'neck_pitch',
    label: 'Neck Pitch',
    parentLink: 'neck_carrier',
    childLink: 'head',
    localAxis: [1, 0, 0],
    minRad: -0.55,
    maxRad: 0.65,
    maxTorque: 3.2,
    kp: 8.0,
    kd: 0.65,
    homeRad: 0.04,
    provisionalMassKg: 1.85,
    segmentLengthM: 0.08,
  },
  {
    id: 'l_shoulder_pitch',
    label: 'L Shoulder Pitch',
    parentLink: 'torso',
    childLink: 'l_pitch_carrier',
    localAxis: [-1, 0, 0],
    minRad: -1.45,
    maxRad: 1.85,
    maxTorque: 8.0,
    kp: 14.0,
    kd: 1.5,
    homeRad: 0.18,
    provisionalMassKg: 0.08,
    segmentLengthM: 0.0,
  },
  {
    id: 'l_shoulder_roll',
    label: 'L Shoulder Roll',
    parentLink: 'l_pitch_carrier',
    childLink: 'l_roll_carrier',
    localAxis: [0, 0, -1],
    minRad: -0.02,
    maxRad: 1.78,
    maxTorque: 7.0,
    kp: 12.0,
    kd: 1.3,
    homeRad: 0.22,
    provisionalMassKg: 0.08,
    segmentLengthM: 0.0,
  },
  {
    id: 'l_shoulder_yaw',
    label: 'L Shoulder Yaw',
    parentLink: 'l_roll_carrier',
    childLink: 'l_upper_arm',
    localAxis: [0, 1, 0],
    minRad: -0.95,
    maxRad: 0.95,
    maxTorque: 0.85,
    kp: 1.4,
    kd: 0.08,
    homeRad: 0.08,
    provisionalMassKg: 0.85,
    segmentLengthM: 0.1863,
  },
  {
    id: 'l_elbow',
    label: 'L Elbow',
    parentLink: 'l_upper_arm',
    childLink: 'l_forearm',
    localAxis: [-1, 0, 0],
    minRad: 0.05,
    maxRad: 2.15,
    maxTorque: 4.5,
    kp: 8.5,
    kd: 0.72,
    homeRad: 0.62,
    provisionalMassKg: 0.58,
    segmentLengthM: 0.1798,
  },
  {
    id: 'l_wrist',
    label: 'L Wrist',
    parentLink: 'l_forearm',
    childLink: 'l_hand',
    localAxis: [0, 0, 1],
    minRad: -0.85,
    maxRad: 0.85,
    maxTorque: 0.38,
    kp: 0.65,
    kd: 0.032,
    homeRad: 0.0,
    provisionalMassKg: 0.24,
    segmentLengthM: 0.06,
  },
  {
    id: 'r_shoulder_pitch',
    label: 'R Shoulder Pitch',
    parentLink: 'torso',
    childLink: 'r_pitch_carrier',
    localAxis: [-1, 0, 0],
    minRad: -1.45,
    maxRad: 1.85,
    maxTorque: 8.0,
    kp: 14.0,
    kd: 1.5,
    homeRad: 0.18,
    provisionalMassKg: 0.08,
    segmentLengthM: 0.0,
  },
  {
    id: 'r_shoulder_roll',
    label: 'R Shoulder Roll',
    parentLink: 'r_pitch_carrier',
    childLink: 'r_roll_carrier',
    localAxis: [0, 0, 1],
    minRad: -0.02,
    maxRad: 1.78,
    maxTorque: 7.0,
    kp: 12.0,
    kd: 1.3,
    homeRad: 0.22,
    provisionalMassKg: 0.08,
    segmentLengthM: 0.0,
  },
  {
    id: 'r_shoulder_yaw',
    label: 'R Shoulder Yaw',
    parentLink: 'r_roll_carrier',
    childLink: 'r_upper_arm',
    localAxis: [0, -1, 0],
    minRad: -0.95,
    maxRad: 0.95,
    maxTorque: 0.85,
    kp: 1.4,
    kd: 0.08,
    homeRad: 0.08,
    provisionalMassKg: 0.85,
    segmentLengthM: 0.1863,
  },
  {
    id: 'r_elbow',
    label: 'R Elbow',
    parentLink: 'r_upper_arm',
    childLink: 'r_forearm',
    localAxis: [-1, 0, 0],
    minRad: 0.05,
    maxRad: 2.15,
    maxTorque: 4.5,
    kp: 8.5,
    kd: 0.72,
    homeRad: 0.62,
    provisionalMassKg: 0.58,
    segmentLengthM: 0.1798,
  },
  {
    id: 'r_wrist',
    label: 'R Wrist',
    parentLink: 'r_forearm',
    childLink: 'r_hand',
    localAxis: [0, 0, -1],
    minRad: -0.85,
    maxRad: 0.85,
    maxTorque: 0.38,
    kp: 0.65,
    kd: 0.032,
    homeRad: 0.0,
    provisionalMassKg: 0.24,
    segmentLengthM: 0.06,
  },
] as const;

export const DOF_COUNT = VIVI_JOINTS.length; // 12
export const TOUCH_DIM = TOUCH_ZONES.length; // 6
export const EGO_VISION_COLS = 8;
export const EGO_VISION_ROWS = 4;
export const EGO_VISION_DIM = EGO_VISION_COLS * EGO_VISION_ROWS; // 32

/**
 * 57D Compact Ego-Observation Contract (legacy + core sensor core):
 *  qpos (12) + qvel (12) + lastAppliedAction (12) + gravityEgo (3) + gyroEgo (3)
 *  + touchReal (6) + audio (3) + needs (3) + homeostasis (3) = 57 floats.
 */
export const EGO_OBS_DIM = 57;

export interface SensorChannelSpec {
  id: string;
  dim: number;
  origin:
    | 'rapier_joint_quaternion'
    | 'rapier_body_angvel_diff'
    | 'actuator_clamp_readback'
    | 'rapier_head_imu'
    | 'rapier_contact_manifold_force'
    | 'head_ego_acoustic_proxy'
    | 'rapier_head_raycast_grid_8x4'
    | 'head_ego_hand_kinematics'
    | 'homeostasis_reg';
  unit: string;
  coordinateFrame: 'joint_local' | 'head_ego' | 'link_surface' | 'internal';
  rateHz: number;
  delaySteps: number;
  noiseStd: number;
  isProxy: boolean;
  isPrivileged: boolean;
}

export const VIVI_SENSOR_CHANNELS: readonly SensorChannelSpec[] = [
  {
    id: 'joint_qpos',
    dim: 12,
    origin: 'rapier_joint_quaternion',
    unit: 'rad',
    coordinateFrame: 'joint_local',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.004,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'joint_qvel',
    dim: 12,
    origin: 'rapier_body_angvel_diff',
    unit: 'rad/s',
    coordinateFrame: 'joint_local',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.015,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'last_applied_action',
    dim: 12,
    origin: 'actuator_clamp_readback',
    unit: 'norm [-1,1]',
    coordinateFrame: 'joint_local',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.0,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'vestibular_gravity',
    dim: 3,
    origin: 'rapier_head_imu',
    unit: 'unit_vec',
    coordinateFrame: 'head_ego',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.008,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'vestibular_gyro',
    dim: 3,
    origin: 'rapier_head_imu',
    unit: 'rad/s',
    coordinateFrame: 'head_ego',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.012,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'touch_real',
    dim: 6,
    origin: 'rapier_contact_manifold_force',
    unit: 'norm [0,1]',
    coordinateFrame: 'link_surface',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.005,
    isProxy: true,
    isPrivileged: false,
  },
  {
    id: 'audio_ego_proxy',
    dim: 3,
    origin: 'head_ego_acoustic_proxy',
    unit: '[pan, prox, onset]',
    coordinateFrame: 'head_ego',
    rateHz: 50,
    delaySteps: 1,
    noiseStd: 0.02,
    isProxy: true,
    isPrivileged: false,
  },
  {
    id: 'hands_ego_pos',
    dim: 6,
    origin: 'head_ego_hand_kinematics',
    unit: 'm',
    coordinateFrame: 'head_ego',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.003,
    isProxy: false,
    isPrivileged: false,
  },
  {
    id: 'ego_vision_depth',
    dim: EGO_VISION_DIM,
    origin: 'rapier_head_raycast_grid_8x4',
    unit: 'proximity [0,1]',
    coordinateFrame: 'head_ego',
    rateHz: 25,
    delaySteps: 1,
    noiseStd: 0.01,
    isProxy: true,
    isPrivileged: false,
  },
  {
    id: 'interoception',
    dim: 6,
    origin: 'homeostasis_reg',
    unit: 'norm [0,1]',
    coordinateFrame: 'internal',
    rateHz: 50,
    delaySteps: 0,
    noiseStd: 0.0,
    isProxy: true,
    isPrivileged: false,
  },
] as const;

/**
 * Strict 4-stage action pipeline trace per 50 Hz physics tick.
 */
export interface ActionPipelineRecord {
  commandMode: JointCommandMode;
  requestedAction: number[]; // length 12: raw command (norm torque or target rad)
  maskedAction: number[]; // length 12: after stage/S0 mask
  appliedTorqueNm: number[]; // length 12: clamped physical torque N*m
  appliedActionNorm: number[]; // length 12: appliedTorqueNm / maxTorque in [-1, 1]
  resultingQpos: number[]; // length 12: measured coupled Rapier angle
  resultingQvel: number[]; // length 12: measured coupled Rapier angular velocity
  resultingQacc: number[]; // length 12: finite-difference angular acceleration
}

/**
 * Privileged ground-truth diagnostics: NEVER fed into policy or world model inputs!
 */
export interface DiagnosticTruth {
  orbWorldPos: Vec3Tuple;
  rawContactImpulseNm: number;
  touchDiagnosticInjection: [number, number, number, number, number, number];
  hasDiagnosticTouchInjection: boolean;
  jointLimitViolations: number;
  coupledPhysicsEngine: 'rapier3d_coupled_revolute_v2';
}

export interface EgoStateSnapshot {
  simTimeSec: number;
  stepCount: number;
  workerStepMs: number;
  qpos: number[]; // length 12
  qvel: number[]; // length 12
  qacc?: number[]; // length 12
  lastAppliedAction: number[]; // length 12 normalized in [-1, 1]
  requestedAction?: number[]; // length 12
  maskedAction?: number[]; // length 12
  appliedTorqueNm?: number[]; // length 12
  gravityEgo: [number, number, number];
  gyroEgo: [number, number, number];
  touch: [number, number, number, number, number, number]; // effective display touch (real + diagnostic if pulsed)
  touchReal?: [number, number, number, number, number, number]; // strictly real Rapier manifold forces
  audio: [number, number, number]; // head-ego [pan, prox, onset] (marked proxy)
  egoVision?: number[]; // 32D head-ego depth proximity [0..1]
  headPos: Vec3Tuple;
  headQuat?: [number, number, number, number];
  leftElbowPos?: Vec3Tuple;
  leftHandPos: Vec3Tuple;
  rightElbowPos?: Vec3Tuple;
  rightHandPos: Vec3Tuple;
  orbPos: Vec3Tuple;
  activeJointIndex: number;
  diagnosticTruth?: DiagnosticTruth;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function clampJointAngle(jointIndex: number, angleRad: number): number {
  const spec = VIVI_JOINTS[jointIndex];
  return clamp(angleRad, spec.minRad, spec.maxRad);
}

/**
 * Bounded PD torque actuator returning both physical torque (N*m) and
 * normalized last_applied_action in [-1, 1].
 */
export function computeBoundedPdTorque(
  jointIndex: number,
  qpos: number,
  qvel: number,
  targetRad: number,
  gainScale = 1.0,
  actuatorScale = 1.0,
): {torque: number; normalizedApplied: number} {
  const spec = VIVI_JOINTS[jointIndex];
  const clampedTarget = clamp(targetRad, spec.minRad, spec.maxRad);
  const maxT = spec.maxTorque * actuatorScale;
  const rawTorque =
    spec.kp * gainScale * actuatorScale * (clampedTarget - qpos) -
    spec.kd * Math.sqrt(Math.max(0.2, gainScale)) * actuatorScale * qvel;
  const torque = clamp(rawTorque, -maxT, maxT);
  return {
    torque,
    normalizedApplied: maxT > 0 ? clamp(torque / spec.maxTorque, -1, 1) : 0,
  };
}

/**
 * Rule-based comparison baselines / fallback reference controller.
 * NOTE: Explicit diagnostic/baseline trajectories — NOT learned motor skills.
 */
export function computePolicyTargets(params: {
  mode: PolicyMode;
  simTimeSec: number;
  rigOrigin: Vec3Tuple;
  orbPos: Vec3Tuple;
  audioCuePos: Vec3Tuple | null;
  audioCueEnergy: number;
  touch: readonly number[];
}): {targets: number[]; activeJointIndex: number} {
  const {mode, simTimeSec, rigOrigin, orbPos, audioCuePos, audioCueEnergy, touch} = params;
  const targets = VIVI_JOINTS.map((j) => j.homeRad);
  let activeJointIndex = -1;

  if (mode === 'rest') {
    targets[0] = 0;
    targets[1] = 0.22;
    targets[2] = -0.15;
    targets[3] = 0.08;
    targets[5] = 0.35;
    targets[7] = -0.15;
    targets[8] = 0.08;
    targets[10] = 0.35;
    return {targets, activeJointIndex};
  }

  if (mode === 'home') {
    return {targets, activeJointIndex};
  }

  if (mode === 'babbling') {
    const slotDuration = 2.4;
    activeJointIndex = Math.floor(simTimeSec / slotDuration) % DOF_COUNT;
    const localPhase = (simTimeSec % slotDuration) / slotDuration;
    const spec = VIVI_JOINTS[activeJointIndex];
    const span = (spec.maxRad - spec.minRad) * 0.42;
    const center = spec.homeRad;
    const wave = Math.sin(localPhase * Math.PI * 2);
    targets[activeJointIndex] = clamp(center + span * wave, spec.minRad, spec.maxRad);
    return {targets, activeJointIndex};
  }

  const lookTarget = audioCuePos && audioCueEnergy > 0.25 ? audioCuePos : orbPos;
  const dx = lookTarget.x - rigOrigin.x;
  const dy = lookTarget.y - (rigOrigin.y + VIVI_ANTHROPOMETRY.shoulderY + 0.08);
  const dz = lookTarget.z - rigOrigin.z;
  const planarDist = Math.max(0.25, Math.hypot(dx, dz));

  const yaw = Math.atan2(dx, dz);
  const pitch = -Math.atan2(dy, planarDist);

  targets[0] = clamp(yaw, VIVI_JOINTS[0].minRad, VIVI_JOINTS[0].maxRad);
  targets[1] = clamp(pitch, VIVI_JOINTS[1].minRad, VIVI_JOINTS[1].maxRad);

  const orbDx = orbPos.x - rigOrigin.x;
  const orbDy = orbPos.y - (rigOrigin.y + VIVI_ANTHROPOMETRY.shoulderY);
  const orbDz = Math.max(0.12, orbPos.z - rigOrigin.z);

  const reachLeft = orbDx <= 0.08;
  const reachRight = orbDx >= -0.08;

  if (reachLeft) {
    const elev = clamp(Math.atan2(orbDy, orbDz) + 0.65, -0.8, 1.55);
    const abduct = clamp(Math.abs(Math.min(0, orbDx + 0.14)) * 1.6 + 0.18, 0.05, 1.35);
    const dist = Math.hypot(orbDx + 0.165, orbDy, orbDz);
    const elbowBend = clamp(1.45 - dist * 1.4, 0.15, 1.95);
    targets[2] = clamp(elev, VIVI_JOINTS[2].minRad, VIVI_JOINTS[2].maxRad);
    targets[3] = clamp(abduct, VIVI_JOINTS[3].minRad, VIVI_JOINTS[3].maxRad);
    targets[4] = clamp(orbDx * 0.8, VIVI_JOINTS[4].minRad, VIVI_JOINTS[4].maxRad);
    targets[5] = elbowBend;
  }

  if (reachRight) {
    const elev = clamp(Math.atan2(orbDy, orbDz) + 0.65, -0.8, 1.55);
    const abduct = clamp(Math.abs(Math.max(0, orbDx - 0.14)) * 1.6 + 0.18, 0.05, 1.35);
    const dist = Math.hypot(orbDx - 0.165, orbDy, orbDz);
    const elbowBend = clamp(1.45 - dist * 1.4, 0.15, 1.95);
    targets[7] = clamp(elev, VIVI_JOINTS[7].minRad, VIVI_JOINTS[7].maxRad);
    targets[8] = clamp(abduct, VIVI_JOINTS[8].minRad, VIVI_JOINTS[8].maxRad);
    targets[9] = clamp(-orbDx * 0.8, VIVI_JOINTS[9].minRad, VIVI_JOINTS[9].maxRad);
    targets[10] = elbowBend;
  }

  if (touch[0] > 0.5) {
    targets[1] = clamp(targets[1] - 0.25 * touch[0], VIVI_JOINTS[1].minRad, VIVI_JOINTS[1].maxRad);
  }

  return {targets, activeJointIndex};
}

export interface ViviKinematics {
  headPos: Vec3Tuple;
  leftElbowPos: Vec3Tuple;
  leftHandPos: Vec3Tuple;
  rightElbowPos: Vec3Tuple;
  rightHandPos: Vec3Tuple;
}

/**
 * Pure analytical forward kinematics for the 12-DoF Vivi upper body facing +Z.
 * Preserved for unit verification and initial link pose placement; during physics
 * steps, actual link positions come from the coupled Rapier3D rigid bodies.
 */
export function computeViviKinematics(
  rigOrigin: Vec3Tuple,
  qpos: readonly number[],
): ViviKinematics {
  const {shoulderY, shoulderHalfWidth, neckLength, upperArmLength, forearmLength} =
    VIVI_ANTHROPOMETRY;

  const neckYaw = qpos[0] ?? 0;
  const neckPitch = qpos[1] ?? 0;
  const headPos: Vec3Tuple = {
    x: rigOrigin.x + Math.sin(neckYaw) * neckLength * 0.45,
    y: rigOrigin.y + shoulderY + neckLength + 0.09 * Math.cos(neckPitch),
    z: rigOrigin.z + Math.cos(neckYaw) * Math.sin(neckPitch) * 0.04,
  };

  const solveArm = (
    sideSign: -1 | 1,
    pitch: number,
    roll: number,
    yaw: number,
    elbow: number,
  ): {elbowPos: Vec3Tuple; handPos: Vec3Tuple} => {
    const sx = rigOrigin.x + sideSign * shoulderHalfWidth;
    const sy = rigOrigin.y + shoulderY;
    const sz = rigOrigin.z;

    const dirX = sideSign * Math.sin(roll) * Math.cos(pitch * 0.35) + Math.sin(yaw) * 0.25;
    const dirY = -Math.cos(pitch) * Math.cos(roll);
    const dirZ = Math.sin(pitch);
    const uNorm = Math.hypot(dirX, dirY, dirZ) || 1;
    const ux = (dirX / uNorm) * upperArmLength;
    const uy = (dirY / uNorm) * upperArmLength;
    const uz = (dirZ / uNorm) * upperArmLength;

    const elbowPos: Vec3Tuple = {x: sx + ux, y: sy + uy, z: sz + uz};

    const totalPitch = pitch + elbow;
    const fDirX = sideSign * Math.sin(roll * 0.5) + Math.sin(yaw) * 0.35;
    const fDirY = -Math.cos(totalPitch) * Math.cos(roll * 0.5);
    const fDirZ = Math.sin(totalPitch);
    const fNorm = Math.hypot(fDirX, fDirY, fDirZ) || 1;

    const handPos: Vec3Tuple = {
      x: elbowPos.x + (fDirX / fNorm) * forearmLength,
      y: elbowPos.y + (fDirY / fNorm) * forearmLength,
      z: elbowPos.z + (fDirZ / fNorm) * forearmLength,
    };

    return {elbowPos, handPos};
  };

  const left = solveArm(-1, qpos[2] ?? 0, qpos[3] ?? 0, qpos[4] ?? 0, qpos[5] ?? 0);
  const right = solveArm(1, qpos[7] ?? 0, qpos[8] ?? 0, qpos[9] ?? 0, qpos[10] ?? 0);

  return {
    headPos,
    leftElbowPos: left.elbowPos,
    leftHandPos: left.handPos,
    rightElbowPos: right.elbowPos,
    rightHandPos: right.handPos,
  };
}

export function computeEgoVestibular(
  neckYaw: number,
  neckPitch: number,
  neckYawVel: number,
  neckPitchVel: number,
): {
  gravityEgo: [number, number, number];
  gyroEgo: [number, number, number];
} {
  const gx = Math.sin(neckYaw) * Math.sin(neckPitch) * 0.15;
  const gy = -Math.cos(neckPitch);
  const gz = Math.sin(neckPitch);
  const gLen = Math.hypot(gx, gy, gz) || 1;
  return {
    gravityEgo: [gx / gLen, gy / gLen, gz / gLen],
    gyroEgo: [neckPitchVel, neckYawVel, 0],
  };
}

/**
 * Packs an EgoStateSnapshot + internal needs/homeostasis into the exact 57D array.
 * Uses touchReal (when available) so diagnostic touch injections never pollute policy observations.
 */
export function packEgoObservation57D(
  snapshot: EgoStateSnapshot,
  needs: readonly [number, number, number],
  homeostasis: readonly [number, number, number],
): Float32Array {
  const out = new Float32Array(EGO_OBS_DIM);
  const realTouch = snapshot.touchReal ?? snapshot.touch;
  let offset = 0;
  for (let i = 0; i < DOF_COUNT; i++) out[offset++] = snapshot.qpos[i] ?? 0;
  for (let i = 0; i < DOF_COUNT; i++) out[offset++] = snapshot.qvel[i] ?? 0;
  for (let i = 0; i < DOF_COUNT; i++) out[offset++] = snapshot.lastAppliedAction[i] ?? 0;
  out[offset++] = snapshot.gravityEgo[0];
  out[offset++] = snapshot.gravityEgo[1];
  out[offset++] = snapshot.gravityEgo[2];
  out[offset++] = snapshot.gyroEgo[0];
  out[offset++] = snapshot.gyroEgo[1];
  out[offset++] = snapshot.gyroEgo[2];
  for (let i = 0; i < TOUCH_DIM; i++) out[offset++] = realTouch[i] ?? 0;
  out[offset++] = snapshot.audio[0];
  out[offset++] = snapshot.audio[1];
  out[offset++] = snapshot.audio[2];
  out[offset++] = needs[0];
  out[offset++] = needs[1];
  out[offset++] = needs[2];
  out[offset++] = homeostasis[0];
  out[offset++] = homeostasis[1];
  out[offset++] = homeostasis[2];
  return out;
}
