import {
  DOF_COUNT,
  EGO_VISION_DIM,
  TOUCH_DIM,
  VIVI_JOINTS,
  clamp,
  type DiagnosticTruth,
  type EgoStateSnapshot,
  type Vec3Tuple,
} from './viviContract.ts';

/**
 * Deterministic PRNG (Mulberry32) for reproducible noise, domain randomization, and training.
 */
export class SeededRng {
  private state: number;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 1;
  }

  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  uniform(min: number, max: number): number {
    return min + (max - min) * this.next();
  }

  gaussian(std = 1.0): number {
    const u1 = Math.max(1e-7, this.next());
    const u2 = this.next();
    return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2) * std;
  }
}

export interface SensorNoiseDelayConfig {
  qposNoiseStd: number;
  qvelNoiseStd: number;
  vestibularNoiseStd: number;
  touchNoiseStd: number;
  audioNoiseStd: number;
  visionNoiseStd: number;
  delaySteps: number; // 0 = no lag, 1 = 20ms lag, 2 = 40ms lag
}

export const DEFAULT_SENSOR_CONFIG: SensorNoiseDelayConfig = {
  qposNoiseStd: 0.003,
  qvelNoiseStd: 0.012,
  vestibularNoiseStd: 0.006,
  touchNoiseStd: 0.004,
  audioNoiseStd: 0.015,
  visionNoiseStd: 0.01,
  delaySteps: 1,
};

/**
 * Clean Policy Observation strictly isolated from privileged world ground truth.
 * Matches the 39D WorldModel sensor core + 6D ego-hands + 32D head ego depth grid.
 */
export interface PolicySensorPacket {
  timestampSec: number;
  stepCount: number;
  qpos: number[]; // 12
  qvel: number[]; // 12
  lastAppliedAction: number[]; // 12
  gravityEgo: [number, number, number];
  gyroEgo: [number, number, number];
  touchReal: [number, number, number, number, number, number];
  audioEgoProxy: [number, number, number];
  leftHandEgo: Vec3Tuple;
  rightHandEgo: Vec3Tuple;
  egoVision: number[]; // 32D [0..1] depth proximity from headBody
  valid: boolean;
}

export function transformWorldPointToHeadEgo(
  pointWorld: Vec3Tuple,
  headPos: Vec3Tuple,
  headQuat: [number, number, number, number],
): Vec3Tuple {
  const dx = pointWorld.x - headPos.x;
  const dy = pointWorld.y - headPos.y;
  const dz = pointWorld.z - headPos.z;
  // Rotate by conjugate of unit quaternion (qx, qy, qz, qw) -> (-qx, -qy, -qz, qw)
  const qx = -headQuat[0];
  const qy = -headQuat[1];
  const qz = -headQuat[2];
  const qw = headQuat[3];

  const ix = qw * dx + qy * dz - qz * dy;
  const iy = qw * dy + qz * dx - qx * dz;
  const iz = qw * dz + qx * dy - qy * dx;
  const iw = -qx * dx - qy * dy - qz * dz;

  return {
    x: ix * qw + iw * -qx + iy * -qz - iz * -qy,
    y: iy * qw + iw * -qy + iz * -qx - ix * -qz,
    z: iz * qw + iw * -qz + ix * -qy - iy * -qx,
  };
}

/**
 * Applies realistic measurement noise and ring-buffer temporal delay,
 * while guaranteeing zero leakage of DiagnosticTruth into PolicySensorPacket.
 */
export class SensorObservationPipeline {
  private readonly ring: PolicySensorPacket[] = [];
  private readonly rng: SeededRng;
  private config: SensorNoiseDelayConfig;

  constructor(seed = 101, config: Partial<SensorNoiseDelayConfig> = {}) {
    this.rng = new SeededRng(seed);
    this.config = {...DEFAULT_SENSOR_CONFIG, ...config};
  }

  reset(config?: Partial<SensorNoiseDelayConfig>): void {
    this.ring.length = 0;
    if (config) {
      this.config = {...DEFAULT_SENSOR_CONFIG, ...config};
    }
  }

  observe(snapshot: EgoStateSnapshot): {
    policySensor: PolicySensorPacket;
    diagnosticTruth: DiagnosticTruth | undefined;
  } {
    const headQuat: [number, number, number, number] = snapshot.headQuat ?? [0, 0, 0, 1];
    const realTouch = snapshot.touchReal ?? snapshot.touch;

    const qpos = new Array<number>(DOF_COUNT);
    const qvel = new Array<number>(DOF_COUNT);
    for (let i = 0; i < DOF_COUNT; i++) {
      const spec = VIVI_JOINTS[i];
      qpos[i] = clamp(
        (snapshot.qpos[i] ?? 0) + this.rng.gaussian(this.config.qposNoiseStd),
        spec.minRad,
        spec.maxRad,
      );
      qvel[i] = (snapshot.qvel[i] ?? 0) + this.rng.gaussian(this.config.qvelNoiseStd);
    }

    const gx = snapshot.gravityEgo[0] + this.rng.gaussian(this.config.vestibularNoiseStd);
    const gy = snapshot.gravityEgo[1] + this.rng.gaussian(this.config.vestibularNoiseStd);
    const gz = snapshot.gravityEgo[2] + this.rng.gaussian(this.config.vestibularNoiseStd);
    const gNorm = Math.hypot(gx, gy, gz) || 1;

    const gyroEgo: [number, number, number] = [
      snapshot.gyroEgo[0] + this.rng.gaussian(this.config.vestibularNoiseStd * 1.5),
      snapshot.gyroEgo[1] + this.rng.gaussian(this.config.vestibularNoiseStd * 1.5),
      snapshot.gyroEgo[2] + this.rng.gaussian(this.config.vestibularNoiseStd * 1.5),
    ];

    const touchReal: [number, number, number, number, number, number] = [0, 0, 0, 0, 0, 0];
    for (let i = 0; i < TOUCH_DIM; i++) {
      touchReal[i] = clamp(
        (realTouch[i] ?? 0) + Math.abs(this.rng.gaussian(this.config.touchNoiseStd)),
        0,
        1,
      );
    }

    const audioEgoProxy: [number, number, number] = [
      clamp(snapshot.audio[0] + this.rng.gaussian(this.config.audioNoiseStd), -1, 1),
      clamp(snapshot.audio[1] + this.rng.gaussian(this.config.audioNoiseStd), 0, 1),
      clamp(snapshot.audio[2] + this.rng.gaussian(this.config.audioNoiseStd * 0.5), 0, 1),
    ];

    const egoVision = new Array<number>(EGO_VISION_DIM);
    for (let i = 0; i < EGO_VISION_DIM; i++) {
      const raw = snapshot.egoVision?.[i] ?? 0;
      egoVision[i] = clamp(raw + this.rng.gaussian(this.config.visionNoiseStd), 0, 1);
    }

    const packet: PolicySensorPacket = {
      timestampSec: snapshot.simTimeSec,
      stepCount: snapshot.stepCount,
      qpos,
      qvel,
      lastAppliedAction: [...snapshot.lastAppliedAction],
      gravityEgo: [gx / gNorm, gy / gNorm, gz / gNorm],
      gyroEgo,
      touchReal,
      audioEgoProxy,
      leftHandEgo: transformWorldPointToHeadEgo(snapshot.leftHandPos, snapshot.headPos, headQuat),
      rightHandEgo: transformWorldPointToHeadEgo(snapshot.rightHandPos, snapshot.headPos, headQuat),
      egoVision,
      valid: true,
    };

    this.ring.push(packet);
    const delay = Math.max(0, Math.round(this.config.delaySteps));
    while (this.ring.length > delay + 2) {
      this.ring.shift();
    }
    const readIdx = Math.max(0, this.ring.length - 1 - delay);
    return {
      policySensor: this.ring[readIdx],
      diagnosticTruth: snapshot.diagnosticTruth,
    };
  }
}

/**
 * Extracts the 39D non-privileged sensory observation vector for the World Model
 * directly from PolicySensorPacket (zero goal, zero reward, zero privileged truth).
 */
export const WORLD_MODEL_SENSOR_DIM = 39;

export function packSensorPacket39D(packet: PolicySensorPacket, out?: Float32Array): Float32Array {
  const vec = out ?? new Float32Array(WORLD_MODEL_SENSOR_DIM);
  let idx = 0;
  for (let i = 0; i < DOF_COUNT; i++) vec[idx++] = packet.qpos[i] ?? 0;
  for (let i = 0; i < DOF_COUNT; i++) vec[idx++] = clamp((packet.qvel[i] ?? 0) * 0.2, -2, 2);
  vec[idx++] = packet.gravityEgo[0];
  vec[idx++] = packet.gravityEgo[1];
  vec[idx++] = packet.gravityEgo[2];
  vec[idx++] = clamp(packet.gyroEgo[0] * 0.2, -2, 2);
  vec[idx++] = clamp(packet.gyroEgo[1] * 0.2, -2, 2);
  vec[idx++] = clamp(packet.gyroEgo[2] * 0.2, -2, 2);
  for (let i = 0; i < TOUCH_DIM; i++) vec[idx++] = packet.touchReal[i] ?? 0;
  vec[idx++] = packet.audioEgoProxy[0];
  vec[idx++] = packet.audioEgoProxy[1];
  vec[idx++] = packet.audioEgoProxy[2];
  return vec;
}
