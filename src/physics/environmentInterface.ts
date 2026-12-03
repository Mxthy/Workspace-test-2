import type {PolicySensorPacket} from '../sim/sensorPipeline.ts';
import type {
  ActionPipelineRecord,
  DiagnosticTruth,
  EgoStateSnapshot,
  JointCommandMode,
  Vec3Tuple,
} from '../sim/viviContract.ts';

/**
 * Parameterized domain-randomization & assumption configuration.
 * Defaults represent nominal provisional engineering parameters.
 */
export interface DomainRandomizationConfig {
  label: string;
  massScale: number;
  dampingScale: number;
  actuatorStrengthScale: number;
  gravityY: number;
  orbMassScale: number;
  sensorNoiseScale: number;
  sensorDelaySteps: number;
}

export const NOMINAL_DOMAIN_CONFIG: DomainRandomizationConfig = {
  label: 'nominal_id',
  massScale: 1.0,
  dampingScale: 1.0,
  actuatorStrengthScale: 1.0,
  gravityY: -9.81,
  orbMassScale: 1.0,
  sensorNoiseScale: 1.0,
  sensorDelaySteps: 1,
};

export const OOD_DOMAIN_CONFIG: DomainRandomizationConfig = {
  label: 'ood_heavy_weak_delayed',
  massScale: 1.45,
  dampingScale: 1.55,
  actuatorStrengthScale: 0.72,
  gravityY: -9.81,
  orbMassScale: 1.6,
  sensorNoiseScale: 2.0,
  sensorDelaySteps: 2,
};

export interface PhysicsActionCommand {
  commandMode: JointCommandMode;
  values: readonly number[]; // length 12: target rad if position_rad, norm torque [-1,1] if torque_norm
  activeJointMask?: readonly boolean[]; // optional S0/stage actuator mask (true = enabled)
  holdReferenceRad?: readonly number[]; // optional hold angle for masked joints
  gainScale?: number;
}

export interface CoupledStepResult {
  snapshot: EgoStateSnapshot;
  policySensor: PolicySensorPacket;
  actionRecord: ActionPipelineRecord;
  diagnosticTruth: DiagnosticTruth;
}

export interface PhysicsBodyKinematicState {
  translation: Vec3Tuple;
  rotation: [number, number, number, number];
  linvel: Vec3Tuple;
  angvel: Vec3Tuple;
}

export interface EnvironmentStateSnapshot {
  seed: number;
  simTimeSec: number;
  stepCount: number;
  rigOrigin: Vec3Tuple;
  bodies: Record<string, PhysicsBodyKinematicState>;
  touchSmoothed: number[];
  audioCuePos: Vec3Tuple | null;
  audioCueEnergy: number;
  lastAppliedAction: number[];
  qvelPrev: number[];
  domainConfig: DomainRandomizationConfig;
}

/**
 * Backend-agnostic embodied environment contract for reproducible experiments,
 * swapped physics backends (Rapier3D / MuJoCo / Quest), and paired counterfactual rollouts.
 */
export interface IPhysicsEnvironment {
  readonly backendId: string;
  init(): Promise<void>;
  reset(
    seed: number,
    options?: {
      initialQpos?: readonly number[];
      orbPos?: Vec3Tuple;
      domainConfig?: Partial<DomainRandomizationConfig>;
      sensorSeed?: number;
      disableVisionRaycasts?: boolean;
      fastReset?: boolean;
    },
  ): CoupledStepResult;
  step(command: PhysicsActionCommand): CoupledStepResult;
  setOrbTarget(pos: Vec3Tuple, grabbed: boolean): void;
  pulseContactDiagnostic(zoneIndex: number): void;
  perturbArm(side: 'left' | 'right'): void;
  triggerAudioCue(pos: Vec3Tuple): void;
  exportStateSnapshot(): EnvironmentStateSnapshot;
  restoreStateSnapshot(state: EnvironmentStateSnapshot): void;
  dispose(): void;
}
