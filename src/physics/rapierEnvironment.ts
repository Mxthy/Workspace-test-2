import {
  SensorObservationPipeline,
  type SensorNoiseDelayConfig,
} from '../sim/sensorPipeline.ts';
import type {Vec3Tuple} from '../sim/viviContract.ts';
import {
  CoupledRapierUpperBody,
  ensureRapierInitialized,
} from './coupledRapierBody.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  type CoupledStepResult,
  type DomainRandomizationConfig,
  type EnvironmentStateSnapshot,
  type IPhysicsEnvironment,
  type PhysicsActionCommand,
} from './environmentInterface.ts';

const DEFAULT_RIG_ORIGIN: Vec3Tuple = {x: 0, y: 0, z: -1.35};
const DEFAULT_ORB_POS: Vec3Tuple = {x: -0.36, y: 1.14, z: -1.04};

export class RapierUpperBodyEnv implements IPhysicsEnvironment {
  readonly backendId = 'rapier3d_coupled_revolute_v2';

  private rigOrigin: Vec3Tuple = {...DEFAULT_RIG_ORIGIN};
  private domainConfig: DomainRandomizationConfig = {...NOMINAL_DOMAIN_CONFIG};
  private body: CoupledRapierUpperBody;
  private sensorPipeline: SensorObservationPipeline;
  private currentSeed = 1;
  private initialized = false;

  constructor(rigOrigin: Vec3Tuple = DEFAULT_RIG_ORIGIN) {
    this.rigOrigin = {...rigOrigin};
    this.body = new CoupledRapierUpperBody(this.domainConfig);
    this.sensorPipeline = new SensorObservationPipeline(101);
  }

  async init(): Promise<void> {
    if (this.initialized) return;
    await ensureRapierInitialized();
    this.initialized = true;
    this.reset(this.currentSeed);
  }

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
  ): CoupledStepResult {
    this.currentSeed = seed;
    const nextDomainConfig: DomainRandomizationConfig = {
      ...NOMINAL_DOMAIN_CONFIG,
      ...(options?.domainConfig ?? {}),
    };

    const sensorCfg: Partial<SensorNoiseDelayConfig> = {
      qposNoiseStd: 0.003 * nextDomainConfig.sensorNoiseScale,
      qvelNoiseStd: 0.012 * nextDomainConfig.sensorNoiseScale,
      vestibularNoiseStd: 0.006 * nextDomainConfig.sensorNoiseScale,
      touchNoiseStd: 0.004 * nextDomainConfig.sensorNoiseScale,
      audioNoiseStd: 0.015 * nextDomainConfig.sensorNoiseScale,
      visionNoiseStd: 0.01 * nextDomainConfig.sensorNoiseScale,
      delaySteps: nextDomainConfig.sensorDelaySteps,
    };
    this.sensorPipeline = new SensorObservationPipeline(
      options?.sensorSeed ?? (seed * 7919 + 17),
      sensorCfg,
    );

    if (
      options?.fastReset &&
      this.initialized &&
      this.body.canRepose(this.rigOrigin, nextDomainConfig)
    ) {
      this.domainConfig = nextDomainConfig;
      this.body.reposeInPlace(
        options?.initialQpos,
        options?.orbPos ?? DEFAULT_ORB_POS,
        Boolean(options?.disableVisionRaycasts),
      );
    } else {
      this.domainConfig = nextDomainConfig;
      if (this.initialized) {
        this.body.dispose();
      }
      this.body = new CoupledRapierUpperBody(this.domainConfig);
      this.body.build(
        this.rigOrigin,
        options?.initialQpos,
        options?.orbPos ?? DEFAULT_ORB_POS,
        this.domainConfig,
        Boolean(options?.disableVisionRaycasts),
      );
      this.initialized = true;
    }

    // Perform zero-torque settle observation at t=0
    return this.step({
      commandMode: 'torque_norm',
      values: new Array(12).fill(0),
    });
  }

  step(command: PhysicsActionCommand): CoupledStepResult {
    const raw = this.body.step(command);
    const {policySensor} = this.sensorPipeline.observe(raw.snapshot);
    return {
      snapshot: raw.snapshot,
      policySensor,
      actionRecord: raw.actionRecord,
      diagnosticTruth: raw.diagnosticTruth,
    };
  }

  setOrbTarget(pos: Vec3Tuple, grabbed: boolean): void {
    this.body.setOrbTarget(pos, grabbed);
  }

  pulseContactDiagnostic(zoneIndex: number): void {
    this.body.pulseContactDiagnostic(zoneIndex);
  }

  perturbArm(side: 'left' | 'right'): void {
    this.body.perturbArm(side);
  }

  triggerAudioCue(pos: Vec3Tuple): void {
    this.body.triggerAudioCue(pos);
  }

  exportStateSnapshot(): EnvironmentStateSnapshot {
    const meta = this.body.getMeta();
    return {
      seed: this.currentSeed,
      simTimeSec: meta.simTimeSec,
      stepCount: meta.stepCount,
      rigOrigin: meta.rigOrigin,
      bodies: this.body.exportBodyStates(),
      touchSmoothed: meta.touchSmoothed,
      audioCuePos: meta.audioCuePos,
      audioCueEnergy: meta.audioCueEnergy,
      lastAppliedAction: meta.lastAppliedAction,
      qvelPrev: meta.qvelPrev,
      domainConfig: meta.domainConfig,
    };
  }

  restoreStateSnapshot(state: EnvironmentStateSnapshot): void {
    this.currentSeed = state.seed;
    this.domainConfig = {...state.domainConfig};
    this.body.restoreFromSnapshot(state);
    this.sensorPipeline.reset({
      qposNoiseStd: 0.003 * this.domainConfig.sensorNoiseScale,
      qvelNoiseStd: 0.012 * this.domainConfig.sensorNoiseScale,
      vestibularNoiseStd: 0.006 * this.domainConfig.sensorNoiseScale,
      touchNoiseStd: 0.004 * this.domainConfig.sensorNoiseScale,
      audioNoiseStd: 0.015 * this.domainConfig.sensorNoiseScale,
      visionNoiseStd: 0.01 * this.domainConfig.sensorNoiseScale,
      delaySteps: this.domainConfig.sensorDelaySteps,
    });
  }

  dispose(): void {
    this.body.dispose();
  }
}
