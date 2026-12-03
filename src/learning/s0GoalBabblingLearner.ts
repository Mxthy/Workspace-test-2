import type {
  DomainRandomizationConfig,
  IPhysicsEnvironment,
} from '../physics/environmentInterface.ts';
import type {PolicySensorPacket} from '../sim/sensorPipeline.ts';
import {SeededRng} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';

export const S0_OBS_DIM = 49; // 12 one-hot + 1 goalDelta + 12 qposNorm + 12 qvelNorm + 12 prevAction

export interface S0EpisodeSpec {
  seed: number;
  jointIndex: number;
  startQpos: number[];
  goalRad: number;
  goalDeltaNorm: number;
  horizonSteps: number;
}

export interface SettlingCriteria {
  errorThreshold: number;
  velocityThreshold: number;
  minDwellSteps: number;
}

export const DEFAULT_SETTLING_CRITERIA: SettlingCriteria = {
  errorThreshold: 0.12,
  velocityThreshold: 0.45,
  minDwellSteps: 5,
};

export interface S0EpisodeMetrics {
  seed: number;
  jointIndex: number;
  jointId: string;
  goalRad: number;
  startRad: number;
  finalRad: number;
  finalNormalizedError: number;
  success: boolean;
  overshootNorm: number;
  /** Sustained settling step: earliest 1-indexed step from which joint stays in error+vel band to horizon */
  settlingSteps: number;
  settled: boolean;
  /** Legacy metric retained strictly for historical comparison (first step inside error band) */
  firstHitSteps: number;
  dwellRatioInBand: number;
  diverged: boolean;
  meanAbsTorqueNorm: number;
  /** Convergence-aware stability score: rewards low final error, dwell stability, low overshoot, low oscillation */
  stabilityScore: number;
  /** Legacy kinematic smoothness score without goal convergence term (historical reference only) */
  legacyStabilityScore: number;
}

export interface S0JointSummary {
  jointIndex: number;
  jointId: string;
  episodes: number;
  successCount: number;
  successRate: number;
  settledRate: number;
  meanErrorNorm: number;
  meanOvershootNorm: number;
  meanSettlingSteps: number;
  meanFirstHitSteps: number;
  meanDwellRatioInBand: number;
  meanEffortNorm: number;
  meanStabilityScore: number;
  meanLegacyStabilityScore: number;
}

export interface S0EvaluationReport {
  policyName: string;
  settlingCriteria: SettlingCriteria;
  totalEpisodes: number;
  aggregateSuccessRate: number;
  aggregateSettledRate: number;
  meanErrorNorm: number;
  meanOvershootNorm: number;
  meanSettlingSteps: number;
  meanFirstHitSteps: number;
  meanDwellRatioInBand: number;
  meanEffortNorm: number;
  meanStabilityScore: number;
  meanLegacyStabilityScore: number;
  minPerJointSuccessRate: number;
  perJoint: S0JointSummary[];
  episodes: S0EpisodeMetrics[];
}

export interface CurriculumGateStatus {
  s0Passed: boolean;
  aggregateSuccessRate: number;
  minPerJointSuccessRate: number;
  gainOverBestBaselinePp: number;
  relativeMaeReductionPct: number;
  criteria: {
    minAggregateSuccessRate: number;
    minPerJointSuccessRate: number;
    minGainOverBestBaselinePp: number;
    minRelativeMaeReductionPct: number;
  };
  failures: string[];
  stages: {
    S0: 'PASS' | 'FAIL';
    S1: 'LOCKED_PREREQ_FAILED' | 'READY_NEXT_STAGE_NOT_IMPLEMENTED' | 'PASS' | 'FAIL';
    S2: 'LOCKED';
    S3: 'LOCKED';
    S4: 'LOCKED';
    S5: 'LOCKED';
  };
}

export const S0_LOCAL_OBS_DIM = 4; // [goalDelta, qposNorm[j], qvelNorm[j], prevAction[j]]
export const S0_JOINT_HIDDEN_DIM = 6;
export const S0_HIDDEN_DIM = DOF_COUNT * S0_JOINT_HIDDEN_DIM; // 72 (6 per joint)

export interface RecurrentS0Weights {
  version: 's0_gru_ppo_v2';
  obsDim: number;
  localObsDim: number;
  jointHiddenDim: number;
  hiddenDim: number;
  actionDim: number;
  wz: number[]; // DOF_COUNT * J_H * (L + J_H)
  bz: number[]; // DOF_COUNT * J_H
  wc: number[]; // DOF_COUNT * J_H * (L + J_H)
  bc: number[]; // DOF_COUNT * J_H
  wa: number[]; // DOF_COUNT * J_H
  wSkip: number[]; // DOF_COUNT * L
  ba: number[]; // DOF_COUNT
  wv: number[]; // DOF_COUNT * J_H
  bv: number[]; // DOF_COUNT
  logStd: number[]; // DOF_COUNT
}

function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

export function packS0Observation(
  sensor: PolicySensorPacket,
  jointIndex: number,
  goalRad: number,
  out?: Float32Array,
): Float32Array {
  const vec = out ?? new Float32Array(S0_OBS_DIM);
  vec.fill(0);
  if (jointIndex >= 0 && jointIndex < DOF_COUNT) {
    vec[jointIndex] = 1.0;
  }
  const spec = VIVI_JOINTS[Math.max(0, jointIndex)];
  const span = Math.max(0.1, spec.maxRad - spec.minRad);
  const currQ = sensor.qpos[jointIndex] ?? spec.homeRad;
  vec[12] = clamp((goalRad - currQ) / span, -1.5, 1.5);

  let off = 13;
  for (let i = 0; i < DOF_COUNT; i++) {
    const s = VIVI_JOINTS[i];
    const mid = 0.5 * (s.minRad + s.maxRad);
    const half = Math.max(0.05, 0.5 * (s.maxRad - s.minRad));
    vec[off++] = clamp(((sensor.qpos[i] ?? mid) - mid) / half, -1.5, 1.5);
  }
  for (let i = 0; i < DOF_COUNT; i++) {
    vec[off++] = clamp((sensor.qvel[i] ?? 0) * 0.2, -2, 2);
  }
  for (let i = 0; i < DOF_COUNT; i++) {
    vec[off++] = clamp(sensor.lastAppliedAction[i] ?? 0, -1, 1);
  }
  return vec;
}

export function sampleS0EpisodeSpecs(
  seedBase: number,
  episodesPerJoint: number,
  horizonSteps = 46,
): S0EpisodeSpec[] {
  const specs: S0EpisodeSpec[] = [];
  for (let j = 0; j < DOF_COUNT; j++) {
    const jSpec = VIVI_JOINTS[j];
    const span = jSpec.maxRad - jSpec.minRad;
    for (let k = 0; k < episodesPerJoint; k++) {
      const seed = seedBase + j * 100 + k;
      const rng = new SeededRng(seed);
      const startQpos = VIVI_JOINTS.map((v, idx) => {
        if (idx !== j) return v.homeRad;
        // Start near home with modest perturbation well inside joint limits
        const jitter = rng.uniform(-0.14, 0.14) * (v.maxRad - v.minRad);
        return clamp(v.homeRad + jitter, v.minRad + 0.12 * span, v.maxRad - 0.12 * span);
      });

      // Sample non-trivial goal delta in [0.18, 0.42] * span toward feasible direction
      const mag = rng.uniform(0.18, 0.42) * span;
      const spacePos = jSpec.maxRad - 0.06 * span - startQpos[j];
      const spaceNeg = startQpos[j] - (jSpec.minRad + 0.06 * span);
      let dir = rng.next() < 0.5 ? 1 : -1;
      if (dir > 0 && spacePos < mag) dir = -1;
      if (dir < 0 && spaceNeg < mag) dir = 1;
      const goalRad = clamp(
        startQpos[j] + dir * Math.min(mag, dir > 0 ? spacePos : spaceNeg),
        jSpec.minRad + 0.04 * span,
        jSpec.maxRad - 0.04 * span,
      );

      specs.push({
        seed,
        jointIndex: j,
        startQpos,
        goalRad,
        goalDeltaNorm: Math.abs(goalRad - startQpos[j]) / span,
        horizonSteps,
      });
    }
  }
  return specs;
}

/**
 * Pure trainable modular per-joint GRU-Actor-Critic policy for S0 isolated-joint reaching.
 * Initialized strictly from random Gaussian noise — ZERO teachers, ZERO IK, ZERO PD priors.
 * Modular per-joint latent slices prevent cross-joint gradient interference across disparate inertias.
 */
export class RecurrentS0Policy {
  readonly obsDim = S0_OBS_DIM;
  readonly localObsDim = S0_LOCAL_OBS_DIM;
  readonly jointHiddenDim = S0_JOINT_HIDDEN_DIM;
  readonly hiddenDim = S0_HIDDEN_DIM;
  readonly actionDim = DOF_COUNT;
  readonly concatDim = S0_LOCAL_OBS_DIM + S0_JOINT_HIDDEN_DIM;

  readonly wz: Float64Array;
  readonly bz: Float64Array;
  readonly wc: Float64Array;
  readonly bc: Float64Array;
  readonly wa: Float64Array;
  readonly wSkip: Float64Array;
  readonly ba: Float64Array;
  readonly wv: Float64Array;
  readonly bv: Float64Array;
  readonly logStd: Float64Array;

  // Adam optimizer moment buffers
  private readonly m: Float64Array[];
  private readonly v: Float64Array[];
  private adamStep = 0;

  constructor(seed = 1337, weights?: RecurrentS0Weights) {
    const A = this.actionDim;
    const JH = this.jointHiddenDim;
    const C = this.concatDim;
    const L = this.localObsDim;

    this.wz = new Float64Array(A * JH * C);
    this.bz = new Float64Array(A * JH);
    this.wc = new Float64Array(A * JH * C);
    this.bc = new Float64Array(A * JH);
    this.wa = new Float64Array(A * JH);
    this.wSkip = new Float64Array(A * L);
    this.ba = new Float64Array(A);
    this.wv = new Float64Array(A * JH);
    this.bv = new Float64Array(A);
    this.logStd = new Float64Array(A);

    if (weights && weights.version === 's0_gru_ppo_v2') {
      this.wz.set(weights.wz);
      this.bz.set(weights.bz);
      this.wc.set(weights.wc);
      this.bc.set(weights.bc);
      this.wa.set(weights.wa);
      this.wSkip.set(weights.wSkip);
      this.ba.set(weights.ba);
      this.wv.set(weights.wv);
      this.bv.set(weights.bv);
      this.logStd.set(weights.logStd);
    } else {
      const rng = new SeededRng(seed);
      const scaleIn = Math.sqrt(2.0 / C);
      const scaleOut = Math.sqrt(1.0 / JH);
      for (let i = 0; i < this.wz.length; i++) this.wz[i] = rng.gaussian(scaleIn * 0.4);
      for (let i = 0; i < this.wc.length; i++) this.wc[i] = rng.gaussian(scaleIn * 0.4);
      for (let i = 0; i < this.bz.length; i++) this.bz[i] = -0.35;
      for (let i = 0; i < this.wa.length; i++) this.wa[i] = rng.gaussian(scaleOut * 0.25);
      for (let i = 0; i < this.wSkip.length; i++) this.wSkip[i] = rng.gaussian(0.02);
      for (let i = 0; i < this.wv.length; i++) this.wv[i] = rng.gaussian(scaleOut * 0.2);
      this.logStd.fill(-0.65);
    }

    const arrays = [
      this.wz,
      this.bz,
      this.wc,
      this.bc,
      this.wa,
      this.wSkip,
      this.ba,
      this.wv,
      this.bv,
      this.logStd,
    ];
    this.m = arrays.map((a) => new Float64Array(a.length));
    this.v = arrays.map((a) => new Float64Array(a.length));
  }

  private extractLocalObs(obs: Float32Array, j: number): [number, number, number, number] {
    return [obs[12], obs[13 + j], obs[25 + j], obs[37 + j]];
  }

  forwardStep(
    obs: Float32Array,
    hPrev: Float64Array,
    activeJointIndex: number,
  ): {
    hNext: Float64Array<ArrayBuffer>;
    z: Float64Array<ArrayBuffer>;
    c: Float64Array<ArrayBuffer>;
    mu: number;
    value: number;
    std: number;
  } {
    const j = clamp(activeJointIndex, 0, DOF_COUNT - 1);
    const JH = this.jointHiddenDim;
    const C = this.concatDim;
    const L = this.localObsDim;
    const xLocal = this.extractLocalObs(obs, j);

    const z = new Float64Array(JH);
    const c = new Float64Array(JH);
    const hNext = new Float64Array(hPrev);
    const hOff = j * JH;
    const wMatOff = j * JH * C;

    for (let i = 0; i < JH; i++) {
      let sz = this.bz[hOff + i];
      let sc = this.bc[hOff + i];
      const row = wMatOff + i * C;
      for (let k = 0; k < L; k++) {
        const xk = xLocal[k];
        sz += this.wz[row + k] * xk;
        sc += this.wc[row + k] * xk;
      }
      for (let k = 0; k < JH; k++) {
        const hk = hPrev[hOff + k];
        sz += this.wz[row + L + k] * hk;
        sc += this.wc[row + L + k] * hk;
      }
      const zi = sigmoid(sz);
      const ci = Math.tanh(sc);
      z[i] = zi;
      c[i] = ci;
      hNext[hOff + i] = (1 - zi) * hPrev[hOff + i] + zi * ci;
    }

    let rawA = this.ba[j];
    let val = this.bv[j];
    for (let i = 0; i < JH; i++) {
      const hi = hNext[hOff + i];
      rawA += this.wa[hOff + i] * hi;
      val += this.wv[hOff + i] * hi;
    }
    const sOff = j * L;
    for (let k = 0; k < L; k++) {
      rawA += this.wSkip[sOff + k] * xLocal[k];
    }

    return {
      hNext,
      z,
      c,
      mu: Math.tanh(rawA),
      value: val,
      std: Math.exp(clamp(this.logStd[j], -2.6, -0.25)),
    };
  }

  selectAction(
    sensor: PolicySensorPacket,
    jointIndex: number,
    goalRad: number,
    hState: Float64Array,
    rng?: SeededRng,
  ): {
    torqueNorm: number[];
    actionScalar: number;
    logProb: number;
    value: number;
    hNext: Float64Array<ArrayBuffer>;
  } {
    const obs = packS0Observation(sensor, jointIndex, goalRad);
    const fwd = this.forwardStep(obs, hState, jointIndex);
    let scalar = fwd.mu;
    if (rng) {
      scalar = clamp(fwd.mu + rng.gaussian(fwd.std), -1, 1);
    }
    const diff = scalar - fwd.mu;
    const logProb =
      -0.5 * ((diff * diff) / (fwd.std * fwd.std) + 2 * Math.log(fwd.std) + Math.log(2 * Math.PI));

    const torqueNorm = new Array<number>(DOF_COUNT).fill(0);
    torqueNorm[jointIndex] = scalar;
    return {
      torqueNorm,
      actionScalar: scalar,
      logProb,
      value: fwd.value,
      hNext: fwd.hNext,
    };
  }

  /**
   * Trains the RecurrentS0Policy directly inside the coupled physics environment
   * using Recurrent PPO-Clip + GAE + Value baseline (zero teacher, zero IK).
   */
  trainOnEnvironment(
    env: IPhysicsEnvironment,
    options?: {
      batches?: number;
      episodesPerJoint?: number;
      seedBase?: number;
      horizonSteps?: number;
      learningRate?: number;
      onProgress?: (batch: number, meanReward: number, trainSuccessRate: number) => void;
    },
  ): {batches: number; finalTrainSuccessRate: number; rewardHistory: number[]} {
    const batches = options?.batches ?? 72;
    const episodesPerJoint = options?.episodesPerJoint ?? 5;
    const seedBase = options?.seedBase ?? 10000;
    const horizonSteps = options?.horizonSteps ?? 42;
    const lr = options?.learningRate ?? 0.036;
    const rng = new SeededRng(seedBase + 77);
    const rewardHistory: number[] = [];
    let finalTrainSuccessRate = 0;

    interface StepTrace {
      obs: Float32Array;
      actionScalar: number;
      oldMu: number;
      oldLogProb: number;
      reward: number;
      value: number;
      advantage: number;
      ret: number;
    }

    const JH = this.jointHiddenDim;
    const C = this.concatDim;
    const L = this.localObsDim;

    for (let b = 0; b < batches; b++) {
      const batchSpecs = sampleS0EpisodeSpecs(seedBase + b * 1200, episodesPerJoint, horizonSteps);
      const entropyCoef = 0.008 * Math.max(0.15, 1 - b / batches);
      const batchLr = lr * (1 - 0.65 * (b / batches));
      const res = this.runBatchEpisodesAndPpoUpdate(env, batchSpecs, rng, batchLr, entropyCoef);
      finalTrainSuccessRate = res.successRate;
      rewardHistory.push(res.meanReward);
      options?.onProgress?.(b + 1, res.meanReward, finalTrainSuccessRate);
    }

    return {batches, finalTrainSuccessRate, rewardHistory};
  }

  /**
   * Executes one batch of real coupled-physics episodes for the supplied S0EpisodeSpecs
   * and performs Recurrent PPO-Clip + GAE updates. Shared by main training and real ablation.
   */
  runBatchEpisodesAndPpoUpdate(
    env: IPhysicsEnvironment,
    batchSpecs: readonly S0EpisodeSpec[],
    rng: SeededRng,
    batchLr = 0.025,
    entropyCoef = 0.005,
  ): {
    meanReward: number;
    successRate: number;
    perEpisodeOutcome: Array<{
      jointIndex: number;
      success: boolean;
      finalErrorNorm: number;
      meanTrackingResidual: number;
      meanEffortNorm: number;
    }>;
  } {
    interface StepTrace {
      obs: Float32Array;
      actionScalar: number;
      oldMu: number;
      oldLogProb: number;
      reward: number;
      value: number;
      advantage: number;
      ret: number;
    }

    const JH = this.jointHiddenDim;
    const C = this.concatDim;
    const L = this.localObsDim;
    const rolloutsByJoint: Array<Array<{steps: StepTrace[]; startQpos: number[]}>> = Array.from(
      {length: DOF_COUNT},
      () => [],
    );
    const perEpisodeOutcome: Array<{
      jointIndex: number;
      success: boolean;
      finalErrorNorm: number;
      meanTrackingResidual: number;
      meanEffortNorm: number;
    }> = [];
    let batchSuccesses = 0;
    let batchRewardSum = 0;

    for (const ep of batchSpecs) {
      let stepRes = env.reset(ep.seed, {
        initialQpos: ep.startQpos,
        disableVisionRaycasts: true,
        fastReset: true,
      });
      let h = new Float64Array(this.hiddenDim);
      const mask = new Array<boolean>(DOF_COUNT).fill(false);
      mask[ep.jointIndex] = true;
      const jSpec = VIVI_JOINTS[ep.jointIndex];
      const span = jSpec.maxRad - jSpec.minRad;

      const steps: StepTrace[] = [];
      let lastErr = Math.abs(stepRes.policySensor.qpos[ep.jointIndex] - ep.goalRad) / span;
      let errSqSum = 0;
      let effortSum = 0;
      let epSuccess = false;
      let finalErr = lastErr;

      for (let t = 0; t < ep.horizonSteps; t++) {
        const obs = packS0Observation(stepRes.policySensor, ep.jointIndex, ep.goalRad);
        const fwd = this.forwardStep(obs, h, ep.jointIndex);
        const scalar = clamp(fwd.mu + rng.gaussian(fwd.std), -1, 1);
        const diff = scalar - fwd.mu;
        const oldLogProb =
          -0.5 *
          ((diff * diff) / (fwd.std * fwd.std) +
            2 * Math.log(fwd.std) +
            Math.log(2 * Math.PI));

        const cmd = new Array<number>(DOF_COUNT).fill(0);
        cmd[ep.jointIndex] = scalar;

        stepRes = env.step({
          commandMode: 'torque_norm',
          values: cmd,
          activeJointMask: mask,
          holdReferenceRad: ep.startQpos,
        });
        h = fwd.hNext;

        const err = Math.abs(stepRes.policySensor.qpos[ep.jointIndex] - ep.goalRad) / span;
        const vel = stepRes.policySensor.qvel[ep.jointIndex];
        errSqSum += err * err;
        effortSum += Math.abs(stepRes.actionRecord.appliedActionNorm[ep.jointIndex]);
        const progress = (lastErr - err) * 7.0;
        lastErr = err;
        finalErr = err;

        const inZone = err <= 0.1 ? 0.85 : 0;
        const velPenalty = (err < 0.14 ? 0.08 : 0.015) * Math.abs(vel);
        let reward =
          progress +
          inZone -
          1.6 * err * err -
          0.25 * err -
          velPenalty -
          0.01 * scalar * scalar;
        if (t === ep.horizonSteps - 1) {
          if (err <= 0.12) {
            reward += 3.5;
            batchSuccesses++;
            epSuccess = true;
          } else {
            reward -= err * 3.0;
          }
        }
        batchRewardSum += reward;

        steps.push({
          obs,
          actionScalar: scalar,
          oldMu: fwd.mu,
          oldLogProb,
          reward,
          value: fwd.value,
          advantage: 0,
          ret: 0,
        });
      }

      // GAE(lambda=0.92, gamma=0.95)
      let gae = 0;
      let nextVal = 0;
      for (let t = steps.length - 1; t >= 0; t--) {
        const delta = steps[t].reward + 0.95 * nextVal - steps[t].value;
        gae = delta + 0.95 * 0.92 * gae;
        steps[t].advantage = gae;
        steps[t].ret = gae + steps[t].value;
        nextVal = steps[t].value;
      }
      rolloutsByJoint[ep.jointIndex].push({steps, startQpos: ep.startQpos});
      perEpisodeOutcome.push({
        jointIndex: ep.jointIndex,
        success: epSuccess,
        finalErrorNorm: finalErr,
        meanTrackingResidual: errSqSum / ep.horizonSteps,
        meanEffortNorm: effortSum / ep.horizonSteps,
      });
    }

    // Normalize advantages cleanly per joint across its rollouts
    for (let j = 0; j < DOF_COUNT; j++) {
      let jMean = 0;
      let jCount = 0;
      for (const r of rolloutsByJoint[j]) {
        for (const s of r.steps) {
          jMean += s.advantage;
          jCount++;
        }
      }
      jMean /= Math.max(1, jCount);
      let jVar = 0;
      for (const r of rolloutsByJoint[j]) {
        for (const s of r.steps) {
          const d = s.advantage - jMean;
          jVar += d * d;
        }
      }
      const jStd = Math.sqrt(jVar / Math.max(1, jCount)) + 1e-6;
      for (const r of rolloutsByJoint[j]) {
        for (const s of r.steps) {
          s.advantage = (s.advantage - jMean) / jStd;
        }
      }
    }

    const ppoEpochs = 3;
    const jointStopped = new Array<boolean>(DOF_COUNT).fill(false);

    for (let epoch = 0; epoch < ppoEpochs; epoch++) {
      const gWz = new Float64Array(this.wz.length);
      const gBz = new Float64Array(this.bz.length);
      const gWc = new Float64Array(this.wc.length);
      const gBc = new Float64Array(this.bc.length);
      const gWa = new Float64Array(this.wa.length);
      const gWSkip = new Float64Array(this.wSkip.length);
      const gBa = new Float64Array(this.ba.length);
      const gWv = new Float64Array(this.wv.length);
      const gBv = new Float64Array(this.bv.length);
      const gLogStd = new Float64Array(this.logStd.length);

      for (let j = 0; j < DOF_COUNT; j++) {
        if (jointStopped[j]) continue;
        const jRollouts = rolloutsByJoint[j];
        let jSteps = 0;
        for (const r of jRollouts) jSteps += r.steps.length;
        if (jSteps === 0) continue;

        const invJ = 1.0 / jSteps;
        const hOff = j * JH;
        const wMatOff = j * JH * C;
        const sOff = j * L;
        const std = Math.exp(clamp(this.logStd[j], -2.6, -0.25));
        let jKlSum = 0;

        for (const r of jRollouts) {
          const T = r.steps.length;
          const hList: Float64Array[] = [new Float64Array(this.hiddenDim)];
          const zList: Float64Array[] = [];
          const cList: Float64Array[] = [];
          const muList = new Float64Array(T);
          const valList = new Float64Array(T);

          for (let t = 0; t < T; t++) {
            const fwd = this.forwardStep(r.steps[t].obs, hList[t], j);
            hList.push(fwd.hNext);
            zList.push(fwd.z);
            cList.push(fwd.c);
            muList[t] = fwd.mu;
            valList[t] = fwd.value;
          }

          let dhNext = new Float64Array(JH);
          for (let t = T - 1; t >= 0; t--) {
            const tr = r.steps[t];
            const hCurr = hList[t + 1];
            const hPrev = hList[t];
            const z = zList[t];
            const c = cList[t];
            const mu = muList[t];
            const diff = tr.actionScalar - mu;
            const logProb =
              -0.5 * ((diff * diff) / (std * std) + 2 * Math.log(std) + Math.log(2 * Math.PI));
            const deltaLp = clamp(logProb - tr.oldLogProb, -6, 6);
            const muShift = (mu - tr.oldMu) / std;
            jKlSum += 0.5 * muShift * muShift;
            const ratio = Math.exp(deltaLp);
            const adv = tr.advantage;

            let dLogProb = 0;
            if (!(ratio > 1.2 && adv > 0) && !(ratio < 0.8 && adv < 0)) {
              dLogProb = -ratio * adv * invJ;
            }

            const dMu = dLogProb * (diff / (std * std));
            const dRawA = dMu * (1 - mu * mu);
            gLogStd[j] +=
              dLogProb * ((diff * diff) / (std * std) - 1) - entropyCoef * invJ;

            const dVal = 0.5 * (valList[t] - tr.ret) * invJ;
            gBv[j] += dVal;
            gBa[j] += dRawA;

            const xLocal = this.extractLocalObs(tr.obs, j);
            for (let k = 0; k < L; k++) {
              gWSkip[sOff + k] += dRawA * xLocal[k];
            }

            const dh = new Float64Array(JH);
            for (let i = 0; i < JH; i++) {
              const hi = hCurr[hOff + i];
              gWa[hOff + i] += dRawA * hi;
              gWv[hOff + i] += dVal * hi;
              dh[i] = dhNext[i] + dRawA * this.wa[hOff + i] + dVal * this.wv[hOff + i];
            }

            const dhPrev = new Float64Array(JH);
            for (let i = 0; i < JH; i++) {
              const dhi = dh[i];
              const zi = z[i];
              const ci = c[i];
              dhPrev[i] = dhi * (1 - zi);
              const dZi = dhi * (ci - hPrev[hOff + i]) * zi * (1 - zi);
              const dCi = dhi * zi * (1 - ci * ci);

              gBz[hOff + i] += dZi;
              gBc[hOff + i] += dCi;

              const row = wMatOff + i * C;
              for (let k = 0; k < L; k++) {
                const xk = xLocal[k];
                gWz[row + k] += dZi * xk;
                gWc[row + k] += dCi * xk;
              }
              for (let k = 0; k < JH; k++) {
                const hk = hPrev[hOff + k];
                gWz[row + L + k] += dZi * hk;
                gWc[row + L + k] += dCi * hk;
                dhPrev[k] += dZi * this.wz[row + L + k] + dCi * this.wc[row + L + k];
              }
            }
            dhNext = dhPrev;
          }
        }

        if (epoch > 0 && jKlSum * invJ > 0.08) {
          jointStopped[j] = true;
          gWz.fill(0, wMatOff, wMatOff + JH * C);
          gWc.fill(0, wMatOff, wMatOff + JH * C);
          gBz.fill(0, hOff, hOff + JH);
          gBc.fill(0, hOff, hOff + JH);
          gWa.fill(0, hOff, hOff + JH);
          gWv.fill(0, hOff, hOff + JH);
          gWSkip.fill(0, sOff, sOff + L);
          gBa[j] = 0;
          gBv[j] = 0;
          gLogStd[j] = 0;
          continue;
        }

        let jSq = gBa[j] * gBa[j] + gBv[j] * gBv[j] + gLogStd[j] * gLogStd[j];
        for (let k = wMatOff; k < wMatOff + JH * C; k++) {
          jSq += gWz[k] * gWz[k] + gWc[k] * gWc[k];
        }
        for (let k = hOff; k < hOff + JH; k++) {
          jSq += gBz[k] * gBz[k] + gBc[k] * gBc[k] + gWa[k] * gWa[k] + gWv[k] * gWv[k];
        }
        for (let k = sOff; k < sOff + L; k++) {
          jSq += gWSkip[k] * gWSkip[k];
        }
        if (jSq > 1.0) {
          const jScale = 1.0 / Math.sqrt(jSq);
          for (let k = wMatOff; k < wMatOff + JH * C; k++) {
            gWz[k] *= jScale;
            gWc[k] *= jScale;
          }
          for (let k = hOff; k < hOff + JH; k++) {
            gBz[k] *= jScale;
            gBc[k] *= jScale;
            gWa[k] *= jScale;
            gWv[k] *= jScale;
          }
          for (let k = sOff; k < sOff + L; k++) {
            gWSkip[k] *= jScale;
          }
          gBa[j] *= jScale;
          gBv[j] *= jScale;
          gLogStd[j] *= jScale;
        }
      }

      this.adamStep++;
      const b1 = 0.9;
      const b2 = 0.999;
      const bc1 = 1 - Math.pow(b1, this.adamStep);
      const bc2 = 1 - Math.pow(b2, this.adamStep);
      const grads = [gWz, gBz, gWc, gBc, gWa, gWSkip, gBa, gWv, gBv, gLogStd];
      const params = [
        this.wz,
        this.bz,
        this.wc,
        this.bc,
        this.wa,
        this.wSkip,
        this.ba,
        this.wv,
        this.bv,
        this.logStd,
      ];

      for (let p = 0; p < params.length; p++) {
        const arr = params[p];
        const gr = grads[p];
        const m = this.m[p];
        const v = this.v[p];
        for (let i = 0; i < arr.length; i++) {
          const gi = gr[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          const mHat = m[i] / bc1;
          const vHat = v[i] / bc2;
          arr[i] -= (batchLr * mHat) / (Math.sqrt(vHat) + 1e-8);
        }
      }

      for (let j = 0; j < this.logStd.length; j++) {
        this.logStd[j] = clamp(this.logStd[j], -2.4, -0.35);
      }
    }

    const denom = Math.max(1, batchSpecs.length);
    return {
      meanReward: batchRewardSum / denom,
      successRate: batchSuccesses / denom,
      perEpisodeOutcome,
    };
  }

  toJSON(): RecurrentS0Weights {
    return {
      version: 's0_gru_ppo_v2',
      obsDim: this.obsDim,
      localObsDim: this.localObsDim,
      jointHiddenDim: this.jointHiddenDim,
      hiddenDim: this.hiddenDim,
      actionDim: this.actionDim,
      wz: Array.from(this.wz),
      bz: Array.from(this.bz),
      wc: Array.from(this.wc),
      bc: Array.from(this.bc),
      wa: Array.from(this.wa),
      wSkip: Array.from(this.wSkip),
      ba: Array.from(this.ba),
      wv: Array.from(this.wv),
      bv: Array.from(this.bv),
      logStd: Array.from(this.logStd),
    };
  }

  static fromJSON(data: RecurrentS0Weights): RecurrentS0Policy {
    return new RecurrentS0Policy(1, data);
  }
}

export function evaluateS0PolicyOnSpecs(
  env: IPhysicsEnvironment,
  policyName: string,
  specs: readonly S0EpisodeSpec[],
  controller:
    | {kind: 'home_hold'}
    | {kind: 'masked_random'; seed: number}
    | {kind: 'recurrent_s0'; policy: RecurrentS0Policy},
  domainConfigOverride?: Partial<DomainRandomizationConfig>,
  settlingCriteria: SettlingCriteria = DEFAULT_SETTLING_CRITERIA,
): S0EvaluationReport {
  const episodes: S0EpisodeMetrics[] = [];
  const randomRng =
    controller.kind === 'masked_random' ? new SeededRng(controller.seed) : null;

  for (const ep of specs) {
    let stepRes = env.reset(ep.seed, {
      initialQpos: ep.startQpos,
      domainConfig: domainConfigOverride,
      disableVisionRaycasts: true,
    });
    const jSpec = VIVI_JOINTS[ep.jointIndex];
    const span = jSpec.maxRad - jSpec.minRad;
    const mask = new Array<boolean>(DOF_COUNT).fill(false);
    mask[ep.jointIndex] = true;

    let hState = controller.kind === 'recurrent_s0' ? new Float64Array(controller.policy.hiddenDim) : null;
    let effortSum = 0;
    let maxOvershoot = 0;
    let firstHitSteps = ep.horizonSteps;
    let velSqSum = 0;
    let diverged = false;
    let inBandSteps = 0;
    let signFlips = 0;
    let prevVelSign = 0;
    const errHistory: number[] = [];
    const velAbsHistory: number[] = [];

    const dir = Math.sign(ep.goalRad - ep.startQpos[ep.jointIndex]) || 1;

    for (let t = 0; t < ep.horizonSteps; t++) {
      let cmdValues = new Array<number>(DOF_COUNT).fill(0);
      if (controller.kind === 'home_hold') {
        cmdValues = new Array<number>(DOF_COUNT).fill(0);
      } else if (controller.kind === 'masked_random' && randomRng) {
        cmdValues[ep.jointIndex] = randomRng.uniform(-1, 1);
      } else if (controller.kind === 'recurrent_s0' && hState) {
        const out = controller.policy.selectAction(
          stepRes.policySensor,
          ep.jointIndex,
          ep.goalRad,
          hState,
        );
        cmdValues = out.torqueNorm;
        hState = out.hNext;
      }

      stepRes = env.step({
        commandMode: 'torque_norm',
        values: cmdValues,
        activeJointMask: mask,
        holdReferenceRad: ep.startQpos,
      });

      const qNow = stepRes.snapshot.qpos[ep.jointIndex];
      const vNow = stepRes.snapshot.qvel[ep.jointIndex];
      if (!Number.isFinite(qNow) || !Number.isFinite(vNow) || Math.abs(vNow) > 25) {
        diverged = true;
      }
      const errNow = Number.isFinite(qNow) ? Math.abs(qNow - ep.goalRad) / span : 1.0;
      const absV = Number.isFinite(vNow) ? Math.abs(vNow) : 25;
      errHistory.push(errNow);
      velAbsHistory.push(absV);

      if (errNow <= settlingCriteria.errorThreshold && firstHitSteps === ep.horizonSteps) {
        firstHitSteps = t + 1;
      }
      if (
        errNow <= settlingCriteria.errorThreshold &&
        absV <= settlingCriteria.velocityThreshold
      ) {
        inBandSteps++;
      }

      if (t >= Math.floor(ep.horizonSteps / 2) && absV > 0.15) {
        const s = Math.sign(vNow);
        if (prevVelSign !== 0 && s !== prevVelSign) signFlips++;
        prevVelSign = s;
      }

      const overshoot = Number.isFinite(qNow) ? Math.max(0, dir * (qNow - ep.goalRad)) / span : 0;
      if (overshoot > maxOvershoot) maxOvershoot = overshoot;
      effortSum += Math.abs(stepRes.actionRecord.appliedActionNorm[ep.jointIndex]);
      velSqSum += absV * absV;
    }

    // Sustained settling: earliest 1-indexed step from which error & velocity stay within band to horizon
    const minDwell = Math.min(settlingCriteria.minDwellSteps, Math.max(1, errHistory.length));
    let settlingSteps = ep.horizonSteps;
    let settled = false;
    if (!diverged && errHistory.length >= minDwell) {
      for (let i = 0; i <= errHistory.length - minDwell; i++) {
        let allInBand = true;
        for (let k = i; k < errHistory.length; k++) {
          if (
            errHistory[k] > settlingCriteria.errorThreshold ||
            velAbsHistory[k] > settlingCriteria.velocityThreshold
          ) {
            allInBand = false;
            break;
          }
        }
        if (allInBand) {
          settled = true;
          settlingSteps = i + 1;
          break;
        }
      }
    }

    const finalRad = stepRes.snapshot.qpos[ep.jointIndex];
    const finalError = Number.isFinite(finalRad) ? Math.abs(finalRad - ep.goalRad) / span : 1.0;
    const rmsVel = Math.sqrt(velSqSum / Math.max(1, ep.horizonSteps));
    const dwellRatioInBand = inBandSteps / Math.max(1, ep.horizonSteps);
    const oscillationRatio = clamp(signFlips / Math.max(1, ep.horizonSteps * 0.25), 0, 1);

    const legacyStabilityScore = clamp(1 - rmsVel * 0.12 - maxOvershoot * 0.8, 0, 1);
    const convergenceFactor = clamp(1 - finalError / 0.28, 0, 1);
    const kinematicSmoothness = clamp(
      1 - rmsVel * 0.12 - maxOvershoot * 0.8 - oscillationRatio * 0.25,
      0,
      1,
    );
    const stabilityScore = diverged
      ? 0
      : clamp(convergenceFactor * (0.45 * dwellRatioInBand + 0.55 * kinematicSmoothness), 0, 1);

    episodes.push({
      seed: ep.seed,
      jointIndex: ep.jointIndex,
      jointId: jSpec.id,
      goalRad: ep.goalRad,
      startRad: ep.startQpos[ep.jointIndex],
      finalRad,
      finalNormalizedError: finalError,
      success: !diverged && finalError <= settlingCriteria.errorThreshold,
      overshootNorm: maxOvershoot,
      settlingSteps,
      settled,
      firstHitSteps,
      dwellRatioInBand,
      diverged,
      meanAbsTorqueNorm: effortSum / ep.horizonSteps,
      stabilityScore,
      legacyStabilityScore,
    });
  }

  const perJoint: S0JointSummary[] = [];
  for (let j = 0; j < DOF_COUNT; j++) {
    const sub = episodes.filter((e) => e.jointIndex === j);
    const succ = sub.filter((e) => e.success).length;
    const settledCnt = sub.filter((e) => e.settled).length;
    perJoint.push({
      jointIndex: j,
      jointId: VIVI_JOINTS[j].id,
      episodes: sub.length,
      successCount: succ,
      successRate: sub.length > 0 ? succ / sub.length : 0,
      settledRate: sub.length > 0 ? settledCnt / sub.length : 0,
      meanErrorNorm: sub.reduce((a, e) => a + e.finalNormalizedError, 0) / Math.max(1, sub.length),
      meanOvershootNorm: sub.reduce((a, e) => a + e.overshootNorm, 0) / Math.max(1, sub.length),
      meanSettlingSteps: sub.reduce((a, e) => a + e.settlingSteps, 0) / Math.max(1, sub.length),
      meanFirstHitSteps: sub.reduce((a, e) => a + e.firstHitSteps, 0) / Math.max(1, sub.length),
      meanDwellRatioInBand: sub.reduce((a, e) => a + e.dwellRatioInBand, 0) / Math.max(1, sub.length),
      meanEffortNorm: sub.reduce((a, e) => a + e.meanAbsTorqueNorm, 0) / Math.max(1, sub.length),
      meanStabilityScore: sub.reduce((a, e) => a + e.stabilityScore, 0) / Math.max(1, sub.length),
      meanLegacyStabilityScore:
        sub.reduce((a, e) => a + e.legacyStabilityScore, 0) / Math.max(1, sub.length),
    });
  }

  const totalSucc = episodes.filter((e) => e.success).length;
  const totalSettled = episodes.filter((e) => e.settled).length;
  const minPerJoint = Math.min(...perJoint.map((p) => p.successRate));

  return {
    policyName,
    settlingCriteria,
    totalEpisodes: episodes.length,
    aggregateSuccessRate: totalSucc / Math.max(1, episodes.length),
    aggregateSettledRate: totalSettled / Math.max(1, episodes.length),
    meanErrorNorm: episodes.reduce((a, e) => a + e.finalNormalizedError, 0) / Math.max(1, episodes.length),
    meanOvershootNorm: episodes.reduce((a, e) => a + e.overshootNorm, 0) / Math.max(1, episodes.length),
    meanSettlingSteps: episodes.reduce((a, e) => a + e.settlingSteps, 0) / Math.max(1, episodes.length),
    meanFirstHitSteps: episodes.reduce((a, e) => a + e.firstHitSteps, 0) / Math.max(1, episodes.length),
    meanDwellRatioInBand:
      episodes.reduce((a, e) => a + e.dwellRatioInBand, 0) / Math.max(1, episodes.length),
    meanEffortNorm: episodes.reduce((a, e) => a + e.meanAbsTorqueNorm, 0) / Math.max(1, episodes.length),
    meanStabilityScore: episodes.reduce((a, e) => a + e.stabilityScore, 0) / Math.max(1, episodes.length),
    meanLegacyStabilityScore:
      episodes.reduce((a, e) => a + e.legacyStabilityScore, 0) / Math.max(1, episodes.length),
    minPerJointSuccessRate: minPerJoint,
    perJoint,
    episodes,
  };
}

export function evaluateS0CurriculumGate(
  trained: S0EvaluationReport,
  baselines: readonly S0EvaluationReport[],
): CurriculumGateStatus {
  const bestBaselineSuccess = Math.max(...baselines.map((b) => b.aggregateSuccessRate));
  const bestBaselineMae = Math.min(...baselines.map((b) => b.meanErrorNorm));

  const gainPp = (trained.aggregateSuccessRate - bestBaselineSuccess) * 100;
  const maeRedPct =
    bestBaselineMae > 1e-6
      ? ((bestBaselineMae - trained.meanErrorNorm) / bestBaselineMae) * 100
      : 0;

  const failures: string[] = [];
  if (trained.aggregateSuccessRate < 0.8) {
    failures.push(
      `Aggregate success ${(trained.aggregateSuccessRate * 100).toFixed(1)}% < 80.0%`,
    );
  }
  if (trained.minPerJointSuccessRate < 0.7) {
    failures.push(
      `Min per-joint success ${(trained.minPerJointSuccessRate * 100).toFixed(1)}% < 70.0%`,
    );
  }
  if (gainPp < 10) {
    failures.push(`Gain over best baseline ${gainPp.toFixed(1)} pp < 10.0 pp`);
  }
  if (maeRedPct < 10) {
    failures.push(`Relative MAE reduction ${maeRedPct.toFixed(1)}% < 10.0%`);
  }

  const s0Passed = failures.length === 0;
  return {
    s0Passed,
    aggregateSuccessRate: trained.aggregateSuccessRate,
    minPerJointSuccessRate: trained.minPerJointSuccessRate,
    gainOverBestBaselinePp: gainPp,
    relativeMaeReductionPct: maeRedPct,
    criteria: {
      minAggregateSuccessRate: 0.8,
      minPerJointSuccessRate: 0.7,
      minGainOverBestBaselinePp: 10,
      minRelativeMaeReductionPct: 10,
    },
    failures,
    stages: {
      S0: s0Passed ? 'PASS' : 'FAIL',
      S1: s0Passed ? 'READY_NEXT_STAGE_NOT_IMPLEMENTED' : 'LOCKED_PREREQ_FAILED',
      S2: 'LOCKED',
      S3: 'LOCKED',
      S4: 'LOCKED',
      S5: 'LOCKED',
    },
  };
}
