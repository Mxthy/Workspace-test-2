import type {
  DomainRandomizationConfig,
  IPhysicsEnvironment,
} from '../physics/environmentInterface.ts';
import type {PolicySensorPacket} from '../sim/sensorPipeline.ts';
import {SeededRng} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';
import {DEFAULT_SETTLING_CRITERIA, type SettlingCriteria} from './s0GoalBabblingLearner.ts';

export type S1GroupId = 'left_arm_reach' | 'right_arm_reach' | 'bimanual_gaze';

export const S1_OBS_DIM = 61; // qposNorm(12) + qvelNorm(12) + goalDeltaNorm(12) + activeMask(12) + prevAction(12) + touchMax(1)
export const S1_HIDDEN_DIM = 24;

export interface S1EpisodeSpec {
  seed: number;
  groupId: S1GroupId;
  activeMask: boolean[];
  startQpos: number[];
  goalQpos: number[];
  horizonSteps: number;
}

export interface S1EpisodeMetrics {
  seed: number;
  groupId: S1GroupId;
  activeJointIndices: number[];
  meanActiveErrorNorm: number;
  maxActiveErrorNorm: number;
  success: boolean;
  settled: boolean;
  settlingSteps: number;
  dwellRatioInBand: number;
  meanEffortNorm: number;
  coordinationSpread: number;
  stabilityScore: number;
  diverged: boolean;
}

export interface S1GroupSummary {
  groupId: S1GroupId;
  episodes: number;
  successRate: number;
  settledRate: number;
  meanActiveErrorNorm: number;
  meanMaxActiveErrorNorm: number;
  meanSettlingSteps: number;
  meanEffortNorm: number;
  meanStabilityScore: number;
}

export interface S1EvaluationReport {
  policyName: string;
  settlingCriteria: SettlingCriteria;
  totalEpisodes: number;
  aggregateSuccessRate: number;
  aggregateSettledRate: number;
  meanActiveErrorNorm: number;
  meanMaxActiveErrorNorm: number;
  meanSettlingSteps: number;
  meanEffortNorm: number;
  meanStabilityScore: number;
  minGroupSuccessRate: number;
  perGroup: S1GroupSummary[];
  episodes: S1EpisodeMetrics[];
}

export interface S1CurriculumGateStatus {
  s1Passed: boolean;
  aggregateSuccessRate: number;
  minGroupSuccessRate: number;
  gainOverBestBaselinePp: number;
  relativeMaeReductionPct: number;
  criteria: {
    minAggregateSuccessRate: number;
    minGroupSuccessRate: number;
    minGainOverBestBaselinePp: number;
    minRelativeMaeReductionPct: number;
  };
  failures: string[];
  status: 'PASS' | 'FAIL';
}

export interface RecurrentS1Weights {
  version: 's1_coupled_gru_ppo_v1';
  obsDim: number;
  hiddenDim: number;
  actionDim: number;
  wz: number[];
  bz: number[];
  wc: number[];
  bc: number[];
  wa: number[];
  wSkip: number[];
  ba: number[];
  wv: number[];
  bv: number[];
  logStd: number[];
}

function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

export function getS1GroupMask(groupId: S1GroupId): boolean[] {
  const mask = new Array<boolean>(DOF_COUNT).fill(false);
  if (groupId === 'left_arm_reach') {
    mask[0] = true; // neck_yaw
    mask[2] = true; // l_shoulder_pitch
    mask[3] = true; // l_shoulder_roll
    mask[5] = true; // l_elbow
  } else if (groupId === 'right_arm_reach') {
    mask[0] = true; // neck_yaw
    mask[7] = true; // r_shoulder_pitch
    mask[8] = true; // r_shoulder_roll
    mask[10] = true; // r_elbow
  } else {
    // bimanual_gaze: simultaneous head + dual shoulders + dual elbows
    mask[0] = true;
    mask[1] = true;
    mask[2] = true;
    mask[5] = true;
    mask[7] = true;
    mask[10] = true;
  }
  return mask;
}

export function sampleS1EpisodeSpecs(
  seedBase: number,
  episodesPerGroup: number,
  horizonSteps = 48,
): S1EpisodeSpec[] {
  const groups: S1GroupId[] = ['left_arm_reach', 'right_arm_reach', 'bimanual_gaze'];
  const specs: S1EpisodeSpec[] = [];

  for (let g = 0; g < groups.length; g++) {
    const groupId = groups[g];
    const activeMask = getS1GroupMask(groupId);
    for (let k = 0; k < episodesPerGroup; k++) {
      const seed = seedBase + g * 500 + k;
      const rng = new SeededRng(seed);
      const startQpos = VIVI_JOINTS.map((spec, j) => {
        if (!activeMask[j]) return spec.homeRad;
        const span = spec.maxRad - spec.minRad;
        return clamp(
          spec.homeRad + rng.uniform(-0.1, 0.1) * span,
          spec.minRad + 0.1 * span,
          spec.maxRad - 0.1 * span,
        );
      });

      const goalQpos = VIVI_JOINTS.map((spec, j) => {
        if (!activeMask[j]) return startQpos[j];
        const span = spec.maxRad - spec.minRad;
        const mag = rng.uniform(0.18, 0.34) * span;
        const spacePos = spec.maxRad - 0.08 * span - startQpos[j];
        const spaceNeg = startQpos[j] - (spec.minRad + 0.08 * span);
        let dir = rng.next() < 0.5 ? 1 : -1;
        if (dir > 0 && spacePos < mag) dir = -1;
        if (dir < 0 && spaceNeg < mag) dir = 1;
        return clamp(
          startQpos[j] + dir * Math.min(mag, dir > 0 ? spacePos : spaceNeg),
          spec.minRad + 0.06 * span,
          spec.maxRad - 0.06 * span,
        );
      });

      specs.push({
        seed,
        groupId,
        activeMask,
        startQpos,
        goalQpos,
        horizonSteps,
      });
    }
  }

  return specs;
}

export function packS1Observation(
  sensor: PolicySensorPacket,
  goalQpos: readonly number[],
  activeMask: readonly boolean[],
  out: Float64Array,
): void {
  let off = 0;
  for (let j = 0; j < DOF_COUNT; j++) {
    const spec = VIVI_JOINTS[j];
    const span = Math.max(0.2, spec.maxRad - spec.minRad);
    out[off++] = ((sensor.qpos[j] - spec.minRad) / span) * 2 - 1;
  }
  for (let j = 0; j < DOF_COUNT; j++) {
    out[off++] = clamp(sensor.qvel[j] * 0.25, -2.5, 2.5);
  }
  for (let j = 0; j < DOF_COUNT; j++) {
    if (!activeMask[j]) {
      out[off++] = 0;
    } else {
      const spec = VIVI_JOINTS[j];
      const span = Math.max(0.2, spec.maxRad - spec.minRad);
      out[off++] = clamp((goalQpos[j] - sensor.qpos[j]) / span, -1.5, 1.5);
    }
  }
  for (let j = 0; j < DOF_COUNT; j++) {
    out[off++] = activeMask[j] ? 1.0 : 0.0;
  }
  for (let j = 0; j < DOF_COUNT; j++) {
    out[off++] = activeMask[j] ? clamp(sensor.lastAppliedAction[j], -1, 1) : 0;
  }
  out[off++] = Math.max(...sensor.touchReal);
}

/**
 * Coupled Multi-Joint GRU Actor-Critic Policy for S1 (Simultaneous Limb Coordination).
 * Uses a shared cross-joint latent GRU state so joint commands coordinate across
 * shoulders, elbows, and neck under real Rapier3D dynamic coupling.
 */
export class RecurrentS1Policy {
  readonly obsDim = S1_OBS_DIM;
  readonly hiddenDim = S1_HIDDEN_DIM;
  readonly actionDim = DOF_COUNT;
  readonly concatDim = S1_OBS_DIM + S1_HIDDEN_DIM;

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

  private readonly m: Float64Array[];
  private readonly v: Float64Array[];
  private adamStep = 0;

  constructor(seed = 2401, loaded?: RecurrentS1Weights) {
    const H = this.hiddenDim;
    const C = this.concatDim;
    const O = this.obsDim;
    const A = this.actionDim;

    this.wz = new Float64Array(H * C);
    this.bz = new Float64Array(H);
    this.wc = new Float64Array(H * C);
    this.bc = new Float64Array(H);
    this.wa = new Float64Array(A * H);
    this.wSkip = new Float64Array(A * O);
    this.ba = new Float64Array(A);
    this.wv = new Float64Array(H);
    this.bv = new Float64Array(1);
    this.logStd = new Float64Array(A);

    if (loaded) {
      this.wz.set(loaded.wz);
      this.bz.set(loaded.bz);
      this.wc.set(loaded.wc);
      this.bc.set(loaded.bc);
      this.wa.set(loaded.wa);
      this.wSkip.set(loaded.wSkip);
      this.ba.set(loaded.ba);
      this.wv.set(loaded.wv);
      this.bv[0] = loaded.bv[0] ?? 0;
      this.logStd.set(loaded.logStd);
    } else {
      const rng = new SeededRng(seed);
      const scaleH = Math.sqrt(1.5 / C);
      for (let i = 0; i < this.wz.length; i++) this.wz[i] = rng.gaussian(scaleH);
      for (let i = 0; i < this.wc.length; i++) this.wc[i] = rng.gaussian(scaleH);
      this.bz.fill(-0.8);
      for (let i = 0; i < this.wa.length; i++) this.wa[i] = rng.gaussian(0.14);
      for (let i = 0; i < this.wSkip.length; i++) this.wSkip[i] = rng.gaussian(0.05);
      for (let i = 0; i < this.wv.length; i++) this.wv[i] = rng.gaussian(0.1);
      this.logStd.fill(-0.95);
    }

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
    this.m = params.map((p) => new Float64Array(p.length));
    this.v = params.map((p) => new Float64Array(p.length));
  }

  forwardStep(
    obs: Float64Array,
    hPrev: Float64Array,
  ): {
    hNext: Float64Array;
    z: Float64Array;
    cand: Float64Array;
    concat: Float64Array;
    means: Float64Array;
    value: number;
  } {
    const H = this.hiddenDim;
    const C = this.concatDim;
    const O = this.obsDim;
    const A = this.actionDim;

    const concat = new Float64Array(C);
    concat.set(obs, 0);
    concat.set(hPrev, O);

    const z = new Float64Array(H);
    const cand = new Float64Array(H);
    const hNext = new Float64Array(H);

    for (let i = 0; i < H; i++) {
      let sz = this.bz[i];
      let sc = this.bc[i];
      const off = i * C;
      for (let k = 0; k < C; k++) {
        const ck = concat[k];
        sz += this.wz[off + k] * ck;
        sc += this.wc[off + k] * ck;
      }
      z[i] = sigmoid(sz);
      cand[i] = Math.tanh(sc);
      hNext[i] = (1 - z[i]) * hPrev[i] + z[i] * cand[i];
    }

    const means = new Float64Array(A);
    let val = this.bv[0];
    for (let j = 0; j < A; j++) {
      let aSum = this.ba[j];
      const aOff = j * H;
      for (let i = 0; i < H; i++) {
        aSum += this.wa[aOff + i] * hNext[i];
      }
      const sOff = j * O;
      for (let i = 0; i < O; i++) {
        aSum += this.wSkip[sOff + i] * obs[i];
      }
      means[j] = clamp(Math.tanh(aSum) * 1.15, -1, 1);
    }
    for (let i = 0; i < H; i++) {
      val += this.wv[i] * hNext[i];
    }

    return {hNext, z, cand, concat, means, value: val};
  }

  selectAction(
    sensor: PolicySensorPacket,
    goalQpos: readonly number[],
    activeMask: readonly boolean[],
    hPrev: Float64Array,
  ): {torqueNorm: number[]; hNext: Float64Array} {
    const obs = new Float64Array(this.obsDim);
    packS1Observation(sensor, goalQpos, activeMask, obs);
    const {hNext, means} = this.forwardStep(obs, hPrev);
    const torqueNorm = new Array<number>(DOF_COUNT).fill(0);
    for (let j = 0; j < DOF_COUNT; j++) {
      if (activeMask[j]) {
        torqueNorm[j] = clamp(means[j], -1, 1);
      }
    }
    return {torqueNorm, hNext};
  }

  trainOnEnvironment(
    env: IPhysicsEnvironment,
    options?: {
      batches?: number;
      episodesPerGroup?: number;
      seedBase?: number;
      horizonSteps?: number;
      learningRate?: number;
      onProgress?: (batch: number, meanReward: number, successRate: number) => void;
    },
  ): {
    batches: number;
    finalTrainSuccessRate: number;
    rewardHistory: number[];
    trainSuccessHistory: number[];
  } {
    const batches = options?.batches ?? 60;
    const episodesPerGroup = options?.episodesPerGroup ?? 4;
    const seedBase = options?.seedBase ?? 210000;
    const horizonSteps = options?.horizonSteps ?? 48;
    const baseLr = options?.learningRate ?? 0.0085;

    const ppoRng = new SeededRng(seedBase + 51);
    const rewardHistory: number[] = [];
    const trainSuccessHistory: number[] = [];

    for (let b = 0; b < batches; b++) {
      const specs = sampleS1EpisodeSpecs(seedBase + b * 2000, episodesPerGroup, horizonSteps);
      const entropyCoef = 0.006 * Math.max(0.15, 1 - b / batches);
      const batchLr = baseLr * (1 - 0.55 * (b / batches));

      const res = this.runBatchPpoUpdate(env, specs, ppoRng, batchLr, entropyCoef);
      rewardHistory.push(res.meanReward);
      trainSuccessHistory.push(res.successRate);
      options?.onProgress?.(b + 1, res.meanReward, res.successRate);
    }

    return {
      batches,
      finalTrainSuccessRate: trainSuccessHistory[trainSuccessHistory.length - 1] ?? 0,
      rewardHistory,
      trainSuccessHistory,
    };
  }

  private runBatchPpoUpdate(
    env: IPhysicsEnvironment,
    specs: readonly S1EpisodeSpec[],
    ppoRng: SeededRng,
    batchLr: number,
    entropyCoef: number,
  ): {meanReward: number; successRate: number} {
    const H = this.hiddenDim;
    const O = this.obsDim;
    const C = this.concatDim;
    const A = this.actionDim;
    const gamma = 0.95;
    const gaeLambda = 0.92;
    const clipEps = 0.2;

    interface StepTrace {
      obs: Float64Array;
      actionRaw: Float64Array;
      oldMeans: Float64Array;
      oldLogProbPerJoint: Float64Array;
      teamReward: number;
      jointRewards: Float64Array;
      value: number;
    }

    interface EpTrace {
      activeMask: boolean[];
      activeIndices: number[];
      steps: StepTrace[];
      teamAdvantages: Float64Array;
      teamReturns: Float64Array;
      jointAdvantages: Float64Array[]; // [DOF_COUNT][T]
    }

    const episodes: EpTrace[] = [];
    const activeStepsPerJoint = new Int32Array(A);
    let rewardSum = 0;
    let succCount = 0;

    for (const ep of specs) {
      let stepRes = env.reset(ep.seed, {
        initialQpos: ep.startQpos,
        disableVisionRaycasts: true,
        fastReset: true,
      });

      const activeIndices: number[] = [];
      for (let j = 0; j < DOF_COUNT; j++) {
        if (ep.activeMask[j]) activeIndices.push(j);
      }

      const lastJointErr = new Float64Array(DOF_COUNT);
      for (const j of activeIndices) {
        const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
        lastJointErr[j] = Math.abs(stepRes.policySensor.qpos[j] - ep.goalQpos[j]) / span;
      }

      const h = new Float64Array(H);
      const steps: StepTrace[] = [];
      let epReward = 0;

      for (let t = 0; t < ep.horizonSteps; t++) {
        const obs = new Float64Array(O);
        packS1Observation(stepRes.policySensor, ep.goalQpos, ep.activeMask, obs);
        const fwd = this.forwardStep(obs, h);
        h.set(fwd.hNext);

        const actionRaw = new Float64Array(A);
        const oldLogProbPerJoint = new Float64Array(A);
        const cmd = new Array<number>(DOF_COUNT).fill(0);

        for (const j of activeIndices) {
          const logStdJ = clamp(this.logStd[j], -2.4, -0.35);
          const std = Math.exp(logStdJ);
          const u = clamp(fwd.means[j] + ppoRng.gaussian(std), -1, 1);
          actionRaw[j] = u;
          cmd[j] = u;
          const zDiff = (u - fwd.means[j]) / std;
          oldLogProbPerJoint[j] = -0.5 * zDiff * zDiff - logStdJ - 0.5 * Math.log(2 * Math.PI);
          activeStepsPerJoint[j]++;
        }

        stepRes = env.step({
          commandMode: 'torque_norm',
          values: cmd,
          activeJointMask: ep.activeMask,
          holdReferenceRad: ep.startQpos,
        });

        const jointRewards = new Float64Array(A);
        let rTeamSum = 0;
        let errSum = 0;
        let maxErr = 0;
        const isLast = t === ep.horizonSteps - 1;

        for (const j of activeIndices) {
          const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
          const errJ = Math.abs(stepRes.snapshot.qpos[j] - ep.goalQpos[j]) / span;
          const velJ = Math.abs(stepRes.snapshot.qvel[j]);
          const progJ = (lastJointErr[j] - errJ) * 7.5;
          lastJointErr[j] = errJ;
          errSum += errJ;
          if (errJ > maxErr) maxErr = errJ;

          const inZoneJ = errJ <= 0.1 ? 0.85 : 0;
          const velPenJ = (errJ < 0.14 ? 0.085 : 0.015) * velJ;
          let rJ =
            progJ +
            inZoneJ -
            1.5 * errJ * errJ -
            0.22 * errJ -
            velPenJ -
            0.01 * cmd[j] * cmd[j];
          if (isLast) {
            rJ += errJ <= 0.12 ? 3.2 : -2.6 * errJ;
          }
          jointRewards[j] = rJ;
          rTeamSum += rJ;
        }

        const nAct = Math.max(1, activeIndices.length);
        const meanErr = errSum / nAct;
        let rTeam = rTeamSum / nAct;
        if (meanErr <= 0.12 && maxErr <= 0.18) rTeam += 0.9;
        if (isLast && meanErr <= 0.14 && maxErr <= 0.22) rTeam += 2.2;

        for (const j of activeIndices) {
          jointRewards[j] = 0.72 * jointRewards[j] + 0.28 * rTeam;
        }

        epReward += rTeam;
        steps.push({
          obs,
          actionRaw,
          oldMeans: new Float64Array(fwd.means),
          oldLogProbPerJoint,
          teamReward: rTeam,
          jointRewards,
          value: fwd.value,
        });
      }

      let finalErrSum = 0;
      let finalMaxErr = 0;
      for (const j of activeIndices) {
        const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
        const e = Math.abs(stepRes.snapshot.qpos[j] - ep.goalQpos[j]) / span;
        finalErrSum += e;
        if (e > finalMaxErr) finalMaxErr = e;
      }
      const meanFinalErr = finalErrSum / Math.max(1, activeIndices.length);
      if (meanFinalErr <= 0.14 && finalMaxErr <= 0.22) succCount++;
      rewardSum += epReward;

      const T = steps.length;
      const teamAdvantages = new Float64Array(T);
      const teamReturns = new Float64Array(T);
      let gae = 0;
      let nextVal = 0;
      for (let t = T - 1; t >= 0; t--) {
        const delta = steps[t].teamReward + gamma * nextVal - steps[t].value;
        gae = delta + gamma * gaeLambda * gae;
        teamAdvantages[t] = gae;
        teamReturns[t] = gae + steps[t].value;
        nextVal = steps[t].value;
      }

      const jointAdvantages: Float64Array[] = Array.from(
        {length: A},
        () => new Float64Array(T),
      );
      for (const j of activeIndices) {
        let jGae = 0;
        let nextValJ = 0;
        for (let t = T - 1; t >= 0; t--) {
          const deltaJ = steps[t].jointRewards[j] + gamma * nextValJ - steps[t].value;
          jGae = deltaJ + gamma * gaeLambda * jGae;
          jointAdvantages[j][t] = 0.75 * jGae + 0.25 * teamAdvantages[t];
          nextValJ = steps[t].value;
        }
      }

      episodes.push({
        activeMask: ep.activeMask,
        activeIndices,
        steps,
        teamAdvantages,
        teamReturns,
        jointAdvantages,
      });
    }

    // Normalize advantages cleanly per joint across active steps
    let totalTeamSteps = 0;
    for (const ep of episodes) totalTeamSteps += ep.steps.length;
    totalTeamSteps = Math.max(1, totalTeamSteps);

    for (let j = 0; j < A; j++) {
      if (activeStepsPerJoint[j] === 0) continue;
      let sum = 0;
      for (const ep of episodes) {
        if (!ep.activeMask[j]) continue;
        for (let t = 0; t < ep.steps.length; t++) sum += ep.jointAdvantages[j][t];
      }
      const mean = sum / activeStepsPerJoint[j];
      let varSum = 0;
      for (const ep of episodes) {
        if (!ep.activeMask[j]) continue;
        for (let t = 0; t < ep.steps.length; t++) {
          const d = ep.jointAdvantages[j][t] - mean;
          varSum += d * d;
        }
      }
      const std = Math.sqrt(varSum / activeStepsPerJoint[j]) + 1e-6;
      for (const ep of episodes) {
        if (!ep.activeMask[j]) continue;
        for (let t = 0; t < ep.steps.length; t++) {
          ep.jointAdvantages[j][t] = (ep.jointAdvantages[j][t] - mean) / std;
        }
      }
    }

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
    const actorGrads = [gWz, gBz, gWc, gBc, gWa, gWSkip, gBa, gLogStd];
    const criticGrads = [gWv, gBv];
    const allGrads = [gWz, gBz, gWc, gBc, gWa, gWSkip, gBa, gWv, gBv, gLogStd];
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

    const invTeamSteps = 1.0 / totalTeamSteps;
    const invGruSteps = 1.0 / totalTeamSteps;

    for (let epoch = 0; epoch < 3; epoch++) {
      for (const g of allGrads) g.fill(0);
      let klSum = 0;

      for (const ep of episodes) {
        const T = ep.steps.length;
        const hList: Float64Array[] = [new Float64Array(H)];
        const zList: Float64Array[] = [];
        const candList: Float64Array[] = [];
        const concatList: Float64Array[] = [];
        const meansList: Float64Array[] = [];
        const valList = new Float64Array(T);

        for (let t = 0; t < T; t++) {
          const fwd = this.forwardStep(ep.steps[t].obs, hList[t]);
          hList.push(fwd.hNext);
          zList.push(fwd.z);
          candList.push(fwd.cand);
          concatList.push(fwd.concat);
          meansList.push(fwd.means);
          valList[t] = fwd.value;
        }

        let dhNext = new Float64Array(H);
        for (let t = T - 1; t >= 0; t--) {
          const st = ep.steps[t];
          const hCurr = hList[t + 1];
          const hPrev = hList[t];
          const z = zList[t];
          const cand = candList[t];
          const concat = concatList[t];
          const means = meansList[t];

          const dVal = 0.25 * (valList[t] - ep.teamReturns[t]) * invTeamSteps;
          gBv[0] += dVal;

          const dh = new Float64Array(H);
          for (let i = 0; i < H; i++) {
            gWv[i] += dVal * hCurr[i];
            dh[i] = dhNext[i] + 0.35 * dVal * this.wv[i];
          }

          for (const j of ep.activeIndices) {
            const invJ = 1.0 / Math.max(1, activeStepsPerJoint[j]);
            const logStdJ = clamp(this.logStd[j], -2.4, -0.35);
            const std = Math.exp(logStdJ);
            const mu = means[j];
            const diff = st.actionRaw[j] - mu;
            const zDiff = diff / std;
            const logProbJ = -0.5 * zDiff * zDiff - logStdJ - 0.5 * Math.log(2 * Math.PI);
            const ratioJ = Math.exp(clamp(logProbJ - st.oldLogProbPerJoint[j], -5, 5));
            const muShift = (mu - st.oldMeans[j]) / std;
            klSum += 0.5 * muShift * muShift * invJ;

            const adv = ep.jointAdvantages[j][t];
            const clipped = clamp(ratioJ, 1 - clipEps, 1 + clipEps);
            const usesClipped =
              (adv >= 0 && ratioJ > clipped) || (adv < 0 && ratioJ < clipped);
            const dLogProb = usesClipped ? 0 : -ratioJ * adv * invJ;

            const dMu = dLogProb * (diff / (std * std));
            const rawPreTanh = mu / 1.15;
            const dPre = dMu * 1.15 * (1 - rawPreTanh * rawPreTanh);

            gBa[j] += dPre;
            gLogStd[j] += dLogProb * (zDiff * zDiff - 1) - entropyCoef * invJ;

            const aOff = j * H;
            for (let i = 0; i < H; i++) {
              gWa[aOff + i] += dPre * hCurr[i];
              dh[i] += dPre * this.wa[aOff + i];
            }
            const sOff = j * O;
            for (let i = 0; i < O; i++) {
              gWSkip[sOff + i] += dPre * st.obs[i];
            }
          }

          const dhPrev = new Float64Array(H);
          for (let i = 0; i < H; i++) {
            const dhi = dh[i];
            const zi = z[i];
            const ci = cand[i];
            dhPrev[i] = dhi * (1 - zi);
            const dCand = dhi * zi * (1 - ci * ci);
            const dZ = dhi * (ci - hPrev[i]) * zi * (1 - zi);
            gBc[i] += dCand;
            gBz[i] += dZ;
            const wOff = i * C;
            for (let k = 0; k < C; k++) {
              const ck = concat[k];
              gWc[wOff + k] += dCand * ck;
              gWz[wOff + k] += dZ * ck;
              if (k >= O) {
                const hk = k - O;
                dhPrev[hk] += dZ * this.wz[wOff + k] + dCand * this.wc[wOff + k];
              }
            }
          }
          dhNext = dhPrev;
        }
      }

      if (epoch > 0 && klSum * invGruSteps > 0.08) {
        break;
      }

      // Separate actor vs critic gradient norm clipping so large critic residuals never stall actor updates
      let actorSq = 0;
      for (const g of actorGrads) {
        for (let i = 0; i < g.length; i++) actorSq += g[i] * g[i];
      }
      const actorScale = actorSq > 1.0 ? 1.0 / Math.sqrt(actorSq) : 1.0;
      for (const g of actorGrads) {
        for (let i = 0; i < g.length; i++) g[i] *= actorScale;
      }

      let criticSq = 0;
      for (const g of criticGrads) {
        for (let i = 0; i < g.length; i++) criticSq += g[i] * g[i];
      }
      const criticScale = criticSq > 1.0 ? 1.0 / Math.sqrt(criticSq) : 1.0;
      for (const g of criticGrads) {
        for (let i = 0; i < g.length; i++) g[i] *= criticScale;
      }

      this.adamStep++;
      const b1 = 0.9;
      const b2 = 0.999;
      const bc1 = 1 - Math.pow(b1, this.adamStep);
      const bc2 = 1 - Math.pow(b2, this.adamStep);
      for (let p = 0; p < params.length; p++) {
        const arr = params[p];
        const gr = allGrads[p];
        const m = this.m[p];
        const v = this.v[p];
        for (let i = 0; i < arr.length; i++) {
          const gi = gr[i];
          m[i] = b1 * m[i] + (1 - b1) * gi;
          v[i] = b2 * v[i] + (1 - b2) * gi * gi;
          arr[i] -= (batchLr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + 1e-8);
        }
      }
      for (let j = 0; j < A; j++) {
        this.logStd[j] = clamp(this.logStd[j], -2.4, -0.35);
      }
    }

    const denom = Math.max(1, specs.length);
    return {meanReward: rewardSum / denom, successRate: succCount / denom};
  }

  toJSON(): RecurrentS1Weights {
    return {
      version: 's1_coupled_gru_ppo_v1',
      obsDim: this.obsDim,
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

  static fromJSON(weights: RecurrentS1Weights): RecurrentS1Policy {
    return new RecurrentS1Policy(1, weights);
  }
}

export function evaluateS1PolicyOnSpecs(
  env: IPhysicsEnvironment,
  policyName: string,
  specs: readonly S1EpisodeSpec[],
  controller:
    | {kind: 'home_hold'}
    | {kind: 'coupled_random'; seed: number}
    | {kind: 'recurrent_s1'; policy: RecurrentS1Policy},
  domainConfigOverride?: Partial<DomainRandomizationConfig>,
  settlingCriteria: SettlingCriteria = {
    errorThreshold: 0.14,
    velocityThreshold: 0.5,
    minDwellSteps: 5,
  },
): S1EvaluationReport {
  const episodes: S1EpisodeMetrics[] = [];
  const randomRng =
    controller.kind === 'coupled_random' ? new SeededRng(controller.seed) : null;

  for (const ep of specs) {
    let stepRes = env.reset(ep.seed, {
      initialQpos: ep.startQpos,
      domainConfig: domainConfigOverride,
      disableVisionRaycasts: true,
    });

    const activeIndices: number[] = [];
    for (let j = 0; j < DOF_COUNT; j++) {
      if (ep.activeMask[j]) activeIndices.push(j);
    }

    let h = controller.kind === 'recurrent_s1' ? new Float64Array(controller.policy.hiddenDim) : null;
    let effortSum = 0;
    let velSqSum = 0;
    let diverged = false;
    let inBandSteps = 0;
    const meanErrHist: number[] = [];
    const maxVelHist: number[] = [];

    for (let t = 0; t < ep.horizonSteps; t++) {
      const cmd = new Array<number>(DOF_COUNT).fill(0);
      if (controller.kind === 'coupled_random' && randomRng) {
        for (const j of activeIndices) cmd[j] = randomRng.uniform(-1, 1);
      } else if (controller.kind === 'recurrent_s1' && h) {
        const out = controller.policy.selectAction(
          stepRes.policySensor,
          ep.goalQpos,
          ep.activeMask,
          h,
        );
        h.set(out.hNext);
        for (const j of activeIndices) cmd[j] = out.torqueNorm[j];
      }

      stepRes = env.step({
        commandMode: 'torque_norm',
        values: cmd,
        activeJointMask: ep.activeMask,
        holdReferenceRad: ep.startQpos,
      });

      let errStepSum = 0;
      let velStepMax = 0;
      let effStepSum = 0;
      for (const j of activeIndices) {
        const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
        const qNow = stepRes.snapshot.qpos[j];
        const vNow = stepRes.snapshot.qvel[j];
        if (!Number.isFinite(qNow) || !Number.isFinite(vNow) || Math.abs(vNow) > 25) {
          diverged = true;
        }
        const e = Number.isFinite(qNow) ? Math.abs(qNow - ep.goalQpos[j]) / span : 1.0;
        const av = Number.isFinite(vNow) ? Math.abs(vNow) : 25;
        errStepSum += e;
        if (av > velStepMax) velStepMax = av;
        effStepSum += Math.abs(stepRes.actionRecord.appliedActionNorm[j]);
        velSqSum += av * av;
      }

      const nAct = Math.max(1, activeIndices.length);
      const stepMeanErr = errStepSum / nAct;
      meanErrHist.push(stepMeanErr);
      maxVelHist.push(velStepMax);
      effortSum += effStepSum / nAct;

      if (
        stepMeanErr <= settlingCriteria.errorThreshold &&
        velStepMax <= settlingCriteria.velocityThreshold
      ) {
        inBandSteps++;
      }
    }

    const minDwell = Math.min(settlingCriteria.minDwellSteps, Math.max(1, meanErrHist.length));
    let settled = false;
    let settlingSteps = ep.horizonSteps;
    if (!diverged && meanErrHist.length >= minDwell) {
      for (let i = 0; i <= meanErrHist.length - minDwell; i++) {
        let ok = true;
        for (let k = i; k < meanErrHist.length; k++) {
          if (
            meanErrHist[k] > settlingCriteria.errorThreshold ||
            maxVelHist[k] > settlingCriteria.velocityThreshold
          ) {
            ok = false;
            break;
          }
        }
        if (ok) {
          settled = true;
          settlingSteps = i + 1;
          break;
        }
      }
    }

    const finalErrors = activeIndices.map((j) => {
      const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
      const q = stepRes.snapshot.qpos[j];
      return Number.isFinite(q) ? Math.abs(q - ep.goalQpos[j]) / span : 1.0;
    });
    const meanActiveErrorNorm =
      finalErrors.reduce((a, b) => a + b, 0) / Math.max(1, finalErrors.length);
    const maxActiveErrorNorm = finalErrors.length > 0 ? Math.max(...finalErrors) : 1.0;
    const minActiveErrorNorm = finalErrors.length > 0 ? Math.min(...finalErrors) : 0;
    const coordinationSpread = maxActiveErrorNorm - minActiveErrorNorm;

    const rmsVel = Math.sqrt(velSqSum / Math.max(1, ep.horizonSteps * activeIndices.length));
    const dwellRatioInBand = inBandSteps / Math.max(1, ep.horizonSteps);
    const convFactor = clamp(1 - meanActiveErrorNorm / 0.3, 0, 1);
    const smoothFactor = clamp(1 - rmsVel * 0.12 - coordinationSpread * 0.35, 0, 1);
    const stabilityScore = diverged
      ? 0
      : clamp(convFactor * (0.45 * dwellRatioInBand + 0.55 * smoothFactor), 0, 1);

    const success =
      !diverged &&
      meanActiveErrorNorm <= settlingCriteria.errorThreshold &&
      maxActiveErrorNorm <= 0.22;

    episodes.push({
      seed: ep.seed,
      groupId: ep.groupId,
      activeJointIndices: activeIndices,
      meanActiveErrorNorm,
      maxActiveErrorNorm,
      success,
      settled,
      settlingSteps,
      dwellRatioInBand,
      meanEffortNorm: effortSum / Math.max(1, ep.horizonSteps),
      coordinationSpread,
      stabilityScore,
      diverged,
    });
  }

  const groupIds: S1GroupId[] = ['left_arm_reach', 'right_arm_reach', 'bimanual_gaze'];
  const perGroup: S1GroupSummary[] = groupIds.map((groupId) => {
    const sub = episodes.filter((e) => e.groupId === groupId);
    const succCnt = sub.filter((e) => e.success).length;
    const settledCnt = sub.filter((e) => e.settled).length;
    const n = Math.max(1, sub.length);
    return {
      groupId,
      episodes: sub.length,
      successRate: succCnt / n,
      settledRate: settledCnt / n,
      meanActiveErrorNorm: sub.reduce((a, e) => a + e.meanActiveErrorNorm, 0) / n,
      meanMaxActiveErrorNorm: sub.reduce((a, e) => a + e.maxActiveErrorNorm, 0) / n,
      meanSettlingSteps: sub.reduce((a, e) => a + e.settlingSteps, 0) / n,
      meanEffortNorm: sub.reduce((a, e) => a + e.meanEffortNorm, 0) / n,
      meanStabilityScore: sub.reduce((a, e) => a + e.stabilityScore, 0) / n,
    };
  });

  const nAll = Math.max(1, episodes.length);
  return {
    policyName,
    settlingCriteria,
    totalEpisodes: episodes.length,
    aggregateSuccessRate: episodes.filter((e) => e.success).length / nAll,
    aggregateSettledRate: episodes.filter((e) => e.settled).length / nAll,
    meanActiveErrorNorm: episodes.reduce((a, e) => a + e.meanActiveErrorNorm, 0) / nAll,
    meanMaxActiveErrorNorm: episodes.reduce((a, e) => a + e.maxActiveErrorNorm, 0) / nAll,
    meanSettlingSteps: episodes.reduce((a, e) => a + e.settlingSteps, 0) / nAll,
    meanEffortNorm: episodes.reduce((a, e) => a + e.meanEffortNorm, 0) / nAll,
    meanStabilityScore: episodes.reduce((a, e) => a + e.stabilityScore, 0) / nAll,
    minGroupSuccessRate: Math.min(...perGroup.map((g) => g.successRate)),
    perGroup,
    episodes,
  };
}

export function evaluateS1CurriculumGate(
  trained: S1EvaluationReport,
  baselines: readonly S1EvaluationReport[],
): S1CurriculumGateStatus {
  const bestBaselineSuccess = Math.max(...baselines.map((b) => b.aggregateSuccessRate));
  const bestBaselineMae = Math.min(...baselines.map((b) => b.meanActiveErrorNorm));

  const gainPp = (trained.aggregateSuccessRate - bestBaselineSuccess) * 100;
  const maeRedPct =
    bestBaselineMae > 1e-6
      ? ((bestBaselineMae - trained.meanActiveErrorNorm) / bestBaselineMae) * 100
      : 0;

  const failures: string[] = [];
  if (trained.aggregateSuccessRate < 0.7) {
    failures.push(
      `Aggregate S1 success ${(trained.aggregateSuccessRate * 100).toFixed(1)}% < 70.0%`,
    );
  }
  if (trained.minGroupSuccessRate < 0.5) {
    failures.push(
      `Min group S1 success ${(trained.minGroupSuccessRate * 100).toFixed(1)}% < 50.0%`,
    );
  }
  if (gainPp < 15) {
    failures.push(`Gain over best S1 baseline ${gainPp.toFixed(1)} pp < 15.0 pp`);
  }
  if (maeRedPct < 25) {
    failures.push(`Relative S1 MAE reduction ${maeRedPct.toFixed(1)}% < 25.0%`);
  }

  const s1Passed = failures.length === 0;
  return {
    s1Passed,
    aggregateSuccessRate: trained.aggregateSuccessRate,
    minGroupSuccessRate: trained.minGroupSuccessRate,
    gainOverBestBaselinePp: gainPp,
    relativeMaeReductionPct: maeRedPct,
    criteria: {
      minAggregateSuccessRate: 0.7,
      minGroupSuccessRate: 0.5,
      minGainOverBestBaselinePp: 15,
      minRelativeMaeReductionPct: 25,
    },
    failures,
    status: s1Passed ? 'PASS' : 'FAIL',
  };
}
