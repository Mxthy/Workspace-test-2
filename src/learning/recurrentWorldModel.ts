import {
  SeededRng,
  WORLD_MODEL_SENSOR_DIM,
  packSensorPacket39D,
  type PolicySensorPacket,
} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';

export const WM_ACTION_DIM = DOF_COUNT; // 12
export const WM_INPUT_DIM = WORLD_MODEL_SENSOR_DIM + WM_ACTION_DIM; // 51
export const WM_PRED_DIM = 36; // proprio (24) + vestibular (6) + touch (6)
export const WM_HIDDEN_DIM = 40;

export interface WorldModelTransition {
  sensor39: Float32Array;
  appliedAction12: Float32Array;
  nextSensor39: Float32Array;
}

export interface RecurrentWorldModelWeights {
  version: 'vivi_rwm_gru_v1';
  inputDim: number;
  hiddenDim: number;
  predDim: number;
  wz: number[];
  bz: number[];
  wc: number[];
  bc: number[];
  wOut: number[]; // predDim * hiddenDim
  wSkip?: number[]; // predDim * inputDim
  bOut: number[];
  wUnc: number[]; // hiddenDim
  bUnc: number;
}

export interface WorldModelEvaluationMetrics {
  episodes: number;
  steps: number;
  modelMse: number;
  proprioMse: number;
  vestibularMse: number;
  touchMse: number;
  persistenceMse: number;
  constantVelocityMse: number;
  actionAblatedMse: number;
  gainVsPersistencePct: number;
  gainVsConstVelPct: number;
  actionAblationDegradationPct: number;
  meanPredictedUncertainty: number;
  uncertaintyErrorRatio: number;
  uncertaintyCorrelation: number;
}

export interface DomainSuitabilityAssessment {
  domainLabel: string;
  validated: boolean;
  status: 'validated_id' | 'failed_ood' | 'unvalidated';
  reason: string;
}

export function assessWorldModelDomainSuitability(
  domainLabel: string,
  metrics: Pick<
    WorldModelEvaluationMetrics,
    | 'gainVsPersistencePct'
    | 'gainVsConstVelPct'
    | 'actionAblationDegradationPct'
    | 'uncertaintyErrorRatio'
  >,
): DomainSuitabilityAssessment {
  const beatsBaselines =
    metrics.gainVsPersistencePct > 5 && metrics.gainVsConstVelPct > 5;
  const actionSensitive = metrics.actionAblationDegradationPct > 5;
  const uncCalibrated =
    metrics.uncertaintyErrorRatio >= 0.05 && metrics.uncertaintyErrorRatio <= 25;
  const validated = beatsBaselines && actionSensitive && uncCalibrated;
  const isOod = domainLabel.toLowerCase().includes('ood');
  return {
    domainLabel,
    validated,
    status: validated ? 'validated_id' : isOod ? 'failed_ood' : 'unvalidated',
    reason: validated
      ? `Validated (+${metrics.gainVsPersistencePct.toFixed(1)}% vs Persistence, action-ablation +${metrics.actionAblationDegradationPct.toFixed(1)}%, uncRatio=${metrics.uncertaintyErrorRatio.toFixed(2)})`
      : `Failed validation: gainVsPersist=${metrics.gainVsPersistencePct.toFixed(1)}%, gainVsConstVel=${metrics.gainVsConstVelPct.toFixed(1)}%, actionAbl=${metrics.actionAblationDegradationPct.toFixed(1)}%, uncRatio=${metrics.uncertaintyErrorRatio.toFixed(2)}`,
  };
}

function sigmoid(x: number): number {
  if (x > 20) return 1;
  if (x < -20) return 0;
  return 1 / (1 + Math.exp(-x));
}

/**
 * Recurrent Predictive World Model (VPIL / MNC-1 direction):
 * - GRU latent memory h_t (24D) conditioned on delayed/noisy sensor39 + appliedActionNorm12
 * - Separate prediction heads inside wOut: proprio (0..23), vestibular (24..29), touch (30..35)
 * - Dedicated learned uncertainty head (log-variance)
 * - Full JSON export/import with bit-exact equality & closed-loop MPC action selection.
 */
export class RecurrentWorldModel {
  readonly inputDim = WM_INPUT_DIM;
  readonly hiddenDim = WM_HIDDEN_DIM;
  readonly predDim = WM_PRED_DIM;
  readonly concatDim = WM_INPUT_DIM + WM_HIDDEN_DIM;

  readonly wz: Float64Array;
  readonly bz: Float64Array;
  readonly wc: Float64Array;
  readonly bc: Float64Array;
  readonly wOut: Float64Array;
  readonly wSkip: Float64Array;
  readonly bOut: Float64Array;
  readonly wUnc: Float64Array;
  bUnc = -6.0;

  private readonly m: Float64Array[];
  private readonly v: Float64Array[];
  private mBUnc = 0;
  private vBUnc = 0;
  private adamStep = 0;

  constructor(seed = 2026, weights?: RecurrentWorldModelWeights) {
    const H = this.hiddenDim;
    const C = this.concatDim;
    const P = this.predDim;

    this.wz = new Float64Array(H * C);
    this.bz = new Float64Array(H);
    this.wc = new Float64Array(H * C);
    this.bc = new Float64Array(H);
    this.wOut = new Float64Array(P * H);
    this.wSkip = new Float64Array(P * this.inputDim);
    this.bOut = new Float64Array(P);
    this.wUnc = new Float64Array(H);

    if (weights) {
      this.wz.set(weights.wz);
      this.bz.set(weights.bz);
      this.wc.set(weights.wc);
      this.bc.set(weights.bc);
      this.wOut.set(weights.wOut);
      if (weights.wSkip) this.wSkip.set(weights.wSkip);
      this.bOut.set(weights.bOut);
      this.wUnc.set(weights.wUnc);
      this.bUnc = weights.bUnc;
    } else {
      const rng = new SeededRng(seed);
      const sIn = Math.sqrt(1.5 / C);
      const sOut = Math.sqrt(1.0 / H);
      for (let i = 0; i < this.wz.length; i++) this.wz[i] = rng.gaussian(sIn * 0.35);
      for (let i = 0; i < this.wc.length; i++) this.wc[i] = rng.gaussian(sIn * 0.35);
      for (let i = 0; i < this.bz.length; i++) this.bz[i] = -0.25;
      for (let i = 0; i < this.wOut.length; i++) this.wOut[i] = rng.gaussian(sOut * 0.15);
      for (let i = 0; i < this.wUnc.length; i++) this.wUnc[i] = rng.gaussian(sOut * 0.1);
    }

    const arrays = [this.wz, this.bz, this.wc, this.bc, this.wOut, this.wSkip, this.bOut, this.wUnc];
    this.m = arrays.map((a) => new Float64Array(a.length));
    this.v = arrays.map((a) => new Float64Array(a.length));
  }

  forwardStep(
    sensor39: Float32Array,
    appliedAction12: Float32Array | readonly number[],
    hPrev: Float64Array,
  ): {
    hNext: Float64Array<ArrayBuffer>;
    z: Float64Array<ArrayBuffer>;
    c: Float64Array<ArrayBuffer>;
    predDelta36: Float64Array<ArrayBuffer>;
    predNext36: Float64Array<ArrayBuffer>;
    logUncertainty: number;
  } {
    const H = this.hiddenDim;
    const C = this.concatDim;
    const z = new Float64Array(H);
    const c = new Float64Array(H);
    const hNext = new Float64Array(H);

    for (let i = 0; i < H; i++) {
      let sz = this.bz[i];
      let sc = this.bc[i];
      const row = i * C;
      for (let k = 0; k < WORLD_MODEL_SENSOR_DIM; k++) {
        const x = sensor39[k];
        sz += this.wz[row + k] * x;
        sc += this.wc[row + k] * x;
      }
      for (let k = 0; k < WM_ACTION_DIM; k++) {
        const a = appliedAction12[k] ?? 0;
        sz += this.wz[row + WORLD_MODEL_SENSOR_DIM + k] * a;
        sc += this.wc[row + WORLD_MODEL_SENSOR_DIM + k] * a;
      }
      for (let k = 0; k < H; k++) {
        const hk = hPrev[k];
        sz += this.wz[row + WM_INPUT_DIM + k] * hk;
        sc += this.wc[row + WM_INPUT_DIM + k] * hk;
      }
      const zi = sigmoid(sz);
      const ci = Math.tanh(sc);
      z[i] = zi;
      c[i] = ci;
      hNext[i] = (1 - zi) * hPrev[i] + zi * ci;
    }

    const predDelta36 = new Float64Array(this.predDim);
    const predNext36 = new Float64Array(this.predDim);
    for (let r = 0; r < this.predDim; r++) {
      let sum = this.bOut[r];
      const row = r * H;
      for (let i = 0; i < H; i++) {
        sum += this.wOut[row + i] * hNext[i];
      }
      const sRow = r * this.inputDim;
      for (let k = 0; k < WORLD_MODEL_SENSOR_DIM; k++) {
        sum += this.wSkip[sRow + k] * sensor39[k];
      }
      for (let k = 0; k < WM_ACTION_DIM; k++) {
        sum += this.wSkip[sRow + WORLD_MODEL_SENSOR_DIM + k] * (appliedAction12[k] ?? 0);
      }
      predDelta36[r] = sum;
      predNext36[r] = sensor39[r] + sum;
    }

    let logUnc = this.bUnc;
    for (let i = 0; i < H; i++) logUnc += this.wUnc[i] * hNext[i];

    return {
      hNext,
      z,
      c,
      predDelta36,
      predNext36,
      logUncertainty: clamp(logUnc, -12, 2),
    };
  }

  trainOnEpisodes(
    trainEpisodes: readonly (readonly WorldModelTransition[])[],
    valEpisodes: readonly (readonly WorldModelTransition[])[],
    options?: {epochs?: number; learningRate?: number},
  ): {
    epochs: number;
    trainLossHistory: number[];
    valMetrics: WorldModelEvaluationMetrics;
  } {
    const epochs = options?.epochs ?? 42;
    const baseLr = options?.learningRate ?? 0.016;
    const trainLossHistory: number[] = [];
    const H = this.hiddenDim;
    const C = this.concatDim;
    const P = this.predDim;
    const batchSize = 12;
    const chunkLen = 6;

    const indices = Array.from({length: trainEpisodes.length}, (_, i) => i);
    const shuffleRng = new SeededRng(4242);

    for (let ep = 0; ep < epochs; ep++) {
      const lr = baseLr * (1 - 0.65 * (ep / epochs));
      const closedLoop = false;
      const noiseStd = ep >= 6 ? 0.015 : 0;
      const noiseRng = new SeededRng(9001 + ep * 37);
      let epSqErr = 0;
      let epSteps = 0;

      // Deterministic Fisher-Yates shuffle each epoch
      for (let i = indices.length - 1; i > 0; i--) {
        const j = Math.floor(shuffleRng.next() * (i + 1));
        const tmp = indices[i];
        indices[i] = indices[j];
        indices[j] = tmp;
      }

      for (let bStart = 0; bStart < indices.length; bStart += batchSize) {
        const bEnd = Math.min(indices.length, bStart + batchSize);
        const bCount = bEnd - bStart;

        const gWz = new Float64Array(this.wz.length);
        const gBz = new Float64Array(this.bz.length);
        const gWc = new Float64Array(this.wc.length);
        const gBc = new Float64Array(this.bc.length);
        const gWOut = new Float64Array(this.wOut.length);
        const gWSkip = new Float64Array(this.wSkip.length);
        const gBOut = new Float64Array(this.bOut.length);
        const gWUnc = new Float64Array(this.wUnc.length);
        let gBUnc = 0;

        for (let bi = bStart; bi < bEnd; bi++) {
          const episode = trainEpisodes[indices[bi]];
          let hCarry = new Float64Array(H);

          for (let start = 0; start < episode.length; start += chunkLen) {
            const end = Math.min(episode.length, start + chunkLen);
            const T = end - start;
            if (T <= 0) continue;

            const hList: Float64Array<ArrayBuffer>[] = [hCarry];
            const zList: Float64Array[] = [];
            const cList: Float64Array[] = [];
            const pNextList: Float64Array[] = [];
            const uncList = new Float64Array(T);
            const usedInputs: Float32Array[] = [];

            for (let t = 0; t < T; t++) {
              const tr = episode[start + t];
              let sIn = tr.sensor39;
              if (noiseStd > 0) {
                const noisy = new Float32Array(tr.sensor39);
                for (let r = 0; r < 24; r++) noisy[r] += noiseRng.gaussian(noiseStd);
                sIn = noisy;
              }
              usedInputs.push(sIn);
              const fwd = this.forwardStep(sIn, tr.appliedAction12, hList[t]);
              hList.push(fwd.hNext);
              zList.push(fwd.z);
              cList.push(fwd.c);
              pNextList.push(fwd.predNext36);
              uncList[t] = fwd.logUncertainty;
            }
            hCarry = hList[T];

            let dhNext = new Float64Array(H);
            let dSNext = new Float64Array(P);
            const scale = 1.0 / (bCount * episode.length * P);

            for (let t = T - 1; t >= 0; t--) {
              const tr = episode[start + t];
              const hNext = hList[t + 1];
              const hPrev = hList[t];
              const z = zList[t];
              const c = cList[t];
              const predNext = pNextList[t];
              const sIn = usedInputs[t];

              let stepSqErr = 0;
              const dPredNext = new Float64Array(P);
              const dh = new Float64Array(H);
              const stepWeight = closedLoop ? 0.65 + 0.7 * (t / Math.max(1, T - 1)) : 1.0;

              for (let r = 0; r < P; r++) {
                const err = predNext[r] - tr.nextSensor39[r];
                stepSqErr += err * err;
                const headWeight = r >= 30 ? 1.8 : r >= 12 ? 1.35 : 1.15;
                const lossGrad = 2 * clamp(err, -1.5, 1.5) * headWeight * stepWeight * scale;
                const unclipped = closedLoop && t < T - 1 && Math.abs(predNext[r]) < 6;
                const dpn = lossGrad + (unclipped ? clamp(dSNext[r], -0.25, 0.25) : 0);
                dPredNext[r] = dpn;

                gBOut[r] += dpn;
                const row = r * H;
                for (let i = 0; i < H; i++) {
                  gWOut[row + i] += dpn * hNext[i];
                  dh[i] += dpn * this.wOut[row + i];
                }
                const sRow = r * this.inputDim;
                for (let k = 0; k < WORLD_MODEL_SENSOR_DIM; k++) {
                  gWSkip[sRow + k] += dpn * sIn[k];
                }
                for (let k = 0; k < WM_ACTION_DIM; k++) {
                  gWSkip[sRow + WORLD_MODEL_SENSOR_DIM + k] += dpn * tr.appliedAction12[k];
                }
              }
              epSqErr += stepSqErr / P;
              epSteps++;

              const targetLogVar = clamp(Math.log(stepSqErr / P + 1e-6), -12, 2);
              const dUnc = (0.08 * (uncList[t] - targetLogVar)) / (bCount * episode.length);
              gBUnc += dUnc;
              for (let i = 0; i < H; i++) {
                gWUnc[i] += dUnc * hNext[i];
                dh[i] += dUnc * this.wUnc[i] + dhNext[i];
              }

              const dhPrev = new Float64Array(H);
              const dSCurr = new Float64Array(P);
              for (let r = 0; r < P; r++) {
                // Identity residual predNext[r] = sIn[r] + predDelta[r]
                dSCurr[r] = dPredNext[r];
              }
              for (let r = 0; r < P; r++) {
                const dpn = dPredNext[r];
                const sRow = r * this.inputDim;
                for (let k = 0; k < P; k++) {
                  dSCurr[k] += dpn * this.wSkip[sRow + k];
                }
              }

              for (let i = 0; i < H; i++) {
                const dhi = dh[i];
                const zi = z[i];
                const ci = c[i];
                dhPrev[i] = dhi * (1 - zi);
                const dZi = dhi * (ci - hPrev[i]) * zi * (1 - zi);
                const dCi = dhi * zi * (1 - ci * ci);
                gBz[i] += dZi;
                gBc[i] += dCi;

                const row = i * C;
                for (let k = 0; k < WORLD_MODEL_SENSOR_DIM; k++) {
                  const x = sIn[k];
                  gWz[row + k] += dZi * x;
                  gWc[row + k] += dCi * x;
                  if (k < P) {
                    dSCurr[k] += dZi * this.wz[row + k] + dCi * this.wc[row + k];
                  }
                }
                for (let k = 0; k < WM_ACTION_DIM; k++) {
                  const a = tr.appliedAction12[k];
                  gWz[row + WORLD_MODEL_SENSOR_DIM + k] += dZi * a;
                  gWc[row + WORLD_MODEL_SENSOR_DIM + k] += dCi * a;
                }
                for (let k = 0; k < H; k++) {
                  const hk = hPrev[k];
                  gWz[row + WM_INPUT_DIM + k] += dZi * hk;
                  gWc[row + WM_INPUT_DIM + k] += dCi * hk;
                  dhPrev[k] +=
                    dZi * this.wz[row + WM_INPUT_DIM + k] + dCi * this.wc[row + WM_INPUT_DIM + k];
                }
              }
              dhNext = dhPrev;
              dSNext = dSCurr;
            }
          }
        }

        // Clip + AdamW step per mini-batch
        const grads = [gWz, gBz, gWc, gBc, gWOut, gWSkip, gBOut, gWUnc];
        const params = [
          this.wz,
          this.bz,
          this.wc,
          this.bc,
          this.wOut,
          this.wSkip,
          this.bOut,
          this.wUnc,
        ];
        let sqNorm = gBUnc * gBUnc;
        for (const g of grads) {
          for (let i = 0; i < g.length; i++) sqNorm += g[i] * g[i];
        }
        const gScale = sqNorm > 1.0 ? 1.0 / Math.sqrt(sqNorm) : 1.0;

        this.adamStep++;
        const b1 = 0.9;
        const b2 = 0.999;
        const bc1 = 1 - Math.pow(b1, this.adamStep);
        const bc2 = 1 - Math.pow(b2, this.adamStep);
        for (let p = 0; p < params.length; p++) {
          const arr = params[p];
          const gr = grads[p];
          const m = this.m[p];
          const v = this.v[p];
          for (let i = 0; i < arr.length; i++) {
            const gi = gr[i] * gScale;
            m[i] = b1 * m[i] + (1 - b1) * gi;
            v[i] = b2 * v[i] + (1 - b2) * gi * gi;
            arr[i] =
              arr[i] * (1 - lr * 1e-4) -
              (lr * (m[i] / bc1)) / (Math.sqrt(v[i] / bc2) + 1e-8);
          }
        }
        const gu = gBUnc * gScale;
        this.mBUnc = b1 * this.mBUnc + (1 - b1) * gu;
        this.vBUnc = b2 * this.vBUnc + (1 - b2) * gu * gu;
        this.bUnc -= (lr * (this.mBUnc / bc1)) / (Math.sqrt(this.vBUnc / bc2) + 1e-8);
      }

      trainLossHistory.push(epSqErr / Math.max(1, epSteps));
    }

    const valMetrics = this.evaluate(valEpisodes);
    return {epochs, trainLossHistory, valMetrics};
  }

  evaluate(episodes: readonly (readonly WorldModelTransition[])[]): WorldModelEvaluationMetrics {
    let totalSteps = 0;
    let modelSq = 0;
    let proprioSq = 0;
    let vestSq = 0;
    let touchSq = 0;
    let persistSq = 0;
    let constVelSq = 0;
    let ablatedSq = 0;
    let uncSum = 0;
    const stepMses: number[] = [];
    const stepUncs: number[] = [];

    const zeroAction = new Float32Array(WM_ACTION_DIM);

    for (const ep of episodes) {
      let h = new Float64Array(this.hiddenDim);
      let hAbl = new Float64Array(this.hiddenDim);

      for (const tr of ep) {
        const fwd = this.forwardStep(tr.sensor39, tr.appliedAction12, h);
        const ablated = this.forwardStep(tr.sensor39, zeroAction, hAbl);
        h = fwd.hNext;
        hAbl = ablated.hNext;
        const stepUnc = Math.exp(fwd.logUncertainty);
        uncSum += stepUnc;

        let stepModelSq = 0;
        for (let r = 0; r < this.predDim; r++) {
          const target = tr.nextSensor39[r];
          const err = fwd.predNext36[r] - target;
          const pErr = tr.sensor39[r] - target;
          const aErr = ablated.predNext36[r] - target;

          stepModelSq += err * err;
          modelSq += err * err;
          persistSq += pErr * pErr;
          ablatedSq += aErr * aErr;

          if (r < 24) proprioSq += err * err;
          else if (r < 30) vestSq += err * err;
          else touchSq += err * err;

          // Constant-velocity baseline: q_{t+1} = q_t + qvel_t * 0.02, others persist
          let cvPred = tr.sensor39[r];
          if (r < DOF_COUNT) {
            const qvelTrueScale = tr.sensor39[DOF_COUNT + r] / 0.2;
            cvPred = tr.sensor39[r] + qvelTrueScale * 0.02;
          }
          const cvErr = cvPred - target;
          constVelSq += cvErr * cvErr;
        }
        stepMses.push(stepModelSq / this.predDim);
        stepUncs.push(stepUnc);
        totalSteps++;
      }
    }

    const denom = Math.max(1, totalSteps * this.predDim);
    const modelMse = modelSq / denom;
    const persistMse = persistSq / denom;
    const constVelMse = constVelSq / denom;
    const ablatedMse = ablatedSq / denom;
    const meanPredictedUncertainty = uncSum / Math.max(1, totalSteps);
    const uncertaintyErrorRatio = meanPredictedUncertainty / Math.max(1e-9, modelMse);

    // Pearson correlation between step predicted uncertainty and realized step MSE
    let uncertaintyCorrelation = 0;
    if (stepMses.length > 2) {
      const meanMse = stepMses.reduce((a, b) => a + b, 0) / stepMses.length;
      const meanUnc = meanPredictedUncertainty;
      let cov = 0;
      let varMse = 0;
      let varUnc = 0;
      for (let i = 0; i < stepMses.length; i++) {
        const dm = stepMses[i] - meanMse;
        const du = stepUncs[i] - meanUnc;
        cov += dm * du;
        varMse += dm * dm;
        varUnc += du * du;
      }
      const corrDenom = Math.sqrt(varMse * varUnc);
      uncertaintyCorrelation = corrDenom > 1e-12 ? cov / corrDenom : 0;
    }

    return {
      episodes: episodes.length,
      steps: totalSteps,
      modelMse,
      proprioMse: proprioSq / Math.max(1, totalSteps * 24),
      vestibularMse: vestSq / Math.max(1, totalSteps * 6),
      touchMse: touchSq / Math.max(1, totalSteps * 6),
      persistenceMse: persistMse,
      constantVelocityMse: constVelMse,
      actionAblatedMse: ablatedMse,
      gainVsPersistencePct:
        persistMse > 1e-9 ? ((persistMse - modelMse) / persistMse) * 100 : 0,
      gainVsConstVelPct:
        constVelMse > 1e-9 ? ((constVelMse - modelMse) / constVelMse) * 100 : 0,
      actionAblationDegradationPct:
        modelMse > 1e-9 ? ((ablatedMse - modelMse) / modelMse) * 100 : 0,
      meanPredictedUncertainty,
      uncertaintyErrorRatio,
      uncertaintyCorrelation,
    };
  }

  toJSON(): RecurrentWorldModelWeights {
    return {
      version: 'vivi_rwm_gru_v1',
      inputDim: this.inputDim,
      hiddenDim: this.hiddenDim,
      predDim: this.predDim,
      wz: Array.from(this.wz),
      bz: Array.from(this.bz),
      wc: Array.from(this.wc),
      bc: Array.from(this.bc),
      wOut: Array.from(this.wOut),
      wSkip: Array.from(this.wSkip),
      bOut: Array.from(this.bOut),
      wUnc: Array.from(this.wUnc),
      bUnc: this.bUnc,
    };
  }

  static fromJSON(weights: RecurrentWorldModelWeights): RecurrentWorldModel {
    return new RecurrentWorldModel(1, weights);
  }
}

/**
 * Closed-loop World-Model MPC Action Selector:
 * Evaluates candidate action vectors using RecurrentWorldModel one-step / short rollouts
 * and selects the torque minimizing goal error + predicted uncertainty + effort.
 * This proves the World Model actively steers motor selection rather than sitting passive.
 */
export class WorldModelActionSelector {
  private readonly sensorBuf = new Float32Array(WORLD_MODEL_SENSOR_DIM);

  selectAction(
    model: RecurrentWorldModel,
    hState: Float64Array,
    sensor: PolicySensorPacket,
    targetQpos: readonly number[],
    activeMask?: readonly boolean[],
  ): {
    selectedTorqueNorm: number[];
    predictedBestCost: number;
    predictedZeroActionCost: number;
    predictedUncertainty: number;
  } {
    packSensorPacket39D(sensor, this.sensorBuf);
    const activeJoints: number[] = [];
    for (let j = 0; j < DOF_COUNT; j++) {
      if (!activeMask || activeMask[j]) activeJoints.push(j);
    }

    const chosenTorque = new Array<number>(DOF_COUNT).fill(0);
    const candidates = [-1.0, -0.65, -0.35, -0.15, 0, 0.15, 0.35, 0.65, 1.0];

    const rolloutScore = (action: readonly number[]): {cost: number; unc: number} => {
      let h = hState;
      let s = new Float32Array(this.sensorBuf);
      let totalCost = 0;
      let lastUnc = 0;
      const horizon = 3;
      for (let step = 0; step < horizon; step++) {
        const fwd = model.forwardStep(s, action, h);
        h = fwd.hNext;
        lastUnc = Math.exp(fwd.logUncertainty);
        const weight = (step + 1) / horizon;
        totalCost +=
          weight * this.scorePrediction(fwd.predNext36, fwd.logUncertainty, action, targetQpos);
        // Feed predicted proprio + vest + touch forward into imagined sensor vector
        const nextS = new Float32Array(s);
        for (let i = 0; i < 36; i++) nextS[i] = fwd.predNext36[i];
        s = nextS;
      }
      return {cost: totalCost, unc: lastUnc};
    };

    const zeroEval = rolloutScore(new Array<number>(DOF_COUNT).fill(0));
    let bestCost = zeroEval.cost;
    let bestUnc = zeroEval.unc;

    // Coordinate shooting over active joints using exact multi-step imagined rollout cost
    const trialAction = new Array<number>(DOF_COUNT).fill(0);
    for (const j of activeJoints) {
      let jointBestVal = trialAction[j];
      let jointBestScore = bestCost;

      for (const c of candidates) {
        trialAction[j] = c;
        const evalRes = rolloutScore(trialAction);
        if (evalRes.cost < jointBestScore) {
          jointBestScore = evalRes.cost;
          jointBestVal = c;
          bestUnc = evalRes.unc;
        }
      }
      trialAction[j] = jointBestVal;
      chosenTorque[j] = jointBestVal;
      bestCost = jointBestScore;
    }

    return {
      selectedTorqueNorm: chosenTorque,
      predictedBestCost: bestCost,
      predictedZeroActionCost: zeroEval.cost,
      predictedUncertainty: bestUnc,
    };
  }

  private scorePrediction(
    predNext36: Float64Array,
    logUnc: number,
    action: readonly number[],
    targetQpos: readonly number[],
  ): number {
    let cost = 0;
    for (let j = 0; j < DOF_COUNT; j++) {
      const span = Math.max(0.1, VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad);
      const err = (predNext36[j] - targetQpos[j]) / span;
      const vPred = predNext36[DOF_COUNT + j] / 0.2;
      cost += err * err * 24.0 + 0.015 * vPred * vPred + 0.008 * action[j] * action[j];
    }
    cost += 0.35 * Math.exp(logUnc);
    return cost;
  }
}
