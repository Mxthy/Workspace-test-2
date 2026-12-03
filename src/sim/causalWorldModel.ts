import {
  DOF_COUNT,
  TOUCH_DIM,
  clamp,
  type EgoStateSnapshot,
  type PolicyMode,
} from './viviContract.ts';

/**
 * Compact state subset predicted by the online Action-Conditioned ESM:
 *  - next qpos (12)
 *  - next qvel normalized (12)
 *  - next gravityEgo (3)
 *  - next touch (6)
 * Total target dim = 33.
 */
export const ESM_STATE_DIM = 33;
/**
 * Input feature vector to the ESM residual predictor:
 *  - current state subset (33)
 *  - last_applied_action (12)
 *  - bias (1)
 * Total input dim = 46.
 */
export const ESM_INPUT_DIM = ESM_STATE_DIM + DOF_COUNT + 1;

export type WorkspaceBroadcast =
  | 'Idle-Prediction'
  | 'Motor-Babbling'
  | 'Tactile-Reflex'
  | 'Orient-Audio'
  | 'Rest-Recovery';

export interface CausalDiagnostics {
  stepCount: number;
  esmMse: number;
  persistenceMse: number;
  esmGainPct: number;
  causalActionSensitivity: number;
  causalRatioPct: number;
  surprise: number;
  needs: [number, number, number]; // [orient, rest, approach]
  homeostasis: [number, number, number]; // [effortLoad, thermalLoad, stability]
  workspace: WorkspaceBroadcast;
  maxTouch: number;
}

/**
 * Online Action-Conditioned Embodied Simulation Model (ESM) +
 * Interoceptive Homeostasis + Capacity-Limited Global Workspace.
 *
 * Predicts next-step delta Δs = W * [s_t, a_applied_t, 1] and updates weights
 * online with clipped SGD + weight decay. Exposes a live counterfactual
 * causal action sensitivity check ||f(s, a) - f(s, 0)|| to guard against
 * ESM-0's weak action-conditioning failure.
 */
export class CausalWorldModel {
  private readonly weights = new Float32Array(ESM_STATE_DIM * ESM_INPUT_DIM);
  private prevState: Float32Array | null = null;
  private prevInput: Float32Array | null = null;
  private prevActionNormSq = 0;

  private stepCount = 0;
  private emaEsmMse = 0.05;
  private emaPersistenceMse = 0.05;
  private emaCausalDelta = 0;
  private emaPredNorm = 0.01;
  private emaSurprise = 0;

  private learningRate = 0.08;
  private effortLoad = 0.05;
  private thermalLoad = 0.05;
  private stability = 0.98;
  private needs: [number, number, number] = [0.25, 0.1, 0.35];
  private workspace: WorkspaceBroadcast = 'Idle-Prediction';

  // Reusable scratch buffers to keep hot loop allocation-free
  private readonly currState = new Float32Array(ESM_STATE_DIM);
  private readonly currInput = new Float32Array(ESM_INPUT_DIM);
  private readonly predState = new Float32Array(ESM_STATE_DIM);
  private readonly zeroActionPred = new Float32Array(ESM_STATE_DIM);

  constructor() {
    this.reset();
  }

  setLearningRate(rate: number): void {
    this.learningRate = clamp(rate, 0.005, 0.25);
  }

  getLearningRate(): number {
    return this.learningRate;
  }

  reset(): void {
    this.weights.fill(0);
    // Light kinematic prior: Δqpos ≈ 0.02 * qvel (one 50 Hz step) so initial model is stable
    for (let j = 0; j < DOF_COUNT; j++) {
      this.weights[j * ESM_INPUT_DIM + (DOF_COUNT + j)] = 0.02;
    }
    this.prevState = null;
    this.prevInput = null;
    this.prevActionNormSq = 0;
    this.stepCount = 0;
    this.emaEsmMse = 0.04;
    this.emaPersistenceMse = 0.04;
    this.emaCausalDelta = 0;
    this.emaPredNorm = 0.01;
    this.emaSurprise = 0;
    this.effortLoad = 0.05;
    this.thermalLoad = 0.05;
    this.stability = 0.98;
    this.needs = [0.25, 0.1, 0.35];
    this.workspace = 'Idle-Prediction';
  }

  private packState(snapshot: EgoStateSnapshot, out: Float32Array): void {
    let idx = 0;
    for (let i = 0; i < DOF_COUNT; i++) out[idx++] = snapshot.qpos[i] ?? 0;
    for (let i = 0; i < DOF_COUNT; i++) out[idx++] = clamp((snapshot.qvel[i] ?? 0) * 0.2, -2, 2);
    out[idx++] = snapshot.gravityEgo[0];
    out[idx++] = snapshot.gravityEgo[1];
    out[idx++] = snapshot.gravityEgo[2];
    for (let i = 0; i < TOUCH_DIM; i++) out[idx++] = snapshot.touch[i] ?? 0;
  }

  private packInput(
    state: Float32Array,
    action: readonly number[],
    out: Float32Array,
  ): void {
    out.set(state, 0);
    for (let i = 0; i < DOF_COUNT; i++) {
      out[ESM_STATE_DIM + i] = clamp(action[i] ?? 0, -1, 1);
    }
    out[ESM_INPUT_DIM - 1] = 1.0;
  }

  private predictDelta(input: Float32Array, outDelta: Float32Array): void {
    for (let r = 0; r < ESM_STATE_DIM; r++) {
      const rowOffset = r * ESM_INPUT_DIM;
      let sum = 0;
      for (let c = 0; c < ESM_INPUT_DIM; c++) {
        sum += this.weights[rowOffset + c] * input[c];
      }
      outDelta[r] = sum;
    }
  }

  step(snapshot: EgoStateSnapshot, mode: PolicyMode, dtSec = 0.02): CausalDiagnostics {
    this.packState(snapshot, this.currState);

    let maxTouch = 0;
    for (let i = 0; i < TOUCH_DIM; i++) {
      if (snapshot.touch[i] > maxTouch) maxTouch = snapshot.touch[i];
    }

    if (this.prevState !== null && this.prevInput !== null) {
      // 1. Evaluate previous prediction against actual currState
      this.predictDelta(this.prevInput, this.predState);

      let esmSqErr = 0;
      let persistSqErr = 0;
      let predSqNorm = 0;

      // Input squared norm for normalized LMS stability
      let inputNormSq = 1.0;
      for (let c = 0; c < ESM_INPUT_DIM; c++) {
        const v = this.prevInput[c];
        inputNormSq += v * v;
      }
      const stepAlpha = this.learningRate / inputNormSq;

      for (let r = 0; r < ESM_STATE_DIM; r++) {
        const actualDelta = this.currState[r] - this.prevState[r];
        const predDelta = this.predState[r];
        const err = actualDelta - predDelta;

        esmSqErr += err * err;
        persistSqErr += actualDelta * actualDelta;
        predSqNorm += predDelta * predDelta;

        // Online weight update with light L2 decay (slightly higher step on action slice so causal torque->qvel learns fast)
        const rowOffset = r * ESM_INPUT_DIM;
        const clampedErr = clamp(err, -0.5, 0.5);
        for (let c = 0; c < ESM_STATE_DIM; c++) {
          const w = this.weights[rowOffset + c];
          this.weights[rowOffset + c] =
            w * 0.9995 + stepAlpha * clampedErr * this.prevInput[c];
        }
        for (let c = ESM_STATE_DIM; c < ESM_STATE_DIM + DOF_COUNT; c++) {
          const w = this.weights[rowOffset + c];
          this.weights[rowOffset + c] =
            w * 0.9995 + stepAlpha * 3.0 * clampedErr * this.prevInput[c];
        }
        const biasCol = ESM_INPUT_DIM - 1;
        this.weights[rowOffset + biasCol] =
          this.weights[rowOffset + biasCol] * 0.9995 +
          stepAlpha * clampedErr * this.prevInput[biasCol];
      }

      const esmMse = esmSqErr / ESM_STATE_DIM;
      const persistMse = persistSqErr / ESM_STATE_DIM;

      // 2. Counterfactual Causal Action Sensitivity: ||f(s, a_applied) - f(s, 0)||
      let causalDeltaSq = 0;
      if (this.prevActionNormSq > 1e-4) {
        // Temporarily zero out the action slice in prevInput scratch copy via currInput
        for (let i = 0; i < ESM_STATE_DIM; i++) this.currInput[i] = this.prevInput[i];
        for (let i = 0; i < DOF_COUNT; i++) this.currInput[ESM_STATE_DIM + i] = 0;
        this.currInput[ESM_INPUT_DIM - 1] = 1.0;

        this.predictDelta(this.currInput, this.zeroActionPred);
        for (let r = 0; r < ESM_STATE_DIM; r++) {
          const diff = this.predState[r] - this.zeroActionPred[r];
          causalDeltaSq += diff * diff;
        }
      }

      const alpha = this.stepCount < 20 ? 0.25 : 0.06;
      this.emaEsmMse = this.emaEsmMse * (1 - alpha) + esmMse * alpha;
      this.emaPersistenceMse = this.emaPersistenceMse * (1 - alpha) + persistMse * alpha;
      this.emaCausalDelta =
        this.emaCausalDelta * (1 - alpha) + Math.sqrt(causalDeltaSq / ESM_STATE_DIM) * alpha;
      this.emaPredNorm =
        this.emaPredNorm * (1 - alpha) + Math.sqrt(predSqNorm / ESM_STATE_DIM) * alpha;

      const normalizedSurprise = clamp(esmMse / Math.max(1e-4, this.emaEsmMse * 1.6), 0, 2);
      this.emaSurprise = this.emaSurprise * 0.82 + normalizedSurprise * 0.18;
      this.stepCount++;
    } else {
      this.prevState = new Float32Array(ESM_STATE_DIM);
      this.prevInput = new Float32Array(ESM_INPUT_DIM);
    }

    // Store current transition origin for next step
    this.prevState.set(this.currState);
    this.packInput(this.currState, snapshot.lastAppliedAction, this.prevInput);

    let actionSq = 0;
    for (let i = 0; i < DOF_COUNT; i++) {
      const a = snapshot.lastAppliedAction[i] ?? 0;
      actionSq += a * a;
    }
    this.prevActionNormSq = actionSq;

    // 3. Interoceptive Homeostasis & 3D Needs
    const rmsEffort = Math.sqrt(actionSq / DOF_COUNT);
    this.effortLoad = clamp(this.effortLoad * 0.92 + rmsEffort * 0.08, 0, 1);
    const heatGain = rmsEffort * 0.18 * dtSec;
    const heatCool = (mode === 'rest' ? 0.14 : 0.05) * dtSec;
    this.thermalLoad = clamp(this.thermalLoad + heatGain - heatCool, 0, 1);

    let rmsVel = 0;
    for (let i = 0; i < DOF_COUNT; i++) {
      const v = snapshot.qvel[i] ?? 0;
      rmsVel += v * v;
    }
    rmsVel = Math.sqrt(rmsVel / DOF_COUNT);
    this.stability = clamp(
      1.0 - rmsVel * 0.12 - maxTouch * 0.35 - clamp(this.emaSurprise - 0.5, 0, 0.5) * 0.4,
      0,
      1,
    );

    const audioSalience = clamp(snapshot.audio[2] * 0.9 + snapshot.audio[1] * 0.35, 0, 1);
    this.needs[0] = clamp(this.needs[0] * 0.94 + (audioSalience + this.emaSurprise * 0.35) * 0.12, 0.05, 1);
    this.needs[1] = clamp(
      this.needs[1] * 0.96 + (this.thermalLoad * 0.7 + this.effortLoad * 0.4) * 0.08,
      0.02,
      1,
    );
    this.needs[2] = clamp(
      this.needs[2] * 0.95 + (mode === 'reach' ? 0.45 : 0.2) * 0.05 - maxTouch * 0.06,
      0.05,
      1,
    );

    // 4. Capacity-Limited Global Workspace Selection (Winner-Take-All Salience)
    if (maxTouch >= 0.18 || this.emaSurprise > 0.9) {
      this.workspace = 'Tactile-Reflex';
    } else if (audioSalience >= 0.25 || (this.needs[0] > 0.52 && mode === 'reach')) {
      this.workspace = 'Orient-Audio';
    } else if (mode === 'rest' || this.needs[1] > 0.65) {
      this.workspace = 'Rest-Recovery';
    } else if (mode === 'babbling') {
      this.workspace = 'Motor-Babbling';
    } else {
      this.workspace = 'Idle-Prediction';
    }

    const esmGainPct =
      this.emaPersistenceMse > 1e-7
        ? ((this.emaPersistenceMse - this.emaEsmMse) / this.emaPersistenceMse) * 100
        : 0;
    const causalRatioPct =
      this.emaPredNorm > 1e-5
        ? clamp((this.emaCausalDelta / this.emaPredNorm) * 100, 0, 200)
        : 0;

    return {
      stepCount: this.stepCount,
      esmMse: this.emaEsmMse,
      persistenceMse: this.emaPersistenceMse,
      esmGainPct,
      causalActionSensitivity: this.emaCausalDelta,
      causalRatioPct,
      surprise: this.emaSurprise,
      needs: [this.needs[0], this.needs[1], this.needs[2]],
      homeostasis: [this.effortLoad, this.thermalLoad, this.stability],
      workspace: this.workspace,
      maxTouch,
    };
  }
}
