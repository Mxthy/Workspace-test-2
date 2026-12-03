import {SeededRng} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';

export interface JointLearningStat {
  jointIndex: number;
  jointId: string;
  trials: number;
  competenceFastEma: number;
  competenceSlowEma: number;
  learningProgress: number; // max(0, fast - slow)
  modelUncertainty: number;
  meanEffortCost: number;
  priorityScore: number;
}

export type SelectorMode = 'intrinsic' | 'competence_only' | 'uniform';

export interface IntrinsicExperimentChoice {
  jointIndex: number;
  jointId: string;
  goalRad: number;
  reason:
    | 'competence_gap'
    | 'learning_progress'
    | 'uncertainty'
    | 'exploration_floor'
    | 'competence_weighted_only'
    | 'uniform_random';
  priorityScore: number;
  competenceGap: number;
  learningProgress: number;
  normalizedUncertainty: number;
  effortPenalty: number;
}

export interface SelectorAblationResult {
  methodology?: 'synthetic_unit_check_only';
  totalSelections: number;
  intrinsicWeakJointShare: number;
  uniformWeakJointShare: number;
  intrinsicFinalWeakCompetence: number;
  uniformFinalWeakCompetence: number;
  weakJointFocusGainPct: number;
  competenceGainPp: number;
}

/**
 * Intrinsic Goal & Experiment Selector decoupled strictly from motor execution
 * and world-model parameter updates:
 * 1. Maintains per-joint competence, empirical Learning Progress (LP), model uncertainty & effort cost.
 * 2. Selects informative experiments balancing competence deficit (1 - C_j), LP, uncertainty, and effort.
 */
export class IntrinsicGoalSelector {
  private readonly stats: JointLearningStat[];
  private seedingSource: 'default_uniform_prior' | 'calibration_split' = 'default_uniform_prior';

  constructor() {
    this.stats = VIVI_JOINTS.map((j, idx) => ({
      jointIndex: idx,
      jointId: j.id,
      trials: 0,
      competenceFastEma: 0.25,
      competenceSlowEma: 0.25,
      learningProgress: 0.0,
      modelUncertainty: 0.05,
      meanEffortCost: 0.25,
      priorityScore: 1.0,
    }));
  }

  getSeedingSource(): 'default_uniform_prior' | 'calibration_split' {
    return this.seedingSource;
  }

  seedInitialCompetence(
    perJointSuccess: readonly number[],
    perJointUncertainty?: readonly number[],
    source: 'default_uniform_prior' | 'calibration_split' = 'calibration_split',
  ): void {
    this.seedingSource = source;
    for (let j = 0; j < DOF_COUNT; j++) {
      const c = clamp(perJointSuccess[j] ?? 0.25, 0, 1);
      this.stats[j].competenceFastEma = c;
      this.stats[j].competenceSlowEma = c;
      this.stats[j].learningProgress = 0;
      if (perJointUncertainty) {
        this.stats[j].modelUncertainty = Math.max(0, perJointUncertainty[j] ?? 0.05);
      }
      this.recomputeScore(j);
    }
  }

  private recomputeScore(j: number): void {
    const s = this.stats[j];
    const competenceGap = 1.0 - s.competenceFastEma;
    const lp = Math.max(0, s.learningProgress);
    const unc = clamp(s.modelUncertainty * 6.0, 0, 1);
    const effortPenalty = 0.08 * s.meanEffortCost;
    s.priorityScore = Math.max(0.05, 0.55 * competenceGap + 0.35 * lp + 0.25 * unc - effortPenalty);
  }

  selectNextExperiment(
    rng: SeededRng,
    currentQpos: readonly number[],
    mode: SelectorMode = 'intrinsic',
  ): IntrinsicExperimentChoice {
    let selectedJoint = 0;
    let reason: IntrinsicExperimentChoice['reason'] = 'competence_gap';

    if (mode === 'uniform') {
      selectedJoint = Math.floor(rng.next() * DOF_COUNT) % DOF_COUNT;
      reason = 'uniform_random';
    } else if (rng.next() < 0.12) {
      selectedJoint = Math.floor(rng.next() * DOF_COUNT) % DOF_COUNT;
      reason = 'exploration_floor';
    } else if (mode === 'competence_only') {
      const weights = this.stats.map((s) => Math.max(0.05, 1.0 - s.competenceFastEma));
      let totalWeight = 0;
      for (const w of weights) totalWeight += w;
      let pick = rng.uniform(0, totalWeight);
      for (let j = 0; j < DOF_COUNT; j++) {
        pick -= weights[j];
        if (pick <= 0) {
          selectedJoint = j;
          break;
        }
      }
      reason = 'competence_weighted_only';
    } else {
      let totalWeight = 0;
      for (const s of this.stats) totalWeight += s.priorityScore;
      let pick = rng.uniform(0, totalWeight);
      for (let j = 0; j < DOF_COUNT; j++) {
        pick -= this.stats[j].priorityScore;
        if (pick <= 0) {
          selectedJoint = j;
          break;
        }
      }
      const st = this.stats[selectedJoint];
      if (st.learningProgress > 0.06) reason = 'learning_progress';
      else if (st.modelUncertainty > 0.04) reason = 'uncertainty';
      else reason = 'competence_gap';
    }

    const spec = VIVI_JOINTS[selectedJoint];
    const span = spec.maxRad - spec.minRad;
    const curr = clamp(currentQpos[selectedJoint] ?? spec.homeRad, spec.minRad, spec.maxRad);
    const mag = rng.uniform(0.2, 0.4) * span;
    const dir = curr > 0.5 * (spec.minRad + spec.maxRad) ? -1 : 1;
    const goalRad = clamp(
      curr + dir * mag,
      spec.minRad + 0.05 * span,
      spec.maxRad - 0.05 * span,
    );

    const chosenStat = this.stats[selectedJoint];
    return {
      jointIndex: selectedJoint,
      jointId: spec.id,
      goalRad,
      reason,
      priorityScore: chosenStat.priorityScore,
      competenceGap: 1.0 - chosenStat.competenceFastEma,
      learningProgress: chosenStat.learningProgress,
      normalizedUncertainty: clamp(chosenStat.modelUncertainty * 6.0, 0, 1),
      effortPenalty: 0.08 * chosenStat.meanEffortCost,
    };
  }

  observeOutcome(
    jointIndex: number,
    success: boolean,
    modelMse: number,
    effortNorm: number,
  ): void {
    const s = this.stats[jointIndex];
    if (!s) return;
    s.trials += 1;
    const obsComp = success ? 1.0 : 0.0;
    s.competenceFastEma = s.competenceFastEma * 0.78 + obsComp * 0.22;
    s.competenceSlowEma = s.competenceSlowEma * 0.94 + obsComp * 0.06;
    s.learningProgress = Math.max(0, s.competenceFastEma - s.competenceSlowEma);
    s.modelUncertainty = s.modelUncertainty * 0.8 + clamp(modelMse, 0, 1) * 0.2;
    s.meanEffortCost = s.meanEffortCost * 0.85 + clamp(effortNorm, 0, 1) * 0.15;
    this.recomputeScore(jointIndex);
  }

  getStats(): JointLearningStat[] {
    return this.stats.map((s) => ({...s}));
  }
}

/**
 * Controlled Ablation: compares IntrinsicGoalSelector vs UniformRandomSelector
 * on a mixed-difficulty 12-joint skill profile (4 weak high-gap joints + 8 already mastered).
 */
export function evaluateSelectorAblation(seed = 505, totalTrials = 240): SelectorAblationResult {
  const weakJoints = new Set([2, 5, 7, 10]); // Shoulders & elbows start weak (0.20), others strong (0.92)
  const initialComp: number[] = VIVI_JOINTS.map((_, j) => (weakJoints.has(j) ? 0.2 : 0.92));

  const runArm = (intrinsic: boolean) => {
    const rng = new SeededRng(seed);
    const selector = new IntrinsicGoalSelector();
    selector.seedInitialCompetence(initialComp);
    const trueSkill: number[] = [...initialComp];
    const currentQ = VIVI_JOINTS.map((j) => j.homeRad);
    let weakCount = 0;

    for (let t = 0; t < totalTrials; t++) {
      const joint = intrinsic
        ? selector.selectNextExperiment(rng, currentQ).jointIndex
        : Math.floor(rng.next() * DOF_COUNT) % DOF_COUNT;
      if (weakJoints.has(joint)) weakCount++;

      // Practice raises skill on chosen joint toward 0.95 (diminishing returns)
      trueSkill[joint] = clamp(trueSkill[joint] + 0.045 * (0.96 - trueSkill[joint]), 0, 1);
      const success = rng.next() < trueSkill[joint];
      const syntheticMse = (1 - trueSkill[joint]) * 0.04;
      selector.observeOutcome(joint, success, syntheticMse, 0.35);
    }

    let weakCompSum = 0;
    for (const j of weakJoints) weakCompSum += trueSkill[j];
    return {
      weakShare: weakCount / totalTrials,
      weakComp: weakCompSum / weakJoints.size,
    };
  };

  const intr = runArm(true);
  const unif = runArm(false);

  return {
    methodology: 'synthetic_unit_check_only',
    totalSelections: totalTrials,
    intrinsicWeakJointShare: intr.weakShare,
    uniformWeakJointShare: unif.weakShare,
    intrinsicFinalWeakCompetence: intr.weakComp,
    uniformFinalWeakCompetence: unif.weakComp,
    weakJointFocusGainPct:
      ((intr.weakShare - unif.weakShare) / Math.max(1e-6, unif.weakShare)) * 100,
    competenceGainPp: (intr.weakComp - unif.weakComp) * 100,
  };
}
