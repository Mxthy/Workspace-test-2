import type {RecurrentWorldModel} from './recurrentWorldModel.ts';
import type {IntrinsicExperimentChoice} from './intrinsicSelector.ts';

export interface PredictiveSubmodelDecomposition {
  bodyModelMse: number; // Proprioception qpos + qvel [0..23]
  physicsContactMse: number; // Vestibular + touch [24..35]
  totalPredictionMse: number;
  zeroActionPredictionMse: number;
  actionEffectL2: number; // ||pred_a - pred_0||
  unexpectedResidualL2: number; // ||actual - pred_a||
  selfAttributionShare: number; // [0..1] fraction attributable to own motor command
  externalAttributionShare: number; // 1 - selfAttributionShare
  likelyExternalDisturbance: boolean;
}

export interface PredictiveLoopTraceEntry {
  step: number;
  simTimeSec: number;
  domainLabel: string;
  jointId: string;
  observedQ: number;
  requestedAction: number;
  appliedAction: number;
  predictedQ: number;
  actualNextQ: number;
  bodyErrorMse: number;
  physicsErrorMse: number;
  totalErrorMse: number;
  predictedUncertainty: number;
  uncertaintyCalRatio: number;
  selfAttributionShare: number;
  externalDisturbance: boolean;
  sharedLatentNorm: number;
  modelUpdateNote: string;
  intrinsicGoalReason: string;
}

export function decomposePredictiveSubmodels(
  wm: RecurrentWorldModel,
  preSensor39: Float32Array,
  appliedAction12: readonly number[],
  nextSensor39: Float32Array,
  hPrev: Float64Array,
  hAblPrev?: Float64Array,
): {
  fwdAction: ReturnType<RecurrentWorldModel['forwardStep']>;
  fwdZero: ReturnType<RecurrentWorldModel['forwardStep']>;
  decomposition: PredictiveSubmodelDecomposition;
  sharedLatentNorm: number;
} {
  const zeroAction = new Float32Array(12);
  const fwdAction = wm.forwardStep(preSensor39, appliedAction12, hPrev);
  const fwdZero = wm.forwardStep(preSensor39, zeroAction, hAblPrev ?? hPrev);

  let bodySq = 0;
  let physContactSq = 0;
  let totalSq = 0;
  let zeroSq = 0;
  let actionEffSq = 0;

  for (let i = 0; i < 36; i++) {
    const target = nextSensor39[i];
    const pa = fwdAction.predNext36[i];
    const pz = fwdZero.predNext36[i];
    const errA = pa - target;
    const errZ = pz - target;
    const actDiff = pa - pz;

    totalSq += errA * errA;
    zeroSq += errZ * errZ;
    actionEffSq += actDiff * actDiff;
    if (i < 24) bodySq += errA * errA;
    else physContactSq += errA * errA;
  }

  let hSq = 0;
  for (let i = 0; i < fwdAction.hNext.length; i++) {
    hSq += fwdAction.hNext[i] * fwdAction.hNext[i];
  }

  const actionEffectL2 = Math.sqrt(actionEffSq);
  const unexpectedResidualL2 = Math.sqrt(totalSq);
  const selfAttributionShare =
    actionEffectL2 + unexpectedResidualL2 > 1e-6
      ? actionEffectL2 / (actionEffectL2 + unexpectedResidualL2)
      : 0.5;
  const externalAttributionShare = 1 - selfAttributionShare;

  const predUnc = Math.exp(fwdAction.logUncertainty);
  const totalPredictionMse = totalSq / 36;
  const likelyExternalDisturbance =
    unexpectedResidualL2 > 0.28 ||
    (totalPredictionMse > predUnc * 4.5 && externalAttributionShare > 0.62);

  return {
    fwdAction,
    fwdZero,
    sharedLatentNorm: Math.sqrt(hSq),
    decomposition: {
      bodyModelMse: bodySq / 24,
      physicsContactMse: physContactSq / 12,
      totalPredictionMse,
      zeroActionPredictionMse: zeroSq / 36,
      actionEffectL2,
      unexpectedResidualL2,
      selfAttributionShare,
      externalAttributionShare,
      likelyExternalDisturbance,
    },
  };
}

export function buildIntrinsicReasonText(choice?: IntrinsicExperimentChoice | null): string {
  if (!choice) return 'standby (no active intrinsic goal)';
  return `${choice.jointId} [${choice.reason}] score=${choice.priorityScore.toFixed(2)} (gap=${choice.competenceGap.toFixed(2)}, LP=${choice.learningProgress.toFixed(2)}, unc=${choice.normalizedUncertainty.toFixed(2)})`;
}
