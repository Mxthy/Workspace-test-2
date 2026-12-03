import type {
  SelectorAblationResult,
} from '../learning/intrinsicSelector.ts';
import type {RealSelectorAblationReport} from '../learning/realSelectorAblation.ts';
import type {
  RecurrentWorldModelWeights,
  WorldModelEvaluationMetrics,
} from '../learning/recurrentWorldModel.ts';
import type {
  CurriculumGateStatus,
  RecurrentS0Weights,
  S0EvaluationReport,
} from '../learning/s0GoalBabblingLearner.ts';
import type {DomainRandomizationConfig} from '../physics/environmentInterface.ts';
import {
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  VIVI_SENSOR_CHANNELS,
} from '../sim/viviContract.ts';

export interface CounterfactualInterventionTrial {
  jointIndex: number;
  jointId: string;
  seed: number;
  physicalDeltaL2: number;
  predictedDeltaL2: number;
  cosineSimilarity: number;
  predictionMse: number;
  persistenceMse: number;
}

export interface CounterfactualInterventionSummary {
  trials: number;
  meanPhysicalDeltaL2: number;
  meanPredictedDeltaL2: number;
  meanCosineSimilarity: number;
  meanInterventionPredMse: number;
  meanPersistenceMse: number;
  modelVsPersistenceReductionPct: number;
  details: CounterfactualInterventionTrial[];
}

export interface ReloadParityVerification {
  s0Policy: {
    weightMaxAbsDiff: number;
    actionMaxAbsDiff: number;
    hiddenMaxAbsDiff: number;
    verifiedExact: boolean;
  };
  worldModel: {
    weightMaxAbsDiff: number;
    predMaxAbsDiff: number;
    hiddenMaxAbsDiff: number;
    uncertaintyMaxAbsDiff: number;
    verifiedExact: boolean;
  };
}

export interface RunBundleArtifact {
  schemaVersion: 'vivi_run_bundle_v1';
  runId: string;
  timestampIso: string;
  gitCommit: string | null;
  sourceSha256: Record<string, string>;
  physicsBackend: 'rapier3d_coupled_revolute_v2';
  contract: {
    anthropometry: typeof VIVI_ANTHROPOMETRY;
    joints: typeof VIVI_JOINTS;
    sensorChannels: typeof VIVI_SENSOR_CHANNELS;
  };
  seeds: {
    policyInitSeed: number;
    trainSeedBase: number;
    valSeedBase: number;
    sealedHoldoutSeedBase: number;
    worldModelSeedBase: number;
    selectorRealAblationSeed: number;
  };
  timingsSec: {
    totalSec: number;
    baselinesSec: number;
    s0TrainingSec: number;
    s0EvalSec: number;
    worldModelCollectSec: number;
    worldModelTrainSec: number;
    counterfactualsSec: number;
    selectorRealAblationSec: number;
  };
  datasetVolume: {
    s0TrainEpisodes: number;
    s0TrainSteps: number;
    s0ValidationEpisodes: number;
    s0SealedHoldoutEpisodes: number;
    wmTrainEpisodes: number;
    wmTrainSteps: number;
    wmValEpisodes: number;
    wmHoldoutIdEpisodes: number;
    wmHoldoutOodEpisodes: number;
    selectorRealAblationEpisodesPerArm: number;
  };
  optimizerConfig: {
    s0Policy: {
      algorithm: string;
      ppoEpochs: number;
      learningRate: number;
      gaeLambda: number;
      gamma: number;
      clipRatio: number;
      horizonSteps: number;
      batches: number;
      episodesPerJointPerBatch: number;
      totalEpisodes: number;
      parameterCount: number;
    };
    worldModel: {
      algorithm: string;
      epochs: number;
      batchSize: number;
      chunkLen: number;
      learningRate: number;
      hiddenDim: number;
      parameterCount: number;
    };
  };
  domainConfigs: {
    nominal: DomainRandomizationConfig;
    ood: DomainRandomizationConfig;
  };
  baselines: {
    homeHold: S0EvaluationReport;
    maskedRandom: S0EvaluationReport;
    untrainedInitial: S0EvaluationReport;
  };
  trainedS0: {
    trainingBatches: number;
    finalTrainSuccessRate: number;
    rewardHistory: number[];
    validationReport: S0EvaluationReport;
    holdoutReportId: S0EvaluationReport;
    holdoutReportOod: S0EvaluationReport;
    curriculumGate: CurriculumGateStatus;
  };
  worldModel: {
    epochs: number;
    trainLossHistory: number[];
    valMetrics: WorldModelEvaluationMetrics;
    holdoutMetrics: WorldModelEvaluationMetrics;
    holdoutOodMetrics: WorldModelEvaluationMetrics;
    serializationParityMaxDiff: number;
    counterfactualInterventions: CounterfactualInterventionSummary;
  };
  reloadParity: ReloadParityVerification;
  intrinsicSelectorAblation: SelectorAblationResult;
  intrinsicSelectorRealAblation: RealSelectorAblationReport;
  checkpoints: {
    s0Policy: RecurrentS0Weights;
    worldModel: RecurrentWorldModelWeights;
  };
}

export interface BrowserRuntimeBundle {
  runId: string;
  timestampIso: string;
  bundleSha256: string;
  curriculumGate: CurriculumGateStatus;
  holdoutSuccessRate: number;
  minPerJointSuccessRate: number;
  perJointSuccessRates?: number[];
  perJointIds?: string[];
  worldModelHoldoutMse: number;
  worldModelHoldoutOodMse?: number;
  worldModelGainVsPersistencePct: number;
  counterfactualCosine: number;
  intrinsicSelectorRealGainPp?: number;
  s0Policy: RecurrentS0Weights;
  worldModel: RecurrentWorldModelWeights;
}

/**
 * Computes SHA-256 hex digest in the browser using WebCrypto subtle digest.
 */
export async function sha256HexBrowser(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}
