import type {SelectorAblationResult} from '../learning/intrinsicSelector.ts';
import type {
  MultiSeedSelectorAblationReport,
  RealSelectorAblationReport,
} from '../learning/realSelectorAblation.ts';
import type {
  DomainSuitabilityAssessment,
  RecurrentWorldModelWeights,
  WorldModelEvaluationMetrics,
} from '../learning/recurrentWorldModel.ts';
import type {
  CurriculumGateStatus,
  RecurrentS0Weights,
  S0EvaluationReport,
} from '../learning/s0GoalBabblingLearner.ts';
import type {
  RecurrentS1Weights,
  S1CurriculumGateStatus,
  S1EvaluationReport,
} from '../learning/s1CoordinatedLearner.ts';
import type {DomainRandomizationConfig} from '../physics/environmentInterface.ts';
import {
  DOF_COUNT,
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

export interface BundleProvenance {
  verifiedBaseCommit: string;
  gitCommit: string | null;
  gitAvailable: boolean;
  sourceTreeSha256: string;
}

export interface DatasetSplitManifest {
  s0TrainSeedBase: number;
  s0CalibrationSeedBase: number;
  s0ValSeedBase: number;
  s0HoldoutSeedBase: number;
  s1TrainSeedBase: number;
  s1ValSeedBase: number;
  s1HoldoutSeedBase: number;
  wmTrainSeedBase: number;
  wmValSeedBase: number;
  wmHoldoutIdSeedBase: number;
  wmHoldoutOodSeedBase: number;
  selectorSeed: number;
  disjointVerified: boolean;
}

export interface S1StageArtifact {
  baselines: {
    homeHold: S1EvaluationReport;
    coupledRandom: S1EvaluationReport;
    untrainedInitial: S1EvaluationReport;
  };
  trained: {
    trainingBatches: number;
    finalTrainSuccessRate: number;
    rewardHistory: number[];
    validationReport: S1EvaluationReport;
    holdoutReportId: S1EvaluationReport;
    holdoutReportOod: S1EvaluationReport;
    curriculumGate: S1CurriculumGateStatus;
  };
  checkpoint: RecurrentS1Weights;
}

export interface RunBundleArtifact {
  schemaVersion: 'vivi_run_bundle_v1' | 'vivi_run_bundle_v2';
  runId: string;
  timestampIso: string;
  gitCommit: string | null;
  provenance?: BundleProvenance;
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
    calibrationSeedBase?: number;
    valSeedBase: number;
    sealedHoldoutSeedBase: number;
    worldModelSeedBase: number;
    selectorRealAblationSeed: number;
  };
  datasetSplits?: DatasetSplitManifest;
  timingsSec: {
    totalSec: number;
    baselinesSec: number;
    s0TrainingSec: number;
    s0EvalSec: number;
    s1TotalSec?: number;
    worldModelCollectSec: number;
    worldModelTrainSec: number;
    counterfactualsSec: number;
    selectorRealAblationSec: number;
  };
  datasetVolume: {
    s0TrainEpisodes: number;
    s0TrainSteps: number;
    s0CalibrationEpisodes?: number;
    s0ValidationEpisodes: number;
    s0SealedHoldoutEpisodes: number;
    s1TrainEpisodes?: number;
    s1ValidationEpisodes?: number;
    s1SealedHoldoutEpisodes?: number;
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
    calibrationReport?: S0EvaluationReport;
    validationReport: S0EvaluationReport;
    holdoutReportId: S0EvaluationReport;
    holdoutReportOod: S0EvaluationReport;
    curriculumGate: CurriculumGateStatus;
  };
  s1Coordinated?: S1StageArtifact;
  worldModel: {
    epochs: number;
    trainLossHistory: number[];
    valMetrics: WorldModelEvaluationMetrics;
    holdoutMetrics: WorldModelEvaluationMetrics;
    holdoutOodMetrics: WorldModelEvaluationMetrics;
    suitability?: {
      id: DomainSuitabilityAssessment;
      ood: DomainSuitabilityAssessment;
    };
    serializationParityMaxDiff: number;
    counterfactualInterventions: CounterfactualInterventionSummary;
  };
  reloadParity: ReloadParityVerification;
  intrinsicSelectorAblation: SelectorAblationResult;
  intrinsicSelectorRealAblation: RealSelectorAblationReport;
  intrinsicSelectorMultiSeedAblation?: MultiSeedSelectorAblationReport;
  checkpoints: {
    s0Policy: RecurrentS0Weights;
    worldModel: RecurrentWorldModelWeights;
    s1Policy?: RecurrentS1Weights;
  };
}

export interface BrowserRuntimeBundle {
  runId: string;
  timestampIso: string;
  bundleSha256: string;
  provenance?: BundleProvenance;
  curriculumGate: CurriculumGateStatus;
  holdoutSuccessRate: number;
  minPerJointSuccessRate: number;
  /** Split A calibration success rates used strictly to seed the Intrinsic Selector (no holdout leakage). */
  calibrationPerJointSuccessRates?: number[];
  calibrationPerJointErrorNorm?: number[];
  /** Sealed Holdout per-joint success rates strictly for read-only evaluation display. */
  perJointSuccessRates?: number[];
  perJointIds?: string[];
  worldModelHoldoutMse: number;
  worldModelHoldoutOodMse?: number;
  worldModelGainVsPersistencePct: number;
  worldModelSuitability?: {
    id: DomainSuitabilityAssessment;
    ood: DomainSuitabilityAssessment;
  };
  counterfactualCosine: number;
  intrinsicSelectorRealGainPp?: number;
  intrinsicSelectorMultiSeedGainPp?: number;
  s1CurriculumGate?: S1CurriculumGateStatus;
  s1HoldoutSuccessRate?: number;
  s0Policy: RecurrentS0Weights;
  worldModel: RecurrentWorldModelWeights;
  s1Policy?: RecurrentS1Weights;
}

export interface BundleVerificationResult {
  valid: boolean;
  warnings: string[];
  errors: string[];
}

export function verifyDatasetSplitIsolation(splits: DatasetSplitManifest): {
  disjoint: boolean;
  collisions: string[];
} {
  const namedBases: Array<[string, number]> = [
    ['s0TrainSeedBase', splits.s0TrainSeedBase],
    ['s0CalibrationSeedBase', splits.s0CalibrationSeedBase],
    ['s0ValSeedBase', splits.s0ValSeedBase],
    ['s0HoldoutSeedBase', splits.s0HoldoutSeedBase],
    ['s1TrainSeedBase', splits.s1TrainSeedBase],
    ['s1ValSeedBase', splits.s1ValSeedBase],
    ['s1HoldoutSeedBase', splits.s1HoldoutSeedBase],
    ['wmTrainSeedBase', splits.wmTrainSeedBase],
    ['wmValSeedBase', splits.wmValSeedBase],
    ['wmHoldoutIdSeedBase', splits.wmHoldoutIdSeedBase],
    ['wmHoldoutOodSeedBase', splits.wmHoldoutOodSeedBase],
    ['selectorSeed', splits.selectorSeed],
  ];
  const collisions: string[] = [];
  for (let i = 0; i < namedBases.length; i++) {
    for (let j = i + 1; j < namedBases.length; j++) {
      if (Math.abs(namedBases[i][1] - namedBases[j][1]) < 500) {
        collisions.push(
          `${namedBases[i][0]}(${namedBases[i][1]}) too close to ${namedBases[j][0]}(${namedBases[j][1]})`,
        );
      }
    }
  }
  return {disjoint: collisions.length === 0, collisions};
}

export function verifyRunBundleSchema(bundle: RunBundleArtifact): BundleVerificationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!bundle.runId) errors.push('Missing runId');
  if (bundle.physicsBackend !== 'rapier3d_coupled_revolute_v2') {
    errors.push(`Unexpected physicsBackend: ${String(bundle.physicsBackend)}`);
  }
  if (!bundle.checkpoints?.s0Policy?.wz?.length) errors.push('Missing S0 policy weights');
  if (!bundle.checkpoints?.worldModel?.wz?.length) errors.push('Missing World Model weights');
  if (Object.keys(bundle.sourceSha256 ?? {}).length === 0) {
    errors.push('Missing sourceSha256 integrity records');
  }
  if (bundle.datasetSplits) {
    const splitCheck = verifyDatasetSplitIsolation(bundle.datasetSplits);
    if (!splitCheck.disjoint) {
      errors.push(`Dataset split overlap: ${splitCheck.collisions.join('; ')}`);
    }
  } else {
    warnings.push('Historical v1 RunBundle omits explicit datasetSplits manifest');
  }
  if (!bundle.reloadParity?.s0Policy?.verifiedExact) {
    errors.push('S0 reload parity not exact');
  }
  if (!bundle.reloadParity?.worldModel?.verifiedExact) {
    errors.push('World model reload parity not exact');
  }
  if (bundle.worldModel?.suitability?.ood && !bundle.worldModel.suitability.ood.validated) {
    warnings.push(`OOD world model gate flagged: ${bundle.worldModel.suitability.ood.reason}`);
  }

  return {valid: errors.length === 0, warnings, errors};
}

export function verifyBrowserRuntimeBundle(bundle: BrowserRuntimeBundle): BundleVerificationResult {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!bundle.runId || !bundle.bundleSha256) {
    errors.push('Missing runId or bundleSha256');
  }
  if (!bundle.s0Policy?.wz?.length || !bundle.worldModel?.wz?.length) {
    errors.push('Missing S0 or World Model checkpoint weights');
  }
  if (
    bundle.calibrationPerJointSuccessRates &&
    bundle.calibrationPerJointSuccessRates.length !== DOF_COUNT
  ) {
    errors.push(
      `Invalid calibrationPerJointSuccessRates length (${bundle.calibrationPerJointSuccessRates.length})`,
    );
  }
  if (!bundle.calibrationPerJointSuccessRates) {
    warnings.push(
      'calibrationPerJointSuccessRates absent; selector must fall back to uniform prior (never holdout rates).',
    );
  }

  return {valid: errors.length === 0, warnings, errors};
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
