import type {IPhysicsEnvironment} from '../physics/environmentInterface.ts';
import {SeededRng} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';
import {
  IntrinsicGoalSelector,
  type JointLearningStat,
  type SelectorMode,
} from './intrinsicSelector.ts';
import {
  RecurrentS0Policy,
  evaluateS0PolicyOnSpecs,
  sampleS0EpisodeSpecs,
  type S0EpisodeSpec,
} from './s0GoalBabblingLearner.ts';

export type RealSelectorArmName =
  | 'uniform_random'
  | 'competence_weighted'
  | 'intrinsic_selector';

export interface RealSelectorArmSummary {
  armName: RealSelectorArmName;
  selectionCountsByJoint: number[];
  reasonCounts: Record<string, number>;
  finalSuccessRate: number;
  finalSettledRate: number;
  minPerJointSuccessRate: number;
  meanErrorNorm: number;
  meanStabilityScore: number;
  perJointSuccessRates: number[];
  perJointErrorNorm: number[];
  perJointCompetenceDeltaPp: number[];
  meanCompetenceDeltaPp: number;
  selectorFinalStats?: JointLearningStat[];
}

export interface SelectorSplitManifest {
  calibrationSeedBase: number;
  calibrationEpisodesCount: number;
  trainSeedStart: number;
  trainSeedEndExclusive: number;
  evalSeedBase: number;
  evalEpisodesCount: number;
  disjointVerified: boolean;
}

export interface RealSelectorAblationReport {
  methodology: 'real_coupled_rapier_ppo_3arm_abc_split';
  seed: number;
  rounds: number;
  episodesPerRound: number;
  totalTrainingEpisodesPerArm: number;
  horizonSteps: number;
  evalEpisodesCount: number;
  splitManifest: SelectorSplitManifest;
  calibrationEval: {
    aggregateSuccessRate: number;
    minPerJointSuccessRate: number;
    meanErrorNorm: number;
    perJointSuccessRates: number[];
    perJointErrorNorm: number[];
  };
  initialEval: {
    aggregateSuccessRate: number;
    minPerJointSuccessRate: number;
    meanErrorNorm: number;
    perJointSuccessRates: number[];
    perJointErrorNorm: number[];
  };
  uniformArm: RealSelectorArmSummary;
  competenceWeightedArm: RealSelectorArmSummary;
  intrinsicArm: RealSelectorArmSummary;
  intrinsicVsUniformSuccessGainPp: number;
  intrinsicVsCompetenceSuccessGainPp: number;
  intrinsicVsUniformMinJointGainPp: number;
  intrinsicVsUniformMaeDelta: number;
  uniformWeakJointShare: number;
  competenceWeightedWeakJointShare: number;
  intrinsicWeakJointShare: number;
  weakJointFocusGainPct: number;
  weakJointIds: string[];
}

export interface ArmMultiSeedStats {
  armName: RealSelectorArmName;
  meanSuccessRate: number;
  stdSuccessRate: number;
  ci95SuccessRate: number;
  meanSettledRate: number;
  meanErrorNorm: number;
  stdErrorNorm: number;
  ci95ErrorNorm: number;
  meanMinPerJointSuccessRate: number;
  meanWeakJointShare: number;
}

export interface MultiSeedSelectorAblationReport {
  methodology: 'multi_seed_coupled_rapier_3arm_abc_split';
  seeds: number[];
  rounds: number;
  episodesPerRound: number;
  arms: {
    uniform: ArmMultiSeedStats;
    competenceWeighted: ArmMultiSeedStats;
    intrinsic: ArmMultiSeedStats;
  };
  intrinsicVsUniformGainPpMean: number;
  intrinsicVsUniformGainPpCi95: number;
  intrinsicVsCompetenceGainPpMean: number;
  reports: RealSelectorAblationReport[];
}

function buildSingleEpisodeSpecForJoint(
  jointIndex: number,
  seed: number,
  horizonSteps: number,
  rng: SeededRng,
  explicitGoalRad?: number,
): S0EpisodeSpec {
  const jSpec = VIVI_JOINTS[jointIndex];
  const span = jSpec.maxRad - jSpec.minRad;
  const startQpos = VIVI_JOINTS.map((v, idx) => {
    if (idx !== jointIndex) return v.homeRad;
    const jitter = rng.uniform(-0.14, 0.14) * (v.maxRad - v.minRad);
    return clamp(v.homeRad + jitter, v.minRad + 0.12 * span, v.maxRad - 0.12 * span);
  });

  let goalRad: number;
  if (explicitGoalRad !== undefined) {
    goalRad = clamp(explicitGoalRad, jSpec.minRad + 0.04 * span, jSpec.maxRad - 0.04 * span);
  } else {
    const mag = rng.uniform(0.2, 0.4) * span;
    const spacePos = jSpec.maxRad - 0.06 * span - startQpos[jointIndex];
    const spaceNeg = startQpos[jointIndex] - (jSpec.minRad + 0.06 * span);
    let dir = rng.next() < 0.5 ? 1 : -1;
    if (dir > 0 && spacePos < mag) dir = -1;
    if (dir < 0 && spaceNeg < mag) dir = 1;
    goalRad = clamp(
      startQpos[jointIndex] + dir * Math.min(mag, dir > 0 ? spacePos : spaceNeg),
      jSpec.minRad + 0.04 * span,
      jSpec.maxRad - 0.04 * span,
    );
  }

  return {
    seed,
    jointIndex,
    startQpos,
    goalRad,
    goalDeltaNorm: Math.abs(goalRad - startQpos[jointIndex]) / span,
    horizonSteps,
  };
}

function rangesDisjoint(aStart: number, aEnd: number, bStart: number, bEnd: number): boolean {
  return aEnd <= bStart || bEnd <= aStart;
}

/**
 * Controlled real-physics 3-arm ablation with strict A / B / C split separation:
 * - Split A (Calibration): seeds Initial Selector priors cleanly, NEVER reused in training or final eval.
 * - Split B (Online Training): identical episode budget & initial policy weights across 3 arms:
 *     1. Uniform Random baseline
 *     2. Competence-Weighted Only (ablation removing learning progress & uncertainty terms)
 *     3. Full IntrinsicGoalSelector (competence gap + LP + uncertainty - effort)
 * - Split C (Evaluation): independent unseen episode set used strictly once per arm after training.
 */
export function evaluateRealPhysicsSelectorAblation(
  env: IPhysicsEnvironment,
  options?: {
    seed?: number;
    policyInitSeed?: number;
    rounds?: number;
    episodesPerRound?: number;
    horizonSteps?: number;
    learningRate?: number;
    calibrationSeedBase?: number;
    calibrationEpisodesPerJoint?: number;
    evalSeedBase?: number;
    evalEpisodesPerJoint?: number;
  },
): RealSelectorAblationReport {
  const seed = options?.seed ?? 6060;
  const policyInitSeed = options?.policyInitSeed ?? 1337;
  const rounds = options?.rounds ?? 20;
  const episodesPerRound = options?.episodesPerRound ?? 12;
  const horizonSteps = options?.horizonSteps ?? 42;
  const lr = options?.learningRate ?? 0.034;
  const calibrationSeedBase = options?.calibrationSeedBase ?? 810000;
  const calibrationEpisodesPerJoint = options?.calibrationEpisodesPerJoint ?? 3;
  const evalSeedBase = options?.evalSeedBase ?? 930000;
  const evalEpisodesPerJoint = options?.evalEpisodesPerJoint ?? 3;

  const calSpecs = sampleS0EpisodeSpecs(
    calibrationSeedBase,
    calibrationEpisodesPerJoint,
    horizonSteps,
  );
  const evalSpecs = sampleS0EpisodeSpecs(evalSeedBase, evalEpisodesPerJoint, horizonSteps);

  const calMaxSeed = Math.max(...calSpecs.map((s) => s.seed)) + 1;
  const evalMaxSeed = Math.max(...evalSpecs.map((s) => s.seed)) + 1;
  const trainStart = seed;
  const trainEnd = seed + rounds * 200 + episodesPerRound;
  const disjointVerified =
    rangesDisjoint(calibrationSeedBase, calMaxSeed, evalSeedBase, evalMaxSeed) &&
    rangesDisjoint(calibrationSeedBase, calMaxSeed, trainStart, trainEnd) &&
    rangesDisjoint(trainStart, trainEnd, evalSeedBase, evalMaxSeed);

  if (!disjointVerified) {
    throw new Error(
      `Selector A/B/C split overlap detected: cal=[${calibrationSeedBase},${calMaxSeed}), train=[${trainStart},${trainEnd}), eval=[${evalSeedBase},${evalMaxSeed})`,
    );
  }

  const basePolicy = new RecurrentS0Policy(policyInitSeed);
  const baseWeights = basePolicy.toJSON();

  // Split A (Calibration): seed competence / error priors without touching Split C
  const calibrationEval = evaluateS0PolicyOnSpecs(env, 'Ablation-Calibration-A', calSpecs, {
    kind: 'recurrent_s0',
    policy: RecurrentS0Policy.fromJSON(baseWeights),
  });
  const calPerJointSucc = calibrationEval.perJoint.map((p) => p.successRate);
  const calPerJointErr = calibrationEval.perJoint.map((p) => p.meanErrorNorm);

  // Split C baseline: measured strictly before training for before/after delta on Split C
  const initEval = evaluateS0PolicyOnSpecs(env, 'Ablation-Init-C', evalSpecs, {
    kind: 'recurrent_s0',
    policy: RecurrentS0Policy.fromJSON(baseWeights),
  });
  const initPerJointSucc = initEval.perJoint.map((p) => p.successRate);
  const initPerJointErr = initEval.perJoint.map((p) => p.meanErrorNorm);

  // Identify initially weaker joints from Split A calibration (no Split C peeking!)
  const rankedByCalWeakness = [...calibrationEval.perJoint]
    .sort((a, b) =>
      a.successRate !== b.successRate
        ? a.successRate - b.successRate
        : b.meanErrorNorm - a.meanErrorNorm,
    )
    .slice(0, 4);
  const weakJointSet = new Set(rankedByCalWeakness.map((p) => p.jointIndex));
  const weakJointIds = rankedByCalWeakness.map((p) => p.jointId);

  const runArm = (
    armName: RealSelectorArmName,
    mode: SelectorMode,
  ): {arm: RealSelectorArmSummary; weakShare: number} => {
    const policy = RecurrentS0Policy.fromJSON(baseWeights);
    const goalRng = new SeededRng(seed);
    const ppoRng = new SeededRng(seed + 77);
    const selector = new IntrinsicGoalSelector();
    if (mode !== 'uniform') {
      selector.seedInitialCompetence(calPerJointSucc, calPerJointErr, 'calibration_split');
    }

    const selectionCounts = new Array<number>(DOF_COUNT).fill(0);
    const reasonCounts: Record<string, number> = {};
    const homeQ = VIVI_JOINTS.map((v) => v.homeRad);
    let weakSelections = 0;

    for (let r = 0; r < rounds; r++) {
      const batchSpecs: S0EpisodeSpec[] = [];
      for (let k = 0; k < episodesPerRound; k++) {
        const epSeed = seed + r * 200 + k;
        const choice = selector.selectNextExperiment(goalRng, homeQ, mode);
        const jointIdx = choice.jointIndex;
        const goalRad = mode === 'uniform' ? undefined : choice.goalRad;
        reasonCounts[choice.reason] = (reasonCounts[choice.reason] ?? 0) + 1;
        selectionCounts[jointIdx]++;
        if (weakJointSet.has(jointIdx)) weakSelections++;
        batchSpecs.push(
          buildSingleEpisodeSpecForJoint(jointIdx, epSeed, horizonSteps, goalRng, goalRad),
        );
      }

      const entropyCoef = 0.008 * Math.max(0.15, 1 - r / rounds);
      const batchLr = lr * (1 - 0.55 * (r / rounds));
      const updateRes = policy.runBatchEpisodesAndPpoUpdate(
        env,
        batchSpecs,
        ppoRng,
        batchLr,
        entropyCoef,
      );

      if (mode !== 'uniform') {
        for (const outcome of updateRes.perEpisodeOutcome) {
          selector.observeOutcome(
            outcome.jointIndex,
            outcome.success,
            outcome.meanTrackingResidual,
            outcome.meanEffortNorm,
          );
        }
      }
    }

    const finalEval = evaluateS0PolicyOnSpecs(env, `Ablation-${armName}`, evalSpecs, {
      kind: 'recurrent_s0',
      policy,
    });
    const finalPerJointSucc = finalEval.perJoint.map((p) => p.successRate);
    const finalPerJointErr = finalEval.perJoint.map((p) => p.meanErrorNorm);
    const perJointDeltaPp = finalPerJointSucc.map((s, idx) => (s - initPerJointSucc[idx]) * 100);
    const meanDeltaPp =
      perJointDeltaPp.reduce((acc, d) => acc + d, 0) / Math.max(1, perJointDeltaPp.length);

    return {
      weakShare: weakSelections / Math.max(1, rounds * episodesPerRound),
      arm: {
        armName,
        selectionCountsByJoint: selectionCounts,
        reasonCounts,
        finalSuccessRate: finalEval.aggregateSuccessRate,
        finalSettledRate: finalEval.aggregateSettledRate,
        minPerJointSuccessRate: finalEval.minPerJointSuccessRate,
        meanErrorNorm: finalEval.meanErrorNorm,
        meanStabilityScore: finalEval.meanStabilityScore,
        perJointSuccessRates: finalPerJointSucc,
        perJointErrorNorm: finalPerJointErr,
        perJointCompetenceDeltaPp: perJointDeltaPp,
        meanCompetenceDeltaPp: meanDeltaPp,
        selectorFinalStats: mode !== 'uniform' ? selector.getStats() : undefined,
      },
    };
  };

  const uniformRes = runArm('uniform_random', 'uniform');
  const compRes = runArm('competence_weighted', 'competence_only');
  const intrinsicRes = runArm('intrinsic_selector', 'intrinsic');

  return {
    methodology: 'real_coupled_rapier_ppo_3arm_abc_split',
    seed,
    rounds,
    episodesPerRound,
    totalTrainingEpisodesPerArm: rounds * episodesPerRound,
    horizonSteps,
    evalEpisodesCount: evalSpecs.length,
    splitManifest: {
      calibrationSeedBase,
      calibrationEpisodesCount: calSpecs.length,
      trainSeedStart: trainStart,
      trainSeedEndExclusive: trainEnd,
      evalSeedBase,
      evalEpisodesCount: evalSpecs.length,
      disjointVerified,
    },
    calibrationEval: {
      aggregateSuccessRate: calibrationEval.aggregateSuccessRate,
      minPerJointSuccessRate: calibrationEval.minPerJointSuccessRate,
      meanErrorNorm: calibrationEval.meanErrorNorm,
      perJointSuccessRates: calPerJointSucc,
      perJointErrorNorm: calPerJointErr,
    },
    initialEval: {
      aggregateSuccessRate: initEval.aggregateSuccessRate,
      minPerJointSuccessRate: initEval.minPerJointSuccessRate,
      meanErrorNorm: initEval.meanErrorNorm,
      perJointSuccessRates: initPerJointSucc,
      perJointErrorNorm: initPerJointErr,
    },
    uniformArm: uniformRes.arm,
    competenceWeightedArm: compRes.arm,
    intrinsicArm: intrinsicRes.arm,
    intrinsicVsUniformSuccessGainPp:
      (intrinsicRes.arm.finalSuccessRate - uniformRes.arm.finalSuccessRate) * 100,
    intrinsicVsCompetenceSuccessGainPp:
      (intrinsicRes.arm.finalSuccessRate - compRes.arm.finalSuccessRate) * 100,
    intrinsicVsUniformMinJointGainPp:
      (intrinsicRes.arm.minPerJointSuccessRate - uniformRes.arm.minPerJointSuccessRate) * 100,
    intrinsicVsUniformMaeDelta:
      intrinsicRes.arm.meanErrorNorm - uniformRes.arm.meanErrorNorm,
    uniformWeakJointShare: uniformRes.weakShare,
    competenceWeightedWeakJointShare: compRes.weakShare,
    intrinsicWeakJointShare: intrinsicRes.weakShare,
    weakJointFocusGainPct:
      ((intrinsicRes.weakShare - uniformRes.weakShare) /
        Math.max(1e-6, uniformRes.weakShare)) *
      100,
    weakJointIds,
  };
}

function meanStdCi(values: readonly number[]): {mean: number; std: number; ci95: number} {
  const n = Math.max(1, values.length);
  const mean = values.reduce((a, b) => a + b, 0) / n;
  const variance =
    n > 1 ? values.reduce((acc, v) => acc + (v - mean) * (v - mean), 0) / (n - 1) : 0;
  const std = Math.sqrt(variance);
  const ci95 = n > 1 ? 1.96 * (std / Math.sqrt(n)) : 0;
  return {mean, std, ci95};
}

function summarizeArmMultiSeed(
  armName: RealSelectorArmName,
  arms: readonly RealSelectorArmSummary[],
  weakShares: readonly number[],
): ArmMultiSeedStats {
  const succ = meanStdCi(arms.map((a) => a.finalSuccessRate));
  const settled = meanStdCi(arms.map((a) => a.finalSettledRate));
  const err = meanStdCi(arms.map((a) => a.meanErrorNorm));
  const minJ = meanStdCi(arms.map((a) => a.minPerJointSuccessRate));
  const weak = meanStdCi(weakShares);
  return {
    armName,
    meanSuccessRate: succ.mean,
    stdSuccessRate: succ.std,
    ci95SuccessRate: succ.ci95,
    meanSettledRate: settled.mean,
    meanErrorNorm: err.mean,
    stdErrorNorm: err.std,
    ci95ErrorNorm: err.ci95,
    meanMinPerJointSuccessRate: minJ.mean,
    meanWeakJointShare: weak.mean,
  };
}

export function evaluateMultiSeedSelectorAblation(
  env: IPhysicsEnvironment,
  options?: {
    seeds?: readonly number[];
    rounds?: number;
    episodesPerRound?: number;
    horizonSteps?: number;
    learningRate?: number;
    calibrationSeedBase?: number;
    calibrationEpisodesPerJoint?: number;
    evalSeedBase?: number;
    evalEpisodesPerJoint?: number;
  },
): MultiSeedSelectorAblationReport {
  const seeds = [...(options?.seeds ?? [6060, 7070, 8080])];
  const rounds = options?.rounds ?? 20;
  const episodesPerRound = options?.episodesPerRound ?? 12;

  const reports = seeds.map((s, idx) =>
    evaluateRealPhysicsSelectorAblation(env, {
      seed: s,
      policyInitSeed: 1337 + idx * 101,
      rounds,
      episodesPerRound,
      horizonSteps: options?.horizonSteps ?? 42,
      learningRate: options?.learningRate ?? 0.034,
      calibrationSeedBase: (options?.calibrationSeedBase ?? 810000) + idx * 1000,
      calibrationEpisodesPerJoint: options?.calibrationEpisodesPerJoint ?? 3,
      evalSeedBase: (options?.evalSeedBase ?? 930000) + idx * 1000,
      evalEpisodesPerJoint: options?.evalEpisodesPerJoint ?? 3,
    }),
  );

  const uniform = summarizeArmMultiSeed(
    'uniform_random',
    reports.map((r) => r.uniformArm),
    reports.map((r) => r.uniformWeakJointShare),
  );
  const competenceWeighted = summarizeArmMultiSeed(
    'competence_weighted',
    reports.map((r) => r.competenceWeightedArm),
    reports.map((r) => r.competenceWeightedWeakJointShare),
  );
  const intrinsic = summarizeArmMultiSeed(
    'intrinsic_selector',
    reports.map((r) => r.intrinsicArm),
    reports.map((r) => r.intrinsicWeakJointShare),
  );

  const gainUniform = meanStdCi(reports.map((r) => r.intrinsicVsUniformSuccessGainPp));
  const gainComp = meanStdCi(reports.map((r) => r.intrinsicVsCompetenceSuccessGainPp));

  return {
    methodology: 'multi_seed_coupled_rapier_3arm_abc_split',
    seeds,
    rounds,
    episodesPerRound,
    arms: {uniform, competenceWeighted, intrinsic},
    intrinsicVsUniformGainPpMean: gainUniform.mean,
    intrinsicVsUniformGainPpCi95: gainUniform.ci95,
    intrinsicVsCompetenceGainPpMean: gainComp.mean,
    reports,
  };
}
