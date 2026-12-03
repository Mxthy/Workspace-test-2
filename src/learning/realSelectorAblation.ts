import type {IPhysicsEnvironment} from '../physics/environmentInterface.ts';
import {SeededRng} from '../sim/sensorPipeline.ts';
import {DOF_COUNT, VIVI_JOINTS, clamp} from '../sim/viviContract.ts';
import {
  IntrinsicGoalSelector,
  type JointLearningStat,
} from './intrinsicSelector.ts';
import {
  RecurrentS0Policy,
  evaluateS0PolicyOnSpecs,
  sampleS0EpisodeSpecs,
  type S0EpisodeSpec,
} from './s0GoalBabblingLearner.ts';

export interface RealSelectorArmSummary {
  armName: 'uniform_random' | 'intrinsic_selector';
  selectionCountsByJoint: number[];
  reasonCounts: Record<string, number>;
  finalSuccessRate: number;
  minPerJointSuccessRate: number;
  meanErrorNorm: number;
  perJointSuccessRates: number[];
  perJointErrorNorm: number[];
  perJointCompetenceDeltaPp: number[];
  meanCompetenceDeltaPp: number;
  selectorFinalStats?: JointLearningStat[];
}

export interface RealSelectorAblationReport {
  methodology: 'real_coupled_rapier_ppo_ablation';
  seed: number;
  rounds: number;
  episodesPerRound: number;
  totalTrainingEpisodesPerArm: number;
  horizonSteps: number;
  evalEpisodesCount: number;
  initialEval: {
    aggregateSuccessRate: number;
    minPerJointSuccessRate: number;
    meanErrorNorm: number;
    perJointSuccessRates: number[];
    perJointErrorNorm: number[];
  };
  uniformArm: RealSelectorArmSummary;
  intrinsicArm: RealSelectorArmSummary;
  intrinsicVsUniformSuccessGainPp: number;
  intrinsicVsUniformMinJointGainPp: number;
  intrinsicVsUniformMaeDelta: number;
  uniformWeakJointShare: number;
  intrinsicWeakJointShare: number;
  weakJointFocusGainPct: number;
  weakJointIds: string[];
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

/**
 * Controlled real-physics ablation comparing:
 * Arm A: Uniform random goal joint selection
 * Arm B: IntrinsicGoalSelector (competence gap + empirical learning progress + uncertainty)
 *
 * Both arms start from the EXACT same initial RecurrentS0Policy weights, train on the
 * exact same RapierUpperBodyEnv with the exact same episode budget and PPO-Clip updates,
 * and are evaluated on the identical unseen evaluation episode set.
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
  const evalSeedBase = options?.evalSeedBase ?? 910000;
  const evalEpisodesPerJoint = options?.evalEpisodesPerJoint ?? 3;

  const evalSpecs = sampleS0EpisodeSpecs(evalSeedBase, evalEpisodesPerJoint, horizonSteps);
  const basePolicy = new RecurrentS0Policy(policyInitSeed);
  const baseWeights = basePolicy.toJSON();

  // Measure initial competence identically for both arms
  const initEval = evaluateS0PolicyOnSpecs(env, 'Ablation-Init', evalSpecs, {
    kind: 'recurrent_s0',
    policy: RecurrentS0Policy.fromJSON(baseWeights),
  });
  const initPerJointSucc = initEval.perJoint.map((p) => p.successRate);
  const initPerJointErr = initEval.perJoint.map((p) => p.meanErrorNorm);

  // Identify initially weaker half of joints purely for focus telemetry reporting
  const rankedByInitWeakness = [...initEval.perJoint]
    .sort((a, b) =>
      a.successRate !== b.successRate
        ? a.successRate - b.successRate
        : b.meanErrorNorm - a.meanErrorNorm,
    )
    .slice(0, 4);
  const weakJointSet = new Set(rankedByInitWeakness.map((p) => p.jointIndex));
  const weakJointIds = rankedByInitWeakness.map((p) => p.jointId);

  const runArm = (intrinsic: boolean): {arm: RealSelectorArmSummary; weakShare: number} => {
    const policy = RecurrentS0Policy.fromJSON(baseWeights);
    const goalRng = new SeededRng(seed);
    const ppoRng = new SeededRng(seed + 77);
    const selector = new IntrinsicGoalSelector();
    if (intrinsic) {
      selector.seedInitialCompetence(initPerJointSucc, initPerJointErr);
    }

    const selectionCounts = new Array<number>(DOF_COUNT).fill(0);
    const reasonCounts: Record<string, number> = {};
    const homeQ = VIVI_JOINTS.map((v) => v.homeRad);
    let weakSelections = 0;

    for (let r = 0; r < rounds; r++) {
      const batchSpecs: S0EpisodeSpec[] = [];
      for (let k = 0; k < episodesPerRound; k++) {
        const epSeed = seed + r * 200 + k;
        let jointIdx: number;
        let goalRad: number | undefined;
        if (intrinsic) {
          const choice = selector.selectNextExperiment(goalRng, homeQ);
          jointIdx = choice.jointIndex;
          goalRad = choice.goalRad;
          reasonCounts[choice.reason] = (reasonCounts[choice.reason] ?? 0) + 1;
        } else {
          jointIdx = Math.floor(goalRng.next() * DOF_COUNT) % DOF_COUNT;
          reasonCounts.uniform_random = (reasonCounts.uniform_random ?? 0) + 1;
        }
        selectionCounts[jointIdx]++;
        if (weakJointSet.has(jointIdx)) weakSelections++;
        batchSpecs.push(buildSingleEpisodeSpecForJoint(jointIdx, epSeed, horizonSteps, goalRng, goalRad));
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

      if (intrinsic) {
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

    const finalEval = evaluateS0PolicyOnSpecs(
      env,
      intrinsic ? 'Ablation-Intrinsic' : 'Ablation-Uniform',
      evalSpecs,
      {kind: 'recurrent_s0', policy},
    );
    const finalPerJointSucc = finalEval.perJoint.map((p) => p.successRate);
    const finalPerJointErr = finalEval.perJoint.map((p) => p.meanErrorNorm);
    const perJointDeltaPp = finalPerJointSucc.map((s, idx) => (s - initPerJointSucc[idx]) * 100);
    const meanDeltaPp =
      perJointDeltaPp.reduce((acc, d) => acc + d, 0) / Math.max(1, perJointDeltaPp.length);

    return {
      weakShare: weakSelections / Math.max(1, rounds * episodesPerRound),
      arm: {
        armName: intrinsic ? 'intrinsic_selector' : 'uniform_random',
        selectionCountsByJoint: selectionCounts,
        reasonCounts,
        finalSuccessRate: finalEval.aggregateSuccessRate,
        minPerJointSuccessRate: finalEval.minPerJointSuccessRate,
        meanErrorNorm: finalEval.meanErrorNorm,
        perJointSuccessRates: finalPerJointSucc,
        perJointErrorNorm: finalPerJointErr,
        perJointCompetenceDeltaPp: perJointDeltaPp,
        meanCompetenceDeltaPp: meanDeltaPp,
        selectorFinalStats: intrinsic ? selector.getStats() : undefined,
      },
    };
  };

  const uniformRes = runArm(false);
  const intrinsicRes = runArm(true);

  return {
    methodology: 'real_coupled_rapier_ppo_ablation',
    seed,
    rounds,
    episodesPerRound,
    totalTrainingEpisodesPerArm: rounds * episodesPerRound,
    horizonSteps,
    evalEpisodesCount: evalSpecs.length,
    initialEval: {
      aggregateSuccessRate: initEval.aggregateSuccessRate,
      minPerJointSuccessRate: initEval.minPerJointSuccessRate,
      meanErrorNorm: initEval.meanErrorNorm,
      perJointSuccessRates: initPerJointSucc,
      perJointErrorNorm: initPerJointErr,
    },
    uniformArm: uniformRes.arm,
    intrinsicArm: intrinsicRes.arm,
    intrinsicVsUniformSuccessGainPp:
      (intrinsicRes.arm.finalSuccessRate - uniformRes.arm.finalSuccessRate) * 100,
    intrinsicVsUniformMinJointGainPp:
      (intrinsicRes.arm.minPerJointSuccessRate - uniformRes.arm.minPerJointSuccessRate) * 100,
    intrinsicVsUniformMaeDelta:
      intrinsicRes.arm.meanErrorNorm - uniformRes.arm.meanErrorNorm,
    uniformWeakJointShare: uniformRes.weakShare,
    intrinsicWeakJointShare: intrinsicRes.weakShare,
    weakJointFocusGainPct:
      ((intrinsicRes.weakShare - uniformRes.weakShare) /
        Math.max(1e-6, uniformRes.weakShare)) *
      100,
    weakJointIds,
  };
}
