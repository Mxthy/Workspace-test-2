import type {
  BrowserRuntimeBundle,
  CounterfactualInterventionTrial,
} from '../experiments/runBundle.ts';
import {
  IntrinsicGoalSelector,
  type IntrinsicExperimentChoice,
  type JointLearningStat,
} from '../learning/intrinsicSelector.ts';
import {
  buildIntrinsicReasonText,
  decomposePredictiveSubmodels,
  type PredictiveLoopTraceEntry,
  type PredictiveSubmodelDecomposition,
} from '../learning/predictiveDiagnostics.ts';
import {
  RecurrentWorldModel,
  WorldModelActionSelector,
} from '../learning/recurrentWorldModel.ts';
import {
  RecurrentS0Policy,
  type CurriculumGateStatus,
} from '../learning/s0GoalBabblingLearner.ts';
import {
  RecurrentS1Policy,
  getS1GroupMask,
  type S1CurriculumGateStatus,
  type S1GroupId,
} from '../learning/s1CoordinatedLearner.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  OOD_DOMAIN_CONFIG,
  type DomainRandomizationConfig,
} from '../physics/environmentInterface.ts';
import {RapierUpperBodyEnv} from '../physics/rapierEnvironment.ts';
import {
  SeededRng,
  packSensorPacket39D,
  type PolicySensorPacket,
} from '../sim/sensorPipeline.ts';
import {
  DOF_COUNT,
  VIVI_JOINTS,
  clamp,
  computePolicyTargets,
  type ActionPipelineRecord,
  type EgoStateSnapshot,
  type PolicyMode,
  type Vec3Tuple,
} from '../sim/viviContract.ts';

export interface WorldModelStepTelemetry {
  predQpos12: number[];
  predQvel12: number[];
  predTouch6: number[];
  oneStepMse: number;
  persistenceMse: number;
  gainVsPersistencePct: number;
  logUncertainty: number;
  stepCount: number;
  modelSource: 'trained_gru_bundle' | 'unloaded_fallback';
  submodels: PredictiveSubmodelDecomposition | null;
  sharedLatentNorm: number;
}

export interface IntrinsicRuntimeInfo {
  targetJointIndex: number;
  targetJointId: string;
  targetRad: number;
  selectionReason: IntrinsicExperimentChoice['reason'] | 'initial_home';
  priorityScore: number;
  competenceGap: number;
  learningProgress: number;
  normalizedUncertainty: number;
  effortPenalty: number;
  seedingSource: 'default_uniform_prior' | 'calibration_split';
  currentErrorNorm: number;
  episodeProgressPct: number;
  topWeakJoints: Array<{
    jointId: string;
    competence: number;
    uncertainty: number;
    selectionCount: number;
  }>;
}

export interface S1RuntimeInfo {
  groupId: S1GroupId;
  activeJointIds: string[];
  meanActiveErrorNorm: number;
  episodeProgressPct: number;
}

export interface MpcRuntimeInfo {
  status: 'active_id' | 'blocked_unvalidated_ood' | 'experimental_ood_probe';
  bestCost: number;
  zeroActionCost: number;
  predictedUncertainty: number;
  reason?: string;
}

export interface WorkerTelemetryFrame {
  snapshot: EgoStateSnapshot;
  delayedSensor: PolicySensorPacket;
  actionRecord: ActionPipelineRecord;
  worldModelPred: WorldModelStepTelemetry;
  predictiveTrace: PredictiveLoopTraceEntry | null;
  intrinsicInfo: IntrinsicRuntimeInfo | null;
  s1Info: S1RuntimeInfo | null;
  selectorJointStats: JointLearningStat[];
  mpcInfo: MpcRuntimeInfo | null;
  curriculumGate: CurriculumGateStatus | null;
  s1CurriculumGate: S1CurriculumGateStatus | null;
  domainConfig: DomainRandomizationConfig;
  domainLabel: string;
  isOodDomain: boolean;
  worldModelOodValidated: boolean;
  experimentalOodMpc: boolean;
  bundleLoaded: boolean;
  bundleRunId: string | null;
}

export type WorkerInboundMessage =
  | {type: 'init'; rigOrigin: Vec3Tuple; orbPos: Vec3Tuple}
  | {type: 'setMode'; mode: PolicyMode}
  | {type: 'setGainScale'; gainScale: number}
  | {type: 'setDomainMode'; ood: boolean}
  | {type: 'setCustomDomainConfig'; config: Partial<DomainRandomizationConfig>; isOod: boolean}
  | {type: 'setExperimentalOodMpc'; enabled: boolean}
  | {type: 'loadBundle'; bundle: BrowserRuntimeBundle}
  | {type: 'setOrbTarget'; pos: Vec3Tuple; grabbed: boolean}
  | {type: 'pulseContact'; zoneIndex: number}
  | {type: 'perturbArm'; side: 'left' | 'right'}
  | {type: 'triggerAudio'; pos: Vec3Tuple}
  | {type: 'runCounterfactualTest'; jointIndex?: number}
  | {type: 'reset'};

export type WorkerOutboundMessage =
  | {type: 'ready'}
  | {type: 'error'; message: string}
  | {type: 'snapshot'; frame: WorkerTelemetryFrame}
  | {type: 'counterfactualResult'; trial: CounterfactualInterventionTrial};

const FIXED_DT = 0.02; // 50 Hz coupled physics & motor control
const S0_EPISODE_STEPS = 42;
const S1_EPISODE_STEPS = 48;

let rigOrigin: Vec3Tuple = {x: 0, y: 0, z: -1.35};
let orbInitialPos: Vec3Tuple = {x: -0.36, y: 1.14, z: -1.04};

let env: RapierUpperBodyEnv | null = null;
let envCfClone: RapierUpperBodyEnv | null = null;
let timerId: number | null = null;

let policyMode: PolicyMode = 'babbling';
let gainScale = 1.0;
let isOodDomain = false;
let activeDomainConfig: DomainRandomizationConfig = {...NOMINAL_DOMAIN_CONFIG};
let worldModelOodValidated = false;
let experimentalOodMpc = false;

let lastPolicySensor: PolicySensorPacket | null = null;
let lastSensor39: Float32Array | null = null;

// Learned S0 policy + Intrinsic Goal Selector runtime state
let s0Policy: RecurrentS0Policy | null = null;
let s0Hidden = new Float64Array(1);
let s0GoalJoint = 0;
let s0GoalTargetRad = VIVI_JOINTS[0].homeRad;
let s0GoalChoice: IntrinsicExperimentChoice | null = null;
let s0GoalReason: IntrinsicRuntimeInfo['selectionReason'] = 'initial_home';
let s0GoalPriorityScore = 1.0;
let s0GoalStep = 0;
let s0MinErrNorm = 1;
let s0EffortSum = 0;
const intrinsicSelector = new IntrinsicGoalSelector();
const selectorRng = new SeededRng(707);

// Learned S1 multi-joint policy runtime state
let s1Policy: RecurrentS1Policy | null = null;
let s1Hidden = new Float64Array(24);
let s1GroupIndex = 0;
const S1_GROUPS: readonly S1GroupId[] = ['left_arm_reach', 'right_arm_reach', 'bimanual_gaze'];
let s1GoalQpos = VIVI_JOINTS.map((j) => j.homeRad);
let s1GoalStep = 0;

// Learned Recurrent World Model + MPC runtime state
let worldModel: RecurrentWorldModel | null = null;
let wmHidden = new Float64Array(1);
let wmAblHidden = new Float64Array(1);
let wmStepCount = 0;
let wmModelMseEma = 0;
let wmPersistMseEma = 0;

const wmActionSelector = new WorldModelActionSelector();
let curriculumGate: CurriculumGateStatus | null = null;
let s1CurriculumGate: S1CurriculumGateStatus | null = null;
let loadedBundleRunId: string | null = null;

function initS0Goal(useSelector = true): void {
  if (useSelector) {
    const currentQpos = lastPolicySensor?.qpos ?? VIVI_JOINTS.map((j) => j.homeRad);
    const picked = intrinsicSelector.selectNextExperiment(selectorRng, currentQpos, 'intrinsic');
    s0GoalChoice = picked;
    s0GoalJoint = picked.jointIndex;
    s0GoalTargetRad = picked.goalRad;
    s0GoalReason = picked.reason;
    s0GoalPriorityScore = picked.priorityScore;
  } else {
    s0GoalChoice = null;
    s0GoalJoint = 0;
    s0GoalTargetRad = VIVI_JOINTS[0].homeRad;
    s0GoalReason = 'initial_home';
    s0GoalPriorityScore = 1.0;
  }
  s0GoalStep = 0;
  s0MinErrNorm = 1;
  s0EffortSum = 0;
  if (s0Policy) {
    s0Hidden = new Float64Array(s0Policy.hiddenDim);
  }
}

function initS1Goal(): void {
  const groupId = S1_GROUPS[s1GroupIndex % S1_GROUPS.length];
  s1GroupIndex++;
  const mask = getS1GroupMask(groupId);
  const current = lastPolicySensor?.qpos ?? VIVI_JOINTS.map((j) => j.homeRad);
  s1GoalQpos = VIVI_JOINTS.map((spec, j) => {
    if (!mask[j]) return current[j] ?? spec.homeRad;
    const span = spec.maxRad - spec.minRad;
    const delta = selectorRng.uniform(0.18, 0.32) * span * (selectorRng.next() < 0.5 ? 1 : -1);
    return clamp(spec.homeRad + delta, spec.minRad + 0.08 * span, spec.maxRad - 0.08 * span);
  });
  s1GoalStep = 0;
  if (s1Policy) {
    s1Hidden = new Float64Array(s1Policy.hiddenDim);
  }
}

function resetWorldModelState(): void {
  if (worldModel) {
    wmHidden = new Float64Array(worldModel.hiddenDim);
    wmAblHidden = new Float64Array(worldModel.hiddenDim);
  }
  wmStepCount = 0;
  wmModelMseEma = 0;
  wmPersistMseEma = 0;
}

/**
 * Seeds IntrinsicGoalSelector strictly from Split A calibration rates (never holdout rates!).
 * Falls back cleanly to a uniform 0.25 prior if no calibration rates are present.
 */
function seedIntrinsicSelectorCleanly(bundle: BrowserRuntimeBundle): void {
  if (
    Array.isArray(bundle.calibrationPerJointSuccessRates) &&
    bundle.calibrationPerJointSuccessRates.length === DOF_COUNT
  ) {
    intrinsicSelector.seedInitialCompetence(
      bundle.calibrationPerJointSuccessRates,
      bundle.calibrationPerJointErrorNorm,
      'calibration_split',
    );
  } else {
    intrinsicSelector.seedInitialCompetence(
      new Array<number>(DOF_COUNT).fill(0.25),
      new Array<number>(DOF_COUNT).fill(0.05),
      'default_uniform_prior',
    );
  }
}

async function initWorkerPhysics(): Promise<void> {
  env = new RapierUpperBodyEnv(rigOrigin);
  envCfClone = new RapierUpperBodyEnv(rigOrigin);
  await env.init();
  await envCfClone.init();

  const initRes = env.reset(101, {
    orbPos: orbInitialPos,
    domainConfig: activeDomainConfig,
  });
  lastPolicySensor = initRes.policySensor;
  lastSensor39 = packSensorPacket39D(initRes.policySensor);
  initS0Goal(false);
  initS1Goal();
  resetWorldModelState();
}

function stepSimulation(): void {
  if (!env || !lastPolicySensor || !lastSensor39) return;
  const startMs = performance.now();

  const homeTargets = VIVI_JOINTS.map((j) => j.homeRad);
  const preSensor = lastPolicySensor;
  const preSensor39 = lastSensor39;
  const snapPrev = env.exportStateSnapshot();
  const orbPosNow = snapPrev.bodies.orb?.translation ?? orbInitialPos;

  let mpcInfo: MpcRuntimeInfo | null = null;
  let intrinsicInfo: IntrinsicRuntimeInfo | null = null;
  let s1Info: S1RuntimeInfo | null = null;

  let stepRes;
  if (policyMode === 'learned_s0' && s0Policy) {
    if (s0GoalStep >= S0_EPISODE_STEPS) {
      const success = s0MinErrNorm <= 0.16;
      const modelMseEstimate = worldModel ? wmModelMseEma : s0MinErrNorm * 0.05;
      intrinsicSelector.observeOutcome(
        s0GoalJoint,
        success,
        modelMseEstimate,
        s0EffortSum / S0_EPISODE_STEPS,
      );
      initS0Goal(true);
    }

    const mask = new Array<boolean>(DOF_COUNT).fill(false);
    mask[s0GoalJoint] = true;
    const {torqueNorm, hNext} = s0Policy.selectAction(
      preSensor,
      s0GoalJoint,
      s0GoalTargetRad,
      s0Hidden,
    );
    s0Hidden = hNext;

    stepRes = env.step({
      commandMode: 'torque_norm',
      values: torqueNorm,
      activeJointMask: mask,
      holdReferenceRad: homeTargets,
      gainScale,
    });

    const spec = VIVI_JOINTS[s0GoalJoint];
    const span = Math.max(0.2, spec.maxRad - spec.minRad);
    const errNorm = Math.abs(stepRes.policySensor.qpos[s0GoalJoint] - s0GoalTargetRad) / span;
    if (errNorm < s0MinErrNorm) s0MinErrNorm = errNorm;
    s0EffortSum += Math.abs(stepRes.actionRecord.appliedActionNorm[s0GoalJoint]);
    s0GoalStep++;

    const stat = intrinsicSelector.getStats()[s0GoalJoint];
    const ranked = [...intrinsicSelector.getStats()]
      .sort((a, b) => a.competenceFastEma - b.competenceFastEma)
      .slice(0, 3)
      .map((r) => ({
        jointId: r.jointId,
        competence: r.competenceFastEma,
        uncertainty: r.modelUncertainty,
        selectionCount: r.trials,
      }));
    intrinsicInfo = {
      targetJointIndex: s0GoalJoint,
      targetJointId: spec.id,
      targetRad: s0GoalTargetRad,
      selectionReason: s0GoalReason,
      priorityScore: s0GoalPriorityScore,
      competenceGap: s0GoalChoice?.competenceGap ?? 1 - (stat?.competenceFastEma ?? 0.25),
      learningProgress: s0GoalChoice?.learningProgress ?? stat?.learningProgress ?? 0,
      normalizedUncertainty: s0GoalChoice?.normalizedUncertainty ?? 0,
      effortPenalty: s0GoalChoice?.effortPenalty ?? 0,
      seedingSource: intrinsicSelector.getSeedingSource(),
      currentErrorNorm: errNorm,
      episodeProgressPct: (s0GoalStep / S0_EPISODE_STEPS) * 100,
      topWeakJoints: ranked,
    };
  } else if (policyMode === 'learned_s1' && s1Policy) {
    if (s1GoalStep >= S1_EPISODE_STEPS) {
      initS1Goal();
    }
    const groupId = S1_GROUPS[(s1GroupIndex - 1 + S1_GROUPS.length) % S1_GROUPS.length];
    const mask = getS1GroupMask(groupId);
    const {torqueNorm, hNext} = s1Policy.selectAction(preSensor, s1GoalQpos, mask, s1Hidden);
    s1Hidden.set(hNext);

    stepRes = env.step({
      commandMode: 'torque_norm',
      values: torqueNorm,
      activeJointMask: mask,
      holdReferenceRad: homeTargets,
      gainScale,
    });
    s1GoalStep++;

    const activeJointIds: string[] = [];
    let errSum = 0;
    for (let j = 0; j < DOF_COUNT; j++) {
      if (!mask[j]) continue;
      activeJointIds.push(VIVI_JOINTS[j].id);
      const span = VIVI_JOINTS[j].maxRad - VIVI_JOINTS[j].minRad;
      errSum += Math.abs(stepRes.policySensor.qpos[j] - s1GoalQpos[j]) / span;
    }
    s1Info = {
      groupId,
      activeJointIds,
      meanActiveErrorNorm: errSum / Math.max(1, activeJointIds.length),
      episodeProgressPct: (s1GoalStep / S1_EPISODE_STEPS) * 100,
    };
  } else if (policyMode === 'mpc_wm' && worldModel) {
    if (isOodDomain && !worldModelOodValidated && !experimentalOodMpc) {
      mpcInfo = {
        status: 'blocked_unvalidated_ood',
        bestCost: 0,
        zeroActionCost: 0,
        predictedUncertainty: 0,
        reason:
          'WM-MPC blocked on OOD domain because World Model failed OOD gate. Enable Experimental OOD Probe to override.',
      };
      stepRes = env.step({
        commandMode: 'position_rad',
        values: homeTargets,
        gainScale,
      });
    } else {
      const goal = computePolicyTargets({
        mode: 'reach',
        simTimeSec: snapPrev.simTimeSec,
        rigOrigin,
        orbPos: orbPosNow,
        audioCuePos: snapPrev.audioCuePos,
        audioCueEnergy: snapPrev.audioCueEnergy,
        touch: snapPrev.touchSmoothed,
      });
      const orbDx = orbPosNow.x - rigOrigin.x;
      const activeMask = new Array<boolean>(DOF_COUNT).fill(false);
      activeMask[0] = true;
      activeMask[1] = true;
      if (orbDx <= 0.12) {
        activeMask[2] = true;
        activeMask[3] = true;
        activeMask[5] = true;
      }
      if (orbDx >= -0.12) {
        activeMask[7] = true;
        activeMask[8] = true;
        activeMask[10] = true;
      }

      const mpc = wmActionSelector.selectAction(
        worldModel,
        wmHidden,
        preSensor,
        goal.targets,
        activeMask,
      );
      mpcInfo = {
        status: isOodDomain ? 'experimental_ood_probe' : 'active_id',
        bestCost: mpc.predictedBestCost,
        zeroActionCost: mpc.predictedZeroActionCost,
        predictedUncertainty: mpc.predictedUncertainty,
      };

      stepRes = env.step({
        commandMode: 'torque_norm',
        values: mpc.selectedTorqueNorm,
        activeJointMask: activeMask,
        holdReferenceRad: homeTargets,
        gainScale,
      });
    }
  } else {
    const fallbackMode =
      policyMode === 'learned_s0' || policyMode === 'learned_s1' || policyMode === 'mpc_wm'
        ? 'home'
        : policyMode;
    const {targets, activeJointIndex} = computePolicyTargets({
      mode: fallbackMode,
      simTimeSec: snapPrev.simTimeSec,
      rigOrigin,
      orbPos: orbPosNow,
      audioCuePos: snapPrev.audioCuePos,
      audioCueEnergy: snapPrev.audioCueEnergy,
      touch: snapPrev.touchSmoothed,
    });

    stepRes = env.step({
      commandMode: 'position_rad',
      values: targets,
      gainScale,
    });
    stepRes.snapshot.activeJointIndex = activeJointIndex;
  }

  if (policyMode === 'learned_s0') {
    stepRes.snapshot.activeJointIndex = s0GoalJoint;
  }

  const nextSensor = stepRes.policySensor;
  const nextSensor39 = packSensorPacket39D(nextSensor);

  const focusedJoint =
    policyMode === 'learned_s0'
      ? s0GoalJoint
      : stepRes.snapshot.activeJointIndex >= 0
        ? stepRes.snapshot.activeJointIndex
        : 2;

  let worldModelPred: WorldModelStepTelemetry;
  let predictiveTrace: PredictiveLoopTraceEntry | null = null;

  if (worldModel) {
    const diagRes = decomposePredictiveSubmodels(
      worldModel,
      preSensor39,
      stepRes.actionRecord.appliedActionNorm,
      nextSensor39,
      wmHidden,
      wmAblHidden,
    );
    const fwd = diagRes.fwdAction;
    wmHidden = fwd.hNext;
    wmAblHidden = diagRes.fwdZero.hNext;

    let pSq = 0;
    for (let i = 0; i < 36; i++) {
      const pe = preSensor39[i] - nextSensor39[i];
      pSq += pe * pe;
    }
    const stepMse = diagRes.decomposition.totalPredictionMse;
    const stepPers = pSq / 36;
    const alpha = wmStepCount < 15 ? 0.25 : 0.04;
    wmModelMseEma = wmStepCount === 0 ? stepMse : wmModelMseEma * (1 - alpha) + stepMse * alpha;
    wmPersistMseEma =
      wmStepCount === 0 ? stepPers : wmPersistMseEma * (1 - alpha) + stepPers * alpha;
    wmStepCount++;

    const predQpos12 = new Array<number>(DOF_COUNT);
    const predQvel12 = new Array<number>(DOF_COUNT);
    const predTouch6 = new Array<number>(6);
    for (let i = 0; i < DOF_COUNT; i++) {
      predQpos12[i] = fwd.predNext36[i];
      predQvel12[i] = fwd.predNext36[DOF_COUNT + i] / 0.2;
    }
    for (let i = 0; i < 6; i++) {
      predTouch6[i] = clamp(fwd.predNext36[30 + i], 0, 1);
    }

    worldModelPred = {
      predQpos12,
      predQvel12,
      predTouch6,
      oneStepMse: wmModelMseEma,
      persistenceMse: wmPersistMseEma,
      gainVsPersistencePct:
        wmPersistMseEma > 1e-9
          ? ((wmPersistMseEma - wmModelMseEma) / wmPersistMseEma) * 100
          : 0,
      logUncertainty: fwd.logUncertainty,
      stepCount: wmStepCount,
      modelSource: 'trained_gru_bundle',
      submodels: diagRes.decomposition,
      sharedLatentNorm: diagRes.sharedLatentNorm,
    };

    const predUnc = Math.exp(fwd.logUncertainty);
    predictiveTrace = {
      step: stepRes.snapshot.stepCount,
      simTimeSec: stepRes.snapshot.simTimeSec,
      domainLabel: activeDomainConfig.label,
      jointId: VIVI_JOINTS[focusedJoint].id,
      observedQ: preSensor.qpos[focusedJoint],
      requestedAction: stepRes.actionRecord.requestedAction[focusedJoint],
      appliedAction: stepRes.actionRecord.appliedActionNorm[focusedJoint],
      predictedQ: fwd.predNext36[focusedJoint],
      actualNextQ: nextSensor39[focusedJoint],
      bodyErrorMse: diagRes.decomposition.bodyModelMse,
      physicsErrorMse: diagRes.decomposition.physicsContactMse,
      totalErrorMse: diagRes.decomposition.totalPredictionMse,
      predictedUncertainty: predUnc,
      uncertaintyCalRatio: predUnc / Math.max(1e-7, diagRes.decomposition.totalPredictionMse),
      selfAttributionShare: diagRes.decomposition.selfAttributionShare,
      externalDisturbance: diagRes.decomposition.likelyExternalDisturbance,
      sharedLatentNorm: diagRes.sharedLatentNorm,
      modelUpdateNote:
        policyMode === 'learned_s0' || policyMode === 'learned_s1'
          ? 'Frozen checkpoint inference (GRU h_t updated; weights fixed)'
          : 'Shadow GRU evaluation (weights fixed)',
      intrinsicGoalReason: buildIntrinsicReasonText(s0GoalChoice),
    };
  } else {
    worldModelPred = {
      predQpos12: [...nextSensor.qpos],
      predQvel12: [...nextSensor.qvel],
      predTouch6: [...nextSensor.touchReal],
      oneStepMse: 0,
      persistenceMse: 0,
      gainVsPersistencePct: 0,
      logUncertainty: -6,
      stepCount: 0,
      modelSource: 'unloaded_fallback',
      submodels: null,
      sharedLatentNorm: 0,
    };
  }

  lastPolicySensor = nextSensor;
  lastSensor39 = nextSensor39;
  stepRes.snapshot.workerStepMs = performance.now() - startMs;

  const frame: WorkerTelemetryFrame = {
    snapshot: stepRes.snapshot,
    delayedSensor: nextSensor,
    actionRecord: stepRes.actionRecord,
    worldModelPred,
    predictiveTrace,
    intrinsicInfo,
    s1Info,
    selectorJointStats: intrinsicSelector.getStats(),
    mpcInfo,
    curriculumGate,
    s1CurriculumGate,
    domainConfig: activeDomainConfig,
    domainLabel: activeDomainConfig.label,
    isOodDomain,
    worldModelOodValidated,
    experimentalOodMpc,
    bundleLoaded: Boolean(s0Policy && worldModel),
    bundleRunId: loadedBundleRunId,
  };

  self.postMessage({type: 'snapshot', frame} satisfies WorkerOutboundMessage);
}

function runSingleCounterfactualProbe(jointIndex: number): CounterfactualInterventionTrial | null {
  if (!env || !envCfClone || !worldModel) return null;

  const j = clamp(Math.round(jointIndex), 0, DOF_COUNT - 1);
  const savedLive = env.exportStateSnapshot();

  env.restoreStateSnapshot(savedLive);
  envCfClone.restoreStateSnapshot(savedLive);

  let hCurrA = new Float64Array(wmHidden);
  let hCurrB = new Float64Array(wmHidden);

  let sPredA = new Float32Array(lastSensor39 ?? new Float32Array(39));
  let sPredB = new Float32Array(sPredA);
  let resA = env.step({commandMode: 'torque_norm', values: new Array(DOF_COUNT).fill(0)});
  let resB = envCfClone.step({commandMode: 'torque_norm', values: new Array(DOF_COUNT).fill(0)});
  let predA36 = new Float64Array(36);
  let predB36 = new Float64Array(36);

  for (let t = 0; t < 6; t++) {
    const cmdA = new Array<number>(DOF_COUNT).fill(0);
    const cmdB = new Array<number>(DOF_COUNT).fill(0);
    cmdA[j] = 0.78;
    cmdB[j] = -0.78;
    resA = env.step({commandMode: 'torque_norm', values: cmdA});
    resB = envCfClone.step({commandMode: 'torque_norm', values: cmdB});

    const fA = worldModel.forwardStep(sPredA, resA.actionRecord.appliedActionNorm, hCurrA);
    const fB = worldModel.forwardStep(sPredB, resB.actionRecord.appliedActionNorm, hCurrB);
    hCurrA = fA.hNext;
    hCurrB = fB.hNext;
    predA36 = fA.predNext36;
    predB36 = fB.predNext36;

    const nextA = new Float32Array(sPredA);
    const nextB = new Float32Array(sPredB);
    for (let i = 0; i < 36; i++) {
      nextA[i] = predA36[i];
      nextB[i] = predB36[i];
    }
    sPredA = nextA;
    sPredB = nextB;
  }

  const realA = packSensorPacket39D(resA.policySensor);
  const realB = packSensorPacket39D(resB.policySensor);

  env.restoreStateSnapshot(savedLive);

  let physSq = 0;
  let predSq = 0;
  let dot = 0;
  let errSq = 0;
  for (let i = 0; i < 30; i++) {
    const dp = realA[i] - realB[i];
    const dd = predA36[i] - predB36[i];
    physSq += dp * dp;
    predSq += dd * dd;
    dot += dp * dd;
    const e = dd - dp;
    errSq += e * e;
  }
  const physL2 = Math.sqrt(physSq);
  const predL2 = Math.sqrt(predSq);

  return {
    jointIndex: j,
    jointId: VIVI_JOINTS[j].id,
    seed: savedLive.stepCount,
    physicalDeltaL2: physL2,
    predictedDeltaL2: predL2,
    cosineSimilarity: physL2 > 1e-8 && predL2 > 1e-8 ? dot / (physL2 * predL2) : 0,
    predictionMse: errSq / 30,
    persistenceMse: physSq / 30,
  };
}

self.onmessage = async (event: MessageEvent<WorkerInboundMessage>) => {
  const msg = event.data;
  if (msg.type === 'init') {
    try {
      rigOrigin = {...msg.rigOrigin};
      orbInitialPos = {...msg.orbPos};
      await initWorkerPhysics();
      if (timerId !== null) clearInterval(timerId);
      timerId = self.setInterval(stepSimulation, FIXED_DT * 1000);
      self.postMessage({type: 'ready'} satisfies WorkerOutboundMessage);
    } catch (error) {
      self.postMessage({
        type: 'error',
        message: error instanceof Error ? error.message : String(error),
      } satisfies WorkerOutboundMessage);
    }
    return;
  }

  if (msg.type === 'loadBundle') {
    try {
      s0Policy = RecurrentS0Policy.fromJSON(msg.bundle.s0Policy);
      worldModel = RecurrentWorldModel.fromJSON(msg.bundle.worldModel);
      s1Policy = msg.bundle.s1Policy ? RecurrentS1Policy.fromJSON(msg.bundle.s1Policy) : null;
      curriculumGate = msg.bundle.curriculumGate;
      s1CurriculumGate = msg.bundle.s1CurriculumGate ?? null;
      worldModelOodValidated = msg.bundle.worldModelSuitability?.ood?.validated ?? false;
      loadedBundleRunId = msg.bundle.runId;
      seedIntrinsicSelectorCleanly(msg.bundle);
      initS0Goal(true);
      initS1Goal();
      resetWorldModelState();
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      } satisfies WorkerOutboundMessage);
    }
    return;
  }

  if (!env) return;

  if (msg.type === 'setMode') {
    policyMode = msg.mode;
    if (policyMode === 'learned_s0') {
      initS0Goal(true);
    } else if (policyMode === 'learned_s1') {
      initS1Goal();
    }
  } else if (msg.type === 'setGainScale') {
    gainScale = clamp(msg.gainScale, 0.25, 2.2);
  } else if (msg.type === 'setExperimentalOodMpc') {
    experimentalOodMpc = msg.enabled;
  } else if (msg.type === 'setDomainMode') {
    isOodDomain = msg.ood;
    activeDomainConfig = isOodDomain ? {...OOD_DOMAIN_CONFIG} : {...NOMINAL_DOMAIN_CONFIG};
    const res = env.reset(202 + (isOodDomain ? 100 : 0), {
      orbPos: orbInitialPos,
      domainConfig: activeDomainConfig,
    });
    lastPolicySensor = res.policySensor;
    lastSensor39 = packSensorPacket39D(res.policySensor);
    initS0Goal(true);
    initS1Goal();
    resetWorldModelState();
  } else if (msg.type === 'setCustomDomainConfig') {
    isOodDomain = msg.isOod;
    activeDomainConfig = {
      ...(isOodDomain ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG),
      ...msg.config,
    };
    const res = env.reset(303 + (isOodDomain ? 100 : 0), {
      orbPos: orbInitialPos,
      domainConfig: activeDomainConfig,
    });
    lastPolicySensor = res.policySensor;
    lastSensor39 = packSensorPacket39D(res.policySensor);
    initS0Goal(true);
    initS1Goal();
    resetWorldModelState();
  } else if (msg.type === 'setOrbTarget') {
    env.setOrbTarget(msg.pos, msg.grabbed);
  } else if (msg.type === 'pulseContact') {
    env.pulseContactDiagnostic(msg.zoneIndex);
  } else if (msg.type === 'perturbArm') {
    env.perturbArm(msg.side);
  } else if (msg.type === 'triggerAudio') {
    env.triggerAudioCue(msg.pos);
  } else if (msg.type === 'runCounterfactualTest') {
    const targetJ = msg.jointIndex ?? (policyMode === 'learned_s0' ? s0GoalJoint : 4);
    const trial = runSingleCounterfactualProbe(targetJ);
    if (trial) {
      self.postMessage({type: 'counterfactualResult', trial} satisfies WorkerOutboundMessage);
    }
  } else if (msg.type === 'reset') {
    const res = env.reset(101, {
      orbPos: orbInitialPos,
      domainConfig: activeDomainConfig,
    });
    lastPolicySensor = res.policySensor;
    lastSensor39 = packSensorPacket39D(res.policySensor);
    initS0Goal(true);
    initS1Goal();
    resetWorldModelState();
  }
};
