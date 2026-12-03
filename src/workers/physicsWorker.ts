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
  RecurrentWorldModel,
  WorldModelActionSelector,
} from '../learning/recurrentWorldModel.ts';
import {
  RecurrentS0Policy,
  type CurriculumGateStatus,
} from '../learning/s0GoalBabblingLearner.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  OOD_DOMAIN_CONFIG,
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
}

export interface IntrinsicRuntimeInfo {
  targetJointIndex: number;
  targetJointId: string;
  targetRad: number;
  selectionReason: IntrinsicExperimentChoice['reason'] | 'initial_home';
  priorityScore: number;
  currentErrorNorm: number;
  episodeProgressPct: number;
  topWeakJoints: Array<{
    jointId: string;
    competence: number;
    uncertainty: number;
    selectionCount: number;
  }>;
}

export interface MpcRuntimeInfo {
  bestCost: number;
  zeroActionCost: number;
  predictedUncertainty: number;
}

export interface WorkerTelemetryFrame {
  snapshot: EgoStateSnapshot;
  delayedSensor: PolicySensorPacket;
  actionRecord: ActionPipelineRecord;
  worldModelPred: WorldModelStepTelemetry;
  intrinsicInfo: IntrinsicRuntimeInfo | null;
  selectorJointStats: JointLearningStat[];
  mpcInfo: MpcRuntimeInfo | null;
  curriculumGate: CurriculumGateStatus | null;
  domainLabel: string;
  isOodDomain: boolean;
  bundleLoaded: boolean;
  bundleRunId: string | null;
}

export type WorkerInboundMessage =
  | {type: 'init'; rigOrigin: Vec3Tuple; orbPos: Vec3Tuple}
  | {type: 'setMode'; mode: PolicyMode}
  | {type: 'setGainScale'; gainScale: number}
  | {type: 'setDomainMode'; ood: boolean}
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

let rigOrigin: Vec3Tuple = {x: 0, y: 0, z: -1.35};
let orbInitialPos: Vec3Tuple = {x: -0.36, y: 1.14, z: -1.04};

let env: RapierUpperBodyEnv | null = null;
let envCfClone: RapierUpperBodyEnv | null = null;
let timerId: number | null = null;

let policyMode: PolicyMode = 'babbling';
let gainScale = 1.0;
let isOodDomain = false;

let lastPolicySensor: PolicySensorPacket | null = null;
let lastSensor39: Float32Array | null = null;

// Learned S0 policy + Intrinsic Goal Selector runtime state
let s0Policy: RecurrentS0Policy | null = null;
let s0Hidden = new Float64Array(1);
let s0GoalJoint = 0;
let s0GoalTargetRad = VIVI_JOINTS[0].homeRad;
let s0GoalReason: IntrinsicRuntimeInfo['selectionReason'] = 'initial_home';
let s0GoalPriorityScore = 1.0;
let s0GoalStep = 0;
let s0MinErrNorm = 1;
let s0EffortSum = 0;
const intrinsicSelector = new IntrinsicGoalSelector();
const selectorRng = new SeededRng(707);

// Learned Recurrent World Model + MPC runtime state
let worldModel: RecurrentWorldModel | null = null;
let wmHidden = new Float64Array(1);
let wmStepCount = 0;
let wmModelMseEma = 0;
let wmPersistMseEma = 0;

const wmActionSelector = new WorldModelActionSelector();
let curriculumGate: CurriculumGateStatus | null = null;
let loadedBundleRunId: string | null = null;

function initS0Goal(useSelector = true): void {
  if (useSelector) {
    const currentQpos = lastPolicySensor?.qpos ?? VIVI_JOINTS.map((j) => j.homeRad);
    const picked = intrinsicSelector.selectNextExperiment(selectorRng, currentQpos);
    s0GoalJoint = picked.jointIndex;
    s0GoalTargetRad = picked.goalRad;
    s0GoalReason = picked.reason;
    s0GoalPriorityScore = picked.priorityScore;
  } else {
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

function resetWorldModelState(): void {
  if (worldModel) {
    wmHidden = new Float64Array(worldModel.hiddenDim);
  }
  wmStepCount = 0;
  wmModelMseEma = 0;
  wmPersistMseEma = 0;
}

function seedIntrinsicSelectorFromGate(
  gate: CurriculumGateStatus,
  perJointSuccessRates?: readonly number[],
): void {
  const recs: JointLearningStat[] = intrinsicSelector.getStats();
  const initialComp = recs.map((_, idx) => {
    const succ = perJointSuccessRates?.[idx] ?? gate.aggregateSuccessRate;
    return clamp(succ, 0.05, 0.99);
  });
  intrinsicSelector.seedInitialCompetence(initialComp);
}

async function initWorkerPhysics(): Promise<void> {
  env = new RapierUpperBodyEnv(rigOrigin);
  envCfClone = new RapierUpperBodyEnv(rigOrigin);
  await env.init();
  await envCfClone.init();

  const initRes = env.reset(101, {
    orbPos: orbInitialPos,
    domainConfig: isOodDomain ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG,
  });
  lastPolicySensor = initRes.policySensor;
  lastSensor39 = packSensorPacket39D(initRes.policySensor);
  initS0Goal(false);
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
      currentErrorNorm: errNorm,
      episodeProgressPct: (s0GoalStep / S0_EPISODE_STEPS) * 100,
      topWeakJoints: ranked,
    };
  } else if (policyMode === 'mpc_wm' && worldModel) {
    const goal = computePolicyTargets({
      mode: 'reach',
      simTimeSec: snapPrev.simTimeSec,
      rigOrigin,
      orbPos: orbPosNow,
      audioCuePos: snapPrev.audioCuePos,
      audioCueEnergy: snapPrev.audioCueEnergy,
      touch: snapPrev.touchSmoothed,
    });
    // Use active subset (neck + reaching arm(s)) for responsive 50 Hz closed-loop MPC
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
  } else {
    const fallbackMode =
      policyMode === 'learned_s0' || policyMode === 'mpc_wm' ? 'home' : policyMode;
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

  // Evaluate world-model prediction for transition (preSensor39, appliedActionNorm) -> nextSensor39
  let worldModelPred: WorldModelStepTelemetry;
  if (worldModel) {
    const fwd = worldModel.forwardStep(
      preSensor39,
      stepRes.actionRecord.appliedActionNorm,
      wmHidden,
    );
    wmHidden = fwd.hNext;

    let mSq = 0;
    let pSq = 0;
    for (let i = 0; i < 36; i++) {
      const me = fwd.predNext36[i] - nextSensor39[i];
      const pe = preSensor39[i] - nextSensor39[i];
      mSq += me * me;
      pSq += pe * pe;
    }
    const stepMse = mSq / 36;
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
    intrinsicInfo,
    selectorJointStats: intrinsicSelector.getStats(),
    mpcInfo,
    curriculumGate,
    domainLabel: isOodDomain ? OOD_DOMAIN_CONFIG.label : NOMINAL_DOMAIN_CONFIG.label,
    isOodDomain,
    bundleLoaded: Boolean(s0Policy && worldModel),
    bundleRunId: loadedBundleRunId,
  };

  self.postMessage({type: 'snapshot', frame} satisfies WorkerOutboundMessage);
}

function runSingleCounterfactualProbe(jointIndex: number): CounterfactualInterventionTrial | null {
  if (!env || !envCfClone || !worldModel) return null;

  const j = clamp(Math.round(jointIndex), 0, DOF_COUNT - 1);
  // Save live state first so user's ongoing simulation isn't interrupted!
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

  // Restore live environment cleanly so user simulation picks up seamlessly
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
      curriculumGate = msg.bundle.curriculumGate;
      loadedBundleRunId = msg.bundle.runId;
      seedIntrinsicSelectorFromGate(curriculumGate, msg.bundle.perJointSuccessRates);
      initS0Goal(true);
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
    }
  } else if (msg.type === 'setGainScale') {
    gainScale = clamp(msg.gainScale, 0.25, 2.2);
  } else if (msg.type === 'setDomainMode') {
    isOodDomain = msg.ood;
    const res = env.reset(202 + (isOodDomain ? 100 : 0), {
      orbPos: orbInitialPos,
      domainConfig: isOodDomain ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG,
    });
    lastPolicySensor = res.policySensor;
    lastSensor39 = packSensorPacket39D(res.policySensor);
    initS0Goal(true);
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
      domainConfig: isOodDomain ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG,
    });
    lastPolicySensor = res.policySensor;
    lastSensor39 = packSensorPacket39D(res.policySensor);
    initS0Goal(true);
    resetWorldModelState();
  }
};
