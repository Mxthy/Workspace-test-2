import * as THREE from 'three';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import * as xb from 'xrblocks';

import {
  sha256HexBrowser,
  type BrowserRuntimeBundle,
  type CounterfactualInterventionTrial,
} from '../experiments/runBundle';
import type {JointLearningStat} from '../learning/intrinsicSelector';
import type {PredictiveLoopTraceEntry} from '../learning/predictiveDiagnostics';
import type {S1CurriculumGateStatus} from '../learning/s1CoordinatedLearner';
import type {DomainRandomizationConfig} from '../physics/environmentInterface';
import {CausalWorldModel, type CausalDiagnostics} from '../sim/causalWorldModel';
import type {PolicySensorPacket} from '../sim/sensorPipeline';
import {
  VIVI_JOINTS,
  type ActionPipelineRecord,
  type EgoStateSnapshot,
  type PolicyMode,
  type Vec3Tuple,
} from '../sim/viviContract';
import {PhysicsWorkerBridge, type WorkerStatus} from '../workers/physicsBridge';
import type {WorkerTelemetryFrame} from '../workers/physicsWorker';
import {SpatialAudioBeacon} from './SpatialAudioBeacon';
import {ViviAvatarRig} from './ViviAvatarRig';
import {
  QUEST_RUNTIME_ADAPTER_SPEC,
  type QuestRuntimeAdapterSpec,
  type VrmCalibrationReport,
} from './vrmCalibration';

const RIG_ORIGIN: Vec3Tuple = {x: 0, y: 0, z: -1.35};
const ORB_INITIAL_POS: Vec3Tuple = {x: -0.36, y: 1.14, z: -1.04};

export interface TestbedTelemetryView {
  workerStatus: WorkerStatus;
  workerError: string | null;
  mode: PolicyMode;
  gainScale: number;
  esmLearningRate: number;
  showColliders: boolean;
  isOodDomain: boolean;
  domainLabel: string;
  domainConfig: DomainRandomizationConfig | null;
  worldModelOodValidated: boolean;
  experimentalOodMpc: boolean;
  bundleLoaded: boolean;
  bundleStatusText: string;
  bundleSummary: {
    runId: string;
    holdoutSuccessRate: number;
    minPerJointSuccessRate: number;
    worldModelGainPct: number;
    counterfactualCosine: number;
    s1HoldoutSuccessRate: number | null;
    s1GateStatus: string | null;
    hasS1Policy: boolean;
  } | null;
  avatarName: string;
  vrmCalibration: VrmCalibrationReport;
  questAdapter: QuestRuntimeAdapterSpec;
  snapshot: EgoStateSnapshot | null;
  delayedSensor: PolicySensorPacket | null;
  actionRecord: ActionPipelineRecord | null;
  worldModelPred: WorkerTelemetryFrame['worldModelPred'] | null;
  predictiveTrace: PredictiveLoopTraceEntry | null;
  predictiveTraceHistory: PredictiveLoopTraceEntry[];
  intrinsicInfo: WorkerTelemetryFrame['intrinsicInfo'];
  s1Info: WorkerTelemetryFrame['s1Info'];
  selectorJointStats: JointLearningStat[];
  calibrationPerJointSuccessRates: number[] | null;
  perJointBundleSuccessRates: number[] | null;
  mpcInfo: WorkerTelemetryFrame['mpcInfo'];
  curriculumGate: WorkerTelemetryFrame['curriculumGate'];
  s1CurriculumGate: S1CurriculumGateStatus | null;
  counterfactualTrial: CounterfactualInterventionTrial | null;
  diagnostics: CausalDiagnostics | null;
}

class OrbManipulationScript extends xb.Script {
  private readonly onGrabState: (grabbed: boolean) => void;

  constructor(onGrabState: (grabbed: boolean) => void) {
    super();
    this.onGrabState = onGrabState;
  }

  onObjectManipulate(event: xb.ManipulationEvent): void {
    if (event.phase === 'start' || event.phase === 'update') {
      this.onGrabState(true);
    } else if (event.phase === 'end' || event.phase === 'cancel') {
      this.onGrabState(false);
    }
  }
}

export class ViviSpatialTestbed extends xb.Script {
  private readonly worldModel = new CausalWorldModel();
  private readonly physicsBridge: PhysicsWorkerBridge;
  private readonly rig: ViviAvatarRig;
  private readonly audioBeacon = new SpatialAudioBeacon();

  private readonly orbGroup = new THREE.Group();
  private readonly orbCoreMat: THREE.MeshStandardMaterial;
  private readonly orbStandGroup = new THREE.Group();
  private readonly targetOrbVec = new THREE.Vector3();

  private readonly isSoftwareGl: boolean;
  private readonly onTelemetry?: (view: TestbedTelemetryView) => void;

  private mode: PolicyMode = 'babbling';
  private gainScale = 1.0;
  private esmLearningRate = 0.08;
  private showColliders = false;
  private isOodDomain = false;
  private avatarName = 'Procedural DCs_Vivi_n_v01 (12-DoF)';
  private orbGrabbed = false;
  private audioToggleSide = 1;

  private loadedBundle: BrowserRuntimeBundle | null = null;
  private bundleStatusText = 'Loading S0/S1/WM RunBundle...';

  private latestFrame: WorkerTelemetryFrame | null = null;
  private latestDiag: CausalDiagnostics | null = null;
  private predictiveTraceHistory: PredictiveLoopTraceEntry[] = [];
  private experimentalOodMpc = false;

  private leftCard!: xb.UICard;
  private rightCard!: xb.UICard;
  private statusText!: xb.UIText;
  private workspaceText!: xb.UIText;
  private stateText!: xb.UIText;
  private actionText!: xb.UIText;
  private esmText!: xb.UIText;
  private needsText!: xb.UIText;
  private touchText!: xb.UIText;
  private domainButton!: xb.UIButton;
  private modeButtons!: Record<PolicyMode, xb.UIButton>;
  private uiValidated = false;
  private uiUpdateAccum = 0;

  private envTexture: THREE.Texture | null = null;
  private readonly disposables: Array<{dispose: () => void}> = [];

  constructor(
    isSoftwareGl: boolean,
    onTelemetry?: (view: TestbedTelemetryView) => void,
  ) {
    super();
    this.isSoftwareGl = isSoftwareGl;
    this.onTelemetry = onTelemetry;

    this.physicsBridge = new PhysicsWorkerBridge(() => {
      this.emitTelemetry();
    });

    this.rig = new ViviAvatarRig(isSoftwareGl);
    this.rig.position.set(RIG_ORIGIN.x, RIG_ORIGIN.y, RIG_ORIGIN.z);

    this.orbCoreMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.2,
      metalness: 0.35,
      emissive: 0x0284c7,
      emissiveIntensity: 0.55,
    });
    this.disposables.push(this.orbCoreMat);

    this.buildEnvironmentRig();
    this.buildStimulusOrb();
    this.buildSpatialCards();
  }

  private buildEnvironmentRig(): void {
    const hemi = new THREE.HemisphereLight(0xdbeafe, 0x1e293b, 2.2);
    const key = new THREE.DirectionalLight(0xfff1e0, 2.6);
    key.position.set(1.8, 3.6, 1.4);
    key.castShadow = !this.isSoftwareGl;
    if (key.castShadow) {
      key.shadow.mapSize.set(1024, 1024);
      key.shadow.camera.left = -2.2;
      key.shadow.camera.right = 2.2;
      key.shadow.camera.top = 2.5;
      key.shadow.camera.bottom = -1.5;
      key.shadow.bias = -0.0005;
    }
    const rim = new THREE.DirectionalLight(0x7dd3fc, 1.1);
    rim.position.set(-2.0, 2.2, -2.5);
    this.add(hemi, key, rim);

    const labDiscGeo = new THREE.CylinderGeometry(1.15, 1.18, 0.014, 48);
    const labDiscMat = new THREE.MeshStandardMaterial({
      color: 0x111827,
      roughness: 0.82,
      metalness: 0.25,
    });
    const labDisc = new THREE.Mesh(labDiscGeo, labDiscMat);
    labDisc.position.set(RIG_ORIGIN.x, -0.007, RIG_ORIGIN.z + 0.12);
    labDisc.receiveShadow = !this.isSoftwareGl;
    labDisc.xb = {pointerEvents: 'none'};

    const gridRingGeo = new THREE.RingGeometry(0.95, 0.97, 48);
    const gridRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.35,
      side: THREE.DoubleSide,
    });
    const gridRing = new THREE.Mesh(gridRingGeo, gridRingMat);
    gridRing.rotation.x = -Math.PI / 2;
    gridRing.position.set(RIG_ORIGIN.x, 0.003, RIG_ORIGIN.z + 0.12);
    gridRing.xb = {pointerEvents: 'none'};

    this.disposables.push(labDiscGeo, labDiscMat, gridRingGeo, gridRingMat);
    this.add(labDisc, gridRing, this.rig, this.audioBeacon);
  }

  private buildStimulusOrb(): void {
    const standGeo = new THREE.CylinderGeometry(0.11, 0.14, 1.04, 24);
    const standMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.55,
      metalness: 0.6,
    });
    const stand = new THREE.Mesh(standGeo, standMat);
    stand.position.set(ORB_INITIAL_POS.x, 0.52, ORB_INITIAL_POS.z);
    stand.receiveShadow = !this.isSoftwareGl;
    stand.xb = {pointerEvents: 'none'};

    const cupGeo = new THREE.TorusGeometry(0.08, 0.01, 10, 24);
    const cup = new THREE.Mesh(cupGeo, standMat);
    cup.rotation.x = Math.PI / 2;
    cup.position.set(ORB_INITIAL_POS.x, 1.045, ORB_INITIAL_POS.z);
    cup.xb = {pointerEvents: 'none'};

    this.orbStandGroup.add(stand, cup);
    this.disposables.push(standGeo, standMat, cupGeo);
    this.add(this.orbStandGroup);

    const sphereGeo = new THREE.SphereGeometry(0.068, 24, 18);
    const coreMesh = new THREE.Mesh(sphereGeo, this.orbCoreMat);
    coreMesh.castShadow = !this.isSoftwareGl;

    const ringGeo = new THREE.TorusGeometry(0.074, 0.007, 10, 28);
    const ringMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      roughness: 0.25,
      metalness: 0.85,
    });
    const equatorRing = new THREE.Mesh(ringGeo, ringMat);
    const meridianRing = new THREE.Mesh(ringGeo, ringMat);
    meridianRing.rotation.y = Math.PI / 2;

    this.orbGroup.name = 'Tactile Stimulus Orb';
    this.orbGroup.position.set(ORB_INITIAL_POS.x, ORB_INITIAL_POS.y, ORB_INITIAL_POS.z);
    this.orbGroup.add(coreMesh, equatorRing, meridianRing);
    this.orbGroup.xb = {manipulation: true};
    this.orbGroup.add(
      new OrbManipulationScript((grabbed) => {
        this.orbGrabbed = grabbed;
      }),
    );

    this.disposables.push(sphereGeo, ringGeo, ringMat);
    this.add(this.orbGroup);
  }

  private buildSpatialCards(): void {
    const secondaryBtnStyle = {
      flexGrow: 1,
      backgroundColor: 'rgba(226, 232, 240, 0.14)',
      color: '#f1f5f9',
      ':hover': {backgroundColor: 'rgba(226, 232, 240, 0.24)'},
    };

    this.modeButtons = {
      babbling: new xb.UIButton({
        label: 'Babbling',
        icon: 'autorenew',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('babbling'),
      }),
      learned_s0: new xb.UIButton({
        label: 'Learned S0',
        icon: 'psychology',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('learned_s0'),
      }),
      learned_s1: new xb.UIButton({
        label: 'Learned S1',
        icon: 'hub',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('learned_s1'),
      }),
      mpc_wm: new xb.UIButton({
        label: 'WM-MPC',
        icon: 'model_training',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('mpc_wm'),
      }),
      reach: new xb.UIButton({
        label: 'Reach Ref',
        icon: 'pan_tool',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('reach'),
      }),
      home: new xb.UIButton({
        label: 'Home Hold',
        icon: 'accessibility_new',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('home'),
      }),
      rest: new xb.UIButton({
        label: 'Rest',
        icon: 'bedtime',
        style: {...secondaryBtnStyle},
        onClick: () => this.setMode('rest'),
      }),
    };

    const stiffnessText = new xb.UIText({
      text: 'PD Stiffness: 1.00x',
      style: {fontSize: 18, lineHeight: 1.3, color: '#e2e8f0'},
    });
    const stiffnessSlider = new xb.UISlider({
      ariaLabel: 'PD Stiffness Gain',
      min: 0.3,
      max: 2.0,
      step: 0.05,
      value: 1.0,
      style: {width: '100%', height: 30},
      onInput: (val) => {
        this.setGainScale(val);
        stiffnessText.text = `PD Stiffness: ${val.toFixed(2)}x`;
      },
    });

    const ghostToggle = new xb.UIToggle({
      ariaLabel: 'Show Rapier Colliders',
      checked: false,
      onChange: (checked) => this.setColliderGhostsVisible(checked),
    });

    this.domainButton = new xb.UIButton({
      label: 'Domain: ID',
      icon: 'tune',
      style: {...secondaryBtnStyle},
      onClick: () => this.setDomainOod(!this.isOodDomain),
    });

    this.leftCard = new xb.UICard({
      size: {width: 0.72, height: 'auto'},
      manipulation: true,
      edge: true,
      style: {flexDirection: 'column', gap: 10, padding: 20},
      children: [
        new xb.UIText({
          text: 'VIVI EMBODIMENT LAB',
          style: {fontSize: 24, lineHeight: 1.25, fontWeight: 'bold', textAlign: 'center', color: '#f8fafc'},
        }),
        new xb.UIText({
          text: '12-DoF Coupled Rapier + S0/S1 Policy + GRU WM',
          style: {fontSize: 15, lineHeight: 1.3, color: '#cbd5e1', textAlign: 'center'},
        }),
        new xb.UIPanel({
          style: {width: '100%', flexDirection: 'row', gap: 8},
          children: [
            this.modeButtons.babbling,
            this.modeButtons.learned_s0,
            this.modeButtons.learned_s1,
            this.modeButtons.mpc_wm,
          ],
        }),
        new xb.UIPanel({
          style: {width: '100%', flexDirection: 'row', gap: 8},
          children: [this.modeButtons.reach, this.modeButtons.home, this.modeButtons.rest],
        }),
        new xb.UIPanel({
          style: {width: '100%', flexDirection: 'row', gap: 8},
          children: [
            new xb.UIButton({
              label: 'Audio Ping',
              icon: 'graphic_eq',
              style: {...secondaryBtnStyle},
              onClick: () => this.triggerAudioCue(),
            }),
            new xb.UIButton({
              label: 'Perturb Arm',
              icon: 'bolt',
              style: {...secondaryBtnStyle},
              onClick: () => this.perturbArm('left'),
            }),
            new xb.UIButton({
              label: 'CF Probe',
              icon: 'science',
              style: {...secondaryBtnStyle},
              onClick: () => this.runCounterfactualProbe(),
            }),
            this.domainButton,
          ],
        }),
        stiffnessText,
        stiffnessSlider,
        new xb.UIPanel({
          style: {
            width: '100%',
            flexDirection: 'row',
            justifyContent: 'space-between',
            alignItems: 'center',
          },
          children: [
            new xb.UIText({text: 'Collider Ghosts', style: {fontSize: 18, lineHeight: 1.3, color: '#e2e8f0'}}),
            ghostToggle,
          ],
        }),
        new xb.UIExitButton(),
      ],
    });
    this.leftCard.name = 'Vivi Controls Card';
    this.leftCard.position.set(-0.92, 1.34, -1.24);
    this.leftCard.rotation.y = 0.36;

    this.statusText = new xb.UIText({
      text: 'Worker: initializing Coupled Rapier3D...',
      style: {fontSize: 16, lineHeight: 1.3, color: '#93c5fd'},
    });
    this.workspaceText = new xb.UIText({
      text: 'RunBundle: Standby (Unloaded) | Gate: Pending',
      style: {fontSize: 17, lineHeight: 1.3, fontWeight: 'bold', color: '#a5b4fc'},
    });
    this.stateText = new xb.UIText({
      text: 'Physical State vs Sensor: --',
      style: {fontSize: 15, lineHeight: 1.35, color: '#5eead4'},
    });
    this.actionText = new xb.UIText({
      text: 'Action Req -> App: --',
      style: {fontSize: 15, lineHeight: 1.35, color: '#fcd34d'},
    });
    this.esmText = new xb.UIText({
      text: 'World Model: Unloaded (Standby)',
      style: {fontSize: 15, lineHeight: 1.35, color: '#f1f5f9'},
    });
    this.needsText = new xb.UIText({
      text: 'S0 Goal & Intrinsic Selector: Standby',
      style: {fontSize: 15, lineHeight: 1.35, color: '#cbd5e1'},
    });
    this.touchText = new xb.UIText({
      text: 'CF Probe / Rig: Pending',
      style: {fontSize: 15, lineHeight: 1.35, color: '#cbd5e1'},
    });

    this.rightCard = new xb.UICard({
      size: {width: 0.72, height: 'auto'},
      manipulation: true,
      edge: true,
      style: {flexDirection: 'column', gap: 10, padding: 20},
      children: [
        new xb.UIText({
          text: 'CLOSED-LOOP TELEMETRY',
          style: {fontSize: 22, lineHeight: 1.25, fontWeight: 'bold', textAlign: 'center', color: '#f8fafc'},
        }),
        this.statusText,
        this.workspaceText,
        new xb.UIPanel({
          style: {
            width: '100%',
            flexDirection: 'column',
            gap: 8,
            padding: 14,
            borderRadius: 14,
            backgroundColor: 'rgba(15, 23, 42, 0.85)',
          },
          children: [this.stateText, this.actionText, this.esmText, this.needsText, this.touchText],
        }),
      ],
    });
    this.rightCard.name = 'Vivi Telemetry Card';
    this.rightCard.position.set(0.92, 1.34, -1.24);
    this.rightCard.rotation.y = -0.36;

    this.add(this.leftCard, this.rightCard);
    this.syncModeButtonStyles();
  }

  init(): void {
    const renderer = xb.core.renderer as THREE.WebGLRenderer | undefined;
    if (renderer && typeof THREE.PMREMGenerator === 'function') {
      try {
        const pmrem = new THREE.PMREMGenerator(renderer);
        this.envTexture = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
        xb.core.scene.environment = this.envTexture;
        pmrem.dispose();
      } catch {
        // Ignore if PMREM is unavailable
      }
    }

    this.physicsBridge.start(RIG_ORIGIN, ORB_INITIAL_POS);
    this.physicsBridge.setMode(this.mode);
    this.physicsBridge.setGainScale(this.gainScale);
    void this.fetchVerifiedBundle();
    this.emitTelemetry();
  }

  private async fetchVerifiedBundle(): Promise<void> {
    try {
      const resp = await fetch('/assets/vivi_s0_bundle.json', {cache: 'no-store'});
      if (!resp.ok) {
        this.bundleStatusText = `No pre-trained bundle (${resp.status})`;
        this.emitTelemetry();
        return;
      }
      const bundle = (await resp.json()) as BrowserRuntimeBundle;
      this.loadedBundle = bundle;
      this.bundleStatusText = `Bundle ${bundle.runId.slice(0, 18)} (S0 ${(bundle.holdoutSuccessRate * 100).toFixed(0)}%)`;
      this.physicsBridge.loadBundle(bundle);
      this.syncModeButtonStyles();
      this.emitTelemetry();
    } catch {
      this.bundleStatusText = 'No verified RunBundle loaded (models inactive)';
      this.syncModeButtonStyles();
      this.emitTelemetry();
    }
  }

  update(): void {
    const dtSec = Math.min(0.05, Math.max(0.001, xb.getDeltaTime() || 0.016));
    this.audioBeacon.update(dtSec);

    if (this.orbGrabbed) {
      this.physicsBridge.setOrbTarget(
        {
          x: this.orbGroup.position.x,
          y: this.orbGroup.position.y,
          z: this.orbGroup.position.z,
        },
        true,
      );
    }

    const frames = this.physicsBridge.drainFrames();
    for (const frame of frames) {
      this.latestFrame = frame;
      this.latestDiag = this.worldModel.step(frame.snapshot, this.mode, 0.02);
      if (frame.predictiveTrace && frame.snapshot.stepCount % 5 === 0) {
        this.predictiveTraceHistory.push(frame.predictiveTrace);
        if (this.predictiveTraceHistory.length > 24) {
          this.predictiveTraceHistory.shift();
        }
      }
    }

    const snap = this.latestFrame?.snapshot ?? null;
    const diag = this.latestDiag;
    if (snap && diag) {
      this.rig.applyState(snap, diag.workspace);

      if (!this.orbGrabbed) {
        this.targetOrbVec.set(snap.orbPos.x, snap.orbPos.y, snap.orbPos.z);
        this.orbGroup.position.lerp(this.targetOrbVec, 0.55);
      }

      const maxT = diag.maxTouch;
      this.orbCoreMat.color.setHex(maxT > 0.18 ? 0xf97316 : 0x38bdf8);
      this.orbCoreMat.emissive.setHex(maxT > 0.18 ? 0xea580c : 0x0284c7);
      this.orbCoreMat.emissiveIntensity = 0.55 + maxT * 1.4;
    }

    this.uiUpdateAccum += dtSec;
    if (this.uiUpdateAccum >= 0.13) {
      this.uiUpdateAccum = 0;
      this.refreshSpatialCards();
      this.emitTelemetry();

      if (!this.uiValidated && xb.ui?.validate) {
        this.uiValidated = true;
        xb.ui.validate(this.leftCard);
        xb.ui.validate(this.rightCard);
      }
    }
  }

  private refreshSpatialCards(): void {
    const status = this.physicsBridge.getStatus();
    const frame = this.latestFrame;
    const snap = frame?.snapshot ?? null;

    if (status === 'ready' && snap && frame) {
      this.statusText.text = `50 Hz Rapier (${snap.workerStepMs.toFixed(2)} ms) · Domain: ${frame.domainLabel}`;
      this.statusText.style.color = frame.isOodDomain ? '#fbbf24' : '#4ade80';
    } else if (status === 'error') {
      this.statusText.text = `Worker Error: ${this.physicsBridge.getError() ?? 'unknown'}`;
      this.statusText.style.color = '#fb7185';
    }

    if (!snap || !frame) return;

    const gate = frame.curriculumGate;
    const gateStr = frame.bundleLoaded && gate ? `S0 ${gate.stages.S0}` : 'Unloaded / Untrained';
    this.workspaceText.text = `Gate: ${gateStr} | Mode: ${this.mode}`;

    const wm = frame.worldModelPred;
    const jIdx = frame.intrinsicInfo?.targetJointIndex ?? (snap.activeJointIndex >= 0 ? snap.activeJointIndex : 2);
    const jId = VIVI_JOINTS[jIdx].id;

    this.stateText.text =
      `State [${jId}]: q=${(snap.qpos[jIdx] ?? 0).toFixed(2)} rad, v=${(snap.qvel[jIdx] ?? 0).toFixed(2)} | Sensor q=${(frame.delayedSensor.qpos[jIdx] ?? 0).toFixed(2)}`;

    const act = frame.actionRecord;
    this.actionText.text =
      `Action (${act.commandMode}): Req ${(act.requestedAction[jIdx] ?? 0).toFixed(2)} -> App ${(act.appliedActionNorm[jIdx] ?? 0).toFixed(2)} (${(act.appliedTorqueNm[jIdx] ?? 0).toFixed(2)} Nm)`;

    if (wm.modelSource === 'trained_gru_bundle') {
      this.esmText.text =
        `GRU Pred: q=${(wm.predQpos12[jIdx] ?? 0).toFixed(2)} | Err MSE=${wm.oneStepMse.toFixed(5)} vs Pers=${wm.persistenceMse.toFixed(5)} (${wm.gainVsPersistencePct.toFixed(1)}%, logσ²=${wm.logUncertainty.toFixed(2)})`;
    } else {
      this.esmText.text = 'GRU World Model: UNLOADED (Standby — no trained weights)';
    }

    if (frame.intrinsicInfo && frame.bundleLoaded) {
      const info = frame.intrinsicInfo;
      const compPct = ((frame.selectorJointStats[info.targetJointIndex]?.competenceFastEma ?? 0) * 100).toFixed(0);
      this.needsText.text =
        `S0 Goal: ${info.targetJointId}->${info.targetRad.toFixed(2)} (${info.episodeProgressPct.toFixed(0)}%) | ${info.selectionReason} p=${info.priorityScore.toFixed(2)} | C=${compPct}%`;
    } else if (frame.mpcInfo && frame.bundleLoaded) {
      this.needsText.text = `WM-MPC Cost: ${frame.mpcInfo.bestCost.toFixed(2)} (vs Zero ${frame.mpcInfo.zeroActionCost.toFixed(2)})`;
    } else if (!frame.bundleLoaded) {
      this.needsText.text = 'S0 Policy / Intrinsic Selector: Inactive (RunBundle not loaded)';
    } else {
      const topWeak = [...frame.selectorJointStats]
        .sort((a, b) => a.competenceFastEma - b.competenceFastEma)[0];
      this.needsText.text =
        `Intrinsic Priority: ${topWeak?.jointId ?? '--'} (${((topWeak?.competenceFastEma ?? 0) * 100).toFixed(0)}% comp) | Touch ${(this.latestDiag?.maxTouch ?? 0).toFixed(2)}`;
    }

    const cf = this.physicsBridge.getLatestCounterfactualTrial();
    this.touchText.text = cf
      ? `CF (${cf.jointId}): Cos=${cf.cosineSimilarity.toFixed(3)} | PredMSE=${cf.predictionMse.toFixed(4)} vs Pers=${cf.persistenceMse.toFixed(4)}`
      : `VRM: ${this.rig.getCalibrationReport().status} (visualSkinOnly)`;
  }

  private syncModeButtonStyles(): void {
    const bundleReady = Boolean(this.loadedBundle);
    const hasS1 = Boolean(this.loadedBundle?.s1Policy);
    (Object.keys(this.modeButtons) as PolicyMode[]).forEach((m) => {
      const btn = this.modeButtons[m];
      const requiresBundle = m === 'learned_s0' || m === 'mpc_wm' || m === 'learned_s1';
      const locked = (requiresBundle && !bundleReady) || (m === 'learned_s1' && !hasS1);
      btn.disabled = locked;
      const active = m === this.mode && !locked;
      btn.style.backgroundColor = locked
        ? 'rgba(100, 116, 139, 0.25)'
        : active
          ? '#38bdf8'
          : 'rgba(226, 232, 240, 0.14)';
      btn.style.color = locked ? '#64748b' : active ? '#0f172a' : '#f1f5f9';
    });
    if (this.domainButton) {
      this.domainButton.label = this.isOodDomain ? 'Domain: OOD' : 'Domain: ID';
    }
  }

  private emitTelemetry(): void {
    this.onTelemetry?.({
      workerStatus: this.physicsBridge.getStatus(),
      workerError: this.physicsBridge.getError(),
      mode: this.mode,
      gainScale: this.gainScale,
      esmLearningRate: this.esmLearningRate,
      showColliders: this.showColliders,
      isOodDomain: this.isOodDomain,
      domainLabel: this.latestFrame?.domainLabel ?? (this.isOodDomain ? 'ood_heavy_weak_delayed' : 'nominal_id'),
      domainConfig: this.latestFrame?.domainConfig ?? null,
      worldModelOodValidated: this.latestFrame?.worldModelOodValidated ?? false,
      experimentalOodMpc: this.experimentalOodMpc,
      bundleLoaded: Boolean(this.loadedBundle),
      bundleStatusText: this.bundleStatusText,
      bundleSummary: this.loadedBundle
        ? {
            runId: this.loadedBundle.runId,
            holdoutSuccessRate: this.loadedBundle.holdoutSuccessRate,
            minPerJointSuccessRate: this.loadedBundle.minPerJointSuccessRate,
            worldModelGainPct: this.loadedBundle.worldModelGainVsPersistencePct,
            counterfactualCosine: this.loadedBundle.counterfactualCosine,
            s1HoldoutSuccessRate: this.loadedBundle.s1HoldoutSuccessRate ?? null,
            s1GateStatus: this.loadedBundle.s1CurriculumGate?.status ?? null,
            hasS1Policy: Boolean(this.loadedBundle.s1Policy),
          }
        : null,
      avatarName: this.avatarName,
      vrmCalibration: this.rig.getCalibrationReport(),
      questAdapter: QUEST_RUNTIME_ADAPTER_SPEC,
      snapshot: this.latestFrame?.snapshot ?? null,
      delayedSensor: this.latestFrame?.delayedSensor ?? null,
      actionRecord: this.latestFrame?.actionRecord ?? null,
      worldModelPred: this.latestFrame?.worldModelPred ?? null,
      predictiveTrace: this.latestFrame?.predictiveTrace ?? null,
      predictiveTraceHistory: [...this.predictiveTraceHistory],
      intrinsicInfo: this.latestFrame?.intrinsicInfo ?? null,
      s1Info: this.latestFrame?.s1Info ?? null,
      selectorJointStats: this.latestFrame?.selectorJointStats ?? [],
      calibrationPerJointSuccessRates: this.loadedBundle?.calibrationPerJointSuccessRates ?? null,
      perJointBundleSuccessRates: this.loadedBundle?.perJointSuccessRates ?? null,
      mpcInfo: this.latestFrame?.mpcInfo ?? null,
      curriculumGate: this.latestFrame?.curriculumGate ?? this.loadedBundle?.curriculumGate ?? null,
      s1CurriculumGate:
        this.latestFrame?.s1CurriculumGate ?? this.loadedBundle?.s1CurriculumGate ?? null,
      counterfactualTrial: this.physicsBridge.getLatestCounterfactualTrial(),
      diagnostics: this.latestDiag,
    });
  }

  setMode(mode: PolicyMode): void {
    if ((mode === 'learned_s0' || mode === 'mpc_wm' || mode === 'learned_s1') && !this.loadedBundle) {
      return;
    }
    if (mode === 'learned_s1' && !this.loadedBundle?.s1Policy) {
      return;
    }
    this.mode = mode;
    this.physicsBridge.setMode(mode);
    this.syncModeButtonStyles();
    this.emitTelemetry();
  }

  setDomainOod(ood: boolean): void {
    this.isOodDomain = ood;
    this.physicsBridge.setDomainMode(ood);
    this.syncModeButtonStyles();
    this.emitTelemetry();
  }

  setCustomDomainConfig(config: Partial<DomainRandomizationConfig>, isOod: boolean): void {
    this.isOodDomain = isOod;
    this.physicsBridge.setCustomDomainConfig(config, isOod);
    this.syncModeButtonStyles();
    this.emitTelemetry();
  }

  setExperimentalOodMpc(enabled: boolean): void {
    this.experimentalOodMpc = enabled;
    this.physicsBridge.setExperimentalOodMpc(enabled);
    this.emitTelemetry();
  }

  loadCustomRuntimeBundle(bundle: BrowserRuntimeBundle): void {
    this.loadedBundle = bundle;
    this.bundleStatusText = `Bundle ${bundle.runId.slice(0, 22)} (S0 ${(bundle.holdoutSuccessRate * 100).toFixed(0)}%)`;
    this.physicsBridge.loadBundle(bundle);
    this.syncModeButtonStyles();
    this.emitTelemetry();
  }

  setSpatialCardsVisible(visible: boolean): void {
    this.leftCard.visible = visible;
    this.rightCard.visible = visible;
  }

  setGainScale(scale: number): void {
    this.gainScale = scale;
    this.physicsBridge.setGainScale(scale);
    this.emitTelemetry();
  }

  setEsmLearningRate(rate: number): void {
    this.esmLearningRate = rate;
    this.worldModel.setLearningRate(rate);
    this.emitTelemetry();
  }

  setColliderGhostsVisible(visible: boolean): void {
    this.showColliders = visible;
    this.rig.setColliderGhostsVisible(visible);
    this.emitTelemetry();
  }

  triggerAudioCue(): void {
    this.audioToggleSide *= -1;
    const pingPos: Vec3Tuple = {
      x: this.audioToggleSide * 0.58,
      y: 1.48,
      z: -0.92,
    };
    this.audioBeacon.trigger(pingPos, RIG_ORIGIN);
    this.physicsBridge.triggerAudio(pingPos);
    if (this.mode === 'home' || this.mode === 'rest') {
      this.setMode('reach');
    }
  }

  perturbArm(side: 'left' | 'right' = 'left'): void {
    this.physicsBridge.perturbArm(side);
  }

  pulseContact(zoneIndex = 2): void {
    this.physicsBridge.pulseContact(zoneIndex);
  }

  runCounterfactualProbe(jointIndex?: number): void {
    this.physicsBridge.runCounterfactualTest(jointIndex);
  }

  async exportRunBundleJson(): Promise<{fileName: string; sha256: string}> {
    const payloadObj = {
      exportedAtIso: new Date().toISOString(),
      mode: this.mode,
      domainLabel: this.latestFrame?.domainLabel ?? 'nominal_id',
      vrmCalibration: this.rig.getCalibrationReport(),
      questAdapter: QUEST_RUNTIME_ADAPTER_SPEC,
      liveFrame: this.latestFrame,
      counterfactualProbe: this.physicsBridge.getLatestCounterfactualTrial(),
      verifiedBundle: this.loadedBundle,
    };
    const jsonText = JSON.stringify(payloadObj, null, 2);
    const digest = await sha256HexBrowser(jsonText);
    const stampedText = JSON.stringify({sha256: digest, ...payloadObj}, null, 2);
    const blob = new Blob([stampedText], {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    const fileName = `vivi_run_bundle_${digest.slice(0, 10)}.json`;
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = fileName;
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return {fileName, sha256: digest};
  }

  resetAll(): void {
    this.worldModel.reset();
    this.physicsBridge.reset();
    this.latestDiag = null;
    this.emitTelemetry();
  }

  async loadAvatarFile(files: File | FileList | File[]): Promise<VrmCalibrationReport> {
    const res = await this.rig.loadLocalAvatarFile(files);
    this.avatarName = res.avatarName;
    this.emitTelemetry();
    return res.calibration;
  }

  revertAvatar(): void {
    this.rig.revertToProceduralRig();
    this.avatarName = 'Procedural DCs_Vivi_n_v01 (12-DoF)';
    this.emitTelemetry();
  }

  dispose(): void {
    this.physicsBridge.dispose();
    this.rig.dispose();
    this.audioBeacon.dispose();
    this.envTexture?.dispose();
    for (const d of this.disposables) {
      d.dispose();
    }
  }
}
