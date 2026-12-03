import {VIVI_JOINTS, type PolicyMode} from '../sim/viviContract';
import type {ViviSpatialTestbed, TestbedTelemetryView} from '../xr/ViviSpatialTestbed';

const MODE_LABELS: Array<{mode: PolicyMode; label: string; requiresBundle?: boolean}> = [
  {mode: 'babbling', label: 'Babbling S0'},
  {mode: 'learned_s0', label: 'Learned S0', requiresBundle: true},
  {mode: 'mpc_wm', label: 'WM-MPC', requiresBundle: true},
  {mode: 'reach', label: 'Orient & Reach'},
  {mode: 'home', label: 'Home Hold'},
  {mode: 'rest', label: 'Rest'},
];

const SHORT_JOINT_LABELS = [
  'neck_y',
  'neck_p',
  'l_sh_p',
  'l_sh_r',
  'l_sh_y',
  'l_elb',
  'l_wr',
  'r_sh_p',
  'r_sh_r',
  'r_sh_y',
  'r_elb',
  'r_wr',
];

/**
 * Accessible, collapsible research HUD for desktop & automated verification.
 * Strictly separates physical ground truth, delayed sensors, requested vs applied
 * actions, trained world-model predictions/errors, S0 goal & intrinsic selector
 * reasoning, per-joint competence, domain configuration, and RunBundle status.
 */
export class TestbedOverlay {
  private readonly root = document.createElement('div');
  private readonly badge = document.createElement('header');
  private readonly badgeTitle = document.createElement('span');
  private readonly badgeState = document.createElement('span');

  private readonly dockWrapper = document.createElement('section');
  private readonly collapseBtn = document.createElement('button');
  private readonly dockPanel = document.createElement('div');

  private readonly modeBtns = new Map<PolicyMode, HTMLButtonElement>();
  private readonly oodBtn: HTMLButtonElement;
  private readonly cfBtn: HTMLButtonElement;
  private readonly exportBtn: HTMLButtonElement;
  private readonly ghostBtn: HTMLButtonElement;
  private readonly avatarLabel = document.createElement('span');

  private readonly bundleStatusReadout = document.createElement('span');
  private readonly domainReadout = document.createElement('span');

  private readonly physicalValue = document.createElement('div');
  private readonly actionValue = document.createElement('div');
  private readonly worldModelValue = document.createElement('div');
  private readonly s0SelectorValue = document.createElement('div');
  private readonly jointCells: Array<{cell: HTMLDivElement; pct: HTMLSpanElement}> = [];

  private collapsed = false;
  private avatarStatusOverride: string | null = null;

  constructor(private readonly testbed: ViviSpatialTestbed) {
    this.root.className = 'vivi-hud-root';
    this.root.setAttribute('aria-label', 'Vivi Embodied Testbed Controls');

    // Top-left minimal spec badge
    this.badge.className = 'vivi-top-badge';
    this.badgeTitle.className = 'vivi-badge-title';
    this.badgeTitle.textContent = 'Vivi Embodied XR Testbed';
    this.badgeState.className = 'vivi-badge-state';
    this.badgeState.textContent = 'Worker: Initializing';
    this.badge.append(this.badgeTitle, this.badgeState);

    // Top-right collapsible dock
    this.dockWrapper.className = 'vivi-dock-wrapper';

    this.collapseBtn.type = 'button';
    this.collapseBtn.className = 'vivi-collapse-btn';
    this.collapseBtn.textContent = 'Hide Controls';
    this.collapseBtn.setAttribute('aria-expanded', 'true');
    this.collapseBtn.addEventListener('click', () => this.toggleCollapsed());

    this.dockPanel.className = 'vivi-dock-panel';

    // 1. RunBundle & Domain bar
    const statusBar = document.createElement('div');
    statusBar.className = 'vivi-status-bar';
    statusBar.setAttribute('data-testid', 'bundle-domain-bar');

    this.bundleStatusReadout.className = 'vivi-bundle-status';
    this.bundleStatusReadout.textContent = 'RunBundle: Standby (checking /assets/vivi_s0_bundle.json)';

    this.domainReadout.className = 'vivi-domain-status';
    this.domainReadout.textContent = 'Domain: nominal_id';

    this.oodBtn = this.makeActionButton('Domain: ID -> Switch OOD', () => {
      const nextOod = this.oodBtn.getAttribute('aria-pressed') !== 'true';
      this.testbed.setDomainOod(nextOod);
    });
    this.oodBtn.setAttribute('data-testid', 'toggle-ood-btn');
    this.oodBtn.setAttribute('aria-pressed', 'false');

    this.exportBtn = this.makeActionButton('Export RunBundle JSON', () => {
      void this.testbed.exportRunBundleJson();
    });
    this.exportBtn.setAttribute('data-testid', 'export-bundle-btn');

    statusBar.append(this.bundleStatusReadout, this.domainReadout, this.oodBtn, this.exportBtn);

    // 2. Separated Telemetry Grid (Physical State | Action Pipeline | World Model | S0 + Selector)
    const telemetryGrid = document.createElement('div');
    telemetryGrid.className = 'vivi-telemetry-grid';
    telemetryGrid.setAttribute('data-testid', 'telemetry-strip');

    telemetryGrid.append(
      this.makeTelemetryCard('Physical State & Sensor', 'readout-physical', this.physicalValue, '--'),
      this.makeTelemetryCard('Action (Requested -> Applied)', 'readout-action', this.actionValue, '--'),
      this.makeTelemetryCard('World Model Pred & Error', 'readout-worldmodel', this.worldModelValue, 'Standby (unloaded)'),
      this.makeTelemetryCard('S0 Goal & Intrinsic Selector', 'readout-s0', this.s0SelectorValue, 'Standby'),
    );

    // 3. Per-Joint Competence Strip (12 Joints)
    const jointGrid = document.createElement('div');
    jointGrid.className = 'vivi-joint-grid';
    jointGrid.setAttribute('data-testid', 'per-joint-competence');
    for (let j = 0; j < VIVI_JOINTS.length; j++) {
      const cell = document.createElement('div');
      cell.className = 'vivi-joint-cell';
      cell.title = VIVI_JOINTS[j].label;

      const name = document.createElement('span');
      name.className = 'vivi-joint-name';
      name.textContent = SHORT_JOINT_LABELS[j] ?? VIVI_JOINTS[j].id;

      const pct = document.createElement('span');
      pct.className = 'vivi-joint-pct';
      pct.textContent = '--';

      cell.append(name, pct);
      jointGrid.appendChild(cell);
      this.jointCells.push({cell, pct});
    }

    // 4. Policy Modes & Physics Stimuli
    const controlsRow = document.createElement('div');
    controlsRow.className = 'vivi-controls-row';

    for (const item of MODE_LABELS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'vivi-btn';
      btn.textContent = item.label;
      btn.dataset.mode = item.mode;
      btn.setAttribute('aria-pressed', item.mode === 'babbling' ? 'true' : 'false');
      if (item.requiresBundle) {
        btn.disabled = true;
        btn.title = 'Requires verified RunBundle checkpoint';
      }
      btn.addEventListener('click', () => this.testbed.setMode(item.mode));
      this.modeBtns.set(item.mode, btn);
      controlsRow.appendChild(btn);
    }

    const audioBtn = this.makeActionButton('Audio Ping', () => this.testbed.triggerAudioCue());
    const perturbBtn = this.makeActionButton('Perturb Arm', () => this.testbed.perturbArm('left'));
    const touchBtn = this.makeActionButton('Pulse Touch', () => this.testbed.pulseContact(2));
    this.cfBtn = this.makeActionButton('CF Probe', () => this.testbed.runCounterfactualProbe());
    this.cfBtn.disabled = true;
    this.cfBtn.title = 'Requires trained World Model bundle';
    this.cfBtn.setAttribute('data-testid', 'cf-probe-btn');

    this.ghostBtn = this.makeActionButton('Collider Ghosts', () => {
      const next = this.ghostBtn.getAttribute('aria-pressed') !== 'true';
      this.testbed.setColliderGhostsVisible(next);
    });
    this.ghostBtn.setAttribute('aria-pressed', 'false');

    const resetBtn = this.makeActionButton('Reset', () => this.testbed.resetAll());

    controlsRow.append(audioBtn, perturbBtn, touchBtn, this.cfBtn, this.ghostBtn, resetBtn);

    // 5. Sliders + Local VRM/GLB loader
    const tuningRow = document.createElement('div');
    tuningRow.className = 'vivi-tuning-row';

    const gainLabel = document.createElement('label');
    gainLabel.className = 'vivi-slider-label';
    const gainText = document.createElement('span');
    gainText.textContent = 'PD Gain: 1.00x';
    const gainInput = document.createElement('input');
    gainInput.type = 'range';
    gainInput.min = '0.3';
    gainInput.max = '2.0';
    gainInput.step = '0.05';
    gainInput.value = '1.0';
    gainInput.setAttribute('aria-label', 'PD Stiffness Gain');
    gainInput.addEventListener('input', () => {
      const val = Number(gainInput.value);
      gainText.textContent = `PD Gain: ${val.toFixed(2)}x`;
      this.testbed.setGainScale(val);
    });
    gainLabel.append(gainText, gainInput);

    const lrLabel = document.createElement('label');
    lrLabel.className = 'vivi-slider-label';
    const lrText = document.createElement('span');
    lrText.textContent = 'Diag LR: 0.08';
    const lrInput = document.createElement('input');
    lrInput.type = 'range';
    lrInput.min = '0.01';
    lrInput.max = '0.24';
    lrInput.step = '0.01';
    lrInput.value = '0.08';
    lrInput.setAttribute('aria-label', 'Online Diagnostic ESM Learning Rate');
    lrInput.addEventListener('input', () => {
      const val = Number(lrInput.value);
      lrText.textContent = `Diag LR: ${val.toFixed(2)}`;
      this.testbed.setEsmLearningRate(val);
    });
    lrLabel.append(lrText, lrInput);

    const vrmWrapper = document.createElement('label');
    vrmWrapper.className = 'vivi-file-label';
    vrmWrapper.textContent = 'Load .VRM / .GLB';
    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.vrm,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp';
    fileInput.multiple = true;
    fileInput.className = 'vivi-sr-input';
    fileInput.addEventListener('change', async () => {
      const files = fileInput.files ? Array.from(fileInput.files) : [];
      fileInput.value = '';
      if (files.length === 0) return;
      this.avatarStatusOverride = `Loading ${files[0].name}...`;
      this.avatarLabel.textContent = this.avatarStatusOverride;
      try {
        await this.testbed.loadAvatarFile(files);
        this.avatarStatusOverride = null;
        this.avatarLabel.title = '';
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        this.avatarStatusOverride = `Load error: ${message}`;
        this.avatarLabel.textContent = this.avatarStatusOverride;
        this.avatarLabel.title = message;
        console.warn('Could not load local VRM/GLB:', err);
      }
    });
    vrmWrapper.appendChild(fileInput);

    this.avatarLabel.className = 'vivi-avatar-name';
    this.avatarLabel.textContent = 'Rig: Procedural DCs_Vivi_n_v01';

    tuningRow.append(gainLabel, lrLabel, vrmWrapper, this.avatarLabel);

    this.dockPanel.append(statusBar, telemetryGrid, jointGrid, controlsRow, tuningRow);
    this.dockWrapper.append(this.collapseBtn, this.dockPanel);
    this.root.append(this.badge, this.dockWrapper);
    document.body.appendChild(this.root);

    window.addEventListener('keydown', this.onKeyDown);
  }

  private makeTelemetryCard(
    title: string,
    testId: string,
    valueEl: HTMLDivElement,
    initialText: string,
  ): HTMLDivElement {
    const card = document.createElement('div');
    card.className = 'vivi-telemetry-card';
    card.setAttribute('data-testid', testId);

    const heading = document.createElement('div');
    heading.className = 'vivi-telemetry-heading';
    heading.textContent = title;

    valueEl.className = 'vivi-telemetry-val';
    valueEl.textContent = initialText;

    card.append(heading, valueEl);
    return card;
  }

  private onKeyDown = (event: KeyboardEvent): void => {
    if (event.key.toLowerCase() === 'h' && !event.metaKey && !event.ctrlKey) {
      this.toggleCollapsed();
    }
  };

  private makeActionButton(label: string, onClick: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'vivi-btn vivi-btn-secondary';
    btn.textContent = label;
    btn.addEventListener('click', onClick);
    return btn;
  }

  private toggleCollapsed(): void {
    this.collapsed = !this.collapsed;
    this.dockPanel.hidden = this.collapsed;
    this.collapseBtn.textContent = this.collapsed ? 'Show Controls' : 'Hide Controls';
    this.collapseBtn.setAttribute('aria-expanded', String(!this.collapsed));
  }

  update(view: TestbedTelemetryView): void {
    document.body.dataset.state = 'running';
    document.body.dataset.worker = view.workerStatus;
    document.body.dataset.mode = view.mode;
    document.body.dataset.domain = view.domainLabel;
    document.body.dataset.bundle = view.bundleLoaded ? 'loaded' : 'unloaded';
    if (view.diagnostics) {
      document.body.dataset.workspace = view.diagnostics.workspace;
      document.body.dataset.steps = String(view.diagnostics.stepCount);
    }

    const ms = view.snapshot ? `${view.snapshot.workerStepMs.toFixed(2)} ms` : '--';
    this.badgeState.textContent =
      view.workerStatus === 'ready'
        ? `50 Hz Rapier (${ms}) · ${view.domainLabel}`
        : `Worker: ${view.workerStatus}`;

    // RunBundle & Domain Status
    if (view.bundleLoaded && view.bundleSummary) {
      const gateStage = view.curriculumGate?.stages.S0 ?? 'UNKNOWN';
      const holdPct = (view.bundleSummary.holdoutSuccessRate * 100).toFixed(0);
      const minPct = (view.bundleSummary.minPerJointSuccessRate * 100).toFixed(0);
      this.bundleStatusReadout.textContent =
        `RunBundle: ${view.bundleSummary.runId.slice(0, 22)} · S0 ${gateStage} (${holdPct}% agg / ${minPct}% minJ) · WM +${view.bundleSummary.worldModelGainPct.toFixed(1)}% · CF cos ${view.bundleSummary.counterfactualCosine.toFixed(2)}`;
      this.bundleStatusReadout.classList.toggle('is-pass', gateStage === 'PASS');
      this.bundleStatusReadout.classList.toggle('is-fail', gateStage === 'FAIL');
    } else {
      this.bundleStatusReadout.textContent = `RunBundle: NOT LOADED (${view.bundleStatusText})`;
      this.bundleStatusReadout.classList.remove('is-pass', 'is-fail');
    }

    this.domainReadout.textContent = `Domain: ${view.domainLabel}`;
    this.domainReadout.classList.toggle('is-ood', view.isOodDomain);
    this.oodBtn.setAttribute('aria-pressed', String(view.isOodDomain));
    this.oodBtn.classList.toggle('is-active', view.isOodDomain);
    this.oodBtn.textContent = view.isOodDomain ? 'Domain: OOD -> Switch ID' : 'Domain: ID -> Switch OOD';

    // Mode buttons & bundle gates
    for (const item of MODE_LABELS) {
      const btn = this.modeBtns.get(item.mode);
      if (!btn) continue;
      const locked = Boolean(item.requiresBundle && !view.bundleLoaded);
      btn.disabled = locked;
      const active = item.mode === view.mode && !locked;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }
    this.cfBtn.disabled = !view.bundleLoaded;

    this.ghostBtn.classList.toggle('is-active', view.showColliders);
    this.ghostBtn.setAttribute('aria-pressed', String(view.showColliders));
    this.avatarLabel.textContent = this.avatarStatusOverride ?? `Rig: ${view.avatarName}`;

    // Active joint index for focused side-by-side inspection
    const snap = view.snapshot;
    const jIdx =
      view.intrinsicInfo?.targetJointIndex ??
      (snap && snap.activeJointIndex >= 0 ? snap.activeJointIndex : 2);
    const jId = VIVI_JOINTS[jIdx]?.id ?? 'l_shoulder_pitch';

    if (snap && view.delayedSensor) {
      const touchMax = Math.max(...view.delayedSensor.touchReal);
      this.physicalValue.textContent =
        `[${jId}] Measured q=${(snap.qpos[jIdx] ?? 0).toFixed(3)} rad, v=${(snap.qvel[jIdx] ?? 0).toFixed(2)} r/s | Delayed Sensor s_q=${(view.delayedSensor.qpos[jIdx] ?? 0).toFixed(3)}, Touch=${touchMax.toFixed(2)}`;
    }

    if (view.actionRecord) {
      const act = view.actionRecord;
      this.actionValue.textContent =
        `[${act.commandMode}] Req=${(act.requestedAction[jIdx] ?? 0).toFixed(3)} -> Masked=${(act.maskedAction[jIdx] ?? 0).toFixed(3)} -> Applied=${(act.appliedActionNorm[jIdx] ?? 0).toFixed(3)} (${(act.appliedTorqueNm[jIdx] ?? 0).toFixed(2)} Nm)`;
    }

    const wm = view.worldModelPred;
    if (wm) {
      if (wm.modelSource === 'trained_gru_bundle') {
        const cf = view.counterfactualTrial;
        const cfPart = cf
          ? ` | CF(${cf.jointId}): cos=${cf.cosineSimilarity.toFixed(2)}, mse=${cf.predictionMse.toFixed(4)}`
          : '';
        this.worldModelValue.textContent =
          `Pred q̂[${jId}]=${(wm.predQpos12[jIdx] ?? 0).toFixed(3)}, v̂=${(wm.predQvel12[jIdx] ?? 0).toFixed(2)} | 1-step MSE=${wm.oneStepMse.toFixed(5)} vs Persist=${wm.persistenceMse.toFixed(5)} (${wm.gainVsPersistencePct >= 0 ? '+' : ''}${wm.gainVsPersistencePct.toFixed(1)}%, logσ²=${wm.logUncertainty.toFixed(2)})${cfPart}`;
      } else {
        this.worldModelValue.textContent =
          'UNLOADED (Standby — no trained GRU World Model loaded; only physics + delayed sensors active)';
      }
    }

    if (!view.bundleLoaded) {
      this.s0SelectorValue.textContent =
        'UNTRAINED / UNLOADED — Learned S0 Policy & Intrinsic Selector inactive until RunBundle loads';
    } else if (view.intrinsicInfo) {
      const info = view.intrinsicInfo;
      const jComp = ((view.selectorJointStats[info.targetJointIndex]?.competenceFastEma ?? 0) * 100).toFixed(0);
      this.s0SelectorValue.textContent =
        `Goal ${info.targetJointId} -> ${info.targetRad.toFixed(2)} rad (${info.episodeProgressPct.toFixed(0)}%, err=${info.currentErrorNorm.toFixed(3)}) | Selector: ${info.selectionReason} (score=${info.priorityScore.toFixed(2)}, C=${jComp}%)`;
    } else if (view.mpcInfo) {
      this.s0SelectorValue.textContent =
        `WM-MPC Active | Pred Cost=${view.mpcInfo.bestCost.toFixed(2)} vs Zero-Action=${view.mpcInfo.zeroActionCost.toFixed(2)} (unc=${view.mpcInfo.predictedUncertainty.toFixed(4)})`;
    } else {
      const ranked = [...view.selectorJointStats].sort((a, b) => a.priorityScore - b.priorityScore);
      const nextTop = ranked[0];
      this.s0SelectorValue.textContent = nextTop
        ? `Mode=${view.mode} (S0 Policy idle) | Next Intrinsic Priority: ${nextTop.jointId} (p=${nextTop.priorityScore.toFixed(2)}, C=${(nextTop.competenceFastEma * 100).toFixed(0)}%)`
        : `Mode=${view.mode} (S0 Policy idle)`;
    }

    // 12-Joint Competence Grid
    for (let j = 0; j < this.jointCells.length; j++) {
      const {cell, pct} = this.jointCells[j];
      const isFocused = j === jIdx;
      cell.classList.toggle('is-active', isFocused);
      if (!view.bundleLoaded) {
        pct.textContent = '--';
        cell.classList.remove('is-strong', 'is-weak');
      } else {
        const comp =
          view.selectorJointStats[j]?.competenceFastEma ??
          view.perJointBundleSuccessRates?.[j] ??
          0;
        const valPct = Math.round(comp * 100);
        pct.textContent = `${valPct}%`;
        cell.classList.toggle('is-strong', valPct >= 70);
        cell.classList.toggle('is-weak', valPct < 70);
      }
    }
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    this.root.remove();
  }
}
