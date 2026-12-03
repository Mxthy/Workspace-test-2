import {VIVI_JOINTS, type PolicyMode} from '../sim/viviContract.ts';
import type {ViviSpatialTestbed} from '../xr/ViviSpatialTestbed.ts';
import {
  el,
  fmtNum,
  fmtPct,
  makeBtn,
  makeSectionHeader,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

const POLICY_MODES: Array<{
  mode: PolicyMode;
  label: string;
  requiresBundle?: boolean;
  requiresS1?: boolean;
}> = [
  {mode: 'babbling', label: 'Babbling S0'},
  {mode: 'learned_s0', label: 'Learned S0', requiresBundle: true},
  {mode: 'learned_s1', label: 'Learned S1', requiresBundle: true, requiresS1: true},
  {mode: 'mpc_wm', label: 'WM-MPC', requiresBundle: true},
  {mode: 'reach', label: 'Reach Ref [Demo]'},
  {mode: 'home', label: 'Home Hold'},
  {mode: 'rest', label: 'Rest'},
];

export class MotorStudioModule {
  readonly root = el('div', 'wb-module');
  private readonly modeButtons = new Map<PolicyMode, HTMLButtonElement>();
  private readonly ladderBody = el('tbody');
  private readonly s0CompBody = el('tbody');
  private readonly s1CompBody = el('tbody');
  private readonly jointGrid = el('div', 'wb-joint-grid');
  private readonly jointCells: Array<{cell: HTMLDivElement; pct: HTMLSpanElement}> = [];

  constructor(
    private readonly testbed: ViviSpatialTestbed,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'Motor Learning & Curriculum Ladder (S0–S5)',
        'Measured',
        'Live policy actuation modes plus real sealed holdout evaluations vs baselines. Stages S2–S5 are unimplemented roadmap stages.',
      ),
    );

    // Live Policy Mode Switcher
    const modeCard = el('div', 'wb-card');
    modeCard.appendChild(
      makeSectionHeader('Live Controller & Stimulus Modes', 'Configured'),
    );
    const modeRow = el('div', 'wb-btn-row');
    for (const item of POLICY_MODES) {
      const b = makeBtn(item.label, () => this.testbed.setMode(item.mode), 'secondary');
      b.dataset.mode = item.mode;
      this.modeButtons.set(item.mode, b);
      modeRow.appendChild(b);
    }
    const stimRow = el('div', 'wb-btn-row');
    stimRow.append(
      makeBtn('Perturb Left Arm', () => this.testbed.perturbArm('left')),
      makeBtn('Audio Ping', () => this.testbed.triggerAudioCue()),
      makeBtn('Pulse Touch', () => this.testbed.pulseContact(2)),
      makeBtn('Reset Simulation', () => this.testbed.resetAll()),
    );
    modeCard.append(modeRow, stimRow);
    this.root.appendChild(modeCard);

    // Curriculum Ladder S0..S5
    const ladderCard = el('div', 'wb-card');
    ladderCard.appendChild(
      makeSectionHeader('Curriculum Stage Gates (S0–S5 Honesty Ledger)', 'Measured'),
    );
    const ladderTable = el('table', 'wb-table');
    ladderTable.innerHTML = '<thead><tr><th>Stage</th><th>Scope</th><th>Status</th><th>Evidence</th></tr></thead>';
    ladderTable.appendChild(this.ladderBody);
    ladderCard.appendChild(ladderTable);
    this.root.appendChild(ladderCard);

    // S0 Baselines vs Holdout ID/OOD Table
    const s0Card = el('div', 'wb-card');
    s0Card.appendChild(
      makeSectionHeader(
        'S0 Single-Joint Policy vs Baselines (Sustained Settling + Convergence-Aware Stability)',
        'Measured',
      ),
    );
    const s0Wrap = el('div', 'wb-table-wrap');
    const s0Table = el('table', 'wb-table');
    s0Table.innerHTML = `
      <thead>
        <tr>
          <th>Policy</th>
          <th>Success</th>
          <th>Settled</th>
          <th>Min Joint</th>
          <th>Mean Err</th>
          <th>Settle Steps</th>
          <th>Stab (Conv)</th>
        </tr>
      </thead>
    `;
    s0Table.appendChild(this.s0CompBody);
    s0Wrap.appendChild(s0Table);
    s0Card.appendChild(s0Wrap);
    this.root.appendChild(s0Card);

    // S1 Multi-Joint Table
    const s1Card = el('div', 'wb-card');
    s1Card.appendChild(
      makeSectionHeader('S1 Coupled Multi-Joint Coordination (Left / Right / Bimanual+Gaze)', 'Measured'),
    );
    const s1Wrap = el('div', 'wb-table-wrap');
    const s1Table = el('table', 'wb-table');
    s1Table.innerHTML = `
      <thead>
        <tr>
          <th>Policy</th>
          <th>Success</th>
          <th>Settled</th>
          <th>Min Group</th>
          <th>Active Err</th>
          <th>Settle Steps</th>
        </tr>
      </thead>
    `;
    s1Table.appendChild(this.s1CompBody);
    s1Wrap.appendChild(s1Table);
    s1Card.appendChild(s1Wrap);
    this.root.appendChild(s1Card);

    // 12-Joint Competence Grid
    const jCard = el('div', 'wb-card');
    jCard.appendChild(
      makeSectionHeader(
        '12-Joint Live Competence EMA vs Sealed Holdout',
        'Computed',
        'Live selector competence tracks Calibration Split A seeding + runtime outcomes (never Holdout leakage).',
      ),
    );
    this.jointGrid.setAttribute('data-testid', 'per-joint-competence');
    for (const spec of VIVI_JOINTS) {
      const cell = el('div', 'wb-joint-cell');
      const name = el('span', 'wb-joint-name mono-num', spec.id);
      const pct = el('span', 'wb-joint-pct mono-num', '--');
      cell.append(name, pct);
      this.jointGrid.appendChild(cell);
      this.jointCells.push({cell, pct});
    }
    jCard.appendChild(this.jointGrid);
    this.root.appendChild(jCard);
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    const detail = this.ctx.getSelectedRunDetail();
    const bundle = detail?.bundle;

    for (const item of POLICY_MODES) {
      const btn = this.modeButtons.get(item.mode);
      if (!btn) continue;
      const locked =
        Boolean(item.requiresBundle && !view?.bundleLoaded) ||
        Boolean(item.requiresS1 && !view?.bundleSummary?.hasS1Policy);
      btn.disabled = locked;
      const active = item.mode === view?.mode && !locked;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    // Ladder
    const s0Gate = bundle?.trainedS0.curriculumGate.stages.S0 ?? view?.curriculumGate?.stages.S0 ?? 'Unloaded';
    const s1Gate =
      bundle?.s1Coordinated?.trained.curriculumGate.status ??
      view?.s1CurriculumGate?.status ??
      'Not Evaluated';
    this.ladderBody.innerHTML = `
      <tr>
        <td class="mono-num">S0</td>
        <td>Isolated 12-DoF Joint Goal Babbling</td>
        <td class="mono-num">${s0Gate}</td>
        <td>60 coupled Rapier holdout episodes + baselines</td>
      </tr>
      <tr>
        <td class="mono-num">S1</td>
        <td>Coordinated Multi-Joint Reaching & Gaze</td>
        <td class="mono-num">${s1Gate}</td>
        <td>3 groups (L arm, R arm, Bimanual+Gaze) on coupled Rapier</td>
      </tr>
      <tr><td class="mono-num">S2</td><td>Spatio-Goal Reaching in 3D Coordinates</td><td>[Unvalidated] Roadmap Only</td><td>Pending S1 stabilization</td></tr>
      <tr><td class="mono-num">S3</td><td>Contact & Object Manipulation</td><td>[Unvalidated] Roadmap Only</td><td>Pending S2</td></tr>
      <tr><td class="mono-num">S4</td><td>Tool / Dual-Arm Balance & Perturbation</td><td>[Unvalidated] Roadmap Only</td><td>Pending S3</td></tr>
      <tr><td class="mono-num">S5</td><td>Autonomous Open-Ended Curriculum</td><td>[Unvalidated] Roadmap Only</td><td>Pending S4</td></tr>
    `;

    // S0 comparison
    this.s0CompBody.innerHTML = '';
    if (bundle) {
      const reports = [
        bundle.baselines.homeHold,
        bundle.baselines.maskedRandom,
        bundle.baselines.untrainedInitial,
        bundle.trainedS0.holdoutReportId,
        bundle.trainedS0.holdoutReportOod,
      ];
      for (const r of reports) {
        const tr = el('tr');
        tr.innerHTML = `
          <td>${r.policyName}</td>
          <td class="mono-num">${fmtPct(r.aggregateSuccessRate)}</td>
          <td class="mono-num">${fmtPct(r.aggregateSettledRate ?? r.aggregateSuccessRate)}</td>
          <td class="mono-num">${fmtPct(r.minPerJointSuccessRate)}</td>
          <td class="mono-num">${fmtNum(r.meanErrorNorm, 3)}</td>
          <td class="mono-num">${fmtNum(r.meanSettlingSteps, 1)}</td>
          <td class="mono-num">${fmtNum(r.meanStabilityScore, 3)}</td>
        `;
        this.s0CompBody.appendChild(tr);
      }
    } else {
      this.s0CompBody.innerHTML = '<tr><td colspan="7" class="wb-muted-cell">Select or run a RunBundle in Overview to inspect baseline vs holdout metrics.</td></tr>';
    }

    // S1 comparison
    this.s1CompBody.innerHTML = '';
    const s1 = bundle?.s1Coordinated;
    if (s1) {
      const list = [
        s1.baselines.homeHold,
        s1.baselines.coupledRandom,
        s1.baselines.untrainedInitial,
        s1.trained.holdoutReportId,
        s1.trained.holdoutReportOod,
      ];
      for (const r of list) {
        const tr = el('tr');
        tr.innerHTML = `
          <td>${r.policyName}</td>
          <td class="mono-num">${fmtPct(r.aggregateSuccessRate)}</td>
          <td class="mono-num">${fmtPct(r.aggregateSettledRate)}</td>
          <td class="mono-num">${fmtPct(r.minGroupSuccessRate)}</td>
          <td class="mono-num">${fmtNum(r.meanActiveErrorNorm, 3)}</td>
          <td class="mono-num">${fmtNum(r.meanSettlingSteps, 1)}</td>
        `;
        this.s1CompBody.appendChild(tr);
      }
    } else {
      this.s1CompBody.innerHTML = '<tr><td colspan="6" class="wb-muted-cell">No S1 checkpoint artifact in selected bundle yet; run Quick or Full experiment.</td></tr>';
    }

    // 12-Joint Competence Grid
    const activeJ = view?.intrinsicInfo?.targetJointIndex ?? view?.snapshot?.activeJointIndex ?? -1;
    for (let j = 0; j < this.jointCells.length; j++) {
      const {cell, pct} = this.jointCells[j];
      cell.classList.toggle('is-active', j === activeJ);
      if (!view?.bundleLoaded) {
        pct.textContent = '--';
        cell.classList.remove('is-strong', 'is-weak');
      } else {
        const liveComp = view.selectorJointStats[j]?.competenceFastEma ?? 0;
        const holdRate = view.perJointBundleSuccessRates?.[j];
        pct.textContent = holdRate !== undefined
          ? `E:${Math.round(liveComp * 100)}% / H:${Math.round(holdRate * 100)}%`
          : `E:${Math.round(liveComp * 100)}%`;
        cell.classList.toggle('is-strong', liveComp >= 0.7);
        cell.classList.toggle('is-weak', liveComp < 0.7);
      }
    }
  }
}
