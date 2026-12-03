import type {ViviSpatialTestbed} from '../xr/ViviSpatialTestbed.ts';
import {
  el,
  fmtNum,
  fmtPct,
  makeBtn,
  makeMetricCard,
  makeSectionHeader,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

export class PredictiveStudioModule {
  readonly root = el('div', 'wb-module');
  private readonly submodelGrid = el('div', 'wb-kpi-grid');
  private readonly oodGateCard = el('div', 'wb-card');
  private readonly probeBtn = makeBtn(
    'Counterfactual Probe',
    () => this.testbed.runCounterfactualProbe(),
    'primary',
    'cf-probe-btn',
  );
  private readonly oodProbeToggle = el('input') as HTMLInputElement;
  private readonly selectorCard = el('div', 'wb-card');
  private readonly traceBody = el('tbody');

  constructor(
    private readonly testbed: ViviSpatialTestbed,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'Predictive Intelligence, Submodels & Intrinsic Goal Selector',
        'Computed',
        'Separates Body Model (proprioception 0..23) vs Physics/Contact Model (24..35) vs Self-Model action attribution via counterfactual rollouts.',
      ),
    );
    this.root.appendChild(this.submodelGrid);

    // Controls + OOD Gate
    const probeCard = el('div', 'wb-card');
    probeCard.appendChild(
      makeSectionHeader('Counterfactual Probes & Perturbation Diagnostics', 'Measured'),
    );
    const btnRow = el('div', 'wb-btn-row');
    btnRow.append(
      this.probeBtn,
      makeBtn('Perturb Left Arm', () => this.testbed.perturbArm('left')),
      makeBtn('Perturb Right Arm', () => this.testbed.perturbArm('right')),
      makeBtn('Pulse Hand Touch', () => this.testbed.pulseContact(2)),
    );

    const oodRow = el('label', 'wb-check-row');
    this.oodProbeToggle.type = 'checkbox';
    this.oodProbeToggle.addEventListener('change', () => {
      this.testbed.setExperimentalOodMpc(this.oodProbeToggle.checked);
    });
    oodRow.append(
      this.oodProbeToggle,
      el('span', undefined, 'Allow Experimental WM-MPC Probe on Unvalidated OOD Domain (override safety block)'),
    );

    probeCard.append(btnRow, oodRow);
    this.root.appendChild(probeCard);
    this.root.appendChild(this.oodGateCard);
    this.root.appendChild(this.selectorCard);

    // Live Step Loop Trace
    const traceCard = el('div', 'wb-card');
    traceCard.appendChild(
      makeSectionHeader(
        'Live Prediction-Error & Update Trace (Observed -> Predicted -> Actual -> Error -> Unc -> Intrinsic)',
        'Measured',
      ),
    );
    const tWrap = el('div', 'wb-table-wrap');
    const tTable = el('table', 'wb-table');
    tTable.innerHTML = `
      <thead>
        <tr>
          <th>Step</th>
          <th>Joint</th>
          <th>Obs q</th>
          <th>App u</th>
          <th>Pred q̂</th>
          <th>Act q'</th>
          <th>Body MSE</th>
          <th>Phys MSE</th>
          <th>Self Share</th>
          <th>Attribution</th>
        </tr>
      </thead>
    `;
    tTable.appendChild(this.traceBody);
    tWrap.appendChild(tTable);
    traceCard.appendChild(tWrap);
    this.root.appendChild(traceCard);
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    const detail = this.ctx.getSelectedRunDetail();
    const bundle = detail?.bundle;
    const wm = view?.worldModelPred;
    const sub = wm?.submodels;

    this.probeBtn.disabled = !view?.bundleLoaded;
    this.oodProbeToggle.checked = Boolean(view?.experimentalOodMpc);

    this.submodelGrid.innerHTML = '';
    this.submodelGrid.append(
      makeMetricCard(
        '1. Body Model (Proprio)',
        sub ? sub.bodyModelMse.toFixed(5) : '--',
        wm?.modelSource === 'trained_gru_bundle' ? 'Computed' : 'Unvalidated',
        'Joint angles + velocities (ch 0..23)',
      ),
      makeMetricCard(
        '2. Physics/Contact Model',
        sub ? sub.physicsContactMse.toFixed(5) : '--',
        wm?.modelSource === 'trained_gru_bundle' ? 'Computed' : 'Unvalidated',
        'Vestibular IMU + 6 touch manifolds (ch 24..35)',
      ),
      makeMetricCard(
        '3. Self-Model Attribution',
        sub ? `${(sub.selfAttributionShare * 100).toFixed(0)}% Self` : '--',
        sub ? 'Computed' : 'Unvalidated',
        sub?.likelyExternalDisturbance ? 'External Disturbance Detected' : 'Nominal Action Causality',
      ),
      makeMetricCard(
        'Shared Latent ||h_t||_2',
        wm ? wm.sharedLatentNorm.toFixed(3) : '--',
        wm?.modelSource === 'trained_gru_bundle' ? 'Computed' : 'Unvalidated',
        `1-Step MSE: ${wm ? wm.oneStepMse.toFixed(5) : '--'} (+${wm ? wm.gainVsPersistencePct.toFixed(1) : '--'}%)`,
      ),
    );

    // OOD Gate + CF status
    this.oodGateCard.innerHTML = '';
    this.oodGateCard.appendChild(
      makeSectionHeader('World Model ID vs OOD Suitability & Uncertainty Calibration', 'Measured'),
    );
    const idSuit = bundle?.worldModel.suitability?.id;
    const oodSuit = bundle?.worldModel.suitability?.ood;
    const cf = view?.counterfactualTrial ?? bundle?.worldModel.counterfactualInterventions.details[0];
    const mpcNote = view?.mpcInfo?.status === 'blocked_unvalidated_ood'
      ? `MPC Status: BLOCKED ON OOD (${view.mpcInfo.reason})`
      : view?.mpcInfo
        ? `MPC Status: ${view.mpcInfo.status} (cost=${view.mpcInfo.bestCost.toFixed(2)})`
        : 'MPC Idle';

    const kv = el('div', 'wb-kv-grid mono-num');
    const rows: Array<[string, string]> = [
      ['ID Suitability', idSuit ? `${idSuit.status} — ${idSuit.reason}` : 'Pending'],
      ['OOD Suitability', oodSuit ? `${oodSuit.status} — ${oodSuit.reason}` : 'Pending'],
      ['WM Live OOD Gate', view?.worldModelOodValidated ? 'VALIDATED' : 'BLOCKED BY DEFAULT ON OOD'],
      ['Live MPC Status', mpcNote],
      [
        'Live CF Intervention',
        cf ? `${cf.jointId}: cos=${cf.cosineSimilarity.toFixed(3)}, predMSE=${cf.predictionMse.toFixed(5)}` : 'Click Counterfactual Probe',
      ],
    ];
    for (const [k, v] of rows) {
      const box = el('div', 'wb-kv-item');
      box.append(el('span', 'wb-kv-k', k), el('span', 'wb-kv-v', v));
      kv.appendChild(box);
    }
    this.oodGateCard.appendChild(kv);

    // Selector A/B/C & Live Reasoning
    this.selectorCard.innerHTML = '';
    this.selectorCard.appendChild(
      makeSectionHeader(
        'Intrinsic Experiment Selector (Split A Seeded — Zero Holdout Leakage)',
        'Measured',
      ),
    );
    const ms = bundle?.intrinsicSelectorMultiSeedAblation;
    if (ms) {
      const sTable = el('table', 'wb-table');
      sTable.innerHTML = `
        <thead>
          <tr><th>Ablation Arm (${ms.seeds.length} seeds)</th><th>Mean Success</th><th>95% CI</th><th>Mean MAE</th></tr>
        </thead>
        <tbody>
          <tr><td>Arm A: Uniform Random</td><td class="mono-num">${fmtPct(ms.arms.uniform.meanSuccessRate)}</td><td class="mono-num">±${fmtPct(ms.arms.uniform.ci95SuccessRate)}</td><td class="mono-num">${fmtNum(ms.arms.uniform.meanErrorNorm, 3)}</td></tr>
          <tr><td>Arm B: Competence Weighted Only</td><td class="mono-num">${fmtPct(ms.arms.competenceWeighted.meanSuccessRate)}</td><td class="mono-num">±${fmtPct(ms.arms.competenceWeighted.ci95SuccessRate)}</td><td class="mono-num">${fmtNum(ms.arms.competenceWeighted.meanErrorNorm, 3)}</td></tr>
          <tr><td>Arm C: Intrinsic (Gap+LP+Unc-Effort)</td><td class="mono-num">${fmtPct(ms.arms.intrinsic.meanSuccessRate)}</td><td class="mono-num">±${fmtPct(ms.arms.intrinsic.ci95SuccessRate)}</td><td class="mono-num">${fmtNum(ms.arms.intrinsic.meanErrorNorm, 3)}</td></tr>
        </tbody>
      `;
      this.selectorCard.appendChild(sTable);
    }
    const info = view?.intrinsicInfo;
    if (info) {
      this.selectorCard.appendChild(
        el(
          'div',
          'wb-inline-note mono-num',
          `Live Choice: ${info.targetJointId} -> ${info.targetRad.toFixed(2)} rad (${info.selectionReason}) | Seed=${info.seedingSource} | Gap=${info.competenceGap.toFixed(2)} LP=${info.learningProgress.toFixed(2)} Unc=${info.normalizedUncertainty.toFixed(2)} Eff=${info.effortPenalty.toFixed(2)}`,
        ),
      );
    }

    // Live Trace Table
    const history = view?.predictiveTraceHistory ?? [];
    this.traceBody.innerHTML = '';
    if (history.length === 0) {
      this.traceBody.innerHTML = '<tr><td colspan="10" class="wb-muted-cell">Waiting for 50 Hz World Model inference steps...</td></tr>';
      return;
    }
    const recent = [...history].reverse().slice(0, 12);
    for (const r of recent) {
      const tr = el('tr');
      tr.innerHTML = `
        <td class="mono-num">${r.step}</td>
        <td class="mono-num">${r.jointId}</td>
        <td class="mono-num">${r.observedQ.toFixed(3)}</td>
        <td class="mono-num">${r.appliedAction.toFixed(3)}</td>
        <td class="mono-num">${r.predictedQ.toFixed(3)}</td>
        <td class="mono-num">${r.actualNextQ.toFixed(3)}</td>
        <td class="mono-num">${r.bodyErrorMse.toFixed(5)}</td>
        <td class="mono-num">${r.physicsErrorMse.toFixed(5)}</td>
        <td class="mono-num">${(r.selfAttributionShare * 100).toFixed(0)}%</td>
        <td>${r.externalDisturbance ? 'External Disturbance' : 'Self Action'}</td>
      `;
      this.traceBody.appendChild(tr);
    }
  }
}
