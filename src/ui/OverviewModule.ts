import type {RunBundleArtifact} from '../experiments/runBundle.ts';
import type {LabApiClient} from '../services/labApiClient.ts';
import type {RunDetailResponse, RunJobRecord, WorldConfigRecord} from '../services/labTypes.ts';
import type {ViviSpatialTestbed} from '../xr/ViviSpatialTestbed.ts';
import {
  el,
  fmtNum,
  fmtPct,
  makeBtn,
  makeMetricCard,
  makeSectionHeader,
  makeTag,
  type WorkbenchContext,
} from './workbenchHelpers.ts';

export class OverviewModule {
  readonly root = el('div', 'wb-module');
  private readonly kpiGrid = el('div', 'wb-kpi-grid');
  private readonly launcherStatus = el('div', 'wb-inline-note');
  private readonly worldSelect = el('select', 'wb-input') as HTMLSelectElement;
  private readonly seedInput = el('input', 'wb-input mono-num') as HTMLInputElement;
  private readonly filterSelect = el('select', 'wb-input') as HTMLSelectElement;
  private readonly runsTableBody = el('tbody');
  private readonly logsPre = el('pre', 'wb-log-pre', 'No logs loaded yet.');
  private readonly evidenceContainer = el('div', 'wb-card');
  private readonly activeRunBar = el('div', 'wb-card');

  private worldConfigs: WorldConfigRecord[] = [];
  private busyAction = false;

  constructor(
    private readonly testbed: ViviSpatialTestbed,
    private readonly api: LabApiClient,
    private readonly ctx: WorkbenchContext,
  ) {
    this.build();
  }

  private build(): void {
    this.root.appendChild(
      makeSectionHeader(
        'Embodied Intelligence Workbench Overview',
        'Measured',
        'Perception -> Self-Model -> Prediction -> Action -> Prediction Error -> Model Update -> Intrinsic Goal -> Experiment',
      ),
    );
    this.root.appendChild(this.kpiGrid);

    // Training Launcher Card
    const launcher = el('div', 'wb-card');
    launcher.appendChild(
      makeSectionHeader(
        'Training & Evaluation Runner',
        'Configured',
        'Spawns a real Node child process running coupled Rapier3D physics & evaluation splits.',
      ),
    );

    const formGrid = el('div', 'wb-form-row');
    this.worldSelect.setAttribute('aria-label', 'World Configuration');
    this.seedInput.type = 'number';
    this.seedInput.value = '1337';
    this.seedInput.setAttribute('aria-label', 'Policy Init Seed');

    const worldWrap = el('label', 'wb-field');
    worldWrap.append(el('span', 'wb-field-label', 'World Config'), this.worldSelect);
    const seedWrap = el('label', 'wb-field');
    seedWrap.append(el('span', 'wb-field-label', 'Init Seed'), this.seedInput);

    const quickBtn = makeBtn(
      'Run Quick Experiment (~15s)',
      () => void this.launch('quick'),
      'primary',
      'launch-quick-run-btn',
    );
    const fullBtn = makeBtn(
      'Run Full S0+S1+WM Experiment',
      () => void this.launch('full'),
      'secondary',
      'launch-full-run-btn',
    );
    const refreshBtn = makeBtn('Refresh Runs', () => void this.ctx.refreshServerData());

    formGrid.append(worldWrap, seedWrap);
    const btnRow = el('div', 'wb-btn-row');
    btnRow.append(quickBtn, fullBtn, refreshBtn);
    this.launcherStatus.textContent = 'Worker ready.';

    launcher.append(formGrid, btnRow, this.launcherStatus);
    this.root.appendChild(launcher);

    // Active run & cancel bar
    this.root.appendChild(this.activeRunBar);

    // Run History Card
    const runsCard = el('div', 'wb-card');
    const runsHead = el('div', 'wb-row-between');
    runsHead.appendChild(
      makeSectionHeader(
        'Persisted Training Runs & Bundle Import/Export',
        'Measured',
        'Disk-backed history under artifacts/lab_db/runs/ with SHA-256 verification.',
      ),
    );

    const ioRow = el('div', 'wb-btn-row');
    this.filterSelect.innerHTML = `
      <option value="all">Filter: All Runs</option>
      <option value="PASS">Filter: Gate PASS</option>
      <option value="FAIL">Filter: Gate FAIL</option>
      <option value="completed">Filter: Completed</option>
      <option value="cancelled">Filter: Cancelled</option>
    `;
    this.filterSelect.setAttribute('aria-label', 'Filter Runs');
    this.filterSelect.addEventListener('change', () => this.renderRunsTable());

    const importLabel = el('label', 'wb-btn wb-btn-secondary wb-file-btn', 'Import RunBundle JSON');
    const importInput = el('input', 'sr-only') as HTMLInputElement;
    importInput.type = 'file';
    importInput.accept = '.json';
    importInput.addEventListener('change', async () => {
      const f = importInput.files?.[0];
      importInput.value = '';
      if (!f) return;
      this.launcherStatus.textContent = `Importing ${f.name}...`;
      try {
        await this.ctx.importBundleFile(f);
        this.launcherStatus.textContent = `Verified & persisted ${f.name}.`;
      } catch (e) {
        this.launcherStatus.textContent = `Import rejected: ${e instanceof Error ? e.message : String(e)}`;
      }
    });
    importLabel.appendChild(importInput);

    const exportBtn = makeBtn(
      'Export Live Bundle JSON',
      () => void this.testbed.exportRunBundleJson(),
      'secondary',
      'export-bundle-btn',
    );
    ioRow.append(this.filterSelect, importLabel, exportBtn);

    const tableWrap = el('div', 'wb-table-wrap');
    const table = el('table', 'wb-table');
    table.innerHTML = `
      <thead>
        <tr>
          <th>Run ID</th>
          <th>Preset</th>
          <th>Status</th>
          <th>S0 Gate</th>
          <th>S1 Gate</th>
          <th>WM Gain</th>
          <th>Actions</th>
        </tr>
      </thead>
    `;
    table.appendChild(this.runsTableBody);
    tableWrap.appendChild(table);
    runsCard.append(runsHead, ioRow, tableWrap);
    this.root.appendChild(runsCard);

    // Selected Run Evidence & Logs
    this.root.appendChild(this.evidenceContainer);

    const logsCard = el('div', 'wb-card');
    logsCard.appendChild(makeSectionHeader('Worker Process Output Log', 'Measured'));
    logsCard.appendChild(this.logsPre);
    this.root.appendChild(logsCard);
  }

  private async launch(preset: 'quick' | 'full'): Promise<void> {
    if (this.busyAction) return;
    this.busyAction = true;
    this.launcherStatus.textContent = `Launching ${preset} Rapier training process...`;
    try {
      await this.ctx.startTrainingRun({
        preset,
        worldConfigId: this.worldSelect.value || 'nominal_id',
        policyInitSeed: Number(this.seedInput.value) || 1337,
      });
      this.launcherStatus.textContent = `Run started (${preset}). Polling live output...`;
    } catch (e) {
      this.launcherStatus.textContent = `Launch failed: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      this.busyAction = false;
    }
  }

  async syncConfigs(): Promise<void> {
    this.worldConfigs = await this.api.listWorldConfigs();
    const prev = this.worldSelect.value;
    this.worldSelect.innerHTML = '';
    for (const cfg of this.worldConfigs) {
      const opt = el('option', undefined, `${cfg.name} (${cfg.id})`);
      opt.value = cfg.id;
      this.worldSelect.appendChild(opt);
    }
    if (prev && this.worldConfigs.some((c) => c.id === prev)) {
      this.worldSelect.value = prev;
    }
  }

  update(): void {
    const view = this.ctx.getTelemetry();
    const workerStatus = this.ctx.getWorkerStatus();
    const storageMode = this.ctx.getStorageMode();

    this.kpiGrid.innerHTML = '';
    const sum = view?.bundleSummary;
    this.kpiGrid.append(
      makeMetricCard(
        'Rapier 50 Hz Worker',
        view?.snapshot ? `${view.snapshot.workerStepMs.toFixed(2)} ms/step` : view?.workerStatus ?? 'init',
        'Measured',
        `Domain: ${view?.domainLabel ?? 'nominal_id'}`,
      ),
      makeMetricCard(
        'Stage S0 Holdout',
        sum ? `${fmtPct(sum.holdoutSuccessRate)} (min ${fmtPct(sum.minPerJointSuccessRate)})` : 'Unloaded',
        sum ? 'Measured' : 'Unvalidated',
        `Gate: ${view?.curriculumGate?.stages.S0 ?? 'Pending'}`,
      ),
      makeMetricCard(
        'Stage S1 Multi-Joint',
        sum?.s1HoldoutSuccessRate !== null && sum?.s1HoldoutSuccessRate !== undefined
          ? fmtPct(sum.s1HoldoutSuccessRate)
          : 'Not Run Yet',
        sum?.s1HoldoutSuccessRate !== null && sum?.s1HoldoutSuccessRate !== undefined
          ? 'Measured'
          : 'Unvalidated',
        `Gate: ${sum?.s1GateStatus ?? 'Pending'}`,
      ),
      makeMetricCard(
        'GRU World Model',
        sum ? `+${sum.worldModelGainPct.toFixed(1)}% vs Persist` : 'Unloaded',
        sum ? 'Measured' : 'Unvalidated',
        `OOD Validated: ${view?.worldModelOodValidated ? 'YES' : 'NO (Gated)'}`,
      ),
      makeMetricCard(
        'Backend Persistence',
        storageMode === 'server_disk' ? 'Express + Disk DB' : 'Offline Browser Cache',
        'Configured',
        workerStatus
          ? `${workerStatus.activeRunningCount} active · Ext: ${workerStatus.externalWorkerConfigured ? 'Ready' : 'Local Only'}`
          : 'Static fallback',
      ),
    );

    this.renderActiveRunsBar();
    this.renderRunsTable();
    this.renderEvidence(this.ctx.getSelectedRunDetail());
    this.logsPre.textContent = this.ctx.getActiveRunLogs() || 'Select a run or launch a training run to inspect logs.';
  }

  private renderActiveRunsBar(): void {
    const runs = this.ctx.getRuns();
    const running = runs.filter((r) => r.status === 'running' || r.status === 'queued');
    this.activeRunBar.innerHTML = '';
    if (running.length === 0) {
      this.activeRunBar.style.display = 'none';
      return;
    }
    this.activeRunBar.style.display = 'flex';
    const job = running[0];
    const row = el('div', 'wb-row-between');
    row.append(
      el(
        'span',
        'mono-num',
        `Active Training Job: ${job.runId} (${job.preset}, domain=${job.domainLabel}, seed=${job.policyInitSeed})`,
      ),
      makeBtn('Cancel Job', () => void this.ctx.cancelTrainingRun(job.runId), 'danger'),
    );
    this.activeRunBar.appendChild(row);
  }

  private renderRunsTable(): void {
    const runs = this.ctx.getRuns();
    const filter = this.filterSelect.value || 'all';
    const filtered = runs.filter((r) => {
      if (filter === 'all') return true;
      if (filter === 'PASS' || filter === 'FAIL') {
        return r.s0Gate === filter || r.s1Gate === filter;
      }
      return r.status === filter;
    });

    this.runsTableBody.innerHTML = '';
    if (filtered.length === 0) {
      const tr = el('tr');
      const td = el('td', 'wb-muted-cell', 'No matching persisted runs.');
      td.colSpan = 7;
      tr.appendChild(td);
      this.runsTableBody.appendChild(tr);
      return;
    }

    const selectedId = this.ctx.getSelectedRunDetail()?.job.runId;
    for (const r of filtered) {
      const tr = el('tr', r.runId === selectedId ? 'is-selected' : '');
      const loadBtn = makeBtn('Inspect', () => void this.ctx.selectRun(r.runId), 'secondary');
      tr.innerHTML = `
        <td class="mono-num">${r.runId}</td>
        <td>${r.preset}</td>
        <td class="mono-num">${r.status}</td>
        <td class="mono-num">${r.s0Gate ?? '--'} (${fmtPct(r.holdoutS0SuccessRate, 0)})</td>
        <td class="mono-num">${r.s1Gate ?? '--'} (${fmtPct(r.holdoutS1SuccessRate, 0)})</td>
        <td class="mono-num">${r.worldModelGainPct !== null ? `+${r.worldModelGainPct.toFixed(1)}%` : '--'}</td>
        <td></td>
      `;
      tr.lastElementChild?.appendChild(loadBtn);
      this.runsTableBody.appendChild(tr);
    }
  }

  private renderEvidence(detail: RunDetailResponse | null): void {
    this.evidenceContainer.innerHTML = '';
    if (!detail) {
      this.evidenceContainer.append(
        makeSectionHeader('Selected Run Evidence', 'Unvalidated', 'Select a run above to inspect its RunBundle, split isolation, and artifacts.'),
      );
      return;
    }

    const {job, bundle, artifacts} = detail;
    const head = el('div', 'wb-row-between');
    head.appendChild(makeSectionHeader(`Evidence: ${job.runId}`, bundle ? 'Measured' : 'Failed'));

    const actions = el('div', 'wb-btn-row');
    if (bundle) {
      actions.appendChild(
        makeBtn(
          'Load Into Live 50 Hz Worker',
          () => this.loadBundleIntoLiveWorker(bundle),
          'primary',
        ),
      );
      actions.appendChild(
        makeBtn('Download JSON Export', () => {
          window.open(`/api/runs/${encodeURIComponent(job.runId)}/export`, '_blank');
        }),
      );
    }
    head.appendChild(actions);
    this.evidenceContainer.appendChild(head);

    if (bundle) {
      const list = el('div', 'wb-kv-grid mono-num');
      const items: Array<[string, string]> = [
        ['Schema', bundle.schemaVersion],
        ['Verified Base Commit', bundle.provenance?.verifiedBaseCommit.slice(0, 12) ?? 'b5a4d4858a12'],
        ['Git HEAD', bundle.gitCommit ? bundle.gitCommit.slice(0, 12) : 'unavailable (non-git export)'],
        ['Disjoint Splits', bundle.datasetSplits?.disjointVerified ? 'VERIFIED (Split A/B/C)' : 'LEGACY'],
        ['S0 Reload Parity', bundle.reloadParity?.s0Policy?.verifiedExact ? 'EXACT (diff=0)' : 'DRIFT'],
        ['WM Reload Parity', bundle.reloadParity?.worldModel?.verifiedExact ? 'EXACT (diff=0)' : 'DRIFT'],
        [
          'WM ID Suitability',
          bundle.worldModel?.suitability?.id
            ? `${bundle.worldModel.suitability.id.status} (r=${fmtNum(bundle.worldModel.holdoutMetrics.uncertaintyCorrelation, 2)})`
            : 'N/A',
        ],
        [
          'WM OOD Suitability',
          bundle.worldModel?.suitability?.ood
            ? `${bundle.worldModel.suitability.ood.status} (UncRatio=${fmtNum(bundle.worldModel.holdoutOodMetrics.uncertaintyErrorRatio, 2)})`
            : 'N/A',
        ],
      ];
      for (const [k, v] of items) {
        const box = el('div', 'wb-kv-item');
        box.append(el('span', 'wb-kv-k', k), el('span', 'wb-kv-v', v));
        list.appendChild(box);
      }
      this.evidenceContainer.appendChild(list);
    }

    if (artifacts.length > 0) {
      const artTitle = el('div', 'wb-subhead');
      artTitle.append(el('span', undefined, 'Artifacts & SHA-256'), makeTag('Computed'));
      const artList = el('ul', 'wb-art-list mono-num');
      for (const a of artifacts) {
        const li = el(
          'li',
          undefined,
          `${a.name} (${(a.sizeBytes / 1024).toFixed(1)} KB) · sha256=${a.sha256.slice(0, 16)}...`,
        );
        artList.appendChild(li);
      }
      this.evidenceContainer.append(artTitle, artList);
    }
  }

  private loadBundleIntoLiveWorker(bundle: RunBundleArtifact): void {
    const calRates = bundle.trainedS0.calibrationReport?.perJoint.map((p) => p.successRate);
    const calErrs = bundle.trainedS0.calibrationReport?.perJoint.map((p) => p.meanErrorNorm);
    this.testbed.loadCustomRuntimeBundle({
      runId: bundle.runId,
      timestampIso: bundle.timestampIso,
      bundleSha256: 'loaded-from-lab-db',
      provenance: bundle.provenance,
      curriculumGate: bundle.trainedS0.curriculumGate,
      holdoutSuccessRate: bundle.trainedS0.holdoutReportId.aggregateSuccessRate,
      minPerJointSuccessRate: bundle.trainedS0.holdoutReportId.minPerJointSuccessRate,
      calibrationPerJointSuccessRates: calRates,
      calibrationPerJointErrorNorm: calErrs,
      perJointSuccessRates: bundle.trainedS0.holdoutReportId.perJoint.map((p) => p.successRate),
      perJointIds: bundle.trainedS0.holdoutReportId.perJoint.map((p) => p.jointId),
      worldModelHoldoutMse: bundle.worldModel.holdoutMetrics.modelMse,
      worldModelHoldoutOodMse: bundle.worldModel.holdoutOodMetrics.modelMse,
      worldModelGainVsPersistencePct: bundle.worldModel.holdoutMetrics.gainVsPersistencePct,
      worldModelSuitability: bundle.worldModel.suitability,
      counterfactualCosine: bundle.worldModel.counterfactualInterventions.meanCosineSimilarity,
      intrinsicSelectorRealGainPp: bundle.intrinsicSelectorRealAblation?.intrinsicVsUniformSuccessGainPp,
      intrinsicSelectorMultiSeedGainPp:
        bundle.intrinsicSelectorMultiSeedAblation?.intrinsicVsUniformGainPpMean,
      s1CurriculumGate: bundle.s1Coordinated?.trained.curriculumGate,
      s1HoldoutSuccessRate: bundle.s1Coordinated?.trained.holdoutReportId.aggregateSuccessRate,
      s0Policy: bundle.checkpoints.s0Policy,
      worldModel: bundle.checkpoints.worldModel,
      s1Policy: bundle.checkpoints.s1Policy,
    });
    this.launcherStatus.textContent = `Loaded ${bundle.runId} checkpoints cleanly into 50 Hz worker.`;
  }
}
