import type {RunBundleArtifact} from '../experiments/runBundle.ts';
import {LabApiClient} from '../services/labApiClient.ts';
import type {
  RunDetailResponse,
  RunJobRecord,
  WorkerProviderStatus,
} from '../services/labTypes.ts';
import type {ViviSpatialTestbed, TestbedTelemetryView} from '../xr/ViviSpatialTestbed.ts';
import {BodyStudioModule} from './BodyStudioModule.ts';
import {MotorStudioModule} from './MotorStudioModule.ts';
import {OverviewModule} from './OverviewModule.ts';
import {PredictiveStudioModule} from './PredictiveStudioModule.ts';
import {WorldStudioModule} from './WorldStudioModule.ts';
import {XrRuntimeModule} from './XrRuntimeModule.ts';
import {el, makeBtn, type WorkbenchContext, type WorkbenchTabId} from './workbenchHelpers.ts';

const TABS: Array<{id: WorkbenchTabId; label: string}> = [
  {id: 'overview', label: 'Overview & Runs'},
  {id: 'body', label: 'Body & Sensors'},
  {id: 'world', label: 'World & Physics'},
  {id: 'motor', label: 'Motor Learning'},
  {id: 'predictive', label: 'Predictive Intel'},
  {id: 'xr', label: 'XR & Vivi'},
];

export class WorkbenchApp {
  private readonly root = el('div', 'wb-root');
  private readonly topBar = el('header', 'wb-topbar');
  private readonly topTitle = el('div', 'wb-top-title');
  private readonly topSummary = el('div', 'wb-top-summary mono-num');
  private readonly toggleDrawerBtn: HTMLButtonElement;

  private readonly drawer = el('aside', 'wb-drawer');
  private readonly nav = el('nav', 'wb-tabs');
  private readonly content = el('main', 'wb-content');

  private readonly api = new LabApiClient();
  private readonly tabBtns = new Map<WorkbenchTabId, HTMLButtonElement>();
  private readonly modules: Record<WorkbenchTabId, {root: HTMLElement; update: () => void}>;

  private activeTab: WorkbenchTabId = 'overview';
  private drawerOpen = true;
  private latestTelemetry: TestbedTelemetryView | null = null;
  private runs: RunJobRecord[] = [];
  private selectedRunDetail: RunDetailResponse | null = null;
  private workerStatus: WorkerProviderStatus | null = null;
  private activeRunLogs = '';
  private pollTimer: number | null = null;
  private renderScheduled = false;

  private readonly overviewModule: OverviewModule;
  private readonly bodyModule: BodyStudioModule;
  private readonly worldModule: WorldStudioModule;
  private readonly motorModule: MotorStudioModule;
  private readonly predictiveModule: PredictiveStudioModule;
  private readonly xrModule: XrRuntimeModule;

  constructor(private readonly testbed: ViviSpatialTestbed) {
    this.root.setAttribute('aria-label', 'Vivi Embodied Intelligence Development Lab');

    // Top minimal telemetry header (<= 48px)
    this.topTitle.textContent = 'Vivi Embodied Intelligence Lab';
    this.topSummary.setAttribute('data-testid', 'bundle-domain-bar');
    this.topSummary.textContent = 'Rapier: Initializing · RunBundle: Checking...';

    this.toggleDrawerBtn = makeBtn(
      'Full 3D / XR View (H)',
      () => this.setDrawerOpen(!this.drawerOpen),
      'secondary',
      'toggle-workbench-btn',
    );
    this.toggleDrawerBtn.setAttribute('aria-expanded', 'true');

    const quickModeRow = el('div', 'wb-top-actions');
    quickModeRow.append(this.topSummary, this.toggleDrawerBtn);
    this.topBar.append(this.topTitle, quickModeRow);

    const ctx: WorkbenchContext = {
      getTelemetry: () => this.latestTelemetry,
      getRuns: () => this.runs,
      getSelectedRunDetail: () => this.selectedRunDetail,
      getWorkerStatus: () => this.workerStatus,
      getStorageMode: () => this.api.storageMode,
      getActiveRunLogs: () => this.activeRunLogs,
      refreshServerData: (id) => this.refreshServerData(id),
      selectRun: (id) => this.selectRun(id),
      startTrainingRun: (req) => this.startTrainingRun(req),
      cancelTrainingRun: (id) => this.cancelTrainingRun(id),
      importBundleFile: (f) => this.importBundleFile(f),
    };

    this.overviewModule = new OverviewModule(testbed, this.api, ctx);
    this.bodyModule = new BodyStudioModule(this.api, ctx);
    this.worldModule = new WorldStudioModule(testbed, this.api, ctx);
    this.motorModule = new MotorStudioModule(testbed, ctx);
    this.predictiveModule = new PredictiveStudioModule(testbed, ctx);
    this.xrModule = new XrRuntimeModule(testbed, ctx);

    this.modules = {
      overview: this.overviewModule,
      body: this.bodyModule,
      world: this.worldModule,
      motor: this.motorModule,
      predictive: this.predictiveModule,
      xr: this.xrModule,
    };

    // 6-Module Navigation
    this.nav.setAttribute('aria-label', 'Workbench Modules');
    for (const tab of TABS) {
      const btn = makeBtn(
        tab.label,
        () => this.switchTab(tab.id),
        'secondary',
        `module-tab-${tab.id}`,
      );
      btn.classList.add('wb-tab-btn');
      btn.setAttribute('aria-selected', tab.id === this.activeTab ? 'true' : 'false');
      this.tabBtns.set(tab.id, btn);
      this.nav.appendChild(btn);
    }

    for (const tab of TABS) {
      const mod = this.modules[tab.id];
      mod.root.hidden = tab.id !== this.activeTab;
      this.content.appendChild(mod.root);
    }

    this.drawer.append(this.nav, this.content);
    this.root.append(this.topBar, this.drawer);
    document.body.appendChild(this.root);

    window.addEventListener('keydown', this.onKeyDown);
    void this.initData();
  }

  private async initData(): Promise<void> {
    await Promise.all([
      this.overviewModule.syncConfigs(),
      this.bodyModule.syncConfigs(),
      this.worldModule.syncConfigs(),
      this.refreshServerData(),
    ]);
    this.pollTimer = window.setInterval(() => {
      const hasRunning = this.runs.some((r) => r.status === 'running' || r.status === 'queued');
      if (hasRunning) {
        void this.refreshServerData(this.selectedRunDetail?.job.runId);
      }
    }, 1500);
  }

  async refreshServerData(selectRunId?: string): Promise<void> {
    const [status, runs] = await Promise.all([
      this.api.getWorkerStatus(),
      this.api.listRuns(),
    ]);
    this.workerStatus = status;
    this.runs = runs;

    const targetId = selectRunId ?? this.selectedRunDetail?.job.runId ?? runs[0]?.runId;
    if (targetId) {
      await this.selectRun(targetId);
    } else {
      this.renderActiveModule();
    }
  }

  async selectRun(runId: string): Promise<void> {
    const [detail, logsRes] = await Promise.all([
      this.api.getRunDetail(runId),
      this.api.getRunLogs(runId).catch(() => null),
    ]);
    this.selectedRunDetail = detail;
    if (logsRes) {
      this.activeRunLogs = logsRes.logs;
    }
    this.renderActiveModule();
  }

  async startTrainingRun(req: {
    preset: 'quick' | 'full';
    worldConfigId: string;
    policyInitSeed: number;
  }): Promise<void> {
    const job = await this.api.startRun(req);
    await this.refreshServerData(job.runId);
  }

  async cancelTrainingRun(runId: string): Promise<void> {
    await this.api.cancelRun(runId);
    await this.refreshServerData(runId);
  }

  async importBundleFile(file: File): Promise<void> {
    const text = await file.text();
    const parsed = JSON.parse(text) as RunBundleArtifact | {bundle: RunBundleArtifact};
    const bundle = 'bundle' in parsed && parsed.bundle ? parsed.bundle : (parsed as RunBundleArtifact);
    const {job} = await this.api.importRunBundle(bundle);
    await this.refreshServerData(job.runId);
  }

  switchTab(tabId: WorkbenchTabId): void {
    this.activeTab = tabId;
    for (const tab of TABS) {
      const btn = this.tabBtns.get(tab.id);
      const isAct = tab.id === tabId;
      btn?.classList.toggle('is-active', isAct);
      btn?.setAttribute('aria-selected', String(isAct));
      this.modules[tab.id].root.hidden = !isAct;
    }
    if (!this.drawerOpen) {
      this.setDrawerOpen(true);
    }
    this.renderActiveModule();
  }

  setDrawerOpen(open: boolean): void {
    this.drawerOpen = open;
    this.drawer.hidden = !open;
    this.toggleDrawerBtn.textContent = open ? 'Full 3D / XR View (H)' : 'Open Workbench (H)';
    this.toggleDrawerBtn.setAttribute('aria-expanded', String(open));
  }

  private onKeyDown = (event: KeyboardEvent): void => {
    const tag = (event.target as HTMLElement | null)?.tagName?.toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    if (event.key.toLowerCase() === 'h' && !event.metaKey && !event.ctrlKey) {
      this.setDrawerOpen(!this.drawerOpen);
    }
  };

  update(view: TestbedTelemetryView): void {
    this.latestTelemetry = view;
    document.body.dataset.state = 'running';
    document.body.dataset.worker = view.workerStatus;
    document.body.dataset.mode = view.mode;
    document.body.dataset.domain = view.domainLabel;
    document.body.dataset.bundle = view.bundleLoaded ? 'loaded' : 'unloaded';
    if (view.diagnostics) {
      document.body.dataset.workspace = view.diagnostics.workspace;
      document.body.dataset.steps = String(view.diagnostics.stepCount);
    }

    const ms = view.snapshot ? `${view.snapshot.workerStepMs.toFixed(2)}ms` : '--';
    const gate = view.curriculumGate?.stages.S0 ?? 'Pending';
    const s1 = view.s1CurriculumGate?.status ?? '--';
    const oodStr = view.isOodDomain ? 'OOD' : 'ID';
    this.topSummary.textContent =
      `50Hz (${ms}) · Mode:${view.mode} · Dom:${oodStr} · S0:${gate} · S1:${s1}`;

    if (!this.renderScheduled) {
      this.renderScheduled = true;
      requestAnimationFrame(() => {
        this.renderScheduled = false;
        this.renderActiveModule();
      });
    }
  }

  private renderActiveModule(): void {
    if (!this.drawerOpen) return;
    this.modules[this.activeTab].update();
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    if (this.pollTimer !== null) {
      window.clearInterval(this.pollTimer);
    }
    this.root.remove();
  }
}
