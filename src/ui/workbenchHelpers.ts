import type {
  RunDetailResponse,
  RunJobRecord,
  WorkerProviderStatus,
} from '../services/labTypes.ts';
import type {TestbedTelemetryView} from '../xr/ViviSpatialTestbed.ts';

export type EpistemicTag =
  | 'Measured'
  | 'Computed'
  | 'Configured'
  | 'Demo'
  | 'Unvalidated'
  | 'Failed';

export type WorkbenchTabId =
  | 'overview'
  | 'body'
  | 'world'
  | 'motor'
  | 'predictive'
  | 'xr';

export interface WorkbenchContext {
  getTelemetry: () => TestbedTelemetryView | null;
  getRuns: () => RunJobRecord[];
  getSelectedRunDetail: () => RunDetailResponse | null;
  getWorkerStatus: () => WorkerProviderStatus | null;
  getStorageMode: () => 'server_disk' | 'browser_offline_cache';
  getActiveRunLogs: () => string;
  refreshServerData: (selectRunId?: string) => Promise<void>;
  selectRun: (runId: string) => Promise<void>;
  startTrainingRun: (req: {preset: 'quick' | 'full'; worldConfigId: string; policyInitSeed: number}) => Promise<void>;
  cancelTrainingRun: (runId: string) => Promise<void>;
  importBundleFile: (file: File) => Promise<void>;
}

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K,
  className?: string,
  text?: string,
): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

export function makeTag(kind: EpistemicTag, customLabel?: string): HTMLSpanElement {
  const span = el('span', `wb-etag wb-etag-${kind.toLowerCase()}`, `[${customLabel ?? kind}]`);
  return span;
}

export function makeSectionHeader(title: string, tag: EpistemicTag, subtitle?: string): HTMLDivElement {
  const wrap = el('div', 'wb-sec-head');
  const top = el('div', 'wb-sec-title-row');
  top.append(el('h3', 'wb-sec-title', title), makeTag(tag));
  wrap.appendChild(top);
  if (subtitle) {
    wrap.appendChild(el('p', 'wb-sec-sub', subtitle));
  }
  return wrap;
}

export function makeMetricCard(
  label: string,
  value: string,
  tag: EpistemicTag,
  note?: string,
): HTMLDivElement {
  const card = el('div', 'wb-kpi');
  const head = el('div', 'wb-kpi-head');
  head.append(el('span', 'wb-kpi-label', label), makeTag(tag));
  const val = el('div', 'wb-kpi-val mono-num', value);
  card.append(head, val);
  if (note) {
    card.appendChild(el('div', 'wb-kpi-note', note));
  }
  return card;
}

export function makeBtn(
  label: string,
  onClick: () => void,
  variant: 'primary' | 'secondary' | 'danger' = 'secondary',
  testId?: string,
): HTMLButtonElement {
  const b = el('button', `wb-btn wb-btn-${variant}`, label);
  b.type = 'button';
  if (testId) b.setAttribute('data-testid', testId);
  b.addEventListener('click', onClick);
  return b;
}

export function fmtPct(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '--';
  return `${(v * 100).toFixed(digits)}%`;
}

export function fmtNum(v: number | null | undefined, digits = 3): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '--';
  return v.toFixed(digits);
}
