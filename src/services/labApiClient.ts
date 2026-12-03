import type {RunBundleArtifact} from '../experiments/runBundle.ts';
import {NOMINAL_DOMAIN_CONFIG, OOD_DOMAIN_CONFIG} from '../physics/environmentInterface.ts';
import {DOF_COUNT, VIVI_ANTHROPOMETRY} from '../sim/viviContract.ts';
import type {
  BodyConfigRecord,
  RunDetailResponse,
  RunJobRecord,
  StartRunRequest,
  WorkerProviderStatus,
  WorldConfigRecord,
} from './labTypes.ts';

export type StorageMode = 'server_disk' | 'browser_offline_cache';

const LS_BODY_KEY = 'vivi_lab_offline_body_configs_v1';
const LS_WORLD_KEY = 'vivi_lab_offline_world_configs_v1';

const DEFAULT_OFFLINE_BODY: BodyConfigRecord[] = [
  {
    id: 'vivi_nominal_v2',
    name: 'DCs_Vivi_n_v01 Nominal 12-DoF',
    version: '2.0.0',
    createdAtIso: '2026-01-01T00:00:00.000Z',
    dofCount: DOF_COUNT,
    upperArmLengthM: VIVI_ANTHROPOMETRY.upperArmLength,
    forearmLengthM: VIVI_ANTHROPOMETRY.forearmLength,
    shoulderHalfWidthM: VIVI_ANTHROPOMETRY.shoulderHalfWidth,
    massNotes: 'Arm lengths measured from VRM; masses provisional.',
    notes: 'Canonical 12-DoF coupled contract.',
    lockedContract: true,
    originTag: 'measured_vrm_geometry',
  },
];

const DEFAULT_OFFLINE_WORLD: WorldConfigRecord[] = [
  {
    id: 'nominal_id',
    name: 'Nominal In-Distribution',
    version: '1.0.0',
    createdAtIso: '2026-01-01T00:00:00.000Z',
    isOod: false,
    domainConfig: {...NOMINAL_DOMAIN_CONFIG},
    notes: 'Nominal ID training/holdout config.',
  },
  {
    id: 'ood_heavy_weak_delayed',
    name: 'OOD Heavy / Weak / Delayed',
    version: '1.0.0',
    createdAtIso: '2026-01-01T00:00:00.000Z',
    isOod: true,
    domainConfig: {...OOD_DOMAIN_CONFIG},
    notes: 'OOD stress domain.',
  },
];

export class LabApiClient {
  storageMode: StorageMode = 'server_disk';

  private async requestJson<T>(url: string, init?: RequestInit): Promise<T> {
    const resp = await fetch(url, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
    const text = await resp.text();
    const data = text ? (JSON.parse(text) as Record<string, unknown>) : {};
    if (!resp.ok) {
      const msg = typeof data.error === 'string' ? data.error : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data as T;
  }

  async getWorkerStatus(): Promise<WorkerProviderStatus | null> {
    try {
      const status = await this.requestJson<WorkerProviderStatus>('/api/worker/status');
      this.storageMode = 'server_disk';
      return status;
    } catch {
      this.storageMode = 'browser_offline_cache';
      return null;
    }
  }

  async listRuns(filters?: {
    status?: string;
    stage?: string;
    gate?: string;
  }): Promise<RunJobRecord[]> {
    const qs = new URLSearchParams();
    if (filters?.status) qs.set('status', filters.status);
    if (filters?.stage) qs.set('stage', filters.stage);
    if (filters?.gate) qs.set('gate', filters.gate);
    const suffix = qs.toString() ? `?${qs.toString()}` : '';
    try {
      const res = await this.requestJson<{runs: RunJobRecord[]}>(`/api/runs${suffix}`);
      this.storageMode = 'server_disk';
      return res.runs;
    } catch {
      this.storageMode = 'browser_offline_cache';
      return [];
    }
  }

  async getRunDetail(runId: string): Promise<RunDetailResponse | null> {
    try {
      return await this.requestJson<RunDetailResponse>(
        `/api/runs/${encodeURIComponent(runId)}`,
      );
    } catch {
      return null;
    }
  }

  async startRun(req: StartRunRequest): Promise<RunJobRecord> {
    const res = await this.requestJson<{job: RunJobRecord}>('/api/runs', {
      method: 'POST',
      body: JSON.stringify(req),
    });
    return res.job;
  }

  async cancelRun(runId: string): Promise<RunJobRecord> {
    const res = await this.requestJson<{job: RunJobRecord}>(
      `/api/runs/${encodeURIComponent(runId)}/cancel`,
      {method: 'POST'},
    );
    return res.job;
  }

  async getRunLogs(runId: string): Promise<{runId: string; status: string; logs: string}> {
    return this.requestJson<{runId: string; status: string; logs: string}>(
      `/api/runs/${encodeURIComponent(runId)}/logs`,
    );
  }

  async importRunBundle(bundle: RunBundleArtifact): Promise<{job: RunJobRecord}> {
    return this.requestJson<{job: RunJobRecord}>('/api/runs/import', {
      method: 'POST',
      body: JSON.stringify(bundle),
    });
  }

  async listBodyConfigs(): Promise<BodyConfigRecord[]> {
    try {
      const res = await this.requestJson<{configs: BodyConfigRecord[]}>('/api/configs/body');
      this.storageMode = 'server_disk';
      return res.configs;
    } catch {
      this.storageMode = 'browser_offline_cache';
      const raw = localStorage.getItem(LS_BODY_KEY);
      return raw ? (JSON.parse(raw) as BodyConfigRecord[]) : [...DEFAULT_OFFLINE_BODY];
    }
  }

  async saveBodyConfig(input: Partial<BodyConfigRecord> & {name: string}): Promise<BodyConfigRecord> {
    try {
      const res = await this.requestJson<{config: BodyConfigRecord}>('/api/configs/body', {
        method: 'POST',
        body: JSON.stringify(input),
      });
      this.storageMode = 'server_disk';
      return res.config;
    } catch {
      this.storageMode = 'browser_offline_cache';
      const current = await this.listBodyConfigs();
      const record: BodyConfigRecord = {
        ...DEFAULT_OFFLINE_BODY[0],
        ...input,
        id: input.id || `body_${Date.now()}`,
        createdAtIso: new Date().toISOString(),
        lockedContract: true,
      };
      const updated = [...current.filter((c) => c.id !== record.id), record];
      localStorage.setItem(LS_BODY_KEY, JSON.stringify(updated));
      return record;
    }
  }

  async listWorldConfigs(): Promise<WorldConfigRecord[]> {
    try {
      const res = await this.requestJson<{configs: WorldConfigRecord[]}>('/api/configs/world');
      this.storageMode = 'server_disk';
      return res.configs;
    } catch {
      this.storageMode = 'browser_offline_cache';
      const raw = localStorage.getItem(LS_WORLD_KEY);
      return raw ? (JSON.parse(raw) as WorldConfigRecord[]) : [...DEFAULT_OFFLINE_WORLD];
    }
  }

  async saveWorldConfig(
    input: Partial<WorldConfigRecord> & {name: string},
  ): Promise<WorldConfigRecord> {
    try {
      const res = await this.requestJson<{config: WorldConfigRecord}>('/api/configs/world', {
        method: 'POST',
        body: JSON.stringify(input),
      });
      this.storageMode = 'server_disk';
      return res.config;
    } catch {
      this.storageMode = 'browser_offline_cache';
      const current = await this.listWorldConfigs();
      const base = input.isOod ? OOD_DOMAIN_CONFIG : NOMINAL_DOMAIN_CONFIG;
      const record: WorldConfigRecord = {
        id: input.id || `world_${Date.now()}`,
        name: input.name,
        version: input.version || '1.0.0',
        createdAtIso: new Date().toISOString(),
        isOod: Boolean(input.isOod),
        domainConfig: {
          ...base,
          ...(input.domainConfig ?? {}),
        },
        notes: input.notes || '',
      };
      const updated = [...current.filter((c) => c.id !== record.id), record];
      localStorage.setItem(LS_WORLD_KEY, JSON.stringify(updated));
      return record;
    }
  }
}
